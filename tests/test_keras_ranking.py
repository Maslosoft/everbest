import hashlib
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

import maslosoft_everbest
from maslosoft_everbest import EvaluationData, EvaluationRecord, EvaluationSpec, ModelStore, maybe_evaluate

HAS_INTEGRATION = find_spec("tensorflow") is not None and find_spec("keras") is not None
if HAS_INTEGRATION:
    import keras
    import tensorflow as tf

    from maslosoft_everbest.keras import PersistentEarlyStopping


@unittest.skipUnless(HAS_INTEGRATION, "requires the tensorflow extra")
class KerasRankingTests(unittest.TestCase):
    def test_inference_loads_only_the_ranked_revisions_after_a_new_fit(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        store = ModelStore(root / "store")
        spec = EvaluationSpec("fixed", "mse-and-mae")
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        data = tf.data.Dataset.from_tensors(([[1.0]], [[0.0]])).with_options(options)

        def validation() -> EvaluationData:
            return EvaluationData(data)

        layer = keras.layers.Dense(1, use_bias=False)
        model = keras.Sequential([keras.Input(shape=(1,)), layer])
        model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.25), loss="mse", metrics=["mae"], run_eagerly=True)
        for model_id, weight in (("alpha", 2.0), ("bravo", 7.0), ("charlie", -1.0)):
            layer.kernel.assign([[weight]])
            source = root / f"{model_id}.keras"
            model.save(source)
            store.adopt(model_id, source)

        training = store.load("charlie", evaluation=spec, data_factory=validation)
        for model_id in ("alpha", "bravo"):
            maybe_evaluate(store.current(model_id), evaluation=spec, data_factory=validation)

        # A separate base-only process passes the exact ranked revisions back as JSON.
        copytree(Path(maslosoft_everbest.__file__).parent, root / "maslosoft_everbest")
        probe = dedent("""
            import sys
            from importlib.util import find_spec
            sys.path.insert(0, sys.argv[1])
            assert find_spec("keras") is None and find_spec("tensorflow") is None
            from maslosoft_everbest import EvaluationSpec, ModelStore, rank_models
            records = ModelStore(sys.argv[2]).list_metrics(evaluation=EvaluationSpec(sys.argv[3], sys.argv[4]))
            for record in rank_models(records, metric="mae", mode="min", top_k=2):
                print(record.to_json())
            """)
        output = subprocess.check_output(
            [sys.executable, "-IBS", "-c", probe, str(root), str(store.root), spec.dataset_id, spec.protocol_id], text=True
        )
        ranked = [EvaluationRecord.from_json(line) for line in output.splitlines()]
        self.assertEqual([(record.checkpoint.model_id, record.metrics["mae"]) for record in ranked], [("charlie", 1.0), ("alpha", 2.0)])
        self.assertEqual(ranked[0], training.record)

        stopping = PersistentEarlyStopping(store=store, model_id="charlie", evaluation=spec, monitor="val_mae", mode="min")
        training.model.fit(data, validation_data=data, callbacks=[stopping], epochs=1, verbose=0)
        current = maybe_evaluate(store.current("charlie"), evaluation=spec)
        self.assertNotEqual(current.checkpoint, ranked[0].checkpoint)
        self.assertEqual(current.metrics["mae"], 0.5)
        self.assertEqual(hashlib.sha256((root / "charlie.keras").read_bytes()).hexdigest(), training.checkpoint.sha256)

        reader = ModelStore(store.root)
        with (
            patch.object(keras.saving, "load_model", wraps=keras.saving.load_model) as load,
            patch.object(keras.Model, "evaluate", side_effect=AssertionError("inference evaluated a prepared checkpoint")),
        ):
            selected = [reader.load_checkpoint(record.checkpoint, evaluation=spec, compile=False) for record in ranked]
        self.assertEqual([call.args[0] for call in load.call_args_list], [record.checkpoint.path for record in ranked])
        self.assertEqual([artifact.record for artifact in selected], ranked)
        self.assertTrue(all(not artifact.model.compiled for artifact in selected))
        self.assertEqual([artifact.model(tf.constant([[1.0]]), training=False).numpy().item() for artifact in selected], [-1.0, 2.0])
