from __future__ import annotations

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from maslosoft_everbest import CheckpointRef, EvaluationData, EvaluationOrigin, EvaluationSpec, ModelStore, evaluate

HAS_INTEGRATION = find_spec("tensorflow") is not None and find_spec("keras") is not None
if HAS_INTEGRATION:
    import keras
    import numpy as np
    import tensorflow as tf


@unittest.skipUnless(HAS_INTEGRATION, "requires the tensorflow extra")
class PersistentFitTests(unittest.TestCase):
    def test_strict_cross_fit_promotion_reloads_exact_weights_and_optimizer(self) -> None:
        from maslosoft_everbest.keras import PersistentEarlyStopping

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        store = ModelStore(root / "store")
        spec = EvaluationSpec("fixed-validation", "signed-input-mae")
        x = np.ones((1, 1), dtype="float32")
        y = np.zeros_like(x)

        def dataset(labels: np.ndarray) -> tf.data.Dataset:
            options = tf.data.Options()
            options.threading.private_threadpool_size = 1
            return tf.data.Dataset.from_tensor_slices((x, labels)).batch(1).with_options(options)

        training = dataset(np.ones_like(y))
        validation = dataset(y)
        dense = keras.layers.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(0.012))
        model = keras.Sequential([keras.Input(shape=(1,)), dense])
        # Each epoch starts with a known weight. Adam accumulates real moments and iterations at zero learning rate.
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0), loss="mse", metrics=[keras.metrics.MeanAbsoluteError(name="val_score")])
        model.optimizer.build(model.trainable_variables)
        source = root / "initial.keras"
        model.save(source)
        initial = store.adopt("example", source)
        initial_record = evaluate(initial, evaluation=spec, data_factory=lambda: EvaluationData(validation))
        self.assertAlmostEqual(initial_record.metrics["val_score"], 0.012)
        initial_predictions = model(x, training=False).numpy()
        unused = Mock(side_effect=AssertionError("cached incumbent requested evaluation data"))
        callback = PersistentEarlyStopping(
            store=store, model_id="example", evaluation=spec, data_factory=unused, monitor="val_val_score", mode="min", patience=10
        )
        observed: list[CheckpointRef] = []
        optimizer_snapshots: list[list[np.ndarray]] = []

        def fit(scores: list[float], initial_epoch: int = 0) -> keras.callbacks.History:
            def set_weight(epoch: int, logs: dict[str, float] | None = None) -> None:
                dense.kernel.assign([[scores[epoch - initial_epoch]]])

            def observe(epoch: int, logs: dict[str, float] | None = None) -> None:
                observed.append(store.current("example"))
                optimizer_snapshots.append([variable.numpy().copy() for variable in model.optimizer.variables])

            callbacks = [keras.callbacks.LambdaCallback(on_epoch_begin=set_weight), callback, keras.callbacks.LambdaCallback(on_epoch_end=observe)]
            return model.fit(
                training, validation_data=validation, initial_epoch=initial_epoch, epochs=initial_epoch + len(scores), callbacks=callbacks, verbose=0
            )

        with patch.object(keras.Model, "evaluate", autospec=True, side_effect=keras.Model.evaluate) as validation_pass:
            worse = fit([0.020, 0.017, 0.014])
            np.testing.assert_allclose(worse.history["val_val_score"], [0.020, 0.017, 0.014])
            self.assertEqual(observed, [initial] * 3)
            self.assertEqual(store.read_record(initial, spec), initial_record)
            unchanged = store.load("example", evaluation=spec)
            np.testing.assert_array_equal(unchanged.model(x, training=False).numpy(), initial_predictions)

            history = fit([0.011, 0.013], initial_epoch=7)
            np.testing.assert_allclose(history.history["val_val_score"], [0.011, 0.013])
            selected = observed[3]
            self.assertNotEqual(selected, initial)
            self.assertEqual(observed[4], selected)
            self.assertEqual(callback.best_checkpoint, selected)
            self.assertEqual(set(initial.path.parent.parent.iterdir()), {initial.path.parent, selected.path.parent})
            self.assertEqual(validation_pass.call_count, 5)
            unused.assert_not_called()

        selected_record = store.read_record(selected, spec)
        assert selected_record is not None
        self.assertEqual((selected_record.origin, selected_record.epoch), (EvaluationOrigin.FIT_VALIDATION, 7))
        self.assertEqual(set(selected_record.metrics), {"loss", "val_score"})
        self.assertAlmostEqual(selected_record.metrics["val_score"], 0.011)
        self.assertEqual(selected_record.metrics["loss"], history.history["val_loss"][0])
        self.assertEqual(selected_record.metrics["val_score"], history.history["val_val_score"][0])
        self.assertNotEqual(history.history["val_score"][0], history.history["val_val_score"][0])
        self.assertAlmostEqual(float(model(x, training=False).numpy()[0, 0]), 0.013)

        fit([0.010])
        self.assertNotEqual(store.current("example"), selected)
        restored = store.load_checkpoint(selected, evaluation=spec)
        self.assertEqual(restored.record, selected_record)
        np.testing.assert_array_equal(restored.model(x, training=False).numpy(), np.full_like(x, 0.011))
        self.assertEqual(int(restored.model.optimizer.iterations.numpy()), 4)
        self.assertGreater(len(optimizer_snapshots[3]), 2)
        for actual, expected in zip(restored.model.optimizer.variables, optimizer_snapshots[3], strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected)
