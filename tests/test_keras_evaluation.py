from __future__ import annotations

import hashlib
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from maslosoft_everbest import (
    CheckpointRef,
    EvaluationData,
    EvaluationError,
    EvaluationOrigin,
    EvaluationSpec,
    IntegrationError,
    InvalidMetricsError,
    ModelStore,
    evaluate,
    maybe_evaluate,
)

HAS_INTEGRATION = find_spec("tensorflow") is not None and find_spec("keras") is not None
if HAS_INTEGRATION:
    import keras
    import numpy as np
    import tensorflow as tf


@unittest.skipUnless(HAS_INTEGRATION, "requires the tensorflow extra")
class KerasEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.store = ModelStore(self.directory / "store")
        self.spec = EvaluationSpec("fixed-examples", "weighted-regression")
        self.x = np.array([[1.0], [3.0]], dtype="float32")
        self.y = np.zeros_like(self.x)

    def scalar_model(self, *, compiled: bool = True) -> keras.Model:
        layer = keras.layers.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(2.0))
        model = keras.Sequential([keras.Input(shape=(1,)), layer])
        if compiled:
            model.compile(optimizer="sgd", loss="mse", metrics=["mae"])
        return model

    def adopt(self, model: keras.Model) -> CheckpointRef:
        source = self.directory / "legacy.keras"
        model.save(source)
        return self.store.adopt("example", source)

    def test_first_load_prepares_once_and_returns_a_fresh_inference_model(self) -> None:
        model = self.scalar_model()
        expected_predictions = model(self.x, training=False).numpy()
        ref = self.adopt(model)
        digest = hashlib.sha256(ref.path.read_bytes()).hexdigest()
        factory = Mock(return_value=EvaluationData(self.x, self.y, sample_weight=np.array([0.5, 1.5]), batch_size=1))
        self.assertIsNone(self.store.read_record(ref, self.spec))
        with patch.object(keras.Model, "evaluate", autospec=True, side_effect=keras.Model.evaluate) as run:
            artifact = self.store.load("example", evaluation=self.spec, data_factory=factory, compile=False)
            run.assert_called_once()
            factory.assert_called_once_with()
            disposable = run.call_args.args[0]
            self.assertTrue(disposable.compiled)
            self.assertIsNot(artifact.model, disposable)
            self.assertFalse(artifact.model.compiled)
            np.testing.assert_array_equal(artifact.model(self.x, training=False).numpy(), expected_predictions)
            record = artifact.record
            self.assertEqual((artifact.checkpoint, record.checkpoint, record.evaluation), (ref, ref, self.spec))
            self.assertEqual(record.metrics, {"loss": 28.0, "mae": 4.0})
            self.assertEqual((record.origin, record.run_id, record.epoch), (EvaluationOrigin.EVALUATE, None, None))

            unused = Mock(side_effect=AssertionError("data factory called on cache hit"))
            hit = maybe_evaluate(ref, evaluation=self.spec, data_factory=unused)
            cached = self.store.load_checkpoint(ref, evaluation=self.spec, data_factory=unused, compile=False)
            self.assertEqual(hit, record)
            self.assertEqual(cached.record, record)
            self.assertIsNot(cached.model, artifact.model)
            unused.assert_not_called()
            run.assert_called_once()

            refreshed = evaluate(ref, evaluation=self.spec, data_factory=factory)
            self.assertEqual((run.call_count, factory.call_count), (2, 2))
            self.assertEqual(refreshed.metrics, record.metrics)
            self.assertEqual(self.store.read_record(ref, self.spec), refreshed)
        self.assertEqual(hashlib.sha256(ref.path.read_bytes()).hexdigest(), digest)
        self.assertEqual(self.store.current("example"), ref)

    def test_multi_input_outputs_and_custom_metric_keep_keras_names(self) -> None:
        def signed_residual(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
            return tf.reduce_mean(y_pred - y_true, axis=-1)

        left = keras.Input(shape=(1,), name="left")
        right = keras.Input(shape=(1,), name="right")
        added = keras.layers.Add(name="sum")([left, right])
        difference = keras.layers.Subtract(name="diff")([left, right])
        model = keras.Model([left, right], [added, difference])
        model.compile(optimizer="sgd", loss=["mse", "mae"], metrics=[[signed_residual], ["mae"]])
        ref = self.adopt(model)
        inputs = (self.x, 2 * self.x)
        factory = Mock(return_value=EvaluationData(inputs, (self.y, self.y)))
        with self.assertRaises(IntegrationError):
            self.store.load_checkpoint(ref, evaluation=self.spec, data_factory=factory)
        factory.assert_not_called()
        artifact = self.store.load_checkpoint(ref, evaluation=self.spec, custom_objects={"signed_residual": signed_residual}, data_factory=factory)
        self.assertTrue(artifact.model.compiled)
        self.assertEqual(artifact.record.metrics, {"loss": 47.0, "sum_loss": 45.0, "sum_signed_residual": 6.0, "diff_loss": 2.0, "diff_mae": 2.0})
        with self.assertRaises(IntegrationError):
            evaluate(ref, evaluation=self.spec, data_factory=factory)
        self.assertEqual(self.store.read_record(ref, self.spec), artifact.record)

    def test_weighted_dataset_and_steps_and_failure_preservation(self) -> None:
        ref = self.adopt(self.scalar_model())
        x = np.array([[1.0], [3.0], [7.0], [9.0]], dtype="float32")
        dataset = tf.data.Dataset.from_tensor_slices((x, np.zeros_like(x), [1.0, 0.0, 1.0, 1.0])).batch(2)
        record = maybe_evaluate(ref, evaluation=self.spec, data_factory=lambda: EvaluationData(dataset, steps=1))
        self.assertEqual(record.metrics, {"loss": 2.0, "mae": 4.0})
        record_path = ref.path.parent / "metrics" / f"{self.spec.fingerprint}.json"
        committed = record_path.read_bytes()
        missing_labels = FileNotFoundError("test labels")
        with self.assertRaises(EvaluationError) as caught:
            evaluate(ref, evaluation=self.spec, data_factory=Mock(side_effect=missing_labels))
        self.assertIs(caught.exception.__cause__, missing_labels)
        self.assertEqual(record_path.read_bytes(), committed)
        for bad_data, error in (
            (EvaluationData(dataset, batch_size=3), EvaluationError),
            (EvaluationData(np.zeros((2, 2)), self.y), EvaluationError),
            (EvaluationData(self.x, np.full_like(self.y, np.nan)), InvalidMetricsError),
        ):
            with self.subTest(error=error.__name__):
                factory = Mock(return_value=bad_data)
                with self.assertRaises(error):
                    evaluate(ref, evaluation=self.spec, data_factory=factory)
                self.assertEqual(record_path.read_bytes(), committed)
                self.assertEqual(self.store.read_record(ref, self.spec), record)
                with self.store.writer("example") as owner:
                    self.assertEqual(owner.current, ref)

    def test_uncompiled_checkpoint_cannot_prepare_even_with_inference_load(self) -> None:
        ref = self.adopt(self.scalar_model(compiled=False))
        factory = Mock(return_value=EvaluationData(self.x, self.y))
        with self.assertRaisesRegex(IntegrationError, "compil"):
            self.store.load_checkpoint(ref, evaluation=self.spec, data_factory=factory, compile=False)
        factory.assert_not_called()
        self.assertIsNone(self.store.read_record(ref, self.spec))
        self.assertEqual(self.store.current("example"), ref)

    def test_unusable_saved_loss_configuration_fails_without_fabricated_metrics(self) -> None:
        model = self.scalar_model(compiled=False)
        model.compile(optimizer="sgd")
        ref = self.adopt(model)
        with self.assertRaisesRegex(EvaluationError, "compile configuration") as caught:
            evaluate(ref, evaluation=self.spec, data_factory=lambda: EvaluationData(self.x, self.y))
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.assertIsNone(self.store.read_record(ref, self.spec))
