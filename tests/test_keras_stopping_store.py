from __future__ import annotations

import multiprocessing
import os
import unittest
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maslosoft_everbest import (
    CheckpointRef,
    CompetingWriterError,
    EvaluationData,
    EvaluationError,
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    InvalidMetricsError,
    MissingEvaluationDataError,
    ModelStore,
    StorageError,
    UnsupportedSchemaError,
    _record_io,
)

HAS_INTEGRATION = find_spec("tensorflow") is not None and find_spec("keras") is not None
if HAS_INTEGRATION:
    import keras
    import tensorflow as tf

    from maslosoft_everbest.keras import PersistentEarlyStopping

SPEC = EvaluationSpec("fixed", "mse-and-absolute-error")


def absolute_error(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return keras.ops.abs(y_pred - y_true)


def _model(weight: float) -> keras.Model:
    layer = keras.layers.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(weight))
    model = keras.Sequential([keras.Input(shape=(1,)), layer])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.0), loss="mse", metrics=[absolute_error], run_eagerly=True)
    return model


def _data() -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(([[1.0]], [[0.0]])).batch(1)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return dataset.with_options(options)


def _fit(model: keras.Model, *callbacks: keras.callbacks.Callback) -> None:
    data = _data()
    model.fit(data, validation_data=data, epochs=1, callbacks=list(callbacks), verbose=0)


def _restart(checkpoint: CheckpointRef) -> None:
    store = ModelStore(checkpoint.store_root)
    stopping = PersistentEarlyStopping(store=store, model_id=checkpoint.model_id, evaluation=SPEC, monitor="val_loss", mode="min")
    _fit(_model(5.0), stopping)
    if stopping.best_checkpoint != checkpoint or store.current(checkpoint.model_id) != checkpoint:
        raise AssertionError("A restarted fit replaced the better saved model")


@unittest.skipUnless(HAS_INTEGRATION, "requires the tensorflow extra")
class CallbackStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.store = ModelStore(self.directory / "store")
        source = self.directory / "legacy.keras"
        _model(1.0).save(source)
        self.ref = self.store.adopt("example", source)

    def seed(self, spec: EvaluationSpec, metrics: dict[str, float]) -> EvaluationRecord:
        record = EvaluationRecord(self.ref, spec, metrics, datetime.now(UTC), EvaluationOrigin.EVALUATE)
        with self.store.writer("example") as owner:
            owner.write_record(record)
        return record

    def stopping(self) -> PersistentEarlyStopping:
        return PersistentEarlyStopping(store=self.store, model_id="example", evaluation=SPEC, monitor="val_loss", mode="min")

    def test_changed_spec_backfills_with_custom_objects_before_first_update(self) -> None:
        previous = self.seed(EvaluationSpec("earlier", SPEC.protocol_id), {"loss": 100.0, "absolute_error": 10.0})
        live = _model(2.0)
        observed_iterations: list[int] = []

        def data_factory() -> EvaluationData:
            observed_iterations.append(int(live.optimizer.iterations.numpy()))
            return EvaluationData(_data())

        stopping = PersistentEarlyStopping(
            store=self.store,
            model_id="example",
            evaluation=SPEC,
            monitor="val_absolute_error",
            mode="min",
            data_factory=data_factory,
            custom_objects={"absolute_error": absolute_error},
        )
        _fit(live, stopping)
        self.assertEqual(observed_iterations, [0])
        self.assertEqual(int(live.optimizer.iterations.numpy()), 1)
        self.assertEqual(self.store.current("example"), self.ref)
        prepared = self.store.read_record(self.ref, SPEC)
        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertEqual((prepared.metrics, prepared.origin), ({"absolute_error": 1.0, "loss": 1.0}, EvaluationOrigin.EVALUATE))
        self.assertEqual(self.store.read_record(self.ref, previous.evaluation), previous)

    def test_startup_failures_abort_before_training(self) -> None:
        live = _model(2.0)
        stopping = self.stopping()
        with self.assertRaises(MissingEvaluationDataError):
            _fit(live, stopping)
        self.assertEqual(int(live.optimizer.iterations.numpy()), 0)
        self.assertIsNone(self.store.read_record(self.ref, SPEC))

        def broken_factory() -> EvaluationData:
            raise ValueError("the validation window is unavailable")

        with self.assertRaises(EvaluationError):
            _fit(
                live,
                PersistentEarlyStopping(
                    store=self.store,
                    model_id="example",
                    evaluation=SPEC,
                    mode="min",
                    data_factory=broken_factory,
                    custom_objects={"absolute_error": absolute_error},
                ),
            )
        self.assertEqual(int(live.optimizer.iterations.numpy()), 0)
        self.assertIsNone(self.store.read_record(self.ref, SPEC))
        self.assertEqual(self.store.current("example"), self.ref)

        incomplete = self.seed(SPEC, {"absolute_error": 1.0})
        with self.assertRaises(InvalidMetricsError):
            _fit(live, stopping)
        self.assertEqual(int(live.optimizer.iterations.numpy()), 0)
        self.assertEqual(self.store.read_record(self.ref, SPEC), incomplete)

        path = self.ref.path.parent / "metrics" / f"{SPEC.fingerprint}.json"
        path.write_text('{"schema_version":2}', encoding="utf-8")
        with self.assertRaises(UnsupportedSchemaError):
            _fit(live, stopping)
        self.assertEqual(int(live.optimizer.iterations.numpy()), 0)
        self.assertEqual(path.read_text(encoding="utf-8"), '{"schema_version":2}')
        self.assertEqual(self.store.current("example"), self.ref)

    def test_promotion_rechecks_a_concurrently_advanced_pointer(self) -> None:
        self.seed(SPEC, {"loss": 1.0})
        stopping = self.stopping()

        def fit_with_new_incumbent(weight: float) -> CheckpointRef:
            replacement_model = _model(weight)
            replacement: CheckpointRef | None = None

            def publish(epoch: int, logs: dict[str, float] | None = None) -> None:
                nonlocal replacement
                with self.store.writer("example") as owner:
                    replacement = owner.publish(
                        replacement_model.save,
                        lambda ref: EvaluationRecord(ref, SPEC, {"loss": weight**2}, datetime.now(UTC), EvaluationOrigin.EVALUATE),
                    )

            _fit(_model(0.5), stopping, keras.callbacks.LambdaCallback(on_epoch_begin=publish))
            assert replacement is not None
            self.assertEqual(stopping.best_checkpoint, self.store.current("example"))
            return replacement

        # Candidate loss .25 must lose to a concurrent score of 0, then beat a concurrent score of 9.
        improved_incumbent = fit_with_new_incumbent(0.0)
        self.assertEqual(self.store.current("example"), improved_incumbent)
        weakened_incumbent = fit_with_new_incumbent(3.0)
        current = self.store.current("example")
        self.assertNotEqual(current, weakened_incumbent)
        record = self.store.read_record(current, SPEC)
        assert record is not None
        self.assertEqual(record.metrics["loss"], 0.25)

    def test_contention_and_failed_writes_preserve_incumbent_without_train_end(self) -> None:
        original = self.seed(SPEC, {"loss": 1.0})
        live = _model(0.0)
        stopping = self.stopping()
        stopping.set_model(live)
        stopping.set_params({"epochs": 1, "steps": 1})
        stopping.on_train_begin()
        stopping.on_epoch_begin(0)
        stopping.on_test_begin()
        stopping.on_test_end({"loss": 0.0})
        with self.store.writer("example"), self.assertRaises(CompetingWriterError):
            stopping.on_epoch_end(0, {"val_loss": 0.0})
        for failure in (
            patch.object(live, "save", side_effect=OSError("model serialization failed")),
            patch.object(_record_io, "write_staged_record", side_effect=OSError("metric write failed")),
        ):
            with failure as failing_write, self.assertRaisesRegex(StorageError, "example"):
                _fit(live, stopping)
            failing_write.assert_called_once()
            self.assertEqual(self.store.current("example"), self.ref)
            self.assertEqual(self.store.read_record(self.ref, SPEC), original)

        self.assert_restart_retains(self.ref)

    def test_interruption_after_pointer_replacement_exposes_the_committed_winner(self) -> None:
        self.seed(SPEC, {"loss": 1.0})
        stopping = self.stopping()
        replace = os.replace

        def interrupt_after_pointer(source: Path, destination: Path) -> None:
            replace(source, destination)
            if Path(destination).name == "current.json":
                raise KeyboardInterrupt("interrupted after pointer replacement")

        with patch("os.replace", interrupt_after_pointer), self.assertRaisesRegex(KeyboardInterrupt, "after pointer replacement"):
            _fit(_model(0.0), stopping)
        winner = self.store.current("example")
        self.assertNotEqual(winner, self.ref)
        self.assertEqual(stopping.best_checkpoint, winner)
        artifact = self.store.load_checkpoint(winner, evaluation=SPEC, custom_objects={"absolute_error": absolute_error})
        self.assertEqual(artifact.record.metrics, {"loss": 0.0, "absolute_error": 0.0})
        self.assertEqual(artifact.record.origin, EvaluationOrigin.FIT_VALIDATION)
        self.assertEqual(artifact.record.epoch, 0)
        self.assertEqual(artifact.model.get_weights()[0].item(), 0.0)
        self.assertEqual(int(artifact.model.optimizer.iterations.numpy()), 1)
        _restart(winner)

    def test_completed_promotion_survives_an_exception_in_a_later_callback(self) -> None:
        self.seed(SPEC, {"loss": 1.0})

        def interrupt(epoch: int, logs: dict[str, float] | None = None) -> None:
            raise RuntimeError("interrupted after validation")

        stopping = self.stopping()
        with self.assertRaisesRegex(RuntimeError, "interrupted after validation"):
            _fit(_model(0.0), stopping, keras.callbacks.LambdaCallback(on_epoch_end=interrupt))
        winner = self.store.current("example")
        self.assertNotEqual(winner, self.ref)
        self.assertEqual(stopping.best_checkpoint, winner)
        record = self.store.read_record(winner, SPEC)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual((record.epoch, record.metrics["loss"]), (0, 0.0))
        self.assert_restart_retains(winner)

    def assert_restart_retains(self, checkpoint: CheckpointRef) -> None:
        process = multiprocessing.get_context("spawn").Process(target=_restart, args=(checkpoint,))
        process.start()
        try:
            process.join(30)
            self.assertFalse(process.is_alive(), "A restarted fit blocked acquiring writer ownership")
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
