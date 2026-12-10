from __future__ import annotations

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from unittest.mock import patch

from maslosoft_everbest import EvaluationOrigin, EvaluationRecord, EvaluationSpec, InvalidMetricsError, MissingCheckpointError, ModelStore

HAS_INTEGRATION = find_spec("tensorflow") is not None and find_spec("keras") is not None
if HAS_INTEGRATION:
    import keras
    import numpy as np
    import tensorflow as tf

    from maslosoft_everbest.keras import PersistentEarlyStopping


@unittest.skipUnless(HAS_INTEGRATION, "requires the tensorflow extra")
class PersistentStoppingPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = ModelStore(Path(directory.name) / "store")
        self.spec = EvaluationSpec("fixed", "score-v1")
        self.model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1)])
        self.model.compile(optimizer="sgd", loss="mse")

    def stopping(
        self, model_id: str = "model", *, mode: Literal["min", "max"] = "min", patience: int = 1, start_from_epoch: int = 0, min_delta: float = 0
    ) -> PersistentEarlyStopping:
        return PersistentEarlyStopping(
            store=self.store,
            model_id=model_id,
            evaluation=self.spec,
            monitor="val_score",
            mode=mode,
            patience=patience,
            start_from_epoch=start_from_epoch,
            min_delta=min_delta,
        )

    def begin(self, callback: PersistentEarlyStopping) -> None:
        self.model.stop_training = False
        callback.set_model(self.model)
        callback.set_params({"epochs": 20, "steps": 1, "verbose": 0})
        callback.on_train_begin({})

    def epoch(self, callback: PersistentEarlyStopping, index: int, score: float) -> None:
        callback.on_epoch_begin(index, {})
        callback.on_test_begin({})
        callback.on_test_end({"score": score, "loss": 7.0})
        logs = {"score": -1.0, "val_score": score, "val_loss": 7.0}
        original = dict(logs)
        callback.on_epoch_end(index, logs)
        self.assertEqual(logs, original)

    def winner(self, model_id: str = "model") -> EvaluationRecord:
        record = self.store.read_record(self.store.current(model_id), self.spec)
        self.assertIsNotNone(record)
        assert record is not None
        return record

    def test_strict_min_and_max_retain_incumbent_on_ties(self) -> None:
        for mode, worse, better in (("min", 5.0, 3.0), ("max", 3.0, 5.0)):
            with self.subTest(mode=mode):
                callback = self.stopping(mode, mode=mode, patience=8)
                self.begin(callback)
                self.epoch(callback, 0, 4.0)
                first = self.winner(mode)
                self.assertEqual(first.metrics, {"score": 4.0, "loss": 7.0})
                for epoch, candidate in ((1, worse), (2, 4.0)):
                    self.epoch(callback, epoch, candidate)
                    self.assertEqual(self.winner(mode), first)
                self.epoch(callback, 3, better)
                winner = self.winner(mode)
                self.assertEqual((winner.epoch, winner.origin, winner.run_id), (3, EvaluationOrigin.FIT_VALIDATION, first.run_id))
                self.assertEqual(winner.metrics["score"], better)
                self.assertNotEqual(winner.checkpoint, first.checkpoint)
                callback.on_train_end({})
                self.assertEqual(self.winner(mode), winner)
                self.assertEqual(callback.best_checkpoint, winner.checkpoint)

    def test_smaller_improvement_than_min_delta_is_saved_on_the_stopping_epoch(self) -> None:
        callback = self.stopping(min_delta=0.25, patience=1)
        self.begin(callback)
        stopper = keras.callbacks.EarlyStopping
        with patch.object(stopper, "on_epoch_end", autospec=True, side_effect=stopper.on_epoch_end) as epoch_end:
            self.epoch(callback, 0, 2.0)
            self.assertFalse(self.model.stop_training)
            self.epoch(callback, 1, 1.875)
        self.assertEqual(epoch_end.call_count, 2)
        self.assertTrue(self.model.stop_training)
        record = self.winner()
        self.assertEqual((record.epoch, record.metrics["score"]), (1, 1.875))
        callback.on_train_end({})
        self.assertEqual(callback.best_checkpoint, record.checkpoint)
        self.assertEqual(self.winner(), record)

    def test_ema_optimizer_without_weight_swapping_saves_validated_weights_and_optimizer(self) -> None:
        model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1, use_bias=False, kernel_initializer="ones")])
        model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.25, use_ema=True, ema_momentum=0.5), loss="mse")
        dataset = tf.data.Dataset.from_tensor_slices(([[1.0], [1.0]], [[0.0], [0.0]])).batch(1)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        dataset = dataset.with_options(options)
        stopping = PersistentEarlyStopping(store=self.store, model_id="model", evaluation=self.spec, mode="min")
        optimizer_state: list[np.ndarray] = []

        def capture(epoch: int, logs: dict[str, float] | None = None) -> None:
            optimizer_state.extend(variable.numpy().copy() for variable in model.optimizer.variables)

        history = model.fit(
            dataset, validation_data=dataset, epochs=1, callbacks=[stopping, keras.callbacks.LambdaCallback(on_epoch_end=capture)], verbose=0
        )
        checkpoint = stopping.best_checkpoint
        assert checkpoint is not None
        restored = self.store.load_checkpoint(checkpoint, evaluation=self.spec)
        loss = restored.record.metrics["loss"]
        self.assertEqual(loss, history.history["val_loss"][0])
        self.assertEqual(loss, restored.model.evaluate(dataset, verbose=0))
        # Keras finalizes the live model with averaged weights after the last epoch callback.
        self.assertNotEqual(loss, model.evaluate(dataset, verbose=0))
        self.assertEqual(int(restored.model.optimizer.iterations.numpy()), 2)
        self.assertGreater(len(optimizer_state), 2)
        for expected, actual in zip(optimizer_state, restored.model.optimizer.variables, strict=True):
            np.testing.assert_array_equal(expected, actual.numpy())

    def test_warmup_and_reuse_of_same_callback_with_nonzero_epoch(self) -> None:
        callback = self.stopping(start_from_epoch=3, patience=1)
        self.begin(callback)
        self.epoch(callback, 1, 2.0)
        warmup = self.winner()
        self.assertEqual(warmup.epoch, 1)
        for index in (2, 3):
            self.epoch(callback, index, 5.0)
            self.assertFalse(self.model.stop_training)
        self.epoch(callback, 4, 6.0)
        self.assertTrue(self.model.stop_training)
        callback.on_train_end({})
        self.assertEqual(self.winner(), warmup)

        self.begin(callback)
        for index, value in ((8, 10.0), (9, 9.0)):
            self.epoch(callback, index, value)
            self.assertFalse(self.model.stop_training)
            self.assertEqual(self.winner(), warmup)
        self.epoch(callback, 10, 1.5)
        new = self.winner()
        self.assertEqual(new.epoch, 10)
        self.assertNotEqual(new.run_id, warmup.run_id)
        self.epoch(callback, 11, 1.5)
        self.assertTrue(self.model.stop_training)
        callback.on_train_end({})
        self.assertEqual(self.winner(), new)

    def test_invalid_or_missing_validation_cannot_promote(self) -> None:
        callback = self.stopping()
        self.begin(callback)
        self.epoch(callback, 0, 2.0)
        incumbent = self.winner()
        for case, validation, epoch_logs in (
            ("validation skipped", None, {"val_score": 0.1}),
            ("training name collision", {"val_score": 2.0}, {"val_score": 0.1, "val_val_score": 2.0}),
            ("monitor absent", {"score": 0.1}, {"score": 0.1}),
            ("epoch score disagrees with validation", {"score": 2.0}, {"val_score": 0.1}),
            ("secondary metric absent", {"score": 0.1, "mae": 0.5}, {"val_score": 0.1}),
            ("nonfinite monitor", {"score": float("nan")}, {"val_score": float("nan")}),
            ("nonfinite secondary metric", {"score": 0.1, "mae": float("inf")}, {"val_score": 0.1, "val_mae": float("inf")}),
            ("vector metric", {"score": [0.1]}, {"val_score": [0.1]}),
            ("boolean metric", {"score": True}, {"val_score": True}),
        ):
            with self.subTest(case=case):
                if validation is not None:
                    self.begin(callback)
                callback.on_epoch_begin(1, {})
                with self.assertRaises(InvalidMetricsError):
                    if validation is not None:
                        callback.on_test_begin({})
                        callback.on_test_end(validation)
                    callback.on_epoch_end(1, epoch_logs)
                self.assertEqual(self.winner(), incumbent)
        callback.on_train_end({})
        self.assertEqual(self.winner(), incumbent)

    def test_zero_epochs_delegate_begin_and_end_and_leave_no_checkpoint(self) -> None:
        stopper = keras.callbacks.EarlyStopping
        with (
            patch.object(stopper, "set_params", autospec=True, side_effect=stopper.set_params) as set_params,
            patch.object(stopper, "set_model", autospec=True, side_effect=stopper.set_model) as set_model,
            patch.object(stopper, "on_train_begin", autospec=True, side_effect=stopper.on_train_begin) as begin,
            patch.object(stopper, "on_train_end", autospec=True, side_effect=stopper.on_train_end) as end,
            patch.object(stopper, "on_epoch_end", autospec=True, side_effect=stopper.on_epoch_end) as epoch_end,
        ):
            callback = self.stopping()
            self.begin(callback)
            callback.on_train_end({})
        set_params.assert_called_once()
        set_model.assert_called_once()
        begin.assert_called_once()
        end.assert_called_once()
        epoch_end.assert_not_called()
        self.assertIsNone(callback.best_checkpoint)
        with self.assertRaises(MissingCheckpointError):
            self.store.current("model")

    def test_invalid_configuration_fails_before_fit(self) -> None:
        with self.assertRaises(TypeError):
            PersistentEarlyStopping(store=self.store, model_id="model", evaluation=self.spec, monitor="val_score")
        arguments = {"store": self.store, "model_id": "model", "evaluation": self.spec, "monitor": "val_score", "mode": "min"}
        for overrides in (
            {"monitor": "loss"},
            {"monitor": "val_"},
            {"mode": "auto"},
            {"patience": -1},
            {"start_from_epoch": -1},
            {"min_delta": -1.0},
            {"min_delta": float("nan")},
            {"min_delta": float("inf")},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                PersistentEarlyStopping(**(arguments | overrides))
