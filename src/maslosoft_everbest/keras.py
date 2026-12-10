"""Keras 3 callbacks for TensorFlow-backed training."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from operator import gt, lt
from typing import Literal
from uuid import uuid4

from ._keras_io import _check_evaluation_model, _metric_values, _require_tensorflow_backend
from .checkpoint_ref import CheckpointRef, _validate_component
from .errors import IntegrationError, InvalidMetricsError
from .evaluation import _evaluate_owned
from .evaluation_data import EvaluationDataFactory
from .evaluation_record import EvaluationOrigin, EvaluationRecord
from .evaluation_spec import EvaluationSpec
from .model_store import ModelStore, _ModelWriter

try:
    import keras
except ModuleNotFoundError as exc:
    if exc.name not in ("keras", "tensorflow"):
        raise
    raise IntegrationError("PersistentEarlyStopping requires Keras 3 with TensorFlow. Install maslosoft-everbest[tensorflow].") from exc


class PersistentEarlyStopping(keras.callbacks.Callback):  # type: ignore[misc]  # Keras 3.10 ships without type annotations.
    """Stop within each fit and immediately publish strictly better validation epochs."""

    def __init__(
        self,
        *,
        store: ModelStore,
        model_id: str,
        evaluation: EvaluationSpec,
        mode: Literal["min", "max"],
        monitor: str = "val_loss",
        patience: int = 0,
        min_delta: float = 0.0,
        start_from_epoch: int = 0,
        data_factory: EvaluationDataFactory | None = None,
        custom_objects: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        _require_tensorflow_backend()
        _validate_component("model_id", model_id)
        if not isinstance(evaluation, EvaluationSpec):
            raise TypeError("evaluation must be an EvaluationSpec")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        if not isinstance(monitor, str) or not monitor.startswith("val_") or not monitor[4:].strip():
            raise ValueError("monitor must be a validation metric beginning with 'val_', such as 'val_loss'")
        for name, value in (("patience", patience), ("start_from_epoch", start_from_epoch)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if isinstance(min_delta, bool) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be a finite nonnegative number")

        self._store = store
        self._model_id = model_id
        self._evaluation = evaluation
        self._data_factory = data_factory
        self._custom_objects = custom_objects
        self._metric = monitor.removeprefix("val_")
        self._improves = lt if mode == "min" else gt
        self._stopper = keras.callbacks.EarlyStopping(
            monitor=monitor, mode=mode, patience=patience, min_delta=min_delta, start_from_epoch=start_from_epoch, restore_best_weights=False
        )
        self._run_id: str | None = None
        self._best_checkpoint: CheckpointRef | None = None
        self._validation_logs: dict[str, object] = {}

    @property
    def best_checkpoint(self) -> CheckpointRef | None:
        """The exact committed revision most recently selected or observed by this callback."""
        return self._best_checkpoint

    def set_model(self, model: keras.Model) -> None:
        super().set_model(model)
        self._stopper.set_model(model)

    def set_params(self, params: dict[str, object]) -> None:
        super().set_params(params)
        self._stopper.set_params(params)

    def on_train_begin(self, logs: dict[str, object] | None = None) -> None:
        import tensorflow as tf

        self._run_id = None
        self._best_checkpoint = None
        self._validation_logs.clear()
        _check_evaluation_model(self.model, f"Training model {self._model_id!r}")
        if isinstance(self.model.distribute_strategy, (tf.distribute.MultiWorkerMirroredStrategy, tf.distribute.ParameterServerStrategy)):
            raise IntegrationError("PersistentEarlyStopping requires single-worker training")

        self._stopper.on_train_begin(logs)
        with self._store.writer(self._model_id) as owner:
            self._incumbent_score(owner)
            self._best_checkpoint = owner.current
        self._run_id = uuid4().hex

    def _score(self, metrics: Mapping[str, float]) -> float:
        try:
            return metrics[self._metric]
        except KeyError as exc:
            raise InvalidMetricsError(f"Missing validation metric {self._metric!r} for model {self._model_id!r}") from exc

    def _incumbent_score(self, owner: _ModelWriter) -> float | None:
        checkpoint = owner.current
        if checkpoint is None:
            return None
        record = _evaluate_owned(
            owner, checkpoint, evaluation=self._evaluation, data_factory=self._data_factory, custom_objects=self._custom_objects, refresh=False
        )
        return self._score(record.metrics)

    def on_epoch_begin(self, epoch: int, logs: dict[str, object] | None = None) -> None:
        self._validation_logs.clear()

    def on_test_end(self, logs: dict[str, object] | None = None) -> None:
        self._validation_logs = dict(logs or {})

    def _epoch_metrics(self, epoch: int, logs: dict[str, object] | None) -> Mapping[str, float]:
        if not self._validation_logs or logs is None:
            raise InvalidMetricsError(f"Model {self._model_id!r} requires completed validation at every epoch (missing at epoch {epoch})")
        try:
            metrics = _metric_values({name: logs[f"val_{name}"] for name in self._validation_logs})
            captured = _metric_values(self._validation_logs)
        except KeyError as exc:
            raise InvalidMetricsError(f"Missing validation result {exc} in epoch {epoch} logs for model {self._model_id!r}") from exc
        except InvalidMetricsError as exc:
            raise InvalidMetricsError(f"Invalid validation results at epoch {epoch} for model {self._model_id!r}: {exc}") from exc
        if metrics != captured:
            raise InvalidMetricsError(f"Epoch {epoch} logs for model {self._model_id!r} differ from the completed validation results")
        return metrics

    def on_epoch_end(self, epoch: int, logs: dict[str, object] | None = None) -> None:
        if self._run_id is None:
            raise RuntimeError("Call on_train_begin before selecting a validation epoch")
        metrics = self._epoch_metrics(epoch, logs)
        candidate = self._score(metrics)
        self._stopper.on_epoch_end(epoch, logs)
        with self._store.writer(self._model_id) as owner:
            incumbent = self._incumbent_score(owner)
            self._best_checkpoint = owner.current
            if incumbent is not None and not self._improves(candidate, incumbent):
                return

            def make_record(ref: CheckpointRef) -> EvaluationRecord:
                return EvaluationRecord(ref, self._evaluation, metrics, datetime.now(UTC), EvaluationOrigin.FIT_VALIDATION, self._run_id, epoch)

            try:
                owner.publish(self.model.save, make_record)
            finally:
                # The pointer may already have advanced when publication is interrupted.
                self._best_checkpoint = owner.current

    def on_train_end(self, logs: dict[str, object] | None = None) -> None:
        self._stopper.on_train_end(logs)
        self._validation_logs.clear()
        self._run_id = None
