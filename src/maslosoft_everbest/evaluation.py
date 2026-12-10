"""Evaluation and lazy metric preparation for an exact managed checkpoint."""

from collections.abc import Mapping
from datetime import UTC, datetime

from . import _keras_io
from .checkpoint_ref import CheckpointRef
from .errors import MissingEvaluationDataError
from .evaluation_data import EvaluationDataFactory
from .evaluation_record import EvaluationOrigin, EvaluationRecord
from .evaluation_spec import EvaluationSpec
from .model_store import ModelStore, _RecordWriter


def evaluate(
    checkpoint: CheckpointRef,
    *,
    evaluation: EvaluationSpec,
    data_factory: EvaluationDataFactory | None = None,
    custom_objects: Mapping[str, object] | None = None,
) -> EvaluationRecord:
    """Evaluate the saved revision and atomically refresh the record for this specification."""
    store = ModelStore(checkpoint.store_root)
    with store._record_writer(checkpoint.model_id) as owner:
        return _evaluate_owned(owner, checkpoint, evaluation=evaluation, data_factory=data_factory, custom_objects=custom_objects, refresh=True)


def maybe_evaluate(
    checkpoint: CheckpointRef,
    *,
    evaluation: EvaluationSpec,
    data_factory: EvaluationDataFactory | None = None,
    custom_objects: Mapping[str, object] | None = None,
) -> EvaluationRecord:
    """Return a matching record, computing it only if its key is absent."""
    store = ModelStore(checkpoint.store_root)
    return _maybe_evaluate(store, checkpoint, evaluation=evaluation, data_factory=data_factory, custom_objects=custom_objects)


def _maybe_evaluate(
    store: ModelStore,
    checkpoint: CheckpointRef,
    *,
    evaluation: EvaluationSpec,
    data_factory: EvaluationDataFactory | None,
    custom_objects: Mapping[str, object] | None,
) -> EvaluationRecord:
    record = store.read_record(checkpoint, evaluation)
    if record is not None:
        return record
    with store._record_writer(checkpoint.model_id) as owner:
        return _evaluate_owned(owner, checkpoint, evaluation=evaluation, data_factory=data_factory, custom_objects=custom_objects, refresh=False)


def _evaluate_owned(
    owner: _RecordWriter,
    checkpoint: CheckpointRef,
    *,
    evaluation: EvaluationSpec,
    data_factory: EvaluationDataFactory | None,
    custom_objects: Mapping[str, object] | None,
    refresh: bool,
) -> EvaluationRecord:
    """Recheck under existing ownership before loading a model or constructing data."""
    existing = owner.read_record(checkpoint, evaluation, repair=refresh)
    if not refresh and existing is not None:
        return existing
    if data_factory is None:
        raise MissingEvaluationDataError(f"Supply a data_factory to evaluate model {checkpoint.model_id!r}, revision {checkpoint.revision!r}")

    metrics = _keras_io.evaluate_model(checkpoint, data_factory, custom_objects)
    record = EvaluationRecord(checkpoint, evaluation, metrics, datetime.now(UTC), EvaluationOrigin.EVALUATE)
    owner.write_record(record, repair=refresh)
    return record
