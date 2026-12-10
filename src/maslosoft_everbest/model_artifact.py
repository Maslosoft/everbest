"""A loaded model and its matching persistent evaluation."""

from dataclasses import dataclass

from .checkpoint_ref import CheckpointRef
from .errors import IncompatibleRecordError
from .evaluation_record import EvaluationRecord


@dataclass(frozen=True)
class ModelArtifact[ModelT]:
    """The model retains its integration-specific type at the load boundary."""

    model: ModelT
    checkpoint: CheckpointRef
    record: EvaluationRecord

    def __post_init__(self) -> None:
        if self.model is None:
            raise ValueError("A loaded model is required")
        if not isinstance(self.record, EvaluationRecord) or self.checkpoint != self.record.checkpoint:
            raise IncompatibleRecordError("A complete evaluation record matching the exact checkpoint is required")
