"""Versioned records for one checkpoint and one evaluation protocol."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Never

from .checkpoint_ref import CheckpointRef
from .errors import InvalidMetricsError, MetadataError, UnsupportedSchemaError
from .evaluation_spec import EvaluationSpec

_SCHEMA_VERSION = 1


class EvaluationOrigin(str, Enum):
    EVALUATE = "evaluate"
    FIT_VALIDATION = "fit_validation"


def _check_version(version: object) -> None:
    if type(version) is not int:
        raise MetadataError("schema_version must be an integer")
    if version != _SCHEMA_VERSION:
        raise UnsupportedSchemaError(f"Unsupported evaluation record schema version {version}")


def _finite_metrics(metrics: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(metrics, Mapping) or not metrics:
        raise InvalidMetricsError("metrics must be a nonempty mapping")
    values: dict[str, float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise InvalidMetricsError("Metric names must be nonempty strings")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise InvalidMetricsError(f"Metric {key!r} must be a real scalar")
        try:
            number = float(value)
        except (OverflowError, ValueError) as exc:
            raise InvalidMetricsError(f"Metric {key!r} cannot be represented as a float") from exc
        if not math.isfinite(number):
            raise InvalidMetricsError(f"Metric {key!r} must be finite")
        values[key] = number
    return MappingProxyType(values)


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise MetadataError(f"Duplicate JSON member {name!r}")
        result[name] = value
    return result


def _reject_constant(token: str) -> Never:
    raise MetadataError(f"Invalid JSON constant {token!r}")


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """Complete metrics and provenance for an immutable checkpoint."""

    checkpoint: CheckpointRef
    evaluation: EvaluationSpec
    metrics: Mapping[str, float]
    timestamp: datetime
    origin: EvaluationOrigin
    run_id: str | None = None
    epoch: int | None = None
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        _check_version(self.schema_version)
        if not isinstance(self.checkpoint, CheckpointRef) or not isinstance(self.evaluation, EvaluationSpec):
            raise MetadataError("A CheckpointRef and EvaluationSpec are required")
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise MetadataError("timestamp must be a timezone-aware datetime")
        try:
            origin = EvaluationOrigin(self.origin)
        except ValueError as exc:
            raise MetadataError(f"Unknown evaluation origin {self.origin!r}") from exc
        if origin is EvaluationOrigin.FIT_VALIDATION:
            if not isinstance(self.run_id, str) or not self.run_id.strip():
                raise MetadataError("fit_validation requires a nonempty run_id")
            if type(self.epoch) is not int or self.epoch < 0:
                raise MetadataError("fit_validation requires a nonnegative integer epoch")
        elif self.run_id is not None or self.epoch is not None:
            raise MetadataError("Only fit_validation records carry run_id and epoch")
        try:
            utc_timestamp = self.timestamp.astimezone(UTC)
        except (OverflowError, ValueError) as exc:
            raise MetadataError("timestamp is outside the UTC datetime range") from exc
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "timestamp", utc_timestamp)
        object.__setattr__(self, "metrics", _finite_metrics(self.metrics))

    def to_json(self) -> str:
        checkpoint = self.checkpoint
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "checkpoint": {
                "model_id": checkpoint.model_id,
                "revision": checkpoint.revision,
                "path": str(checkpoint.path),
                "sha256": checkpoint.sha256,
                "store_root": str(checkpoint.store_root),
            },
            "evaluation": {"dataset_id": self.evaluation.dataset_id, "protocol_id": self.evaluation.protocol_id},
            "metrics": dict(self.metrics),
            "timestamp": self.timestamp.isoformat().replace("+00:00", "Z"),
            "origin": self.origin.value,
        }
        if self.origin is EvaluationOrigin.FIT_VALIDATION:
            payload.update(run_id=self.run_id, epoch=self.epoch)
        return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "EvaluationRecord":
        """Decode one complete record, checking its version before its v1 fields."""
        try:
            raw = json.loads(text, object_pairs_hook=_unique_members, parse_constant=_reject_constant)
            if not isinstance(raw, dict):
                raise MetadataError("Expected an evaluation record object")
            _check_version(raw["schema_version"])
            origin = EvaluationOrigin(raw["origin"])
            fields = {"schema_version", "checkpoint", "evaluation", "metrics", "timestamp", "origin"}
            if origin is EvaluationOrigin.FIT_VALIDATION:
                fields.update(("run_id", "epoch"))
            if raw.keys() != fields:
                raise MetadataError(f"Unexpected or missing record fields: {sorted(fields ^ raw.keys())}")
            checkpoint = raw["checkpoint"]
            checkpoint["path"] = Path(checkpoint["path"])
            checkpoint["store_root"] = Path(checkpoint["store_root"])
            return cls(
                checkpoint=CheckpointRef(**checkpoint),
                evaluation=EvaluationSpec(**raw["evaluation"]),
                metrics=raw["metrics"],
                timestamp=datetime.fromisoformat(raw["timestamp"]),
                origin=origin,
                run_id=raw.get("run_id"),
                epoch=raw.get("epoch"),
                schema_version=raw["schema_version"],
            )
        except MetadataError:
            raise
        except (TypeError, KeyError, ValueError, OverflowError, RecursionError) as exc:
            raise MetadataError(f"Invalid evaluation record: {exc}") from exc
