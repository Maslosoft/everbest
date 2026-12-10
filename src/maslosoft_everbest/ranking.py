"""Selection of exact checkpoint revisions by a common evaluation metric."""

from collections.abc import Iterable
from math import isfinite
from operator import itemgetter
from typing import Literal

from .errors import IncompatibleRecordError, InvalidMetricsError
from .evaluation_record import EvaluationRecord
from .evaluation_spec import EvaluationSpec


def rank_models(records: Iterable[EvaluationRecord], *, metric: str, mode: Literal["min", "max"], top_k: int) -> list[EvaluationRecord]:
    """Return the top original records for one benchmark, breaking score ties by ascending model ID."""
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a nonempty metric name")
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    evaluation: EvaluationSpec | None = None
    seen: set[str] = set()
    scored: list[tuple[float, str, EvaluationRecord]] = []
    for record in records:
        if not isinstance(record, EvaluationRecord):
            raise TypeError("rank_models requires EvaluationRecord inputs")
        model_id = record.checkpoint.model_id
        if model_id in seen:
            raise IncompatibleRecordError(f"Duplicate model ID {model_id!r} in ranking inputs")
        seen.add(model_id)
        if evaluation is None:
            evaluation = record.evaluation
        elif record.evaluation != evaluation:
            raise IncompatibleRecordError(f"Model {model_id!r} was evaluated under {record.evaluation!r}, expected {evaluation!r}")

        score = record.metrics.get(metric)
        if score is None:
            raise InvalidMetricsError(f"Model {model_id!r} has no metric {metric!r}")
        if not isinstance(score, float) or not isfinite(score):
            raise InvalidMetricsError(f"Model {model_id!r} requires a finite scalar for metric {metric!r}")
        scored.append((score if mode == "min" else -score, model_id, record))

    if top_k > len(scored):
        raise ValueError(f"Requested top_k={top_k} from {len(scored)} records")
    scored.sort(key=itemgetter(0, 1))
    return [record for _, _, record in scored[:top_k]]
