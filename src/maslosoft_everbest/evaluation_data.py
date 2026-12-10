from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationData:
    """One evaluation's inputs. The caller owns their contents and replayability."""

    x: object
    y: object | None = None
    sample_weight: object | None = None
    batch_size: int | None = None
    steps: int | None = None

    def __post_init__(self) -> None:
        if self.x is None:
            raise ValueError("x is required")
        for name, value in (("batch_size", self.batch_size), ("steps", self.steps)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer when supplied")


EvaluationDataFactory = Callable[[], EvaluationData]
