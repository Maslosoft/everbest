import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvaluationSpec:
    """Caller-assigned identities for comparable data and evaluation semantics."""

    dataset_id: str
    protocol_id: str

    def __post_init__(self) -> None:
        for name, value in (("dataset_id", self.dataset_id), ("protocol_id", self.protocol_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            # Reject isolated surrogate code points, which cannot identify Unicode text.
            value.encode("utf-8")

    def canonical_json(self) -> str:
        fields = {"dataset_id": self.dataset_id, "protocol_id": self.protocol_id}
        return json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
