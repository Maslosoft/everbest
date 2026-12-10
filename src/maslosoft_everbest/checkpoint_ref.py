import re
from dataclasses import dataclass
from pathlib import Path


def _validate_component(name: str, value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value) or value.endswith("."):
        raise ValueError(f"{name} must be a single safe path component starting with an ASCII letter or digit")
    if re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", value.partition(".")[0], re.IGNORECASE):
        raise ValueError(f"{name} cannot be a reserved device name")


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    """The location and expected digest of one immutable model revision."""

    model_id: str
    revision: str
    path: Path
    sha256: str
    store_root: Path

    def __post_init__(self) -> None:
        _validate_component("model_id", self.model_id)
        _validate_component("revision", self.revision)
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be a lowercase hexadecimal SHA-256 digest")
        for name, path in (("store_root", self.store_root), ("path", self.path)):
            if not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
                raise ValueError(f"{name} must be an absolute path without traversal or NUL characters")
        if self.path == self.store_root or not self.path.is_relative_to(self.store_root) or self.path.suffix != ".keras":
            raise ValueError("path must identify a .keras file inside store_root")
