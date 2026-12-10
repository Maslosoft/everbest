"""Version 1 local checkpoint layout and read-only identity verification."""

import hashlib
import json
import stat
from collections.abc import Iterator
from pathlib import Path

from ._schema import decode_versioned_object
from .checkpoint_ref import CheckpointRef, _validate_component
from .errors import IntegrityError, MetadataError, MissingCheckpointError

_MANIFEST_SCHEMA_VERSION = 1


def file_digest(path: Path) -> str:
    if not stat.S_ISREG(path.stat().st_mode):
        raise IntegrityError(f"Expected a regular checkpoint file at {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def descriptor_text(ref: CheckpointRef) -> str:
    fields = {"schema_version": _MANIFEST_SCHEMA_VERSION, "model_id": ref.model_id, "revision": ref.revision, "sha256": ref.sha256}
    return json.dumps(fields, allow_nan=False, sort_keys=True, separators=(",", ":"))


class StoreLayout:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def checked(self, path: Path) -> Path:
        """Reject traversal and existing symlinks (including dangling links) before I/O."""
        if not path.is_relative_to(self.root) or ".." in path.parts:
            raise IntegrityError(f"Path outside the store: {path}")
        current = self.root
        if current.is_symlink():
            raise IntegrityError(f"Store root became a symlink: {current}")
        for component in path.relative_to(self.root).parts:
            current /= component
            if current.is_symlink():
                raise IntegrityError(f"Unexpected symlink in the store: {current}")
        return path

    def model_dir(self, model_id: str) -> Path:
        _validate_component("model_id", model_id)
        return self.checked(self.root / model_id)

    def ref(self, model_id: str, revision: str, sha256: str) -> CheckpointRef:
        path = self.root / model_id / "revisions" / revision / "model.keras"
        ref = CheckpointRef(model_id, revision, path, sha256, self.root)
        self.checked(ref.path)
        return ref

    def _read_descriptor(self, path: Path, model_id: str) -> CheckpointRef:
        self.checked(path)
        if not stat.S_ISREG(path.stat().st_mode):
            raise MetadataError(f"Expected a regular manifest file at {path}")
        try:
            fields = decode_versioned_object(path.read_text(encoding="utf-8"), _MANIFEST_SCHEMA_VERSION)
            if fields.keys() != {"schema_version", "model_id", "revision", "sha256"}:
                raise MetadataError(f"Unexpected or missing manifest fields at {path}")
            if fields["model_id"] != model_id:
                raise IntegrityError(f"Manifest at {path} belongs to a different model")
            return self.ref(model_id, fields["revision"], fields["sha256"])
        except MetadataError as exc:
            raise type(exc)(f"Invalid manifest for model {model_id!r} at {path}: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise MetadataError(f"Invalid checkpoint manifest for {model_id!r} at {path}: {exc}") from exc

    def current(self, model_id: str) -> CheckpointRef:
        pointer = self.model_dir(model_id) / "current.json"
        try:
            ref = self._read_descriptor(pointer, model_id)
        except FileNotFoundError as exc:
            raise MissingCheckpointError(f"No current checkpoint for {model_id!r}") from exc
        self.verify(ref)
        return ref

    def iter_pointers(self) -> Iterator[CheckpointRef]:
        """Read each current pointer once. Record lookup verifies its descriptor and bytes."""
        try:
            entries = sorted(self.checked(self.root).iterdir())
        except FileNotFoundError:
            return
        for directory in entries:
            if self.checked(directory).is_dir():
                try:
                    ref = self._read_descriptor(directory / "current.json", directory.name)
                except FileNotFoundError:
                    # Writer ownership or an interrupted first adoption can leave no current revision.
                    continue
                yield ref

    def verify(self, ref: CheckpointRef) -> None:
        if ref != self.ref(ref.model_id, ref.revision, ref.sha256):
            raise IntegrityError(f"Checkpoint reference does not match the store layout for {ref.model_id!r}")
        try:
            descriptor = self._read_descriptor(ref.path.with_name("checkpoint.json"), ref.model_id)
            if descriptor != ref:
                raise IntegrityError(f"Checkpoint descriptor disagrees with the reference for {ref.model_id!r} revision {ref.revision!r}")
            if file_digest(ref.path) != ref.sha256:
                raise IntegrityError(f"Checkpoint digest mismatch for {ref.model_id!r} revision {ref.revision!r}")
        except FileNotFoundError as exc:
            raise IntegrityError(f"Incomplete checkpoint for {ref.model_id!r} revision {ref.revision!r}") from exc
