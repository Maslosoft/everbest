"""Filesystem operations for versioned evaluation records inside a local store."""

import os
import stat
from pathlib import Path
from tempfile import mkstemp

from ._schema import decode_versioned_object
from ._store_layout import StoreLayout
from .checkpoint_ref import CheckpointRef
from .errors import IncompatibleRecordError, MetadataError
from .evaluation_record import EvaluationOrigin, EvaluationRecord
from .evaluation_spec import EvaluationSpec


def atomic_write_text(path: Path, text: str) -> None:
    fd, temporary = mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _record_path(revision_dir: Path, spec: EvaluationSpec) -> Path:
    return revision_dir / "metrics" / f"{spec.fingerprint}.json"


def _existing_text(path: Path) -> str | None:
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise MetadataError(f"Expected a regular evaluation record file at {path}")
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeError as exc:
        raise MetadataError(f"Invalid UTF-8 evaluation record at {path}") from exc


def _decode_matching(text: str, ref: CheckpointRef, spec: EvaluationSpec) -> EvaluationRecord:
    record = EvaluationRecord.from_json(text)
    if record.checkpoint != ref or record.evaluation != spec:
        raise IncompatibleRecordError(f"Evaluation record does not match {ref.model_id}/{ref.revision} and specification {spec.fingerprint}")
    return record


def read_record(layout: StoreLayout, ref: CheckpointRef, spec: EvaluationSpec) -> EvaluationRecord | None:
    layout.verify(ref)
    path = layout.checked(_record_path(ref.path.parent, spec))
    text = _existing_text(path)
    return _decode_matching(text, ref, spec) if text is not None else None


def write_staged_record(directory: Path, record: EvaluationRecord) -> None:
    """The caller owns a fresh staging directory and has verified the checkpoint identity."""
    path = _record_path(directory, record.evaluation)
    path.parent.mkdir()
    atomic_write_text(path, record.to_json())
    if EvaluationRecord.from_json(path.read_text(encoding="utf-8")) != record:
        raise IncompatibleRecordError(f"Staged evaluation record differs for {record.checkpoint.model_id}/{record.checkpoint.revision}")


def replace_record(layout: StoreLayout, record: EvaluationRecord, *, repair: bool = False) -> None:
    """Refresh a record under the caller's model writer lock."""
    ref = record.checkpoint
    layout.verify(ref)
    path = layout.checked(_record_path(ref.path.parent, record.evaluation))
    existing = _existing_text(path)
    if existing is not None:
        try:
            _decode_matching(existing, ref, record.evaluation)
        except MetadataError:
            if not repair or record.origin is not EvaluationOrigin.EVALUATE:
                raise
            # Replacing a damaged record requires positive identification of its schema.
            decode_versioned_object(existing, record.schema_version)
    path.parent.mkdir(exist_ok=True)
    atomic_write_text(path, record.to_json())
