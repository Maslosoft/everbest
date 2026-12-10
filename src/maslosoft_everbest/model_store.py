"""Transactional local storage of immutable checkpoint revisions."""

import os
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from typing import BinaryIO
from uuid import uuid4

from . import _record_io
from ._store_layout import StoreLayout, descriptor_text, file_digest
from .checkpoint_ref import CheckpointRef
from .errors import (
    CompetingWriterError,
    EverBestError,
    IncompatibleRecordError,
    IntegrityError,
    MissingCheckpointError,
    ModelExistsError,
    StorageError,
)
from .evaluation_record import EvaluationRecord
from .evaluation_spec import EvaluationSpec


@contextmanager
def _operation(model_id: str, action: str) -> Iterator[None]:
    try:
        yield
    except EverBestError as exc:
        exc.add_note(f"While attempting to {action} for model {model_id!r}")
        raise
    except OSError as exc:
        raise StorageError(f"Could not {action} for model {model_id!r}: {exc}") from exc


class ModelStore:
    """A local store. Construction and reads do not create files or acquire locks."""

    def __init__(self, root: str | Path) -> None:
        self._layout = StoreLayout(Path(root))

    @property
    def root(self) -> Path:
        return self._layout.root

    def current(self, model_id: str) -> CheckpointRef:
        with _operation(model_id, "resolve current checkpoint"):
            return self._layout.current(model_id)

    def read_record(self, checkpoint: CheckpointRef, evaluation: EvaluationSpec) -> EvaluationRecord | None:
        """Verify the exact revision and return its matching record, if present."""
        with _operation(checkpoint.model_id, "read evaluation record"):
            return _record_io.read_record(self._layout, checkpoint, evaluation)

    def adopt(self, model_id: str, filepath: str | Path) -> CheckpointRef:
        """Copy an existing .keras file into the first revision of a logical model."""
        with self.writer(model_id) as owner, _operation(model_id, "adopt checkpoint"):
            if owner.current is not None:
                raise ModelExistsError(f"Model {model_id!r} already has a current checkpoint")
            source = Path(filepath)
            if source.suffix != ".keras":
                raise ValueError(f"Adoption for {model_id!r} requires a .keras file")
            try:
                expected_digest = file_digest(source)
            except FileNotFoundError as exc:
                raise MissingCheckpointError(f"Source checkpoint for {model_id!r} does not exist: {source}") from exc

            def copy_model(target: Path) -> None:
                shutil.copyfile(source, target)

            return owner._commit(copy_model, make_record=None, expected_digest=expected_digest)

    @contextmanager
    def writer(self, model_id: str) -> Iterator["_ModelWriter"]:
        """Acquire per-model ownership and pin the incumbent before yielding."""
        try:
            import fcntl
        except ImportError as exc:
            raise StorageError("Local checkpoint writes require POSIX flock support") from exc

        with ExitStack() as stack:
            with _operation(model_id, "acquire writer"):
                directory = self._layout.model_dir(model_id)
                directory.mkdir(parents=True, exist_ok=True)
                lock_path = self._layout.checked(directory / "writer.lock")
                lock = stack.enter_context(lock_path.open("a+b"))
                if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
                    raise IntegrityError(f"Invalid writer lock file for {model_id!r}")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise CompetingWriterError(f"A writer already owns model {model_id!r}") from exc
                owner_pid = os.getpid()

                def release_lock() -> None:
                    # flock belongs to the open file description, which a fork can duplicate.
                    if os.getpid() == owner_pid:
                        with _operation(model_id, "release writer"):
                            fcntl.flock(lock, fcntl.LOCK_UN)

                stack.callback(release_lock)
                owner = _ModelWriter(self._layout, model_id, lock)
            yield owner


class _ModelWriter:
    """Operations sharing one live writer lock for a logical model."""

    def __init__(self, layout: StoreLayout, model_id: str, lock: BinaryIO) -> None:
        self._layout = layout
        self._model_id = model_id
        self._lock = lock
        self._pid = os.getpid()
        self._thread = get_ident()
        self._current = self._read_current()

    def _read_current(self) -> CheckpointRef | None:
        try:
            return self._layout.current(self._model_id)
        except MissingCheckpointError:
            return None

    def _require_active(self) -> None:
        if self._lock.closed or self._pid != os.getpid() or self._thread != get_ident():
            raise RuntimeError(f"No active writer ownership for model {self._model_id!r}")

    @property
    def current(self) -> CheckpointRef | None:
        self._require_active()
        return self._current

    def write_record(self, record: EvaluationRecord, *, repair: bool = False) -> None:
        self._require_active()
        with _operation(self._model_id, "write evaluation record"):
            if record.checkpoint.model_id != self._model_id:
                raise IncompatibleRecordError(f"Writer for {self._model_id!r} cannot update a different model")
            _record_io.replace_record(self._layout, record, repair=repair)

    def publish(self, write_model: Callable[[Path], None], make_record: Callable[[CheckpointRef], EvaluationRecord]) -> CheckpointRef:
        """Stage a serialized model and its matching record, then advance current."""
        self._require_active()
        if not callable(make_record):
            raise TypeError("Publishing a revision requires a record builder")
        with _operation(self._model_id, "publish checkpoint"):
            return self._commit(write_model, make_record)

    def _commit(
        self, write_model: Callable[[Path], None], make_record: Callable[[CheckpointRef], EvaluationRecord] | None, expected_digest: str | None = None
    ) -> CheckpointRef:
        directory = self._layout.model_dir(self._model_id)
        revisions = self._layout.checked(directory / "revisions")
        revisions.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".stage-", dir=revisions) as staging:
            stage = Path(staging)
            model = stage / "model.keras"
            try:
                write_model(model)
            except EverBestError:
                raise
            except Exception as exc:
                raise StorageError(f"Could not serialize checkpoint for model {self._model_id!r}") from exc
            digest = file_digest(self._layout.checked(model))
            if expected_digest is not None and digest != expected_digest:
                raise IntegrityError(f"Copied checkpoint differs from the source for model {self._model_id!r}")
            with model.open("rb") as stream:
                os.fsync(stream.fileno())
            ref = self._layout.ref(self._model_id, uuid4().hex, digest)
            manifest = descriptor_text(ref)
            _record_io.atomic_write_text(self._layout.checked(stage / "checkpoint.json"), manifest)
            if make_record is not None:
                try:
                    record = make_record(ref)
                except EverBestError:
                    raise
                except Exception as exc:
                    raise StorageError(f"Could not prepare checkpoint record for model {self._model_id!r}") from exc
                if not isinstance(record, EvaluationRecord) or record.checkpoint != ref:
                    raise IncompatibleRecordError(f"Publication requires a record for the exact new revision of {self._model_id!r}")
                _record_io.write_staged_record(stage, record)
            # After this rename, cleanup only targets the (now absent) private staging path.
            stage.rename(ref.path.parent)
        self._layout.verify(ref)
        pointer = self._layout.checked(directory / "current.json")
        try:
            _record_io.atomic_write_text(pointer, manifest)
        except BaseException:
            # An interruption can arrive after the rename has already committed.
            self._current = self._read_current()
            raise
        self._current = ref
        return ref
