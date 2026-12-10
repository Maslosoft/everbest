import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maslosoft_everbest import (
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    IncompatibleRecordError,
    IntegrityError,
    MissingCheckpointError,
    ModelExistsError,
    ModelStore,
)


class ModelStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.store = ModelStore(directory / "models")
        self.source = directory / "legacy.keras"
        self.data = b"unchanged source"
        self.source.write_bytes(self.data)
        self.spec = EvaluationSpec("fixed", "mae-v1")

    def test_adoption_is_a_verified_one_time_copy(self) -> None:
        self.assertFalse(self.store.root.exists())
        modified = self.source.stat().st_mtime_ns
        ref = self.store.adopt("example", self.source)
        self.assertEqual(self.source.stat().st_mtime_ns, modified)
        self.assertEqual(self.source.read_bytes(), self.data)
        self.assertEqual(ref.path.read_bytes(), self.data)
        self.assertEqual(ref.sha256, hashlib.sha256(self.data).hexdigest())
        self.assertFalse(self.source.samefile(ref.path))
        self.assertIsNone(self.store.read_record(ref, self.spec))
        self.source.write_bytes(b"other model")
        with self.assertRaises(ModelExistsError):
            self.store.adopt("example", self.source)
        self.assertEqual(self.store.current("example"), ref)
        self.assertEqual(ref.path.read_bytes(), self.data)

    def test_invalid_source_or_copy_does_not_publish(self) -> None:
        with self.assertRaises(ValueError):
            self.store.adopt("../escape", self.source)
        self.assertFalse(self.store.root.exists())
        with self.assertRaises(ValueError):
            self.store.adopt("example", self.source.with_suffix(".h5"))
        with self.assertRaises(MissingCheckpointError):
            self.store.adopt("example", self.source.with_name("missing.keras"))
        with patch("shutil.copyfile", side_effect=lambda src, dst: dst.write_bytes(b"bad copy")), self.assertRaises(IntegrityError):
            self.store.adopt("example", self.source)
        with self.assertRaises(MissingCheckpointError):
            self.store.current("example")
        self.assertEqual(self.source.read_bytes(), self.data)
        self.assertEqual(self.store.adopt("example", self.source).path.read_bytes(), self.data)

    def test_candidate_metadata_and_writer_must_match_exact_identity(self) -> None:
        ref = self.store.adopt("incumbent", self.source)
        record = EvaluationRecord(ref, self.spec, {"mae": 1.0}, datetime.now(UTC), EvaluationOrigin.EVALUATE)

        def save(path: Path) -> None:
            path.write_bytes(b"new model")

        with self.store.writer("incumbent") as writer, self.assertRaises(IncompatibleRecordError):
            writer.publish(save, lambda new_ref: record)
        self.assertEqual(self.store.current("incumbent"), ref)
        with self.store.writer("other") as writer, self.assertRaises(IncompatibleRecordError):
            writer.write_record(record)
        self.assertIsNone(self.store.read_record(ref, self.spec))

    def test_writer_cannot_be_shared_across_concurrent_threads(self) -> None:
        ref = self.store.adopt("model", self.source)
        record = EvaluationRecord(ref, self.spec, {"mae": 1.0}, datetime.now(UTC), EvaluationOrigin.EVALUATE)
        with self.store.writer("model") as writer, ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaises(RuntimeError):
                pool.submit(writer.write_record, record).result()
            writer.write_record(record)
        self.assertEqual(self.store.read_record(ref, self.spec), record)
