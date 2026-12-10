import os
import subprocess
import sys
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

from maslosoft_everbest import (
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    EverBestError,
    IncompatibleRecordError,
    MetadataError,
    ModelStore,
    UnsupportedSchemaError,
)


class RecordIOTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.root = self.directory / "store"
        self.store = ModelStore(self.root)
        source = self.directory / "legacy.keras"
        source.write_bytes(b"legacy model")
        self.ref = self.store.adopt("example", source)
        self.spec = EvaluationSpec("set", "protocol")
        self.record = EvaluationRecord(self.ref, self.spec, {"output_mae": 0.125}, datetime.now(UTC), EvaluationOrigin.EVALUATE)
        self.path = self.ref.path.parent / "metrics" / f"{self.spec.fingerprint}.json"

    def snapshot(self) -> dict[Path, tuple[int, int, bytes | None]]:
        return {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in self.root.rglob("*")}

    def write(self, record: EvaluationRecord, *, repair: bool = False) -> None:
        with self.store.writer(self.ref.model_id) as writer:
            writer.write_record(record, repair=repair)

    def test_missing_and_cached_metadata_reads_leave_store_untouched(self) -> None:
        before = self.snapshot()
        self.assertIsNone(self.store.read_record(self.ref, self.spec))
        self.assertEqual(self.snapshot(), before)
        self.write(self.record)
        before = self.snapshot()
        probe = dedent("""
            import sys
            from maslosoft_everbest import EvaluationSpec, ModelStore
            store = ModelStore(sys.argv[1])
            ref = store.current("example")
            record = store.read_record(ref, EvaluationSpec("set", "protocol"))
            assert record is not None and record.metrics == {"output_mae": 0.125}
            assert not any(name.partition(".")[0] in {"keras", "tensorflow"} for name in sys.modules)
        """)
        subprocess.run([sys.executable, "-IB", "-c", probe, str(self.root)], cwd=self.directory, check=True)
        self.assertEqual(self.snapshot(), before)
        self.assertIsNone(self.store.read_record(self.ref, replace(self.spec, protocol_id="changed")))

    def test_refresh_replaces_whole_record_and_preserves_other_keys(self) -> None:
        self.write(self.record)
        other = replace(self.record, evaluation=replace(self.spec, dataset_id="second set"))
        self.write(other)
        with self.path.open("rb") as old_snapshot:
            updated = replace(self.record, metrics={"output_mae": 0.0625})
            self.write(updated)
            self.assertEqual(old_snapshot.read().decode(), self.record.to_json())
        self.assertEqual(self.store.read_record(self.ref, self.spec), updated)
        self.assertEqual(self.store.read_record(self.ref, other.evaluation), other)

    def test_failed_flush_preserves_record_and_cleans_only_temporary_file(self) -> None:
        self.write(self.record)
        sentinel = self.path.with_name(".previous-operation")
        sentinel.write_bytes(b"leave alone")
        failure = OSError("fsync failed")
        with (
            self.store.writer(self.ref.model_id) as writer,
            patch.object(os, "fsync", side_effect=failure),
            self.assertRaises(EverBestError) as caught,
        ):
            writer.write_record(replace(self.record, metrics={"output_mae": 0.25}))
        self.assertIs(caught.exception.__cause__, failure)
        self.assertEqual(self.store.read_record(self.ref, self.spec), self.record)
        self.assertEqual(set(self.path.parent.iterdir()), {self.path, sentinel})

    def test_refuses_unknown_ambiguous_and_unreadable_schemas_even_with_explicit_repair(self) -> None:
        self.write(self.record)
        for text, error in (
            (b'{"schema_version":2}', UnsupportedSchemaError),
            (b'{"schema_version":2,"schema_version":1}', MetadataError),
            (b'{"schema_version":1,"metrics":NaN}', MetadataError),
            (b'{"schema_version":1,', MetadataError),
            (b'{"schema_version":"1"}', MetadataError),
            (b"\xff", MetadataError),
        ):
            with self.subTest(text=text):
                self.path.write_bytes(text)
                with self.assertRaises(error):
                    self.store.read_record(self.ref, self.spec)
                with self.assertRaises(error):
                    self.write(self.record, repair=True)
                self.assertEqual(self.path.read_bytes(), text)

    def test_damaged_supported_schema_needs_explicit_repair(self) -> None:
        self.write(self.record)
        damaged = self.record.to_json().replace('"output_mae":0.125', '"output_mae":true')
        self.path.write_text(damaged, encoding="utf-8")
        with self.assertRaises(MetadataError):
            self.store.read_record(self.ref, self.spec)
        with self.assertRaises(MetadataError):
            self.write(self.record)
        with self.assertRaises(MetadataError):
            self.write(replace(self.record, origin=EvaluationOrigin.FIT_VALIDATION, run_id="fit", epoch=0), repair=True)
        self.assertEqual(self.path.read_text(encoding="utf-8"), damaged)
        self.write(self.record, repair=True)
        self.assertEqual(self.store.read_record(self.ref, self.spec), self.record)

    def test_compatible_schema_with_wrong_identity_is_never_a_hit_or_repaired(self) -> None:
        self.write(self.record)
        for wrong in (
            replace(self.record, checkpoint=replace(self.ref, sha256="f" * 64)),
            replace(self.record, evaluation=replace(self.spec, dataset_id="another")),
        ):
            with self.subTest(wrong=wrong):
                self.path.write_text(wrong.to_json(), encoding="utf-8")
                with self.assertRaises(IncompatibleRecordError):
                    self.store.read_record(self.ref, self.spec)
                with self.assertRaises(IncompatibleRecordError):
                    self.write(self.record, repair=True)
                self.assertEqual(self.path.read_text(encoding="utf-8"), wrong.to_json())
