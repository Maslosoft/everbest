import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from maslosoft_everbest import EvaluationSpec, IntegrityError, MetadataError, MissingCheckpointError, ModelStore, UnsupportedSchemaError


class StoreLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "store"
        self.store = ModelStore(self.root)
        self.source = self.root.with_name("original.keras")
        self.source.write_bytes(b"selected model")
        self.ref = self.store.adopt("alpha", self.source)
        self.spec = EvaluationSpec("fixed", "weighted")
        self.pointer = self.root / "alpha" / "current.json"
        self.descriptor = self.ref.path.with_name("checkpoint.json")

    def test_only_absent_pointer_is_a_missing_incumbent(self) -> None:
        with self.assertRaises(MissingCheckpointError):
            self.store.current("absent")
        self.descriptor.unlink()
        with self.assertRaises(IntegrityError):
            self.store.current("alpha")
        with self.assertRaises(IntegrityError):
            self.store.adopt("alpha", self.source)

    def test_strict_versioned_manifests(self) -> None:
        for path in (self.pointer, self.descriptor):
            original = path.read_bytes()
            for payload, error in (
                (b'{"schema_version":2}', UnsupportedSchemaError),
                (b'{"schema_version":true}', MetadataError),
                (b'{"schema_version":1,"schema_version":2}', MetadataError),
                (b'{"schema_version":1,"revision":NaN}', MetadataError),
                (b"[]", MetadataError),
                (b"\xff", MetadataError),
            ):
                with self.subTest(path=path, payload=payload):
                    path.write_bytes(payload)
                    with self.assertRaises(error):
                        self.store.current("alpha")
            path.write_bytes(original)

    def test_manifest_paths_are_derived_from_validated_identities(self) -> None:
        original = json.loads(self.pointer.read_text())
        for fields, error in (
            ({"revision": "../outside"}, MetadataError),
            ({"revision": str(self.source)}, MetadataError),
            ({"path": str(self.source)}, MetadataError),
            ({"model_id": "other"}, IntegrityError),
            ({"sha256": "0" * 64}, IntegrityError),
        ):
            with self.subTest(fields=fields):
                self.pointer.write_text(json.dumps(original | fields))
                with self.assertRaises(error):
                    self.store.current("alpha")
        self.assertEqual(self.source.read_bytes(), b"selected model")

    def test_tampering_is_detected_before_record_lookup(self) -> None:
        self.ref.path.write_bytes(b"substitution!!")
        with self.assertRaises(IntegrityError):
            self.store.read_record(self.ref, self.spec)
        with self.assertRaises(IntegrityError):
            self.store.current("alpha")

    def test_refs_must_belong_to_this_exact_store_and_layout(self) -> None:
        for ref in (
            replace(self.ref, path=self.root / "alias.keras"),
            replace(self.ref, store_root=self.root.parent),
            replace(self.ref, sha256="0" * 64),
        ):
            with self.subTest(ref=ref), self.assertRaises(IntegrityError):
                self.store.read_record(ref, self.spec)

    def test_symlink_cannot_redirect_a_writer_or_reader(self) -> None:
        other = self.root.with_name("outside")
        other.mkdir()
        (self.root / "beta").symlink_to(other, target_is_directory=True)
        with self.assertRaises(IntegrityError):
            self.store.adopt("beta", self.source)
        self.assertEqual(list(other.iterdir()), [])
        # Even a symlink to bytes with the correct digest violates the local layout.
        self.ref.path.unlink()
        self.ref.path.symlink_to(self.source)
        with self.assertRaises(IntegrityError):
            self.store.read_record(self.ref, self.spec)
        self.pointer.unlink()
        self.pointer.symlink_to(other / "missing.json")
        with self.assertRaises(IntegrityError):
            self.store.current("alpha")
