import os
import subprocess
import sys
import unittest
from collections.abc import Iterator
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from maslosoft_everbest import CheckpointRef, EvaluationData, EvaluationSpec


class EvaluationIdentityTests(unittest.TestCase):
    def test_persistent_fingerprint(self) -> None:
        spec = EvaluationSpec("é", "mae-v1")
        self.assertEqual(spec.canonical_json(), r'{"dataset_id":"\u00e9","protocol_id":"mae-v1"}')
        self.assertEqual(spec.fingerprint, "f4796498463c0b993c58251064934c6707a20d5667fa2df8afbe4b300035ac83")
        self.assertNotEqual(spec.fingerprint, replace(spec, protocol_id="mae-v2").fingerprint)
        script = "from maslosoft_everbest import EvaluationSpec; print(EvaluationSpec('é', 'mae-v1').fingerprint)"
        for seed in ("17", "42"):
            result = subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed}, text=True)
            self.assertEqual(result.strip(), spec.fingerprint)

    def test_identities_must_be_explicit(self) -> None:
        for dataset, protocol in (("", "p"), ("data", " \t "), ("data", "\ud800")):
            with self.subTest(dataset=dataset, protocol=protocol), self.assertRaises(ValueError):
                EvaluationSpec(dataset, protocol)


class EvaluationDataTests(unittest.TestCase):
    def test_opaque_inputs(self) -> None:
        def examples() -> Iterator[int]:
            yield 1
            yield 2

        dataset = examples()
        data = EvaluationData(dataset, steps=1)
        self.assertIs(data.x, dataset)
        self.assertEqual(next(dataset), 1)
        inputs = ("a", "b")
        multi_input = EvaluationData(inputs)
        self.assertIs(multi_input.x, inputs)
        self.assertIsNone(multi_input.y)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationData(None)
        for value in (True, 0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                EvaluationData("x", batch_size=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                EvaluationData("x", steps=value)


class CheckpointRefTests(unittest.TestCase):
    def test_reference_to_one_revision_without_io(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "missing-store"
            original = CheckpointRef("model_01", "v1", root / "v1.keras", "0" * 64, root)
            successor = replace(original, revision="v2", path=root / "v2.keras", sha256="1" * 64)
            self.assertNotEqual(original, successor)
            self.assertEqual(original.path, root / "v1.keras")
            with self.assertRaises(FrozenInstanceError):
                original.path = successor.path
            self.assertFalse(root.exists())

    def test_ids_cannot_be_paths_or_reserved_names(self) -> None:
        root = Path.cwd()
        valid = CheckpointRef("model.A-1", "v1", root / "v1.keras", "f" * 64, root)
        for bad_id in ("", ".", "..", "../x", "/x", "a/b", r"a\b", r"C:\m", "D:local", "foo.", "NUL.keras"):
            with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                replace(valid, model_id=bad_id)
        with self.assertRaises(ValueError):
            replace(valid, revision="../escape")

    def test_paths_and_digests_are_validated(self) -> None:
        root = Path.cwd() / "store"
        ref = CheckpointRef("m1", "r123", root / "m1.keras", "c" * 64, root)
        for path in (root.parent / "m1.keras", Path("m1.keras"), root / ".." / "outside.keras", root / "m1.h5", root / "bad\x00.keras"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                replace(ref, path=path)
        for digest in ("", "b" * 63, "g" * 64):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                replace(ref, sha256=digest)
