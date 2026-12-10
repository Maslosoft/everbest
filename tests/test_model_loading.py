import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maslosoft_everbest import (
    CheckpointRef,
    EvaluationData,
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    IncompatibleRecordError,
    IntegrityError,
    InvalidMetricsError,
    MissingEvaluationRecordError,
    ModelStore,
    UnsupportedSchemaError,
)


class ModelLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.store = ModelStore(self.directory / "store")
        self.source = self.directory / "original.keras"
        self.source.write_bytes(b"first")
        self.spec = EvaluationSpec("fixed", "score-v1")

    def record(self, ref: CheckpointRef) -> EvaluationRecord:
        return EvaluationRecord(ref, self.spec, {"score": 1.0}, datetime.now(UTC), EvaluationOrigin.EVALUATE)

    def test_load_pins_once_even_if_current_advances_before_preparation(self) -> None:
        first = self.store.adopt("example", self.source)
        read = self.store.read_record

        def advance_then_read(ref: CheckpointRef, spec: EvaluationSpec) -> EvaluationRecord | None:
            with self.store.writer("example") as owner:
                owner.publish(lambda path: path.write_bytes(b"second"), self.record)
            return read(ref, spec)

        with (
            patch.object(self.store, "read_record", side_effect=advance_then_read),
            patch.object(self.store, "current", wraps=self.store.current) as current,
            patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"score": 0.5}) as compute,
            patch("maslosoft_everbest._keras_io.load_model", side_effect=lambda ref, **kwargs: ref.path.read_bytes()) as load,
        ):

            def factory() -> EvaluationData:
                return EvaluationData([1])

            artifact = self.store.load("example", evaluation=self.spec, data_factory=factory, compile=False)
            current.assert_called_once_with("example")
            compute.assert_called_once_with(first, factory, None)
            load.assert_called_once_with(first, compile=False, custom_objects=None)

        self.assertNotEqual(self.store.current("example"), first)
        self.assertEqual(
            (artifact.model, artifact.checkpoint, artifact.record.checkpoint, artifact.record.metrics), (b"first", first, first, {"score": 0.5})
        )

    def test_load_checkpoint_rejects_foreign_store_before_loading(self) -> None:
        other = ModelStore(self.directory / "other")
        ref = other.adopt("example", self.source)
        with patch("maslosoft_everbest._keras_io.load_model") as load, self.assertRaises(IntegrityError):
            self.store.load_checkpoint(ref, evaluation=self.spec)
        load.assert_not_called()
        self.assertFalse(self.store.root.exists())

    def test_enumeration_checks_every_current_model(self) -> None:
        self.assertEqual(self.store.list_metrics(evaluation=self.spec), [])
        self.assertFalse(self.store.root.exists())
        with self.store.writer("pending"):
            self.assertEqual(self.store.list_metrics(evaluation=self.spec), [])

        beta = self.store.adopt("beta", self.source)
        alpha = self.store.adopt("alpha", self.source)
        a, b = self.record(alpha), self.record(beta)
        with self.store.writer("alpha") as owner:
            owner.write_record(a)
        with self.assertRaisesRegex(MissingEvaluationRecordError, "beta"):
            self.store.list_metrics(evaluation=self.spec)
        with self.store.writer("beta") as owner:
            owner.write_record(b)
            self.assertEqual(self.store.list_metrics(evaluation=self.spec), [a, b])

        path = beta.path.parent / "metrics" / f"{self.spec.fingerprint}.json"
        for text, error in (
            (b.to_json().replace('"score":1.0', '"score":false'), InvalidMetricsError),
            (b.to_json().replace('"score":1.0', '"score":1e999'), InvalidMetricsError),
            ('{"schema_version":2}', UnsupportedSchemaError),
            (replace(b, evaluation=EvaluationSpec("different", "score-v1")).to_json(), IncompatibleRecordError),
        ):
            with self.subTest(error=error):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(error, "beta"):
                    self.store.list_metrics(evaluation=self.spec)

        path.write_text(b.to_json(), encoding="utf-8")
        beta.path.write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(IntegrityError, "beta"):
            self.store.list_metrics(evaluation=self.spec)
