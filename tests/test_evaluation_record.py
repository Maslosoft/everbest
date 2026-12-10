import json
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

from maslosoft_everbest import (
    CheckpointRef,
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    IncompatibleRecordError,
    InvalidMetricsError,
    MetadataError,
    ModelArtifact,
    UnsupportedSchemaError,
)


class EvaluationRecordTest(unittest.TestCase):
    def setUp(self) -> None:
        root = Path.cwd() / "store"
        self.checkpoint = CheckpointRef("alpha", "rev1", root / "alpha" / "rev1.keras", "a" * 64, root)
        self.spec = EvaluationSpec("validation-set", "mae-v1")
        self.metrics = {"loss": 1.0, "output_mae": 0.125, "val_score": 0.25}
        self.record = EvaluationRecord(
            checkpoint=self.checkpoint,
            evaluation=self.spec,
            metrics=self.metrics,
            timestamp=datetime(2026, 12, 1, 23, 30, tzinfo=timezone(timedelta(hours=-2))),
            origin=EvaluationOrigin.EVALUATE,
        )

    def test_round_trip_checks_the_persisted_contract(self) -> None:
        expected = {
            "schema_version": 1,
            "evaluation": {"dataset_id": "validation-set", "protocol_id": "mae-v1"},
            "checkpoint": {
                "model_id": "alpha",
                "revision": "rev1",
                "path": str(self.checkpoint.path),
                "sha256": "a" * 64,
                "store_root": str(self.checkpoint.store_root),
            },
            "metrics": self.metrics,
            "timestamp": "2026-12-02T01:30:00Z",
            "origin": "evaluate",
        }
        self.assertEqual(json.loads(self.record.to_json()), expected)
        self.assertEqual(EvaluationRecord.from_json(json.dumps(expected)), self.record)
        self.assertEqual(self.record.timestamp.tzinfo, UTC)

    def test_only_fit_validation_records_carry_run_and_epoch(self) -> None:
        fit = replace(self.record, origin=EvaluationOrigin.FIT_VALIDATION, run_id="second-fit", epoch=0)
        wire = json.loads(fit.to_json())
        self.assertEqual((wire["origin"], wire["run_id"], wire["epoch"]), ("fit_validation", "second-fit", 0))
        self.assertEqual(EvaluationRecord.from_json(fit.to_json()), fit)
        for run, epoch in (("x", -1), ("x", False), ("x", 1.5), ("x", None), (" ", 0)):
            with self.subTest(run=run, epoch=epoch), self.assertRaises(MetadataError):
                replace(fit, run_id=run, epoch=epoch)
        with self.assertRaises(MetadataError):
            replace(self.record, epoch=0)

    def test_metrics_are_copied_frozen_and_normalized(self) -> None:
        self.metrics.clear()
        self.assertEqual(self.record.metrics["loss"], 1.0)
        with self.assertRaises(TypeError):
            self.record.metrics["loss"] = -1
        with self.assertRaises(FrozenInstanceError):
            self.record.metrics = {}
        with_fraction = replace(self.record, metrics={"loss": Fraction(1, 8)})
        self.assertEqual(json.loads(with_fraction.to_json())["metrics"], {"loss": 0.125})

    def test_invalid_metric_values_are_distinct_failures(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), True, [0.2], "0.2", None, 1 << 2000):
            with self.subTest(value=bad), self.assertRaises(InvalidMetricsError):
                replace(self.record, metrics={"loss": bad})
        for metrics in ({}, {" ": 0.5}, {1: 0.5}):
            with self.subTest(metrics=metrics), self.assertRaises(InvalidMetricsError):
                replace(self.record, metrics=metrics)
        with self.assertRaises(InvalidMetricsError):
            EvaluationRecord.from_json(self.record.to_json().replace('"loss":1.0', '"loss":1e9999'))

    def test_unknown_versions_take_precedence_over_v1_field_checks(self) -> None:
        with self.assertRaises(UnsupportedSchemaError):
            EvaluationRecord.from_json('{"schema_version":2,"new_shape":{}}')
        for bad_version in (None, True, 1.0, "1"):
            with self.subTest(version=bad_version), self.assertRaises(MetadataError):
                replace(self.record, schema_version=bad_version)

    def test_timezone_conversion_must_fit_the_utc_range(self) -> None:
        start = datetime.min.replace(tzinfo=timezone(timedelta(hours=1)))
        with self.assertRaises(MetadataError) as caught:
            replace(self.record, timestamp=start)
        self.assertIsInstance(caught.exception.__cause__, OverflowError)

    def test_malformed_records_fail_at_decode(self) -> None:
        text = self.record.to_json()
        for bad in (
            "[]",
            "{",
            text.replace('"schema_version":1', '"schema_version":1,"schema_version":2'),
            text.replace('"loss":1.0', '"loss":1.0,"loss":2'),
            text.replace('"loss":1.0', '"loss":NaN'),
            text.replace('"model_id":"alpha"', '"model_id":"../alpha"'),
            text.replace('"protocol_id":"mae-v1"', '"protocol":"mae-v1"'),
            text.replace('"origin":"evaluate"', '"origin":"evaluate","epoch":null'),
            text.replace('"origin":"evaluate"', '"origin":"unknown"'),
            text.replace("01:30:00Z", "01:30:00"),
        ):
            with self.subTest(bad=bad), self.assertRaises(MetadataError):
                EvaluationRecord.from_json(bad)
        with self.assertRaises(MetadataError) as caught:
            EvaluationRecord.from_json("{")
        self.assertIsInstance(caught.exception.__cause__, json.JSONDecodeError)

    def test_artifact_requires_record_of_exact_checkpoint(self) -> None:
        model = object()
        artifact = ModelArtifact[object](model, self.checkpoint, self.record)
        self.assertIs(artifact.model, model)
        for other in (replace(self.checkpoint, revision="rev2"), replace(self.checkpoint, sha256="c" * 64)):
            with self.subTest(other=other), self.assertRaises(IncompatibleRecordError):
                ModelArtifact(model, other, self.record)
        with self.assertRaises(IncompatibleRecordError):
            ModelArtifact(model, self.checkpoint, None)
        with self.assertRaises(ValueError):
            ModelArtifact(None, self.checkpoint, self.record)
