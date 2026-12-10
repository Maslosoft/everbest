import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from sys import float_info

from maslosoft_everbest import (
    CheckpointRef,
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    IncompatibleRecordError,
    InvalidMetricsError,
    rank_models,
)


class RankingTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path.cwd() / "store"
        self.records: list[EvaluationRecord] = []
        for index in range(20):
            model_id = f"model-{index:02}"
            checkpoint = CheckpointRef(model_id, "v1", root / model_id / "v1.keras", f"{index:064x}", root)
            spec = EvaluationSpec("fixed", "mae-in-metres")
            metrics = {"mae": float(index % 3), "loss": float(20 - index)}
            self.records.append(EvaluationRecord(checkpoint, spec, metrics, datetime(2026, 12, 1, tzinfo=UTC), EvaluationOrigin.EVALUATE))

    def test_selects_ten_original_records_with_ascending_id_at_tied_cutoff(self) -> None:
        inputs = list(reversed(self.records))
        before = [record.to_json() for record in inputs]
        for mode, indices in (
            ("min", [0, 3, 6, 9, 12, 15, 18, 1, 4, 7]),
            ("max", [2, 5, 8, 11, 14, 17, 1, 4, 7, 10]),
        ):
            with self.subTest(mode=mode):
                selected = rank_models(inputs, metric="mae", mode=mode, top_k=10)
                self.assertEqual(len(selected), 10)
                for actual, index in zip(selected, indices, strict=True):
                    self.assertIs(actual, self.records[index])
                self.assertEqual([record.to_json() for record in inputs], before)

    def test_ranks_the_entire_finite_range_and_breaks_signed_zero_ties_by_id(self) -> None:
        records = [
            replace(record, metrics={"residual": score}) for record, score in zip(self.records[:4], [0.0, -0.0, float_info.max, -float_info.max])
        ]
        ranked = rank_models(reversed(records), metric="residual", mode="max", top_k=4)
        self.assertEqual(ranked, [records[2], records[0], records[1], records[3]])

    def test_rejects_invalid_selection_parameters(self) -> None:
        for count in (True, False, 0, -1, 1.5, 21):
            with self.subTest(count=count), self.assertRaises(ValueError):
                rank_models(self.records, metric="mae", mode="min", top_k=count)
        with self.assertRaises(ValueError):
            rank_models([], metric="mae", mode="min", top_k=1)
        with self.assertRaises(ValueError):
            rank_models(self.records, metric="mae", mode="auto", top_k=10)
        for metric in ("", " "):
            with self.subTest(metric=metric), self.assertRaises(ValueError):
                rank_models(self.records, metric=metric, mode="min", top_k=10)

    def test_rejects_duplicate_model_across_revisions(self) -> None:
        original = self.records[-1]
        revised = replace(original.checkpoint, revision="v2", path=original.checkpoint.path.with_name("v2.keras"), sha256="f" * 64)
        with self.assertRaisesRegex(IncompatibleRecordError, original.checkpoint.model_id):
            rank_models([*self.records, replace(original, checkpoint=revised)], metric="mae", mode="min", top_k=10)

    def test_validates_the_benchmark_and_metric_even_for_an_unselected_model(self) -> None:
        last = self.records[-1]
        for spec in (replace(last.evaluation, dataset_id="different-window"), replace(last.evaluation, protocol_id="mae-in-feet")):
            with self.subTest(spec=spec), self.assertRaisesRegex(IncompatibleRecordError, last.checkpoint.model_id):
                rank_models([*self.records[:-1], replace(last, evaluation=spec)], metric="mae", mode="min", top_k=10)
        with self.assertRaises(InvalidMetricsError) as caught:
            rank_models([*self.records[:-1], replace(last, metrics={"loss": 100.0})], metric="mae", mode="min", top_k=10)
        self.assertIn(last.checkpoint.model_id, str(caught.exception))
        self.assertIn("mae", str(caught.exception))
