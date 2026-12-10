import os
import subprocess
import sys
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import Mock, patch

import maslosoft_everbest
from maslosoft_everbest import (
    EvaluationData,
    EvaluationOrigin,
    EvaluationRecord,
    EvaluationSpec,
    IncompatibleRecordError,
    IntegrityError,
    InvalidMetricsError,
    MetadataError,
    MissingEvaluationDataError,
    ModelStore,
    StorageError,
    UnsupportedSchemaError,
    evaluate,
    maybe_evaluate,
)
from maslosoft_everbest.evaluation import _evaluate_owned
from maslosoft_everbest.model_store import _RecordWriter


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.store = ModelStore(self.directory / "store")
        source = self.directory / "source.keras"
        source.write_bytes(b"saved model")
        self.ref = self.store.adopt("example", source)
        self.spec = EvaluationSpec("fixed", "weighted-v1")
        self.old = EvaluationRecord(
            self.ref, self.spec, {"output_mae": 1.0}, datetime(2026, 1, 1, tzinfo=UTC), EvaluationOrigin.FIT_VALIDATION, "run", 7
        )
        self.path = self.ref.path.parent / "metrics" / f"{self.spec.fingerprint}.json"
        self.factory = Mock(return_value=EvaluationData("inputs"))

    def write_old(self) -> None:
        with self.store.writer(self.ref.model_id) as owner:
            owner.write_record(self.old)

    def test_integration_imports_distinguish_absent_frameworks_from_broken_installations(self) -> None:
        self.write_old()
        probe = dedent("""
            import sys
            from importlib import import_module
            from unittest import TestCase
            from maslosoft_everbest import EvaluationSpec, IntegrationError, ModelStore

            sys.path.insert(0, sys.argv[1])  # Put the simulated Keras installation first.
            store = ModelStore(sys.argv[2])
            spec = EvaluationSpec("fixed", "weighted-v1")
            exception = IntegrationError if sys.argv[3] == "missing" else ImportError
            for operation in (lambda: import_module("maslosoft_everbest.keras"), lambda: store.load("example", evaluation=spec)):
                with TestCase().assertRaisesRegex(exception, sys.argv[4]):
                    operation()
            """)
        for module, kind, message in (
            ("raise ModuleNotFoundError(name='tensorflow')", "missing", r"maslosoft-everbest\[tensorflow\]"),
            ("import missing_keras_dependency", "broken", "missing_keras_dependency"),
            ("from pathlib import missing_keras_symbol", "broken", "missing_keras_symbol"),
        ):
            with self.subTest(module=module):
                (self.directory / "keras.py").write_text(module, encoding="utf-8")
                subprocess.run([sys.executable, "-IB", "-c", probe, str(self.directory), str(self.store.root), kind, message], check=True)

    def test_explicit_refresh_overwrites_fit_provenance_and_preserves_checkpoint(self) -> None:
        self.write_old()
        checkpoint_mtime = self.ref.path.stat().st_mtime_ns
        custom = {"CustomMetric": object()}
        with patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"output_mae": 0.125}) as compute:
            record = evaluate(self.ref, evaluation=self.spec, data_factory=self.factory, custom_objects=custom)
            compute.assert_called_once_with(self.ref, self.factory, custom)
        self.assertEqual(self.store.read_record(self.ref, self.spec), record)
        self.assertEqual((record.origin, record.epoch, record.run_id), (EvaluationOrigin.EVALUATE, None, None))
        self.assertGreater(record.timestamp, self.old.timestamp)
        self.assertEqual(record.metrics, {"output_mae": 0.125})
        self.assertEqual(self.store.current("example"), self.ref)
        self.assertEqual(self.ref.path.stat().st_mtime_ns, checkpoint_mtime)

    def test_read_only_hit_in_framework_free_process_during_write(self) -> None:
        self.write_old()
        only_core = self.directory / "packages"
        # Expose only this package and the standard library, including when running under the integration extra.
        copytree(Path(maslosoft_everbest.__file__).parent, only_core / "maslosoft_everbest")
        probe = dedent("""
            import importlib.util
            import sys
            sys.path.insert(0, sys.argv[1])
            assert all(importlib.util.find_spec(name) is None for name in ("keras", "tensorflow"))
            from maslosoft_everbest import EvaluationSpec, IntegrationError, ModelStore, maybe_evaluate, rank_models
            def unavailable():
                raise AssertionError("cache hit called the data factory")
            store = ModelStore(sys.argv[2])
            ref = store.current("example")
            spec = EvaluationSpec("fixed", "weighted-v1")
            record = maybe_evaluate(ref, evaluation=spec, data_factory=unavailable)
            assert record.metrics == {"output_mae": 1.0} and record.epoch == 7
            assert maybe_evaluate(ref, evaluation=spec) == record
            assert all(name.partition(".")[0] not in {"tensorflow", "keras"} for name in sys.modules)
            try:
                store.load_checkpoint(ref, evaluation=spec)
            except IntegrationError as error:
                assert "maslosoft-everbest[tensorflow]" in str(error)
            else:
                raise AssertionError("model loading requires the integration extra")

            records = store.list_metrics(evaluation=spec)
            opened = []
            def track_opens(event, args):
                if event == "open":
                    opened.append(args[0])
            sys.addaudithook(track_opens)
            assert rank_models(records, metric="output_mae", mode="min", top_k=1) == [record]
            assert not opened, opened
        """)
        before = {p: (p.stat().st_mtime_ns, p.stat().st_ino) for p in self.store.root.rglob("*")}
        with self.store.writer("example"):
            subprocess.run([sys.executable, "-IBS", "-c", probe, str(only_core), str(self.store.root)], cwd=self.directory, check=True)
        self.assertEqual({p: (p.stat().st_mtime_ns, p.stat().st_ino) for p in self.store.root.rglob("*")}, before)
        self.assertEqual(self.path.read_text(), self.old.to_json())

    def test_recheck_observes_record_committed_between_miss_and_acquisition(self) -> None:
        acquire = ModelStore._record_writer

        @contextmanager
        def interleave(store: ModelStore, model_id: str) -> Iterator[_RecordWriter]:
            with acquire(store, model_id) as first:
                first.write_record(self.old)
            with acquire(store, model_id) as second:
                yield second

        with patch.object(ModelStore, "_record_writer", interleave), patch("maslosoft_everbest._keras_io.evaluate_model") as compute:
            self.assertEqual(maybe_evaluate(self.ref, evaluation=self.spec), self.old)
            compute.assert_not_called()

    def test_owned_miss_and_hit_reuse_existing_transaction(self) -> None:
        with self.store.writer("example") as owner, patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"mae": 0.25}) as compute:
            first = _evaluate_owned(owner, self.ref, evaluation=self.spec, data_factory=self.factory, custom_objects=None, refresh=False)
            again = _evaluate_owned(owner, self.ref, evaluation=self.spec, data_factory=None, custom_objects=None, refresh=False)
        self.assertEqual(first, again)
        compute.assert_called_once_with(self.ref, self.factory, None)
        with self.assertRaises(RuntimeError):
            _evaluate_owned(owner, self.ref, evaluation=self.spec, data_factory=None, custom_objects=None, refresh=False)

    def test_context_miss_requires_provider_and_preserves_independent_records(self) -> None:
        self.write_old()
        other = replace(self.spec, protocol_id="weighted-v2")
        with patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"mae": 0.25}) as compute:
            with self.assertRaisesRegex(MissingEvaluationDataError, "data_factory"):
                maybe_evaluate(self.ref, evaluation=other)
            compute.assert_not_called()
            record = maybe_evaluate(self.ref, evaluation=other, data_factory=self.factory)
            compute.assert_called_once_with(self.ref, self.factory, None)
        self.assertEqual(record.evaluation, other)
        self.assertEqual(maybe_evaluate(self.ref, evaluation=self.spec), self.old)
        self.assertEqual(maybe_evaluate(self.ref, evaluation=other), record)

    def test_refresh_repairs_only_identifiable_supported_record_after_success(self) -> None:
        self.write_old()
        damaged = '{"schema_version":1,"metrics":{}}'
        wrong = replace(self.old, evaluation=replace(self.spec, dataset_id="other"))
        with patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"mae": 0.5}) as compute:
            for text, error in (('{"schema_version":2}', UnsupportedSchemaError), ("{", MetadataError), (wrong.to_json(), IncompatibleRecordError)):
                self.path.write_text(text)
                for operation in (maybe_evaluate, evaluate):
                    with self.subTest(operation=operation.__name__, text=text), self.assertRaises(error):
                        operation(self.ref, evaluation=self.spec, data_factory=self.factory)
                self.assertEqual(self.path.read_text(), text)
            self.path.write_text(damaged)
            with self.assertRaises(MetadataError):
                maybe_evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
            compute.assert_not_called()
            with self.assertRaises(MissingEvaluationDataError):
                evaluate(self.ref, evaluation=self.spec)
            self.assertEqual(self.path.read_text(), damaged)
            repaired = evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
            # Repair applies only to the selected metric record, never to the checkpoint descriptor.
            self.ref.path.with_name("checkpoint.json").write_text('{"schema_version":1}')
            with self.assertRaises(MetadataError):
                evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
            compute.assert_called_once_with(self.ref, self.factory, None)
        self.assertEqual(EvaluationRecord.from_json(self.path.read_text()), repaired)

    def test_integrity_errors_precede_evaluation_or_reuse(self) -> None:
        self.write_old()
        self.ref.path.write_bytes(b"changed")
        with patch("maslosoft_everbest._keras_io.evaluate_model") as compute:
            for operation in (evaluate, maybe_evaluate):
                with self.assertRaises(IntegrityError):
                    operation(self.ref, evaluation=self.spec, data_factory=self.factory)
            compute.assert_not_called()
        self.assertEqual(self.path.read_text(), self.old.to_json())

    def test_exact_record_preparation_is_independent_of_damaged_current_pointer(self) -> None:
        def save_new_model(path: Path) -> None:
            path.write_bytes(b"new revision")

        with self.store.writer("example") as owner:
            newer = owner.publish(save_new_model, lambda ref: replace(self.old, checkpoint=ref))
        pointer = self.store.root / "example" / "current.json"
        pointer.write_bytes(b"{")
        with patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"mae": 0.25}) as compute:
            backfill = maybe_evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
            self.assertEqual(backfill.checkpoint, self.ref)
            compute.return_value = {"mae": 0.125}
            refreshed = evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
        self.assertEqual(refreshed.metrics, {"mae": 0.125})
        self.assertEqual(self.store.read_record(self.ref, self.spec), refreshed)
        self.assertEqual(self.store.read_record(newer, self.spec), replace(self.old, checkpoint=newer))
        self.assertEqual(pointer.read_bytes(), b"{")

    def test_validation_and_write_failures_leave_previous_record_usable(self) -> None:
        self.write_old()
        before = self.path.read_bytes()
        with patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"mae": float("inf")}), self.assertRaises(InvalidMetricsError):
            evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
        self.assertEqual(self.path.read_bytes(), before)
        with (
            patch("maslosoft_everbest._keras_io.evaluate_model", return_value={"mae": 0.25}),
            patch.object(os, "fsync", side_effect=OSError("cannot flush")),
            self.assertRaises(StorageError),
        ):
            evaluate(self.ref, evaluation=self.spec, data_factory=self.factory)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(maybe_evaluate(self.ref, evaluation=self.spec), self.old)
        with self.store.writer("example") as owner:
            self.assertEqual(owner.current, self.ref)
