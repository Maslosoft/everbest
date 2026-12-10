import hashlib
import multiprocessing
import os
import unittest
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maslosoft_everbest import CheckpointRef, CompetingWriterError, EvaluationOrigin, EvaluationRecord, EvaluationSpec, EverBestError, ModelStore

SPEC = EvaluationSpec("fixed-validation", "score-v1")


def _model_bytes(epoch: int) -> bytes:
    return f"saved model at epoch {epoch}".encode()


def _record(checkpoint: CheckpointRef, epoch: int) -> EvaluationRecord:
    return EvaluationRecord(checkpoint, SPEC, {"score": float(epoch)}, datetime.now(UTC), EvaluationOrigin.FIT_VALIDATION, run_id="fit", epoch=epoch)


def _publish(store: ModelStore, model_id: str, epoch: int) -> CheckpointRef:
    def write_model(path: Path) -> None:
        path.write_bytes(_model_bytes(epoch))

    with store.writer(model_id) as writer:
        checkpoint = writer.publish(write_model, lambda ref: _record(ref, epoch))
        assert writer.current == checkpoint
        return checkpoint


def _publish_from_disk(root: Path, model_id: str, epoch: int) -> None:
    _publish(ModelStore(root), model_id, epoch)


def _read_while_owned(root: Path, incumbent: CheckpointRef) -> None:
    store = ModelStore(root)
    assert store.current(incumbent.model_id) == incumbent
    record = store.read_record(incumbent, SPEC)
    assert record is not None and record.checkpoint == incumbent and record.metrics["score"] == 0
    assert incumbent.path.read_bytes() == _model_bytes(0)
    try:
        with store.writer(incumbent.model_id):
            raise AssertionError("A second process acquired the active model's writer lock")
    except CompetingWriterError:
        pass
    _publish(store, "independent", 3)


def _interrupt_publication(root: Path, model_id: str, after_replace: bool) -> None:
    replace = os.replace

    def interrupt(src: Path, dst: Path) -> None:
        if Path(dst).name == "current.json":
            if after_replace:
                replace(src, dst)
            os._exit(73)  # Simulate termination with neither context-manager cleanup nor unlock.
        replace(src, dst)

    with patch("os.replace", interrupt):
        _publish(ModelStore(root), model_id, 1)


class StoreTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "store"
        self.store = ModelStore(self.root)

    def run_child(self, target: Callable[..., object], *args: object, exit_code: int = 0) -> None:
        process = multiprocessing.get_context("spawn").Process(target=target, args=args)
        process.start()
        try:
            process.join(10)
            self.assertFalse(process.is_alive(), "Store operation blocked in a separate process")
            self.assertEqual(process.exitcode, exit_code)
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

    def assert_snapshot(self, checkpoint: CheckpointRef, epoch: int) -> None:
        content = _model_bytes(epoch)
        self.assertEqual(checkpoint.path.read_bytes(), content)
        self.assertEqual(checkpoint.sha256, hashlib.sha256(content).hexdigest())
        record = self.store.read_record(checkpoint, SPEC)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual((record.checkpoint, record.evaluation, record.epoch, record.metrics), (checkpoint, SPEC, epoch, {"score": float(epoch)}))

    def test_writer_holds_comparison_and_lets_other_models_and_readers_proceed(self) -> None:
        incumbent = _publish(self.store, "model", 0)

        def write_model(path: Path) -> None:
            path.write_bytes(_model_bytes(1))
            self.run_child(_read_while_owned, self.root, incumbent)

        with self.store.writer("model") as writer:
            self.assertEqual(writer.current, incumbent)
            writer.write_record(_record(incumbent, 0))
            winner = writer.publish(write_model, lambda ref: _record(ref, 1))
            self.assertEqual(writer.current, winner)

        self.assertEqual(self.store.current("model"), winner)
        self.assertNotEqual(winner.revision, incumbent.revision)
        self.assert_snapshot(winner, 1)
        self.assert_snapshot(incumbent, 0)
        self.assert_snapshot(self.store.current("independent"), 3)
        with self.assertRaises((EverBestError, RuntimeError)):
            writer.write_record(_record(incumbent, 9))
        self.assert_snapshot(incumbent, 0)

    def test_serializer_failure_releases_writer_for_another_process(self) -> None:
        incumbent = _publish(self.store, "model", 0)

        def broken_save(path: Path) -> None:
            path.write_bytes(b"partial candidate")
            raise OSError("serializer failed after writing")

        with self.assertRaises(EverBestError) as caught, self.store.writer("model") as writer:
            writer.publish(broken_save, lambda ref: _record(ref, 1))
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(self.store.current("model"), incumbent)
        self.assert_snapshot(incumbent, 0)
        self.run_child(_publish_from_disk, self.root, "model", 2)
        self.assert_snapshot(self.store.current("model"), 2)

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "requires fork")
    def test_owner_releases_lock_while_forked_child_remains_alive(self) -> None:
        context = multiprocessing.get_context("fork")
        finish = context.Event()
        child = context.Process(target=finish.wait, args=(10,))
        with self.store.writer("model"):
            child.start()  # Inherits the open lock descriptor.
        try:
            self.assertTrue(child.is_alive())
            self.assert_snapshot(_publish(self.store, "model", 0), 0)
        finally:
            finish.set()
            child.join(10)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()

    def test_publication_failures_preserve_complete_snapshots(self) -> None:
        replace = os.replace

        def save_candidate(path: Path) -> None:
            path.write_bytes(_model_bytes(1))

        for boundary in ("metric-file", "before-pointer", "after-pointer"):
            with self.subTest(boundary=boundary):
                incumbent = _publish(self.store, boundary, 0)

                def fail_replace(src: Path, dst: Path, *, boundary: str = boundary) -> None:
                    destination = Path(dst)
                    if boundary == "metric-file" and destination.parent.name == "metrics":
                        raise OSError("metric file replacement failed")
                    if destination.name == "current.json":
                        if boundary == "before-pointer":
                            raise OSError("pointer replacement failed")
                        if boundary == "after-pointer":
                            replace(src, dst)
                            raise OSError("failure after publication")
                    replace(src, dst)

                with self.store.writer(boundary) as writer:
                    with self.assertRaises(EverBestError) as caught, patch("os.replace", fail_replace):
                        writer.publish(save_candidate, lambda ref: _record(ref, 1))
                    current = self.store.current(boundary)
                    self.assertEqual(writer.current, current)
                self.assertIsInstance(caught.exception.__cause__, OSError)
                self.assert_snapshot(incumbent, 0)
                if boundary == "after-pointer":
                    self.assertNotEqual(current, incumbent)
                    self.assert_snapshot(current, 1)
                else:
                    self.assertEqual(current, incumbent)

    def test_restart_on_either_side_of_atomic_pointer_replacement(self) -> None:
        for model_id, after in (("before", False), ("after", True)):
            with self.subTest(model=model_id):
                incumbent = _publish(self.store, model_id, 0)
                self.run_child(_interrupt_publication, self.root, model_id, after, exit_code=73)
                reopened = ModelStore(self.root)
                current = reopened.current(model_id)
                self.assert_snapshot(current, int(after))
                self.assert_snapshot(incumbent, 0)
                with reopened.writer(model_id) as writer:
                    self.assertEqual(writer.current, current)
