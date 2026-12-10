"""Adopt a full model, refresh its metrics, and reuse them in a fresh process."""

import multiprocessing
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from maslosoft_everbest import CheckpointRef, EvaluationData, EvaluationSpec, ModelStore, evaluate, maybe_evaluate


def read_cached(checkpoint: CheckpointRef, spec: EvaluationSpec, expected_json: str) -> None:
    record_path = checkpoint.path.parent / "metrics" / f"{spec.fingerprint}.json"
    before = record_path.stat()
    cached = maybe_evaluate(checkpoint, evaluation=spec)
    after = record_path.stat()

    assert cached.to_json() == expected_json  # Includes the original timestamp.
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert {"keras", "tensorflow"}.isdisjoint(sys.modules)


def main() -> None:
    import keras
    import numpy as np

    data_requests = 0

    def validation_data() -> EvaluationData:
        nonlocal data_requests
        data_requests += 1
        x = np.array([[1.0], [3.0]], dtype="float32")
        return EvaluationData(x=x, y=np.ones_like(x), batch_size=2)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "legacy.keras"
        model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1, kernel_initializer="ones", use_bias=False)])
        model.compile(optimizer="sgd", loss="mse", metrics=["mae"])
        model.save(source)
        original_bytes = source.read_bytes()

        store = ModelStore(root / "models")
        checkpoint = store.adopt("example", source)
        spec = EvaluationSpec("two-samples-v1", "mse-and-mae-v1")
        assert store.read_record(checkpoint, spec) is None

        prepared = maybe_evaluate(checkpoint, evaluation=spec, data_factory=validation_data)
        assert prepared.metrics == {"loss": 2.0, "mae": 1.0}
        assert data_requests == 1

        reader = multiprocessing.get_context("spawn").Process(target=read_cached, args=(checkpoint, spec, prepared.to_json()))
        reader.start()
        reader.join()
        assert reader.exitcode == 0

        previous = prepared
        for expected_requests in (2, 3):
            refreshed = evaluate(checkpoint, evaluation=spec, data_factory=validation_data)
            assert refreshed.checkpoint == checkpoint and refreshed.metrics == prepared.metrics
            assert refreshed.timestamp != previous.timestamp
            assert store.read_record(checkpoint, spec) == refreshed
            assert data_requests == expected_requests
            previous = refreshed

        artifact = store.load_checkpoint(checkpoint, evaluation=spec, compile=False)
        assert artifact.model(np.array([[4.0]], dtype="float32"), training=False).numpy().item() == 4.0
        assert source.read_bytes() == original_bytes


if __name__ == "__main__":
    main()
