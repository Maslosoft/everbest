"""Protect a saved model across fits and compare it under a new validation dataset."""

from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import tensorflow as tf

from maslosoft_everbest import EvaluationData, EvaluationOrigin, EvaluationSpec, ModelStore
from maslosoft_everbest.keras import PersistentEarlyStopping


def sample(x: float, y: float) -> tf.data.Dataset:
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return tf.data.Dataset.from_tensors(([[x]], [[y]])).with_options(options)


with TemporaryDirectory() as directory:
    root = Path(directory)
    store = ModelStore(root / "models")
    spec = EvaluationSpec("held-out-x1-target0", "mae-original-units-v1")
    validation = sample(1.0, 0.0)

    model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1, use_bias=False, kernel_initializer="ones")])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.25), loss="mse", metrics=["mae"], run_eagerly=True)
    model.save(root / "initial.keras")
    initial = store.adopt("example", root / "initial.keras")
    artifact = store.load("example", evaluation=spec, data_factory=lambda: EvaluationData(validation))
    initial_record = artifact.record
    assert initial_record.metrics["mae"] == 1.0

    stopping = PersistentEarlyStopping(store=store, model_id="example", evaluation=spec, monitor="val_mae", mode="min", patience=1, min_delta=0.5)
    worse = artifact.model.fit(sample(-1.0, -3.0), validation_data=validation, epochs=5, callbacks=[stopping], verbose=0)
    assert worse.history["val_mae"] == [2.0, 2.5]
    artifact = store.load("example", evaluation=spec)
    assert artifact.record == initial_record and stopping.best_checkpoint == initial
    print(f"Worse fit kept the incumbent at MAE {artifact.record.metrics['mae']}.")

    better = artifact.model.fit(sample(-1.0, 0.0), validation_data=validation, epochs=5, callbacks=[stopping], verbose=0)
    assert better.history["val_mae"] == [0.5, 0.25]
    selected = stopping.best_checkpoint
    assert selected is not None and selected != initial
    artifact = store.load_checkpoint(selected, evaluation=spec)
    assert artifact.record.metrics["mae"] == 0.25 and artifact.record.epoch == 1
    assert int(artifact.model.optimizer.iterations.numpy()) == 2
    print("The stopping epoch saved MAE 0.25 at optimizer iteration 2.")

    # Changed labels give the current revision a different score on the new benchmark.
    changed = EvaluationSpec("held-out-x1-target1", spec.protocol_id)
    changed_validation = sample(1.0, 1.0)
    assert store.read_record(selected, changed) is None

    def observe_baseline(logs: dict[str, object]) -> None:
        # This callback runs immediately after EverBest's on_train_begin, before the first batch.
        baseline = store.read_record(artifact.checkpoint, changed)
        assert baseline is not None and baseline.origin == EvaluationOrigin.EVALUATE and baseline.metrics["mae"] == 0.75
        assert int(artifact.model.optimizer.iterations.numpy()) == 2

    stopping = PersistentEarlyStopping(
        store=store, model_id="example", evaluation=changed, monitor="val_mae", mode="min", data_factory=lambda: EvaluationData(changed_validation)
    )
    observe = keras.callbacks.LambdaCallback(on_train_begin=observe_baseline)
    artifact.model.fit(sample(-1.0, -1.0), validation_data=changed_validation, epochs=1, callbacks=[stopping, observe], verbose=0)
    artifact = store.load("example", evaluation=changed)
    assert artifact.checkpoint != selected and artifact.record.metrics["mae"] == 0.375
    assert int(artifact.model.optimizer.iterations.numpy()) == 3
    assert store.read_record(initial, changed) is None
    print("The new benchmark measured the incumbent at MAE 0.75 before training and selected MAE 0.375.")
