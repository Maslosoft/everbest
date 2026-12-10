# Keeping the best validation epoch across fits

Pass `PersistentEarlyStopping` to a TensorFlow-backed Keras 3 `fit()` when several runs share a model ID and validation protocol. A run can improve at every epoch and still finish behind the model already in the store. In that case the incumbent keeps its checkpoint, metrics, and timestamp.

## Train and reload

This offline example uses the `[tensorflow]` extra and one sample per dataset. The initial model predicts zero. On the validation sample its mean absolute error falls from 2.0 to 1.6 and then 1.28. The second epoch improves by less than `min_delta=0.5`, so Keras stops after two epochs and EverBest saves the 1.28 model.

```python
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import tensorflow as tf

from maslosoft_everbest import EvaluationData, EvaluationSpec, ModelStore
from maslosoft_everbest.keras import PersistentEarlyStopping


def samples(value: float) -> tf.data.Dataset:
    x = tf.constant([[value]], dtype=tf.float32)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return tf.data.Dataset.from_tensor_slices((x, x)).batch(1).with_options(options)


def validation_data() -> EvaluationData:
    return EvaluationData(x=samples(2.0))


with TemporaryDirectory() as directory:
    root = Path(directory)
    store = ModelStore(root / "models")
    spec = EvaluationSpec(dataset_id="held-out-x2-v1", protocol_id="mse-and-mae-v1")

    model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1, use_bias=False, kernel_initializer="zeros")])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1), loss="mse", metrics=["mae"])
    model.save(root / "initial.keras")
    store.adopt("example", root / "initial.keras")

    stopping = PersistentEarlyStopping(
        store=store,
        model_id="example",
        evaluation=spec,
        data_factory=validation_data,
        monitor="val_mae",
        mode="min",
        patience=1,
        min_delta=0.5,
    )
    history = model.fit(samples(1.0), validation_data=samples(2.0), validation_freq=1, epochs=5, callbacks=[stopping], verbose=0)
    assert len(history.epoch) == 2

    current = store.load("example", evaluation=spec)
    selected = stopping.best_checkpoint
    assert selected is not None
    exact = store.load_checkpoint(selected, evaluation=spec)
    assert current.checkpoint == exact.checkpoint == selected
    assert exact.record.epoch == 1
    assert math.isclose(exact.record.metrics["mae"], 1.28, rel_tol=1e-5)
    assert int(exact.model.optimizer.iterations.numpy()) == 2
    model = exact.model
```

`store.load()` resolves the current revision when called. `best_checkpoint` identifies the exact revision the callback last selected or observed. Keep that reference and use `load_checkpoint()` to retrieve it even after a later fit promotes another winner. The callback leaves the live model in Keras's end-of-fit state. Rebind explicitly to the reloaded model when you need the selected epoch's weights and serialized optimizer state. Callback patience, iterator position, arbitrary RNG state, and external resources remain the caller's responsibility. [Loading a checkpoint](evaluation.md)

## Stopping and promotion

| Setting | When Keras stops this fit | When EverBest saves an epoch |
| --- | --- | --- |
| `mode="min"` or `"max"` | Follow standard Keras `EarlyStopping` for the specified direction. Each fit starts a fresh patience count. | A lower score wins in `min` mode and a higher score wins in `max` mode. Ties keep the incumbent. |
| `patience` and `min_delta` | `patience` counts monitored epochs without sufficient improvement. | Any strict improvement qualifies, including on the stopping epoch. |
| `start_from_epoch` | Begin monitoring at this absolute, zero-based Keras epoch index. For example, `initial_epoch=8` already passes a threshold of 5. | Warm-up epochs are eligible, and records retain the actual epoch index. |

`patience` and `start_from_epoch` accept nonnegative integers. `min_delta` accepts a finite nonnegative number. All three default to zero. The composed stopper uses Keras's default baseline and disables weight restoration. [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/)

Each fit starts by verifying the current checkpoint against its saved digest and obtaining its metric under the requested `EvaluationSpec`. A cache hit needs no data factory call. A missing record requires a factory, and the callback evaluates the saved incumbent before the first optimizer update. A changed dataset or protocol ID requires its own record for the current model. Other historical revisions keep their existing records. Supply `custom_objects` when deserializing compiled models that require custom losses, metrics, or layers. Invalid metadata, an absent required metric, and failed backfill abort the fit at startup.

With an empty store, the first valid epoch establishes an incumbent. Save and adopt an already-trained model before starting if you want to protect its initial score. If a fit starts with no incumbent and completes no eligible epoch, `best_checkpoint` is `None`.

At each epoch end the callback checks the current revision again under the model's fail-fast writer lock. For a strict improvement, it writes the full model and that epoch's metric record before publishing the current pointer. A successfully published improvement survives interruption during a later epoch. Competing writers receive `CompetingWriterError`. [Checkpoint store and publication rules](checkpoint-store.md)

## Validation and callback compatibility

Validate every epoch with `validation_freq=1`. The caller must keep the fit's validation input and the factory's evaluation input equivalent, including samples, labels, preprocessing, target scaling, metric definitions, sample weights, batching, and step limits. Change the dataset or protocol ID when these semantics change. The example creates a fresh, finite validation dataset for each use. [Evaluation inputs and identity](evaluation.md)

Use the exact validation log key for `monitor`, which defaults to `val_loss`, and pass an explicit direction. EverBest takes canonical names from the completed validation pass and matches them to the corresponding epoch log keys. For a metric named `val_score`, monitor `val_val_score` to select the validation value. The record contains `val_score`. Each promotion stores all finite scalar validation values from that epoch with origin `fit_validation`, its run ID, and its Keras epoch index. Missing or invalid validation values raise an error. Selection uses the fit's normal validation pass.

Use a serializable compiled model with reproducible evaluation and single-worker training. Stateful recurrent evaluation and custom evaluation that changes model state fall outside the contract. Other callbacks must preserve validation logs and the model state measured during validation until the checkpoint is saved. For example, `SwapEMAWeights` can restore ordinary weights after validating averaged weights. A checkpoint saved at that point would contain different weights from those that produced the score. An optimizer may also finalize weights after the last epoch, another reason to load the committed revision explicitly. [Keras SwapEMAWeights](https://keras.io/api/callbacks/swap_ema_weights/)
