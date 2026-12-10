# Keeping the best validation epoch across fits

Pass `PersistentEarlyStopping` to a TensorFlow-backed Keras 3 `fit()` when several runs share a model ID and validation protocol. A run can improve at every epoch and still finish behind the model already in the store. In that case the incumbent keeps its checkpoint, metrics, and timestamp.

## Train and reload

Run the retraining example from the checkout in an environment with the TensorFlow integration installed. It creates a temporary store, adopts a one-weight model, and loads the compiled artifact before training. [Complete example](../examples/retraining.py)

```sh
python examples/retraining.py
```

| Fit | Validation MAE | Selected checkpoint |
| --- | --- | --- |
| First run | Both candidates, 2.0 and 2.5, are worse than the incumbent's 1.0. | The original revision keeps its record. The example reloads it before the next fit. |
| Second run, same benchmark | MAE falls to 0.5 and then 0.25. The second improvement is smaller than `min_delta=0.5`. | Keras stops on the second epoch. EverBest saves 0.25 and the exact reload restores optimizer iteration 2. |
| Third run, changed validation labels | Under the new dataset ID the incumbent scores 0.75. The candidate scores 0.375. | A callback at training start observes the incumbent's new evaluation record before the first batch. The candidate improves on 0.75 and becomes current. |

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

Validate every epoch with `validation_freq=1`. The caller must keep the fit's validation input and the factory's evaluation input equivalent, including samples, labels, preprocessing, target scaling, metric definitions, sample weights, batching, and step limits. Change the dataset or protocol ID when these semantics change. The example uses a finite, replayable validation dataset for each benchmark. [Evaluation inputs and identity](evaluation.md)

Use the exact validation log key for `monitor`, which defaults to `val_loss`, and pass an explicit direction. EverBest takes canonical names from the completed validation pass and matches them to the corresponding epoch log keys. For a metric named `val_score`, monitor `val_val_score` to select the validation value. The record contains `val_score`. Each promotion stores all finite scalar validation values from that epoch with origin `fit_validation`, its run ID, and its Keras epoch index. Missing or invalid validation values raise an error. Selection uses the fit's normal validation pass.

Use a serializable compiled model with reproducible evaluation and single-worker training. Stateful recurrent evaluation and custom evaluation that changes model state fall outside the contract. Other callbacks must preserve validation logs and the model state measured during validation until the checkpoint is saved. For example, `SwapEMAWeights` can restore ordinary weights after validating averaged weights. A checkpoint saved at that point would contain different weights from those that produced the score. An optimizer may also finalize weights after the last epoch, another reason to load the committed revision explicitly. [Keras SwapEMAWeights](https://keras.io/api/callbacks/swap_ema_weights/)
