# Evaluating and loading a checkpoint

Use `maybe_evaluate` to prepare metrics once for a checkpoint and evaluation specification. Use `evaluate` when you want to measure that same checkpoint again. Both functions return a complete `EvaluationRecord` and preserve the saved model bytes.

| Operation | Matching record | No record for this checkpoint and spec |
| --- | --- | --- |
| `maybe_evaluate(ref, evaluation=spec, …)` | Verify identity and return the stored record with its original timestamp | Evaluate the saved model once and commit the result |
| `evaluate(ref, evaluation=spec, …)` | Run a fresh evaluation and replace the record on success | Evaluate and commit the result |
| `store.load(model_id, evaluation=spec, …)` | Pin current and return a freshly loaded model with that record | Prepare metrics for the pinned revision, then load it into a fresh model |
| `store.load_checkpoint(ref, evaluation=spec, …)` | Load this exact revision, including historical revisions | Prepare metrics and load this exact revision |
| `store.list_metrics(evaluation=spec)` | Return verified records for current models in model ID order | Raise `MissingEvaluationRecordError` naming the model |

A cache hit in `maybe_evaluate` verifies the descriptor, hashes the checkpoint, and reads metadata. It works in the base installation, including while another process owns the writer lock. The data factory, model loader and writer are only needed on a miss. After obtaining ownership the conditional path checks again in case another writer filled the record. A missing factory when computation is required raises `MissingEvaluationDataError`.

## Local example

This example uses the TensorFlow extra and two in-memory samples. It saves a deterministic model, adopts it, and prepares its metrics on the first inference load.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from maslosoft_everbest import EvaluationData, EvaluationSpec, ModelStore, evaluate, maybe_evaluate


def validation_data() -> EvaluationData:
    x = np.array([[1.0], [3.0]], dtype="float32")
    return EvaluationData(x=x, y=np.ones_like(x), batch_size=2)


with TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / "legacy.keras"
    model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1, kernel_initializer="ones", use_bias=False)])
    model.compile(optimizer="sgd", loss="mse", metrics=["mae"])
    model.save(source)

    store = ModelStore(root / "models")
    ref = store.adopt("example", source)
    spec = EvaluationSpec("two-samples-v1", "mse-and-mae-v1")

    artifact = store.load("example", evaluation=spec, data_factory=validation_data, compile=False)
    assert artifact.record.metrics == {"loss": 2.0, "mae": 1.0}
    assert artifact.checkpoint == ref

    cached = maybe_evaluate(ref, evaluation=spec)
    assert cached == artifact.record
    refreshed = evaluate(ref, evaluation=spec, data_factory=validation_data)
    assert store.list_metrics(evaluation=spec) == [refreshed]
```

## Input and model contracts

The caller assigns the dataset and protocol IDs. Change them when samples, labels, preprocessing, target scaling, metrics, sample weights, or relevant batching and steps change. The lookup also binds to the revision and its SHA-256. A changed identity has an independent record. [Core contracts](core-contracts.md)

The factory must return a fresh or replayable `EvaluationData`. Use `x` for model inputs, including tuples of multiple inputs. For arrays supply labels and optional sample weights separately. For a dataset or generator supply batches yielding the structure Keras expects, such as `(inputs, labels, weights)`, and configure batching on the producer. Supply a finite positive `steps` for repeated or infinite input. The caller owns cardinality and reproducibility. The library never samples an iterator to derive its identity. [Keras model evaluation](https://keras.io/api/models/model_training_apis/)

A computation loads a disposable compiled model with `safe_mode=True`, constructs the data once and runs one `model.evaluate(return_dict=True)`. The record keeps every finite real scalar under its Keras name, including multi-output names. Explicit evaluation has origin `evaluate`, a new UTC timestamp and no epoch. Supply `custom_objects` when the saved configuration requires custom metrics, losses or layers. The model must have been saved with a usable compile configuration. [Keras whole-model loading](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/)

`compile=False` controls the model that `load` or `load_checkpoint` returns. Preparing a missing record still uses the saved compile configuration. On a miss, the second deserialization gives the caller a fresh model free of state accumulated during evaluation. On a hit, only the returned model needs deserialization. Supported models have reproducible evaluation on Keras 3 with the TensorFlow backend. Stateful recurrence and arbitrary state-changing custom evaluation fall outside this guarantee. [Keras RNN statefulness](https://keras.io/api/layers/recurrent_layers/rnn/)

## Invalid records and failures

Conditional evaluation and loading propagate malformed metadata, unknown schemas, incompatible identities, and changed checkpoint bytes. Explicit evaluation checks the stored record before loading data or models. It can repair malformed fields in an identifiable schema-1 record after a successful evaluation. Unreadable JSON, unknown schemas, and complete mismatched identities raise an error. Factory, deserialization, evaluation, metric validation, and pre-commit write failures preserve the previous committed record.

Metadata enumeration pins each current model independently and verifies its record. An invalid or missing record raises a diagnostic naming the affected model. To prepare it, call `maybe_evaluate` on that model's exact reference and supply its evaluation data. [Checkpoint store and publication rules](checkpoint-store.md)

Pass the complete list to `rank_models` to select models by a common metric. For inference, call `load_checkpoint(record.checkpoint, evaluation=spec, compile=False)` for each selected record. This preserves the link between the ranked score and the revision used for predictions. [Selecting 10 of 20 models](model-ranking.md)
