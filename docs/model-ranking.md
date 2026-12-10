# Selecting 10 of 20 models

`rank_models(records, *, metric, mode, top_k)` selects the original evaluation records by one named metric. For example, use `metric="mae"` and `mode="min"` to select the lowest mean absolute errors on a common held-out dataset. The scores describe performance across that dataset. Estimating confidence for an individual prediction is a separate task.

## Prepare, rank, and load

This runnable example uses the TensorFlow extra, a temporary local store, and 20 one-weight models. Model `slope-09` predicts `9 * x`, model `slope-10` predicts `10 * x`, and so on. The held-out labels equal `10 * x`, so slopes 9 and 11 tie at MAE 1.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from maslosoft_everbest import EvaluationData, EvaluationSpec, ModelStore, maybe_evaluate, rank_models


def validation_data() -> EvaluationData:
    x = np.array([[-1.0], [1.0]], dtype="float32")
    return EvaluationData(x=x, y=10 * x, batch_size=2)


with TemporaryDirectory() as directory:
    root = Path(directory)
    store = ModelStore(root / "models")
    spec = EvaluationSpec(dataset_id="held-out-minus-one-plus-one", protocol_id="mae-original-units-v1")
    model_ids = [f"slope-{slope:02d}" for slope in range(20)]

    for slope, model_id in enumerate(model_ids):
        layer = keras.layers.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(slope))
        model = keras.Sequential([keras.Input(shape=(1,)), layer])
        model.compile(optimizer="sgd", loss="mse", metrics=["mae"], run_eagerly=True)
        source = root / f"{model_id}.keras"
        model.save(source)
        store.adopt(model_id, source)

    for model_id in model_ids:
        maybe_evaluate(store.current(model_id), evaluation=spec, data_factory=validation_data)

    records = store.list_metrics(evaluation=spec)
    best_ten = rank_models(records, metric="mae", mode="min", top_k=10)
    expected_slopes = [10, 9, 11, 8, 12, 7, 13, 6, 14, 5]
    assert [record.checkpoint.model_id for record in best_ten] == [model_ids[slope] for slope in expected_slopes]

    x_new = np.array([[2.0]], dtype="float32")
    for record, slope in zip(best_ten, expected_slopes, strict=True):
        artifact = store.load_checkpoint(record.checkpoint, evaluation=spec, compile=False)
        assert artifact.record == record
        assert artifact.model(x_new, training=False).numpy().item() == 2 * slope
```

The first pass through `maybe_evaluate` loads and evaluates all 20 unscored checkpoints. Later calls for the same revisions and specification reuse the records. `list_metrics` verifies current checkpoint identities, including hashing their bytes, and raises if any current model lacks a matching valid record. `rank_models` works entirely on the supplied records in the base package. Only the ten calls to `load_checkpoint` deserialize models during inference. Each uses the exact ranked revision even if another training run has since changed the current pointer. [Evaluation and loading](evaluation.md)

## Comparable results

Use the same samples, target units, preprocessing, metric definition and weighting for every candidate. A loss that incorporates different regularization penalties across models can give a different order from a common task metric such as MAE. Assign a new dataset or protocol ID when the benchmark changes, then prepare each current model's record for it. Keep a separate final test set untouched during ranking and use it to assess the selected models after selection.

Every input record must have a unique logical model ID, the same `EvaluationSpec`, and a finite value for the requested metric. Choose `mode="min"` for smaller-is-better metrics or `mode="max"` for larger-is-better metrics. Ties use ascending model ID in both directions. Here, slopes 5 and 15 tie for the tenth place, which goes to `slope-05`. Supply an integer `top_k` from 1 through the number of input records. Invalid requests or incompatible records raise an error before any result is returned.
