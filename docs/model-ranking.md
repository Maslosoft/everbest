# Selecting 10 of 20 models

`rank_models(records, *, metric, mode, top_k)` selects the original evaluation records by one named metric. For example, use `metric="mae"` and `mode="min"` to select the lowest mean absolute errors on a common held-out dataset. The scores describe performance across that dataset. Estimating confidence for an individual prediction is a separate task.

## Prepare, rank, and load

This runnable example uses the TensorFlow extra, a temporary local store, and 20 one-weight models. Model `slope-09` predicts `9 * x`, model `slope-10` predicts `10 * x`, and so on. The held-out labels equal `10 * x`, so slopes 9 and 11 tie at MAE 1.

Run the [complete ranking example](../examples/rank_models.py) from a source checkout or unpacked source distribution.

```sh
python examples/rank_models.py
```

The first pass through `maybe_evaluate` loads and evaluates all 20 unscored checkpoints. Later calls for the same revisions and specification reuse the records. `list_metrics` verifies current checkpoint identities, including hashing their bytes, and raises if any current model lacks a matching valid record. `rank_models` works entirely on the supplied records in the base package. Only the ten calls to `load_checkpoint` deserialize models during inference. Each uses the exact ranked revision even if another training run has since changed the current pointer. [Evaluation and loading](evaluation.md)

## Comparable results

Use the same samples, target units, preprocessing, metric definition and weighting for every candidate. A loss that incorporates different regularization penalties across models can give a different order from a common task metric such as MAE. Assign a new dataset or protocol ID when the benchmark changes, then prepare each current model's record for it. Keep a separate final test set untouched during ranking and use it to assess the selected models after selection.

Every input record must have a unique logical model ID, the same `EvaluationSpec`, and a finite value for the requested metric. Choose `mode="min"` for smaller-is-better metrics or `mode="max"` for larger-is-better metrics. Ties use ascending model ID in both directions. Here, slopes 5 and 15 tie for the tenth place, which goes to `slope-05`. Supply an integer `top_k` from 1 through the number of input records. Invalid requests or incompatible records raise an error before any result is returned.
