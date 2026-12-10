# Maslosoft EverBest — v1 contract

The implementation provides [core contracts and record schema](../core-contracts.md), [local storage](../checkpoint-store.md), [evaluation and loading](../evaluation.md), [persistent early stopping](../persistent-early-stopping.md), and [ranking and exact-reference selection](../model-ranking.md). The [release guide](../release.md) identifies the tested environments and distribution checks.
Prepared: 2026-12-09.

## Purpose and grounding

Build a small reusable open-source Python library for TensorFlow-backed Keras models. It must preserve the best comparable checkpoint across independent training runs, provide persistent evaluation metrics, and select models by recorded evaluation quality. The originating use case selects 10 of 20 models; this is not specific to trading, LSTM, or any application repository.

The initial checkout contained this specification and repository instructions. Names and signatures in this document are deliberate proposed public contracts, not claims about existing code. Inspect the actual target checkout, its instructions, configuration, and tests before implementation. If it already implements these concepts, preserve established contracts where compatible and document any necessary migration.

Use the project name **Maslosoft EverBest**, distribution `maslosoft-everbest`, and import package `maslosoft_everbest`. Name availability has not been reserved or established. Recheck the normalized PyPI name before any later publication. If the owner already created a differently named repository/package, preserve that identity and consistently translate examples. Do not invent compatibility aliases for this proposal.

## Supported scope

- Keras 3 with the TensorFlow backend, using public APIs and zipped full-model `.keras` files.
- Explicitly include TensorFlow 2.20 in the compatibility investigation because it is the user's established environment. Choose actual Python/Keras bounds from available wheels, upstream metadata, and passing tests; do not claim untested combinations or pin a guessed latest release.
- Ordinary compiled, serializable models with a reproducible inference/evaluation protocol. Custom serializable losses, metrics, and layers can be supplied through Keras `custom_objects`.
- Local filesystem storage, with one active writer per logical model. Enforce this using a small fail-fast locking boundary. Do not build distributed locking or claim network/object-store atomicity.
- The base package supports records, cache reads, and ranking without installing or importing TensorFlow/Keras. An optional `[tensorflow]` extra installs the tested integration dependencies; it must not install CUDA tooling. Keep the callback in an explicit integration module.

Stateful recurrent evaluation, arbitrary custom state-changing `test_step`, EMA/weight-swapping callback combinations, distributed multi-worker training, and complete crash-resume are outside the initial support guarantee. Document the boundary. Reject known unsupported configurations through public typed interfaces where possible; do not introduce reflective probes to detect every possible user customization. Custom serialization alone is supported; custom evaluation semantics must still satisfy the documented protocol.

## Public concepts

Keep the implementation cohesive and concrete. These domain names describe required responsibilities, not a mandatory class hierarchy.

| Name | Contract |
| --- | --- |
| `EvaluationSpec` | Immutable `dataset_id` and `protocol_id`, both nonempty. Together identify comparable data and evaluation semantics. |
| `EvaluationData` | Typed input for one evaluation: `x`, optional `y`, `sample_weight`, `batch_size`, and `steps`. Follow real Keras input rules; do not silently unpack an arbitrary tuple. |
| `CheckpointRef` | Immutable reference to one persisted revision: logical `model_id`, revision identity, `.keras` path, checkpoint SHA-256, and the associated store/cache location. |
| `EvaluationRecord` | Validated schema/version, checkpoint identity, evaluation identity, metric mapping, UTC timestamp, and provenance. All metric values are finite real scalars. |
| `ModelArtifact` | A freshly loaded model, its exact `CheckpointRef`, and a complete matching `EvaluationRecord`. A successful load never returns missing metrics. |
| `ModelStore` | A concrete local `.keras` store. It owns adoption, immutable revisions, the current checkpoint pointer, and loading with metric preparation. It is not a generic repository framework. |
| `PersistentEarlyStopping` | A Keras `Callback` composing standard `EarlyStopping` and the store/promotion behavior. It never inherits from or patches `EarlyStopping`. |
| `rank_models` | A pure function selecting records by one explicit comparable metric and direction. |

Use ordinary functions for comparison, canonical serialization, and ranking. Add narrow injected collaborators only at real I/O or framework boundaries; avoid factories, mixins, service locators, and plugin systems.

## Public usage

The following schematic fragment uses the caller's existing checkpoint, training data and validation arrays. For complete runnable programs using synthetic inputs, see [migration and evaluation](../../examples/evaluate_checkpoint.py) and [protected retraining](../../examples/retraining.py).

```python
from maslosoft_everbest import (
    EvaluationData,
    EvaluationSpec,
    ModelStore,
    evaluate,
    maybe_evaluate,
    rank_models,
)
from maslosoft_everbest.keras import PersistentEarlyStopping

store = ModelStore("models")
spec = EvaluationSpec(
    dataset_id="validation-v1",
    protocol_id="regression-mae-v1",
)

def validation_data() -> EvaluationData:
    return EvaluationData(x=x_val, y=y_val, batch_size=256)

# One-time adoption of an existing .keras file. It copies, never moves it.
checkpoint = store.adopt("model_01", "legacy/model_01.keras")

# Compute and persist only if this exact checkpoint/spec has no valid record.
record = maybe_evaluate(
    checkpoint,
    evaluation=spec,
    data_factory=validation_data,
)

# A genuine hit needs no data provider or framework initialization.
same_record = maybe_evaluate(checkpoint, evaluation=spec)

# A deliberate refresh always performs evaluation and persists the new record.
refreshed = evaluate(
    checkpoint,
    evaluation=spec,
    data_factory=validation_data,
)

# A miss is automatically prepared; a hit simply loads its matching record.
artifact = store.load(
    "model_01",
    evaluation=spec,
    data_factory=validation_data,
)

stopping = PersistentEarlyStopping(
    store=store,
    model_id="model_01",
    evaluation=spec,
    data_factory=validation_data,
    monitor="val_mae",
    mode="min",
    patience=30,
    min_delta=1e-5,
)

artifact.model.fit(
    training_data,
    validation_data=(x_val, y_val),
    validation_batch_size=256,
    validation_freq=1,
    epochs=100,
    callbacks=[stopping],
)

# Rebind explicitly: a callback cannot replace the caller's model reference.
artifact = store.load("model_01", evaluation=spec)
model = artifact.model
```

This schematic selection fragment assumes a store containing 20 distinct models with valid records for `spec`. The [runnable ranking example](../../examples/rank_models.py) creates that store and checks the ten selected predictions.

```python
# Metadata-only: validate identities, but do not load neural networks.
records = store.list_metrics(evaluation=spec)
best_ten = rank_models(records, metric="mae", mode="min", top_k=10)

# Load the exact ranked revision, not a possibly newer current pointer.
selected = [
    store.load_checkpoint(item.checkpoint, evaluation=spec, compile=False)
    for item in best_ten
]
```

`x_val`, `y_val`, and `training_data` above belong to the consumer. The library never discovers or loads project datasets by itself. Public evaluation/load boundaries also accept `custom_objects` where loading requires it. Preserve `safe_mode=True`; do not silently turn it off. A clear integration error must replace an implicit guessed `compile()` configuration.

## Evaluation identity and metric semantics

The effective key is `(checkpoint SHA-256/revision, dataset_id, protocol_id)`. A filename or mtime alone is not checkpoint identity. Treat every managed revision as immutable and verify that bytes match the reference before trusting its metrics. A valid cache lookup may read/hash files; the no-op guarantee concerns evaluation, data construction, framework initialization, and writes, not zero disk reads.

The caller owns evaluation identity. Change `dataset_id` when samples, labels, or the evaluated window change. Change `protocol_id` when target units/scaling, preprocessing, loss/metric definitions, sample weighting, batching/steps when relevant, or other evaluation semantics change. The library must not hash arbitrary iterators, infer equivalent custom code, or silently reuse a score across identities.

Use `model.evaluate(..., return_dict=True)` and preserve its actual names such as `loss`, `mae`, and multi-output names. Never zip an evaluation list with `model.metrics_names`. At the fit-validation boundary, `val_` is an exact single prefix: `val_loss` maps to `loss`; `val_val_score` maps to `val_score`. Do not use `lstrip("val_")` or invent aliases. The v1 callback accepts validation monitors only, with an explicit `mode="min"` or `mode="max"`; it must not guess direction from the metric name.

Persist every available validation metric from the same selected epoch. Do not collect independent minima or call training-epoch `loss` an evaluation score. Fit-derived records identify their origin as `fit_validation` and retain `run_id` and the actual zero-based Keras epoch index. Explicit evaluation uses origin `evaluate`. No epoch number is invented for a legacy checkpoint. Training diagnostics, if retained, are separate from selection metrics and do not change this contract.

Identify actual validation metric names through public validation lifecycle logs, for example `on_test_end`, and reset that captured state at each epoch. Do not classify all epoch-log keys starting with `val_` as validation: a custom training metric named `val_score` can coexist with its validation key `val_val_score`. Only the latter maps to the canonical `val_score`; a phantom canonical `score` must never be persisted. Verify the supported Keras lifecycle and test this exact case without an additional evaluation pass.

## `evaluate()` and `maybe_evaluate()`

| Operation / state | Required behavior |
| --- | --- |
| `evaluate()` | Always evaluate the exact saved revision in a disposable loaded model, validate all returned metrics, atomically persist the record, and return it. It deliberately refreshes an existing record. |
| `maybe_evaluate()`: matching valid record | Return that record. No model deserialization, TensorFlow/Keras import, factory call, dataset consumption, evaluation, checkpoint write, metadata rewrite, or timestamp change. |
| `maybe_evaluate()`: no record for this key | Execute the same evaluation/persistence path once. A different evaluation identity is a miss. |
| Missing data factory on a miss | Raise an actionable missing-evaluation-data error. Return no partial artifact. |
| Missing data factory on a hit | Succeed. |
| Malformed record or unsupported schema | Raise an actionable metadata error. Do not silently delete, repair, or downgrade. |
| Explicit `evaluate()` over malformed cache | It may intentionally replace a malformed record of the supported schema after success. An unknown newer schema must fail rather than be overwritten. |
| Checkpoint bytes differ from an immutable reference | Raise an integrity error. Do not relabel changed bytes as the same revision or reuse its old metrics. |
| Loading/evaluation/validation/write failure | Propagate a specific error and preserve the previous complete record and checkpoint. |

Reject missing required monitor values, booleans, vector/non-scalar results, NaN, and infinities where numeric evaluation metrics are required. Store strict JSON with `allow_nan=False`. Use a small contextual exception family; do not collapse corruption, missing data, and framework failures into a silent miss.

Explicit repair requires establishing that the damaged record uses the supported schema. If unreadable data prevents identifying its version, raise a metadata error rather than assuming it is safe to overwrite.

The valid-hit path takes no writer lock and remains usable while a writer stages another revision. On a miss, obtain the existing fail-fast writer ownership and recheck the exact record before loading data/models: another completed writer may have filled it in the meantime. Return that newly available record without evaluation if it is valid. When called inside an already-owned transaction, use the same explicit ownership boundary without recursively acquiring an incompatible lock.

Evaluation performs no training updates, but a live Keras object may contain mutable metrics/state. Therefore evaluation runs on a disposable instance, and a successful `store.load()` / `load_checkpoint()` returns a fresh instance after any necessary preparation. Do not call `clear_session()` or mutate global device/backend settings in consumer processes. Data factories must produce a finite, replayable evaluation input; repeated/infinite datasets require explicit finite `steps`. Document finite-data ownership rather than probing/consuming arbitrary generators to guess it.

`load(model_id, ...)` pins the current checkpoint reference once, prepares its matching record, and loads that same revision even if the current pointer advances during the operation. It must not pair older metrics with a newly resolved current model.

Evaluation requires a saved usable compile configuration. A cache miss with an uncompiled checkpoint raises a clear error explaining how the caller can prepare a compiled checkpoint. Do not add a compiler registry or a guessed loss. Cached metrics can accompany an inference load with `compile=False`.

## Store and publication invariants

`ModelStore(root)` owns a set of logical model IDs. `adopt(model_id, filepath)` copies an existing `.keras` checkpoint into an initial immutable revision and makes it current only when that model ID has no current revision. It never overwrites an existing model ID, alters the original file, or fabricates metrics. This is the one-time migration path. Call `load()` or `maybe_evaluate()` to prepare its metrics without training.

An initial revision without metrics is allowed in the store, but it is never returned as a successful `ModelArtifact` until matching metrics exist. `current(model_id)` returns an exact immutable `CheckpointRef` or a missing-checkpoint error. New training can start with no incumbent; a previously trained in-memory model must first be saved/adopted if it is to be protected.

Use immutable model revisions plus one atomically replaced current-pointer manifest per model. The exact directory names are an implementation choice, but the reviewed storage format must be versioned and documented. A promotion stages a complete `.keras` file and matching metric/provenance record, checks identity, then publishes the pointer last. Two successive replacements of a fixed `best.keras` and `best.metrics.json` are not an atomic pair. On interruption, readers see the previous complete revision or the new complete revision; an incomplete staged revision is never current.

Keep old committed revisions in v1. Do not introduce automatic garbage collection, retention rules, or speculative `latest`/resume checkpoints. Document disk growth. Temporary cleanup may remove only the operation's own uncommitted files and must never delete a referenced revision. Distinguish process-interruption consistency from a platform-independent guarantee against power loss; document actual fsync/rename/filesystem guarantees.

Enforce one active writer per logical model with a fail-fast lock covering the read-compare-publish sequence. Use public OS/library facilities and a narrow ownership boundary so nested evaluation during training cannot deadlock. Readers must still resolve complete committed snapshots. Do not silently accept last-writer-wins overwrites. Test lock release after failure and reacquisition from a separate process.

`list_metrics(evaluation=spec)` performs metadata/identity reads only. If any current model lacks matching valid metrics, it raises a diagnostic naming that model instead of evaluating or silently excluding it. Consumers prepare missing records explicitly before ranking. `load_checkpoint(ref, ...)` loads precisely that revision even if the current pointer later changes.

## Persistent training policy

Composition owns a standard `keras.callbacks.EarlyStopping` for stopping within the current fit, configured with `restore_best_weights=False` and no historical `baseline`. Own persistent selection separately. Do not mutate `best`, `wait`, private comparators, or private framework internals. `ModelCheckpoint` is not a mandatory component: forcing it into a transactional store is unnecessary when public `model.save()` already supplies serialization.

| Policy | v1 rule |
| --- | --- |
| Stopping | Public standard Keras EarlyStopping semantics for the current fit. |
| Promotion, `min` | Candidate finite score is strictly less than the current incumbent's comparable score. |
| Promotion, `max` | Candidate finite score is strictly greater than the current incumbent's comparable score. |
| Equality | Keep incumbent; no checkpoint/metric rewrite. |
| `min_delta` | Affects stopping only. Any strict improvement can be persisted, even below `min_delta`. |
| `start_from_epoch` | Delays stopping only. Valid improving warm-up epochs can be persisted. |
| Missing/nonfinite monitored metric | Fail clearly, preserve incumbent, and never publish an invalid candidate. |
| No incumbent | The first eligible finite epoch can become current; no synthetic infinite score is persisted. |
| New evaluation identity | Re-evaluate the current incumbent under that identity before training updates; no cross-identity numeric comparison. |
| Repeated fit / new process | Reload current selection state from disk; reset only the fit-local stopper. |

The first epoch of retraining must never automatically replace an incumbent. The callback validates/backfills the incumbent's metric before any optimizer update. A missing provider or invalid record aborts at this boundary, preserving the incumbent. If validation identity changes, comparing the reevaluated current incumbent establishes the new baseline; the library does not automatically rescore every historical revision or claim to find the best ever under the new benchmark.

Forward public lifecycle setup and relevant callbacks to the composed stopper exactly once. Keep Keras logs intact for other callbacks. Require validation at every epoch and matching evaluation semantics between the data factory and `fit(validation_data=..., validation_steps=..., validation_batch_size=...)`. The library cannot prove two arbitrary datasets equivalent from an ID; make that caller responsibility explicit. Unsupported monitors and absent `val_*` logs must not silently disable protection.

Promotion saves matching model and optimizer state during the selected epoch, and preserves successful improvements immediately. Do not defer all saving to `on_train_end`, because exceptions/process termination may skip that event. A final unconditional save must never overwrite the selected checkpoint.

The public callback does not silently replace the user's live model. After `fit`, the caller explicitly uses `store.load()` or `load_checkpoint()` and rebinds their model reference. Reloading a full compiled `.keras` model restores its saved optimizer state when available; `set_weights()` alone does not. Do not advertise complete/bit-for-bit training resumption: callback patience, dataset cursor, arbitrary RNG state, and external resources are outside scope. An exposed `best_checkpoint` property may identify the selected revision without offering another restoration framework.

For supported runs, validation metrics and saved state must refer to the same weights. Arbitrary callbacks that swap weights between validation and saving, including uncoordinated EMA usage, are excluded until explicitly supported and tested. Read upstream callback-ordering and optimizer-finalization behavior; do not assume any ordering repairs every customization.

## Ranking

`rank_models(records, *, metric, mode, top_k)` returns the original typed records in selected order. It reads no model files and imports no framework. Require a positive integer `top_k` not exceeding the count of eligible records, unique model IDs, the same evaluation identity, the requested metric in every record, and finite values. Reject invalid/incompatible input rather than silently dropping models or returning fewer than requested. Break ties deterministically by model ID. Never mutate input records.

The records keep exact checkpoint identities so later loading cannot silently substitute a newer revision. Explain that historical aggregate quality is not confidence for an individual prediction. Comparing different tasks/scales/loss weights is a consumer design decision; prefer a common task metric over incomparable regularized losses and keep final test data outside model-selection loops.

## Evidence required before release

Prove core invariants with deterministic unit tests, filesystem interruption tests, and small real CPU Keras integration tests. A comparator mock alone cannot prove callback lifecycle, optimizer restoration, or serialization. Include the following regression: incumbent `0.012`, retraining `0.020, 0.017, 0.014` leaves the incumbent intact; a subsequent `0.011` promotes exactly once; a later `0.013` cannot replace it. Verify the matched saved predictions/state as well as numeric metadata.

Build and install actual distributions in isolation. Keep documented examples runnable without downloaded datasets. Record exact tested dependency versions. No prompt authorizes PyPI publication, repository creation/visibility changes, release tags, or changes in BinTrader or another consumer project. The deliverable is an implementation and reviewable release preparation in the target checkout, with validation gaps explicitly reported.
