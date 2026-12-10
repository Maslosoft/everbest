# Core contracts

All types below are importable from `maslosoft_everbest`. Constructing or decoding a value performs no filesystem or framework I/O.

## Identity and inputs

`EvaluationSpec(dataset_id, protocol_id)` requires two nonblank Unicode strings and preserves their exact spelling. Change the dataset ID for changes to samples, labels, or the evaluated window. Change the protocol ID for changes to preprocessing, target scaling, metrics, sample weights, or the evaluation procedure, including relevant batching and steps.

`spec.canonical_json()` encodes exactly the keys `dataset_id` and `protocol_id` in that order, using Python's JSON string escaping with `ensure_ascii=True` and no separator whitespace. `spec.fingerprint` is the lowercase hexadecimal SHA-256 of those UTF-8 bytes. Unicode normalization and trimming would change identity and are never applied.

`EvaluationData(x, y=None, sample_weight=None, batch_size=None, steps=None)` holds the caller's Keras inputs by reference. The caller supplies `x` and controls whether an input is a multi-input tuple or a dataset yielding structured batches. Explicit batch sizes and step counts must be positive integers. An `EvaluationDataFactory` is a zero-argument callable returning this type. The caller supplies replayable inputs and finite steps for repeated or infinite datasets.

`CheckpointRef(model_id, revision, path, sha256, store_root)` pins one local revision. The model ID and revision each start with an ASCII letter or digit and permit ASCII letters, digits, dots, underscores and hyphens thereafter. Trailing dots and reserved Windows device basenames are rejected. The digest is 64 lowercase hex characters. Supply absolute `Path` values free of traversal, with the checkpoint's `.keras` path below its store root. This is a lexical identity check. The store derives managed paths, checks containment, and verifies the saved bytes when reading a reference.

## Evaluation record schema 1

`EvaluationRecord.to_json()` returns a compact strict JSON object. `EvaluationRecord.from_json(text)` reconstructs and validates the whole record. For example, an explicit evaluation of an adopted checkpoint has this shape.

```json
{
  "schema_version": 1,
  "checkpoint": {
    "model_id": "forecast",
    "revision": "r1",
    "path": "/models/forecast/r1.keras",
    "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "store_root": "/models"
  },
  "evaluation": {"dataset_id": "validation-2026", "protocol_id": "mae-in-metres-v1"},
  "metrics": {"loss": 0.125, "output_mae": 0.25},
  "timestamp": "2026-12-10T12:00:00Z",
  "origin": "evaluate"
}
```

Every field shown is required. `EvaluationOrigin.FIT_VALIDATION` serializes as `fit_validation` and adds two required fields, a nonblank `run_id` and the actual nonnegative, zero-based integer `epoch`. `EvaluationOrigin.EVALUATE` omits both. The constructor accepts a timezone-aware `datetime`; the writer emits UTC with a trailing `Z`. The reader rejects missing, extra and duplicate fields, nonstandard numeric constants, and unsupported schema versions.

The metrics mapping must contain at least one named finite real scalar. The record copies it, converts accepted numeric values to floats, and exposes a read-only mapping. Booleans, vectors, NaN and infinities raise an error. The training callback records the names reported by validation, including multi-output names. A metric named `val_score` appears in the epoch log as `val_val_score` and in the record as `val_score`. [Persistent early stopping](persistent-early-stopping.md)

For persistent lookups, match both the exact checkpoint (including revision and digest) and the evaluation identity. Records include absolute local paths, so moving a store requires an explicit rebinding or migration. See the [local checkpoint store](checkpoint-store.md) for directory layout, manifest schemas and verification semantics.

`ModelArtifact(model, checkpoint, record)` binds a loaded model to a complete record with the same exact checkpoint reference. The type parameter preserves the caller's model type. Both store load methods return this type. See [evaluation and loading](evaluation.md).

## Failures

All package failures below derive from `EverBestError`. Invalid arguments to the identity and input constructors raise `ValueError`.

| Exception | Meaning |
| --- | --- |
| `MetadataError` | Malformed or incomplete persisted metadata, including invalid provenance |
| `UnsupportedSchemaError` | Unknown integer schema version, a distinct metadata failure |
| `InvalidMetricsError` | Missing or invalid metric values, a distinct metadata failure |
| `IncompatibleRecordError` | Identities do not match |
| `MissingCheckpointError` | Requested revision is missing |
| `MissingEvaluationDataError` | An evaluation requires a data provider |
| `MissingEvaluationRecordError` | A current model lacks the requested record during metadata enumeration |
| `IntegrationError` | The Keras dependency, model or saved configuration cannot be loaded or used |
| `EvaluationError` | The evaluation data factory or model evaluation failed |
| `IntegrityError` | Checkpoint bytes differ from the expected digest |
| `CompetingWriterError` | Another writer owns the logical model |
| `ModelExistsError` | Adoption attempted for a model that already has a current revision |
| `StorageError` | Local I/O or a supplied serialization operation failed |

## Framework integration and planned public operations

| Entry point | Responsibility |
| --- | --- |
| `ModelStore(root)` | Adopt, resolve and load exact revisions, or list matching metrics for current models. |
| `evaluate(checkpoint, *, evaluation, data_factory, …)` | Refresh metrics by evaluating that saved revision on a disposable loaded model. |
| `maybe_evaluate(checkpoint, *, evaluation, data_factory=None, …)` | Return matching valid metadata on a hit. On a miss, prepare and persist a complete record. |
| `maslosoft_everbest.keras.PersistentEarlyStopping` | Compose a Keras callback for fit-local stopping and persist strict improvements under one evaluation identity. |
| `rank_models(records, *, metric, mode, top_k)` (planned) | Select comparable records from metadata and retain their exact checkpoint references. |

Model loading and evaluation use the optional Keras integration at the call boundary. Its target is compiled serializable models with reproducible evaluation on the TensorFlow backend. The full planned signatures, cache behavior, and training scope are specified in the [v1 API contract](instructions/API-CONTRACT.md).
