# Local checkpoint store

`ModelStore(root)` manages immutable revisions of full-model `.keras` files on a local filesystem. Supply the store root explicitly. Constructing the store resolves that location without creating directories. Adoption treats the model as a regular file and preserves its bytes. It can prepare an existing model for later evaluation without importing Keras.

This fragment assumes an existing compiled checkpoint at `legacy/model_01.keras`. The [runnable migration example](../examples/evaluate_checkpoint.py) creates one in a temporary directory.

```python
from maslosoft_everbest import EvaluationSpec, ModelStore

store = ModelStore("models")
# Prerequisite: legacy/model_01.keras exists and model_01 has no current revision.
checkpoint = store.adopt("model_01", "legacy/model_01.keras")
assert store.current("model_01") == checkpoint
spec = EvaluationSpec("validation-v1", "regression-mae-v1")
assert store.read_record(checkpoint, spec) is None
```

`adopt` verifies the copy against the source SHA-256 and raises `ModelExistsError` on a second adoption. An adopted revision has a descriptor and may initially lack evaluation records. `current` reads one pointer snapshot, verifies the descriptor and file digest, and returns a reference that stays usable after later promotions. An absent pointer raises `MissingCheckpointError`. A pointer to missing or changed revision data fails integrity verification.

## Storage format 1

```text
<root>/<model_id>/
    writer.lock
    current.json
    revisions/<revision>/
        checkpoint.json
        model.keras
        metrics/<evaluation-fingerprint>.json
```

`current.json` and `checkpoint.json` use the same strict JSON descriptor. For example, a store could contain the following pointer.

```json
{
  "schema_version": 1,
  "model_id": "model_01",
  "revision": "25c0aa71854d432294c599278a6516b7",
  "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
}
```

New revision IDs are UUID4 hex strings. Both manifests require exactly these four fields. The store derives file locations from validated identifiers, rejects symlinks below the resolved root, and checks that the pointer, descriptor and digest agree. The metrics directory is created when a revision first gets a record. Its filename uses the canonical evaluation fingerprint. Its contents use [evaluation record schema 1](core-contracts.md), including the exact revision and absolute local store paths. Moving a store with records requires an explicit migration.

## Reader and writer boundaries

`store.read_record(ref, spec)` verifies the referenced revision independently of the current pointer. It returns a complete matching record or `None` if that exact key is absent. Reads take no writer lock and create no files. Wrong identities raise `IncompatibleRecordError`. Malformed or future metadata raises `MetadataError` or its `UnsupportedSchemaError` subclass. A checksum mismatch raises `IntegrityError` even when the requested record is missing.

For training-stage comparison and publication, use `with store.writer(model_id) as writer`. It acquires a nonblocking exclusive advisory lock on the stable `writer.lock` file and pins `writer.current` under that lock. The initial value is `None` for a new model. A second owner gets `CompetingWriterError` immediately. Other models have independent lock files. Keep the yielded writer on its acquiring thread and process, and pass that writer into nested evaluation or publication operations.

- On a cache miss, recheck with `store.read_record` under ownership. `writer.write_record(record)` verifies the exact revision and writes one complete replacement via a temporary file in the metrics directory. An explicit evaluation refresh can set `repair=True` to replace damaged fields in an identifiable schema-1 record with an `evaluate` record. Mismatched complete records, ambiguous versions and unreadable JSON still fail.
- To promote, compare the pinned incumbent under ownership, then call `writer.publish(write_model, make_record)`. The first callable writes and closes the supplied staging file. The second receives the new final `CheckpointRef` and returns its matching `EvaluationRecord`. Publication returns the reference and updates `writer.current` for further work in the same scope.
- Exiting releases the advisory lock, including on exceptions. Leave the lock file in place between writers to preserve a single inode for all contenders. Keep model serialization, comparison and promotion in one ownership scope. A later fit can acquire a new scope per comparison.

The training callback acquires ownership before training to prepare the incumbent and again at each epoch's comparison. If another fit has advanced the pointer, it compares against the newly committed revision under the same lock used for publication. A missing evaluation record is prepared under that ownership. [Persistent early stopping](persistent-early-stopping.md) · [Evaluation and loading](evaluation.md)

## Publication and interruption

The writer creates a private directory under `revisions/`, writes and syncs the model and descriptor, and stages the candidate record when promoting. It reads back the staged record for validation. It then renames the directory to the immutable revision name, verifies the installed descriptor and checkpoint bytes, and replaces `current.json` last using a same-directory temporary file and `os.replace`. A reader holding the old reference can finish using the old revision at any point.

An error before the pointer replacement leaves the incumbent selected. After replacement the new complete revision is authoritative, even if the caller sees an interruption before receiving the result. Reopen the store and call `current` to recover the outcome. Ordinary cleanup removes only the operation's private staging paths. Abrupt termination can leave a temporary file, staging directory or unreferenced complete revision. V1 retains committed history and provides no automatic reclamation. Budget disk space for previous revisions and in-progress writes.

The pointer identifies the selected revision. Recovering a training run from its last attempted batch requires a separate training-resume policy in the application.

## Filesystem guarantees

The verified configuration is Linux on case-sensitive local ext4 with cooperating writers, immutable managed checkpoints, and same-filesystem renames. The store imports `fcntl` at writer acquisition and uses `flock(LOCK_EX | LOCK_NB)`. The kernel releases an abandoned lock when the last descriptor referencing the locked open file description closes. Normal scope exit explicitly unlocks in the acquiring process, including when a forked child inherited the descriptor. Treat managed paths as store-owned throughout each operation. [Linux flock](https://man7.org/linux/man-pages/man2/flock.2.html)

The writer closes or flushes buffered output and calls `fsync` on model and metadata files before publication. Atomic rename supplies the tested process-interruption guarantee. Directory entries are not fsynced, so sudden power loss is outside that guarantee. Network filesystems, object stores, and hostile concurrent changes to managed paths are outside the verified scope. [Python os.replace](https://docs.python.org/3.12/library/os.html#os.replace) and [Linux fsync](https://man7.org/linux/man-pages/man2/fsync.2.html)
