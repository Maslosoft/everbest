# Primary references and verification notes

Prepared on 2026-12-09. The links below are upstream references, not a promise that an arbitrary installed framework version has identical behavior. At implementation time, inspect the supported installed versions and prove their public behavior with focused tests. Do not base compatibility on an unpinned development branch or assume an unavailable source file was inspected.

## Keras and TensorFlow

| Reference | Why it matters |
| --- | --- |
| [EarlyStopping](https://keras.io/api/callbacks/early_stopping/) | Public patience, min_delta, warm-up, baseline, and restore semantics. The documented baseline is not a historical-checkpoint preservation mechanism. |
| [ModelCheckpoint](https://keras.io/api/callbacks/model_checkpoint/) | Public checkpoint semantics and initial_value_threshold. This callback alone does not publish an application model/metadata transaction. |
| [Base Callback](https://keras.io/api/callbacks/base_callback/) | Public lifecycle methods for composing a standard stopper. |
| [Writing your own callbacks](https://keras.io/guides/writing_your_own_callbacks/) | Model/parameter setup and lifecycle integration; avoid private callback state. |
| [Model training APIs](https://keras.io/api/models/model_training_apis/) | evaluate(return_dict=True), batch/input/weight/steps handling, and metric-name caveats. |
| [Whole-model saving and loading](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/) | Full .keras model/configuration/optimizer persistence, custom_objects, compile, and safe_mode. |
| [Serialization and saving guide](https://keras.io/guides/serialization_and_saving/) | Custom object serialization and complete model round trips. |
| [RNN base layer](https://keras.io/api/layers/recurrent_layers/rnn/) | Stateful recurrent semantics and why generic evaluation is not a universal object-state snapshot. |
| [Custom training/test behavior](https://keras.io/guides/custom_train_step_in_tensorflow/) | Custom model methods and metric accumulation affect the evaluation support boundary. |
| [BatchNormalization](https://keras.io/api/layers/normalization_layers/batch_normalization/) | Ordinary training versus inference behavior used in integration tests. |
| [SwapEMAWeights](https://keras.io/api/callbacks/swap_ema_weights/) | Evaluation can use different weights from a later save unless supported callback ordering is coordinated. |
| [Adam](https://keras.io/api/optimizers/adam/) | Optimizer/EMA lifecycle, including finalization that should not be confused with epoch checkpoint selection. |
| [Keras getting started](https://keras.io/getting_started/) | Supported backend setup and compatibility guidance. |
| [TensorFlow installation](https://www.tensorflow.org/install/pip) | Environment setup guidance; cross-check concrete release metadata and wheel availability. |
| [TensorFlow 2.20 release metadata](https://pypi.org/project/tensorflow/2.20.0/) | User baseline to include in compatibility investigation, not a mandate to install CUDA or replace their existing framework. |

## Python packaging and local persistence

| Reference | Why it matters |
| --- | --- |
| [Distribution versus import packages](https://packaging.python.org/en/latest/discussions/distribution-package-vs-import-package/) | `maslosoft-everbest` is the proposed distribution name; `maslosoft_everbest` is the Python import package. |
| [Name normalization](https://packaging.python.org/en/latest/specifications/name-normalization/) | Hyphens and underscores do not reserve independent PyPI identities. Check availability again before publication. |
| [Writing pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) | Dependency extras, metadata, license fields, and build configuration. |
| [src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) | Avoid a source checkout masking distribution omissions. |
| [Packaging projects](https://packaging.python.org/en/latest/tutorials/packaging-projects/) | Build and validate actual wheel/sdist artifacts; publication remains a separately authorized action. |
| [Distributing typing information](https://typing.python.org/en/latest/spec/distributing.html) | Include the typed package marker and verify downstream typing. |
| [os.replace](https://docs.python.org/3/library/os.html#os.replace) | Same-filesystem replacement semantics; do not equate this with a universal two-file or power-loss transaction. |
| [os.fsync](https://docs.python.org/3/library/os.html#os.fsync) | Persistence/durability boundary when designing the store. |
| [json](https://docs.python.org/3/library/json.html) | Use strict finite JSON values, including explicit NaN/infinity rejection. |

## Verification discipline

- The bundle contains implementation prompts and a proposed contract; it contains no package implementation and no claim that its future integration tests have already passed.
- Inspect the actual target checkout and every applicable AGENTS.md first. Candidate paths and new public names are proposals unless the executing agent verifies an existing implementation.
- Compare checkpoints only under a declared common evaluation context. The IDs are caller assertions, not a magical proof that arbitrary pipelines are equivalent.
- Tests must verify persistent state and real Keras boundaries, not only a comparator's numeric output or a mocked call sequence.
- Preserve a clean no-framework path for metadata/ranking and genuine maybe_evaluate cache hits.
- Report unavailable checks explicitly; do not publish or mark stages complete on assumed results.
