# Maslosoft EverBest

EverBest preserves the best comparable Keras checkpoint across training runs. Its optional callback handles early stopping within each fit and saves a full model whenever validation strictly improves on the stored revision. The standard-library base package manages local checkpoints and their evaluation records.

```python
from maslosoft_everbest import EvaluationSpec

spec = EvaluationSpec(dataset_id="validation-2026", protocol_id="mae-in-metres-v1")
print(spec.fingerprint)
```

- Train and reload the selected model with its saved optimizer state. [Persistent early stopping](docs/persistent-early-stopping.md)
- Rank prepared records by a common validation metric and load just the selected revisions for inference. [Selecting 10 of 20 models](docs/model-ranking.md)
- Evaluate an existing checkpoint or reuse its cached metrics. [Evaluation and loading](docs/evaluation.md)
- Inspect revision identity, writer ownership and interruption guarantees. [Local checkpoint store](docs/checkpoint-store.md)

## Development

Use CPython 3.12 and uv. From the repository root, create a development environment, install the editable package and run the canonical checks.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . --group dev
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m mypy
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
uv build --wheel --python .venv/bin/python
```

Install the base distribution into an existing TensorFlow environment to retain its framework installation. For a fresh CPython 3.12 environment, `uv pip install ".[tensorflow]"` selects TensorFlow 2.20.0 and Keras 3.10.0 without requesting CUDA packages. This pair targets Keras 3's TensorFlow backend. See the [foundation report](docs/reports/2026-12-10.package-foundation-and-contracts.md) for the platform and checks exercised.

For the CPU integration suite, install the `tensorflow` extra in a separate CPython 3.12 environment. The base suite also exercises a cache hit in a fresh process without Keras or TensorFlow.

```sh
integration_env=$(mktemp -d)
uv venv --python .venv/bin/python "$integration_env"
uv pip install --python "$integration_env/bin/python" -e ".[tensorflow]"
CUDA_VISIBLE_DEVICES=-1 KERAS_BACKEND=tensorflow TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 "$integration_env/bin/python" -m unittest discover -s tests -p "test_keras*.py" -v
```
