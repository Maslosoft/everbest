# Maslosoft EverBest

EverBest provides typed Python contracts for identifying a saved Keras checkpoint and recording its evaluation. The base package uses only the standard library. The local checkpoint store adopts existing files, verifies immutable revisions, and publishes matching models and metrics atomically.

```python
from maslosoft_everbest import EvaluationSpec

spec = EvaluationSpec(dataset_id="validation-2026", protocol_id="mae-in-metres-v1")
print(spec.fingerprint)
```

See the [local checkpoint store](docs/checkpoint-store.md) and [core contracts and record format](docs/core-contracts.md) for the implemented API and the [v1 specification](docs/instructions/API-CONTRACT.md) for planned model loading, evaluation, callback and ranking behavior.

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
