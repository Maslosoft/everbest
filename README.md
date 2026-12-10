# Maslosoft EverBest

EverBest keeps the best comparable Keras checkpoint across independent training runs. A fit that finishes behind an earlier model leaves that revision selected. Each improvement saves the full model together with the validation metrics that selected it. You can later rank the records and load just the selected revisions for inference.

## Installation

Use CPython 3.12. From a checkout or unpacked source distribution, install into your active virtual environment with uv.

- **Metadata and ranking** — `uv pip install .` installs the standard-library base package. It can adopt checkpoints, verify cached records and rank prepared evaluations.
- **New Keras environment** — `uv pip install '.[tensorflow]'` installs the tested TensorFlow 2.20.0 and Keras 3.10.0 pair. The extra requests the ordinary TensorFlow wheel without the CUDA extra.
- **Application-managed TensorFlow** — `uv pip install .` leaves your application's framework installation in charge. This route also works with a compatible CPU or custom build distributed under a different package name that provides the `tensorflow` import. Supply Keras 3 configured for the TensorFlow backend before using model operations.

The CPU verification matrix covers Linux x86_64, local files, and single-worker training. It also exercises TensorFlow 2.22.0 with Keras 3.16.0 through the application-managed route. [Compatibility and release checks](https://github.com/Maslosoft/everbest/blob/master/docs/release.md)

## Runnable examples

The examples use temporary stores and synthetic data. Run them from the source directory in an environment with the TensorFlow integration.

| Command | What it verifies |
| --- | --- |
| `python examples/evaluate_checkpoint.py` | Adopt an existing model, prepare metrics once, read them in a fresh process, and explicitly refresh them twice. [Evaluation guide](https://github.com/Maslosoft/everbest/blob/master/docs/evaluation.md) |
| `python examples/retraining.py` | Preserve an incumbent across a worse fit, reload a strict improvement with its optimizer, and measure the incumbent again when the benchmark changes. [Training guide](https://github.com/Maslosoft/everbest/blob/master/docs/persistent-early-stopping.md) |
| `python examples/rank_models.py` | Prepare 20 models on one held-out task, rank by MAE, and load exactly the ten selected revisions. [Ranking guide](https://github.com/Maslosoft/everbest/blob/master/docs/model-ranking.md) |

Use the same dataset and protocol IDs only when the validation samples and evaluation procedure are equivalent. EverBest verifies immutable checkpoint bytes and the matching evaluation record on each cache lookup. [Core contracts](https://github.com/Maslosoft/everbest/blob/master/docs/core-contracts.md) · [Local checkpoint store](https://github.com/Maslosoft/everbest/blob/master/docs/checkpoint-store.md)

## Development

From a repository checkout, use uv and the CPython 3.12 development environment.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . --group dev
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -m mypy
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
bash tools/check-release.sh
```

The release check builds and inspects a wheel and source distribution, rebuilds from the source archive, and exercises the installed packages outside the checkout. The verified archives are written to `dist/`.

## License

MIT. Copyright (c) 2026 Maslosoft LLC. [License text](https://github.com/Maslosoft/everbest/blob/master/LICENSE)
