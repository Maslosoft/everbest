# Compatibility and release checks

The distribution name is `maslosoft-everbest` and the Python import is `maslosoft_everbest`. The project version is declared in `pyproject.toml`. Both archives carry the MIT license and the notice `Copyright (c) 2026 Maslosoft LLC`. [License](../LICENSE)

## Tested environments

| Profile | CPython | TensorFlow | Keras | Verified behavior |
| --- | --- | --- | --- | --- |
| Base wheel | 3.12 | Absent | Absent | Import hygiene, checkpoint identity, cache hits, ranking and store transactions |
| `[tensorflow]` extra | 3.12 | 2.20.0 | 3.10.0 | Full CPU suite, compiled model and optimizer reload, all three example programs |
| Base wheel with an application-managed framework | 3.12 | 2.22.0 | 3.16.0 | Same suite and examples with the newer TensorFlow backend |

These combinations ran on Linux x86_64 with CPython 3.12.3 and local ext4 storage. The package requires Python 3.12. TensorFlow 2.20.0 ships a CPython 3.12 Linux wheel and requires Keras 3.10.0 or later. TensorFlow 2.22.0 also ships a CPython 3.12 Linux wheel and requires Keras 3.12.0 or later. Runtime evidence covers the specific pairs in the table. [TensorFlow 2.20 release metadata](https://pypi.org/pypi/tensorflow/2.20.0/json) · [TensorFlow 2.22 release metadata](https://pypi.org/pypi/tensorflow/2.22.0/json) · [Keras backend setup](https://keras.io/getting_started/)

Install the base package into an application that already supplies its TensorFlow build. EverBest uses the `keras` and `tensorflow` imports, so deployment tools can manage a CPU or custom backend distribution under another name. The real model tests cover reproducible evaluation and single-worker training with full zipped `.keras` files. The callback guide describes stateful evaluation and callbacks that swap weights. The store guide covers locking, filesystem guarantees and retained revisions. [Callback compatibility](persistent-early-stopping.md) · [Storage guarantees](checkpoint-store.md)

## Verify a candidate locally

From the repository checkout, install the development environment as described in the README and run the following commands. The release check uses uv 0.13.10, the project's pinned build backend and the configured Python interpreter.

```sh
.venv/bin/python -m mypy
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
bash tools/check-release.sh
```

The script builds a wheel and source distribution directly from the checkout and unpacks the source archive into a temporary directory. It builds a second wheel there, inspects the archive members, and compares the two wheel payloads. Both wheels must include the typed package, `py.typed`, MIT license and Markdown package description. The source archive also includes the public guides and example scripts. [uv distribution builds](https://docs.astral.sh/uv/concepts/projects/build/) · [Python typing marker](https://typing.python.org/en/latest/spec/distributing.html)

Fresh environments install the direct wheel for the base and managed profiles and the rebuilt wheel for the pinned extra. Each runs `uv pip check` and the test suite from outside the checkout. Each CPU environment also type-checks and executes the examples from the unpacked source distribution. On success, the script copies the verified direct wheel and source archive into `dist/`. Supply another directory as the script's first argument to retain them elsewhere.

## Before public release

1. Review the intended revision, version, license notice, README and distribution contents. Run the local checks above for that revision.
2. Observe the read-only GitHub Actions workflow on the candidate commit. Its push and pull-request jobs run the checks above. [CI workflow](https://github.com/Maslosoft/everbest/blob/master/.github/workflows/ci.yml)
3. Recheck the normalized PyPI name `maslosoft-everbest` and the maintainer's authority to publish that distribution. PyPI treats case and runs of dots, hyphens and underscores as equivalent. A search result cannot reserve a name. [Distribution name normalization](https://packaging.python.org/en/latest/specifications/name-normalization/)
4. Obtain the maintainer's release decision for the verified artifacts. Publication and tagging are separate from CI.
