#!/usr/bin/env bash
# bash tools/check-release.sh [output-directory]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
python="$repo/.venv/bin/python"
output_dir=$(realpath -m -- "${1:-$repo/dist}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"

uv build "$repo" --python "$python" --sdist --wheel --out-dir direct
sdist=(direct/*.tar.gz)
direct=(direct/*.whl)
mkdir source
tar -xzf "${sdist[0]}" --strip-components=1 -C source
uv build source --python "$python" --wheel --out-dir rebuilt
rebuilt=(rebuilt/*.whl)
"$python" -I "$repo/tools/check_archives.py" "${direct[0]}" "${rebuilt[0]}" source

uv venv --python "$python" base
uv pip install --python base/bin/python "${direct[0]}"
uv pip check --python base/bin/python
base/bin/python -I - <<'PY'
from importlib.metadata import distributions
from importlib.util import find_spec

installed = {dist.metadata["Name"].lower() for dist in distributions()}
assert {"keras", "tensorflow", "tensorflow-cpu"}.isdisjoint(installed), installed
assert all(find_spec(name) is None for name in ("keras", "tensorflow"))
PY
base/bin/python -I -m unittest discover -s "$repo/tests" -q

uv venv --python "$python" baseline
uv pip install --python baseline/bin/python "${rebuilt[0]}[tensorflow]"
uv venv --python "$python" managed
uv pip install --python managed/bin/python "${direct[0]}" 'tensorflow==2.22.0' 'keras==3.16.0'
export CUDA_VISIBLE_DEVICES=-1 KERAS_BACKEND=tensorflow TF_CPP_MIN_LOG_LEVEL=3
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 KERAS_HOME="$work/keras-home"
examples=(source/examples/{evaluate_checkpoint,retraining,rank_models}.py)
for profile in baseline managed; do
    integration="$work/$profile/bin/python"
    uv pip check --python "$integration"
    "$integration" -I -m unittest discover -s "$repo/tests" -q
    "$python" -I -m mypy --config-file "$repo/pyproject.toml" --python-executable "$integration" "${examples[@]}"
    for example in "${examples[@]}"; do
        printf 'Running %s in %s\n' "$example" "$profile"
        "$integration" -I "$example"
    done
done
mkdir -p -- "$output_dir"
cp -- "${direct[0]}" "${sdist[0]}" "$output_dir/"
