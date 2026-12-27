# Source from bash entry points. Never implicitly use an activated user environment.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
export WMK_DATA="${WMK_DATA:-$ROOT/.data}"
export WMK_RUN="${WMK_RUN:-$ROOT/.runs/current}"
export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="$ROOT/python:$ROOT:$ROOT/.build/current"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
if [[ -f .build/libs ]]; then
    export LD_LIBRARY_PATH="$(cat .build/libs):${LD_LIBRARY_PATH:-}"
fi
