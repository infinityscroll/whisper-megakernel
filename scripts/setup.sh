#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
command -v uv >/dev/null || { echo 'uv is required' >&2; exit 1; }
case ${1:-cpu} in
  cpu)
    [[ -x "$PYTHON" ]] || uv venv --python 3.12 .venv
    uv pip install --python "$PYTHON" --require-hashes -r manifests/cpu.lock
    ;;
  gpu)
    [[ $(uname -s) = Linux ]] && command -v nvidia-smi >/dev/null || exit 1
    system_python=${WMK_BASE_PYTHON:-$(PATH=${PATH#*:} command -v python3)}
    "$system_python" -c 'import sys, torch; assert sys.version_info[:2] == (3,12); assert torch.__version__.split("+")[0] == "2.15.0" and torch.version.cuda == "13.2"; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_arch_list())'
    if [[ ! -x "$PYTHON" ]]; then
        uv venv --python "$system_python" --system-site-packages .venv
    fi
    mkdir -p .build
    "$system_python" -m pip list --format=freeze | grep -Ei '^(torch|torchaudio|torchvision|triton)==' > .build/base.txt
    # Locked add-ons only: no second torch/CUDA stack and no base-environment changes.
    uv pip install --python "$PYTHON" --no-deps -c .build/base.txt -r manifests/gpu.lock
    "$PYTHON" -c 'import torch, triton, pathlib, site; print(":".join(str(p) for d in site.getsitepackages() for p in pathlib.Path(d).glob("nvidia/*/lib")))' > .build/libs
    source scripts/env.sh
    "$PYTHON" -m wmk.environment --smoke
    ;;
  *) echo 'usage: scripts/setup.sh cpu|gpu' >&2; exit 2;;
esac
