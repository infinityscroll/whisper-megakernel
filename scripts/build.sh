#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
[[ $(uname -s) = Linux ]] || { echo 'Requires Linux NVIDIA hardware' >&2; exit 1; }
"$PYTHON" -c 'from wmk.environment import require_device; require_device()'
mkdir -p .build
build=$(mktemp -d "$ROOT/.build/release.XXXXXXXX")
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PYTHON" \
    -Dpybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" 2>&1 | tee "$build/config.log"
cmake --build "$build" --parallel 2 --verbose 2>&1 | tee "$build/build.log"
PYTHONPATH="$build:$PYTHONPATH" "$PYTHON" -c 'import _wmk; print(_wmk.__file__)'
scripts/native.sh "$build"
cuda_home=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
c++ -O2 -fPIC -shared -I"$cuda_home/include" -L"$cuda_home/lib64" -Wl,-rpath,"$cuda_home/lib64" \
    csrc/prefill_audit.cpp -o "$build/prefill-audit.so" -lcupti
# Switch only a symlink, and only after success. Preserve every previous directory.
ln -s "$build" "$build.next"
if [[ -e .build/current && ! -L .build/current ]]; then echo 'refusing to replace a non-link' >&2; exit 1; fi
mv -Tf "$build.next" .build/current
sha256sum "$build"/_wmk*.so | tee "$build/sha256"
