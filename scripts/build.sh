#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
[[ $(uname -s) = Linux ]] || { echo 'Requires Linux NVIDIA hardware' >&2; exit 1; }
"$PYTHON" -c 'from wmk.environment import require_device; require_device()'
mkdir -p .build
build=$(mktemp -d "$ROOT/.build/release.XXXXXXXX")
case ${WMK_PRESET:-ordered} in
    ordered) algorithm=ON; factor=3 ;;
    portable) algorithm=OFF; factor=1 ;;
    *) echo 'WMK_PRESET must be ordered or portable' >&2; exit 2 ;;
esac
if [[ ${WMK_BITS:-32} = 256 ]]; then
    nvcc -arch=sm_120 -cubin -DWMK_PROBE=1 csrc/isa_probe.cu -o "$build/v8.cubin"
    cuobjdump --dump-sass "$build/v8.cubin" > "$build/v8.sass"
    grep -q 'LDG.*\.256' "$build/v8.sass"
fi
for feature in WMK_NO_ALLOC WMK_HINT; do
    if [[ ${!feature:-OFF} != OFF ]]; then
        i=4; if [[ $feature = WMK_HINT ]]; then i=5; fi
        nvcc -arch=sm_120 -cubin -DWMK_PROBE=$i csrc/isa_probe.cu -o "$build/feature$i.cubin"
        cuobjdump --dump-sass "$build/feature$i.cubin" > "$build/feature$i.sass"
    fi
done
if [[ ${WMK_BALANCE_UP:-OFF} != OFF && -z ${WMK_TRIAL:-} ]]; then
    echo 'MLP redistribution is a trial only; set a distinct WMK_TRIAL' >&2; exit 2
fi
cmake -DWMK_BALANCE_UP="${WMK_BALANCE_UP:-OFF}" -DWMK_NORM_EARLY="${WMK_NORM_EARLY:-$algorithm}" -DWMK_LOCAL_SELF="${WMK_LOCAL_SELF:-OFF}" \
    -DWMK_PAIR_DOWN="${WMK_PAIR_DOWN:-$algorithm}" -DWMK_VECTOR_X="${WMK_VECTOR_X:-OFF}" -DWMK_SPLIT_V="${WMK_SPLIT_V:-OFF}" \
    -DWMK_FUSED_PROBS="${WMK_FUSED_PROBS:-$algorithm}" -DWMK_DOWN_LOOKAHEAD="${WMK_DOWN_LOOKAHEAD:-OFF}" \
    -DWMK_KEYS4="${WMK_KEYS4:-OFF}" -DWMK_GRID_FACTOR="${WMK_GRID_FACTOR:-$factor}" -DWMK_VALUES8="${WMK_VALUES8:-$algorithm}" \
    -DWMK_KEY_TILE="${WMK_KEY_TILE:-$algorithm}" -DWMK_NO_ALLOC="${WMK_NO_ALLOC:-OFF}" -DWMK_HINT="${WMK_HINT:-OFF}" \
    -DWMK_LOCAL_NORM="${WMK_LOCAL_NORM:-$algorithm}" -DWMK_STRIPES="${WMK_STRIPES:-$algorithm}" \
    -DWMK_CLOCKS="${WMK_CLOCKS:-OFF}" -DWMK_UNROLL="${WMK_UNROLL:-4}" -DWMK_V_UNROLL="${WMK_V_UNROLL:-1}" \
    -DWMK_THREADS="${WMK_THREADS:-256}" -DWMK_TILE="${WMK_TILE:-32}" -DWMK_BITS="${WMK_BITS:-32}" -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PYTHON" \
    -Dpybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" 2>&1 | tee "$build/config.log"
cmake --build "$build" --parallel 2 --verbose 2>&1 | tee "$build/build.log"
PYTHONPATH="$build:$PYTHONPATH" "$PYTHON" -c 'import _wmk; print(_wmk.__file__)'
scripts/native.sh "$build"
cuda_home=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
c++ -O2 -fPIC -shared -I"$cuda_home/include" -L"$cuda_home/lib64" -Wl,-rpath,"$cuda_home/lib64" \
    csrc/prefill_audit.cpp -o "$build/prefill-audit.so" -lcupti
# Switch only a symlink, and only after success. Preserve every previous directory.
sha256sum "$build"/_wmk*.so | tee "$build/sha256"
if [[ -n ${WMK_TRIAL:-} ]]; then
    [[ $WMK_TRIAL =~ ^[a-z0-9-]+$ ]] || exit 2
    ln -sT "$build" ".build/trial-$WMK_TRIAL"
    exit
fi
ln -s "$build" "$build.next"
if [[ -e .build/current && ! -L .build/current ]]; then echo 'refusing to replace a non-link' >&2; exit 1; fi
mv -Tf "$build.next" .build/current
