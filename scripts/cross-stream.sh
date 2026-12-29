#!/usr/bin/env bash
# No downloads, provisioning, modification of production builds or substitution of trials.
set -euo pipefail
umask 077
fail() { echo "$*" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd -P)
py=$(command -v "${PYTHON:-python3}") || fail 'provide a Python 3.12 interpreter'
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH PYTHONOPTIMIZE
if [[ $# == 1 && $1 == --verify ]]; then
    cd "$repo"
    "$py" -BS -m unittest -q experiments.cross_stream.test_stream experiments.cross_stream.test_trace \
        experiments.cross_stream.test_archive
    exec "$py" -BS -m experiments.cross_stream.verify
fi
[[ $# == 2 && $2 == /* && ($1 == --prepare || $1 == --study) ]] || \
    fail 'usage: cross-stream.sh --verify | --prepare /abs/NEW | --study /abs/PREPARED'
[[ $(uname -sm) == 'Linux x86_64' ]] || fail 'native experiment requires Linux x86-64'
T=$(realpath -m -- "$2")
[[ $T != "$repo" && $T != "$repo/"* && $T != / && $py == /* ]] || fail 'use an external workspace and absolute Python path'
W=$T/source; D=$W/experiments/cross_stream; B=$T/build; R=$T/receipts
C=${CUDA_HOME:-/usr/local/cuda}
[[ -x $C/bin/nvcc ]] || fail 'set CUDA_HOME to the pinned CUDA 13.2.86 toolkit'
export PATH="$C/bin:$PATH"
L=$C/lib64; [[ -d $L ]] || L=$C/lib
export LD_LIBRARY_PATH="$L${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ $1 == --prepare ]]; then
    # Export committed sources only. Hiding devices also prevents accidental model use.
    export CUDA_VISIBLE_DEVICES=''
    mkdir -- "$T"; mkdir "$W"; cd "$W"
    revision=$(git -C "$repo" rev-parse --verify HEAD)
    git -C "$repo" archive "$revision" csrc python manifests experiments/cross_stream \
        experiments/mel_exact experiments/ordered/packed.patch results/optimized/sass.json | tar -xf -
    printf '%s\n' "$revision" > .revision
    "$py" -Bu "$D/build.py" --build "$B"
    "$py" -BS "$D/native.py" --build "$B"
    flags=(-O2 -std=c++17 -Wall -Wextra -Werror -DWMK_THREADS=256 -DWMK_CLOCKS=0 -I"$C/include" -I"$C/include/cccl")
    g++ "${flags[@]}" -fPIC -shared "$D/trace_counter.cpp" -L"$L" -lcupti -ldl -pthread -o "$D/trace_counter.so"
    g++ "${flags[@]}" "$D/probe.cpp" -L"$L/stubs" -lcuda -o "$T/probe"
    cd "$T"
    find source build probe -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > prepared.sha256
    printf 'Prepared %s from %s (no device tests).\n' "$T" "$revision"
    exit 0
fi
[[ ${WMK_ROLE:-} == development && ${WMK_DATA:-} == /* ]] || fail 'set WMK_ROLE=development and WMK_DATA to the absolute verified data root'
[[ -f $T/prepared.sha256 && ! -e $R ]] || fail 'need your own prepared build and a fresh receipts directory'
cd "$T"
sha256sum --quiet -c prepared.sha256
command -v compute-sanitizer >/dev/null || fail 'Compute Sanitizer required'
export WMK_PRESET=ordered PYTHONPATH="$B/base:$W/python:$W"
mkdir "$R"
arms=(base packed async4 async6 pipe4 pipe6)
for phase in smoke full; do
    extra=(); if [[ $phase == smoke ]]; then extra=(--smoke); fi
    "$py" -BuP "$D/synth.py" --build "$B" --out "$R/$phase" --arms "${arms[@]}" "${extra[@]}"
    "$py" -BS "$D/synth.py" --check --build "$B" --out "$R/$phase"
    # This wrapper repeats the complete six-arm study. Inspect any recorded exclusion, do not ignore it.
    "$py" -BS - "$R/$phase/summary.json" "${arms[@]}" <<'PY'
import json, sys
record = json.load(open(sys.argv[1]))
if record['excluded'] or record['eligible'] != sys.argv[2:]:
    raise SystemExit('Not all six arms passed; stopping before the next stage')
PY
done
"$py" -BuP -m experiments.cross_stream.trace --build "$B" --screen "$R/full" --out "$R/trace"
"$py" -BuP "$D/speech.py" --build "$B" --screen "$R/full" --out "$R/speech"
"$py" -BS "$D/speech.py" --check --build "$B" --screen "$R/full" --out "$R/speech"
images=(); for arm in "${arms[@]}"; do images+=("$B/$arm/link.1.sm_120.cubin"); done
"$T/probe" "${images[@]}" | tee "$R/canary.txt"
for tool in memcheck initcheck synccheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "$T/probe" "${images[@]}" 2>&1 | tee "$R/$tool.txt"
done
printf 'Development run complete. Inspect %s/speech/summary.json for selection and effects.\n' "$R"
