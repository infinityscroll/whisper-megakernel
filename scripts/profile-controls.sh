#!/usr/bin/env bash
# Opt in only after the same-build original session-a + session-b gates.
set -euo pipefail
usage='usage: scripts/profile-controls.sh smoke|trace|measure|all|counters|encoder
Set WMK_RUN=/absolute/qualified-run and explicitly export a matching pair:
WMK_ROLE=release WMK_PRESET=portable (desktop 5090 first)
WMK_ROLE=development WMK_PRESET=ordered (PRO 6000 development only)
Desktop ordered additionally requires a separate WMK_PORTABLE_RUN.'
case ${1:-} in
    -h|--help) echo "$usage"; exit 0;;
    smoke|trace|measure|all|counters|encoder) [[ $# == 1 ]] || { echo "$usage" >&2; exit 2; };;
    *) echo "$usage" >&2; exit 2;;
esac
[[ $(uname -s) = Linux && ${WMK_RUN:-} = /* && -d $WMK_RUN ]] || {
    echo 'Requires a completed same-role Linux qualification; see docs/schedule-controls.md' >&2; exit 1;
}
source "$(dirname "$0")/env.sh"
out=${WMK_CONTROLS:-$WMK_RUN/schedule-controls}
[[ $out = /* && $out != "$WMK_RUN" ]] || { echo 'Use a separate absolute output directory' >&2; exit 2; }
args=(--run "$WMK_RUN" --role "${WMK_ROLE:?export WMK_ROLE explicitly}" --preset "${WMK_PRESET:?set WMK_PRESET}")
case $WMK_ROLE:$WMK_PRESET in
    release:portable|development:ordered)
        [[ -z ${WMK_PORTABLE_RUN:-} ]] || { echo 'unset WMK_PORTABLE_RUN' >&2; exit 2; };;
    release:ordered)
        [[ ${WMK_PORTABLE_RUN:-} = /* ]] || { echo 'set WMK_PORTABLE_RUN to earlier evidence' >&2; exit 2; }
        args+=(--portable-run "$WMK_PORTABLE_RUN");;
    *) echo "$usage" >&2; exit 2;;
esac
mkdir -p "$out"
run() {
    local log="$out/$1.log"
    shift
    (set -C; : > "$log") || { echo 'Use a fresh WMK_CONTROLS directory' >&2; exit 1; }
    if "$@" 2>&1 | tee -a "$log"; then return; else
        local status=$?
        echo "exit=$status (124 is timeout)" >> "$log"
        exit "$status"
    fi
}
if [[ $1 == smoke || $1 == all ]]; then
    run preflight timeout -k 10 180 "$PYTHON" -m bench.schedule_controls "${args[@]}" --preflight --out "$out/preflight.json"
    test_cmd=("$PYTHON" -m pytest -q tests/gpu/test_schedule_controls_cuda.py -x)
    run pytest timeout -k 10 180 "${test_cmd[@]}"
    for tool in memcheck synccheck; do
        run "$tool" timeout -k 10 300 compute-sanitizer --tool "$tool" --error-exitcode 99 "${test_cmd[@]}"
        grep -q 'ERROR SUMMARY: 0 errors' "$out/$tool.log"
    done
fi
if [[ $1 == trace || $1 == all ]]; then
    for mode in group8 graph32; do
        stem=$out/$mode
        run "$mode" timeout -k 15 360 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
            "$PYTHON" -m bench.schedule_controls "${args[@]}" --trace "$mode" --out "$stem.json"
        nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
        "$PYTHON" -m bench.schedule_controls_trace "$stem" | tee "$stem.audit.json"
    done
fi
if [[ $1 == measure || $1 == all ]]; then
    run measure timeout -k 15 420 "$PYTHON" -m bench.schedule_controls "${args[@]}" \
        --measure --out "$out/measure.json"
fi
if [[ $1 == encoder ]]; then
    run encoder timeout -k 15 300 "$PYTHON" -m bench.schedule_controls "${args[@]}" \
        --encoder --out "$out/encoder.json"
fi
# Independent diagnostic: no graph support needed, no application timing.
if [[ $1 == counters ]]; then
    metrics=$("$PYTHON" -m bench.schedule_controls_counters)
    for p in 4 32 128 447; do
        stem=$out/p$p
        run "p$p" timeout -k 15 300 ncu --clock-control none --profile-from-start off --launch-count 1 \
            --kernel-name-base demangled --kernel-name 'regex:wmk_decoder_range' --metrics "$metrics" \
            --section SourceCounters --export "$stem" --target-processes all \
            "$PWD/scripts/dist-python.sh" -m bench.schedule_controls "${args[@]}" \
            --probe "$p" --out "$stem.json"
        ncu --import "$stem.ncu-rep" --page raw --csv --print-units base > "$stem.csv"
    done
    "$PYTHON" -m bench.schedule_controls_counters "$out" | tee "$out/counters.json"
fi
