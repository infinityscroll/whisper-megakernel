#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
which nsys >/dev/null || { echo 'Nsight Systems required' >&2; exit 1; }
mkdir -p "$WMK_RUN/traces"
mode=${1:?usage: scripts/trace.sh positive|negative|full|layerwise|reference}
stem=$WMK_RUN/traces/$mode
out=$WMK_RUN/trace-$mode.json
args=()
case $mode in
    positive|negative) args=(--probe "$mode"); decode=full;;
    full|layerwise|reference)
        decode=$mode
        audit=$WMK_RUN/prefill-audit.json
        [[ -f $audit ]] || "$PYTHON" -m bench.prefill_audit --out "$audit"
        args=(--audit "$audit");;
    *) exit 2;;
esac
[[ ! -e $stem.json && ! -e $out && ! -e $stem.nsys-rep ]] || { echo 'use a fresh trace path' >&2; exit 1; }
timeout 300 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
  "$PYTHON" -m bench.demo --profile --mode "$decode" --out "$stem.json" "${args[@]}"
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
verify() {
 "$PYTHON" -m wmk.trace --sqlite "$stem.sqlite" --raw "$stem.nsys-rep" --mode "$decode" --log "$stem.json" --out "$out"
}
if [[ $mode = negative ]]; then
    if verify; then echo 'unexpected acceptance' >&2; exit 1; fi
    "$PYTHON" -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="FAIL" and any(k in x["error"] for k in ["schedule","count","layer_range","layer range","cooperative"])' "$out"
else
    verify
fi
cat "$out"
