#!/usr/bin/env bash
# Offline re-verification: no CUDA, profiler or model downloads.
set -euo pipefail
if [[ $# != 2 ]]; then echo 'usage: scripts/verify-traces.sh RUN_DIR SUMMARY_DIR' >&2; exit 2; fi
run=$(cd "$1" && pwd)
expected=$(cd "$2" && pwd)
source "$(dirname "$0")/env.sh"
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{positive,negative,full,layerwise,reference}.json; rmdir "$tmp"' EXIT
for label in positive negative full layerwise reference; do
    mode=$label
    if [[ $label = positive || $label = negative ]]; then mode=full; fi
    prefix=$run/traces/$label
    if [[ $label = negative ]]; then echo "Expect the next capture to be rejected: deliberately doubled launch"; fi
    if "$PYTHON" -m wmk.trace --mode "$mode" --log "$prefix.json" --raw "$prefix.nsys-rep" \
       --sqlite "$prefix.sqlite" --out "$tmp/$label.json"; then
        [[ $label != negative ]] || { echo 'negative fixture was accepted' >&2; exit 1; }
    else
        [[ $label = negative ]] || { echo "$label evidence failed" >&2; exit 1; }
        "$PYTHON" -c 'import json, sys; d=json.load(open(sys.argv[1])); assert d["status"]=="FAIL" and d["error"]=="wrong layer range count for mode"' "$tmp/$label.json"
    fi
    cmp "$expected/trace-$label.json" "$tmp/$label.json"
    echo "$label: independently matched summary"
done
