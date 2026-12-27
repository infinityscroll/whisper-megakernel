#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
results=${1:-results}
"$PYTHON" -m bench.traffic --results "$results" --out docs/roofline.md
"$PYTHON" -m bench.report --results "$results" --manifest manifests/audio.json --out docs/report.md
