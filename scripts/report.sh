#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
results=${1:-results}
echo "Desktop GeForce RTX 5090 release report (docs/report.md):"
"$PYTHON" -m bench.traffic --results "$results" --out docs/roofline.md
"$PYTHON" -m bench.report --results "$results" --manifest manifests/audio.json --out docs/report.md
if [[ -f results/development/fusion/evidence.json ]]; then
    "$PYTHON" -m bench.development
    "$PYTHON" -m bench.traffic --results results/development --out docs/roofline-development.md
fi
"$PYTHON" -m bench.trial_report
if [[ -f results/selected/fusion/evidence.json ]]; then
    "$PYTHON" -m bench.development --results results/selected --out docs/selected.md
    "$PYTHON" -m bench.traffic --results results/selected --out docs/roofline-selected.md
fi
"$PYTHON" -m bench.research_report
"$PYTHON" -m bench.pro_report
"$PYTHON" -m bench.bridge_report
"$PYTHON" -m bench.traffic --results results/optimized --out docs/roofline-optimized.md
"$PYTHON" -m bench.figure
"$PYTHON" -m bench.controls_figure
if [[ -e results/optimized/pro-holdout-1/evidence.json ]]; then
    echo 'RTX PRO 6000 development: docs/pro-pilot.md (co-loaded), docs/ct2.md (separate workers and same-loader sensitivity).'
else
    echo 'RTX PRO 6000 independent pilot: not run.'
fi
