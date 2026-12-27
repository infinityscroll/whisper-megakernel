#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
mkdir -p "$WMK_RUN"
case ${1:-} in
  session-a)
    scripts/gpu.sh
    scripts/trace.sh positive
    scripts/trace.sh negative
    "$PYTHON" -m bench.bandwidth --out "$WMK_RUN/bandwidth.json"
    scripts/data.sh
    "$PYTHON" -m wmk.models
    scripts/benchmark.sh --plan smoke
    scripts/benchmark.sh --plan controls
    "$PYTHON" -m bench.golden --run "$WMK_RUN" --calibrate
    ;;
  session-b)
    "$PYTHON" -m bench.golden --run "$WMK_RUN"
    "$PYTHON" -m bench.verify --run "$WMK_RUN"
    scripts/demo.sh --out "$WMK_RUN/demo.json"
    for mode in reference full layerwise; do scripts/trace.sh "$mode"; done
    scripts/benchmark.sh --plan fusion
    ;;
  final)
    WMK_ROLE=release scripts/benchmark.sh --plan evaluation
    scripts/report.sh "$WMK_RUN"
    ;;
  *) echo 'usage: scripts/run.sh session-a|session-b|final' >&2; exit 2;;
esac
