#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
mkdir -p "$WMK_RUN"
"$PYTHON" -m wmk.environment --out "$WMK_RUN/environment.json"
timeout 180 "$PYTHON" -m pytest -q tests/gpu/test_device.py
for tool in memcheck synccheck; do
  timeout -k 10 300 compute-sanitizer --tool "$tool" --error-exitcode 99 \
    "$PYTHON" -m pytest -q tests/gpu/test_device.py -k '(oracle_and_ranges and 131) or production_extreme_ranges' \
    2>&1 | tee "$WMK_RUN/$tool.log"
done
