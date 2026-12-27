#!/usr/bin/env bash
# Existing, authorized RTX PRO 6000 only. Never creates a paid machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export WMK_ROLE=development
export WMK_RUN=${WMK_RUN:?set WMK_RUN to an absolute, fresh run directory}
[[ $WMK_RUN = /* ]] || { echo 'WMK_RUN must be absolute' >&2; exit 1; }
case ${1:-} in
  qualify)
    [[ ! -e $WMK_RUN ]] || { echo 'Use a fresh run directory' >&2; exit 1; }
    scripts/setup.sh gpu
    scripts/cpu.sh
    scripts/build.sh
    source scripts/env.sh
    scripts/gpu.sh
    scripts/trace.sh positive
    scripts/trace.sh negative
    "$PYTHON" -m wmk.models
    "$PYTHON" -m wmk.holdout --include-debug
    "$PYTHON" -m bench.audio_check --holdout --out "$WMK_RUN/audio-check.json"
    scripts/benchmark.sh --plan smoke
    "$PYTHON" -m bench.bandwidth --out "$WMK_RUN/bandwidth.json"
    "$PYTHON" -m bench.golden --run "$WMK_RUN" --calibrate
    scripts/run.sh session-b
    for r in 0 1; do scripts/benchmark.sh --plan pro-debug --repeat "$r"; done
    "$PYTHON" -m bench.ct2_bridge --out "$WMK_RUN/bridge-debug.json"
    ;;
  pilot)
    # Do not change the build, flags, weights, gates, or data between repeats.
    source scripts/env.sh
    for r in 0 1; do scripts/benchmark.sh --plan pro-holdout --repeat "$r"; done
    scripts/benchmark.sh --plan pro-audio
    "$PYTHON" -m bench.ct2_bridge --holdout "$WMK_RUN" --out "$WMK_RUN/bridge.json"
    ;;
  *) echo 'usage: WMK_RUN=/absolute/path scripts/pro-study.sh qualify|pilot' >&2; exit 2;;
esac
