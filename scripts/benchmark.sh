#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec "$PYTHON" -m bench.benchmark --run "$WMK_RUN" "$@"
