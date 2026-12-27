#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
"$PYTHON" -m pytest -q tests/cpu "$@"
