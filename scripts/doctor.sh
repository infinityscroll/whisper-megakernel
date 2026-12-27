#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname -- "$0")/dist-python.sh" -m wmk.doctor "$@"
