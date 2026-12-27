#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export WMK_ROLE=release
export WMK_RUN=${WMK_RUN:-$(mktemp -d "$PWD/.runs-reproduction.XXXXXXXX")}
[[ ! -e "$WMK_RUN/environment.json" ]] || { echo 'need a fresh directory' >&2; exit 1; }
scripts/setup.sh gpu
scripts/cpu.sh
scripts/build.sh
scripts/run.sh session-a
scripts/run.sh session-b
scripts/run.sh final
