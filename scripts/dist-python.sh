#!/usr/bin/env bash
# Keep the caller's cwd, but never resolve modules from it or the user site.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
[[ ${WMK_DATA:-} == /* ]] || { echo 'export WMK_DATA=/absolute/model-cache before launch' >&2; exit 2; }
[[ -x $root/.venv/bin/python ]] || { echo 'Missing local .venv; see docs/install.md' >&2; exit 2; }
[[ ${PYTHON:-$root/.venv/bin/python} == "$root/.venv/bin/python" ]] || { echo 'Unset PYTHON; use the local .venv' >&2; exit 2; }
unset PYTHONHOME PYTHONOPTIMIZE
caller=$PWD
source "$root/scripts/env.sh"
# An empty trailing component would also search the application cwd for DSOs.
if [[ -n ${LD_LIBRARY_PATH:-} ]]; then export LD_LIBRARY_PATH=${LD_LIBRARY_PATH%:}; fi
cd -- "$caller"
exec "$PYTHON" -B -P -s "$@"
