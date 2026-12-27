#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=python:.
export WMK_DATA="${WMK_DATA:-.data}"
exec "${PYTHON:-.venv/bin/python}" -m wmk.data "$@"
