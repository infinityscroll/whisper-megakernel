#!/usr/bin/env bash
# No downloads or automatic device/build changes. The PRO commands never use test-clean.
source "$(dirname "$0")/env.sh"
if [[ $# == 1 && $1 == history ]]; then exec "$PYTHON" -m bench.client_history; fi
if [[ $# == 2 && $1 == profile ]]; then
    exec "$PYTHON" -m bench.client_activity --run "$WMK_RUN" --out "$2"
fi
if [[ $# == 2 && $1 == pro-profile ]]; then
    exec "$PYTHON" -m bench.client_activity --run "$WMK_RUN" --out "$2" --development
fi
if [[ $# == 2 && $1 == check-profile ]]; then
    exec "$PYTHON" -m bench.client_activity --check --out "$2"
fi
if [[ $# != 2 || ! $1 =~ ^(debug|pro-debug|pro-accented|evaluate|check)$ ]]; then
    echo 'usage: scripts/client-study.sh history | {debug|pro-debug|pro-accented|evaluate|check|profile|pro-profile|check-profile} OUTPUT_DIR' >&2
    exit 2
fi
exec "$PYTHON" -m bench.client_study "$1" --run "$WMK_RUN" --out "$2"
