#!/usr/bin/env bash
# Compile only named hypotheses, with the same flags for both partitions.
source "$(dirname "$0")/env.sh"
[[ $# -gt 0 ]] || { echo 'specify trial names' >&2; exit 2; }
for label in "$@"; do
    flags=(WMK_BITS=32 WMK_THREADS=256 WMK_TILE=32 WMK_UNROLL=4 WMK_STRIPES=OFF WMK_LOCAL_NORM=OFF WMK_CLOCKS=OFF WMK_V_UNROLL=1)
    case $label in
        clock) flags+=(WMK_CLOCKS=ON);;
        portable) ;;
        local) flags+=(WMK_LOCAL_NORM=ON);;
        unroll) flags+=(WMK_UNROLL=20);;
        striped) flags+=(WMK_UNROLL=20 WMK_STRIPES=ON);;
        values) flags+=(WMK_V_UNROLL=16);;
        *) echo "Unknown trial $label" >&2; exit 2;;
    esac
    env WMK_TRIAL="$label" "${flags[@]}" scripts/build.sh
    echo "Built: $label"
done
