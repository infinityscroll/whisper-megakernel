#!/usr/bin/env bash
# Compile only named hypotheses, with the same flags for both partitions.
source "$(dirname "$0")/env.sh"
[[ $# -gt 0 ]] || { echo 'specify trial names' >&2; exit 2; }
for label in "$@"; do
    flags=(WMK_BITS=32 WMK_THREADS=256 WMK_TILE=32 WMK_UNROLL=4 WMK_STRIPES=OFF WMK_LOCAL_NORM=OFF WMK_CLOCKS=OFF WMK_V_UNROLL=1 WMK_KEY_TILE=OFF WMK_NO_ALLOC=OFF WMK_HINT=OFF WMK_VALUES8=OFF WMK_GRID_FACTOR=1 WMK_KEYS4=OFF WMK_FUSED_PROBS=OFF WMK_DOWN_LOOKAHEAD=OFF WMK_VECTOR_X=OFF WMK_SPLIT_V=OFF WMK_PAIR_DOWN=OFF WMK_NORM_EARLY=OFF WMK_LOCAL_SELF=OFF)
    case $label in
        clock) flags+=(WMK_CLOCKS=ON);;
        portable) ;;
        local) flags+=(WMK_LOCAL_NORM=ON);;
        unroll) flags+=(WMK_UNROLL=20);;
        striped) flags+=(WMK_UNROLL=20 WMK_STRIPES=ON);;
        values) flags+=(WMK_V_UNROLL=16);;
        keys) flags+=(WMK_KEY_TILE=ON);;
        packed) flags+=(WMK_STRIPES=ON);;
        bypass) flags+=(WMK_STRIPES=ON WMK_NO_ALLOC=ON);;
        hints) flags+=(WMK_HINT=ON);;
        double) flags+=(WMK_GRID_FACTOR=2);;
        dual) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON);;
        value8) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON);;
        dualclock) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_CLOCKS=ON);;
        resident) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2);;
        packet) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_KEYS4=ON);;
        packetclock) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_KEYS4=ON WMK_CLOCKS=ON);;
        triple) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=3);;
        probs) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_FUSED_PROBS=ON);;
        preload) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_DOWN_LOOKAHEAD=ON);;
        resclock) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_CLOCKS=ON);;
        wave3) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=3 WMK_FUSED_PROBS=ON);;
        vectors) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_FUSED_PROBS=ON WMK_VECTOR_X=ON);;
        spread) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_FUSED_PROBS=ON WMK_SPLIT_V=ON);;
        probclock) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=2 WMK_FUSED_PROBS=ON WMK_CLOCKS=ON);;
        paired) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=3 WMK_FUSED_PROBS=ON WMK_PAIR_DOWN=ON);;
        waveclock) flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=3 WMK_FUSED_PROBS=ON WMK_CLOCKS=ON);;
        early|private|self|pairclock)
            flags+=(WMK_KEY_TILE=ON WMK_STRIPES=ON WMK_VALUES8=ON WMK_GRID_FACTOR=3 WMK_FUSED_PROBS=ON WMK_PAIR_DOWN=ON)
            case $label in
                early) flags+=(WMK_NORM_EARLY=ON);;
                private) flags+=(WMK_NORM_EARLY=ON WMK_LOCAL_NORM=ON);;
                self) flags+=(WMK_LOCAL_SELF=ON);;
                pairclock) flags+=(WMK_CLOCKS=ON);;
            esac;;
        *) echo "Unknown trial $label" >&2; exit 2;;
    esac
    env WMK_PRESET=portable WMK_TRIAL="$label" "${flags[@]}" scripts/build.sh
    echo "Built: $label"
done
