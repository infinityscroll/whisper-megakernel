#!/usr/bin/env bash
# Only after proof + the pre-tuning crossover. Never replaces .build/current.
source "$(dirname "$0")/env.sh"
for name in base tile16 block128 w128 w256; do
    case $name in
      base) cfg=(WMK_BITS=32);;
      tile16) cfg=(WMK_BITS=32 WMK_TILE=16);;
      block128) cfg=(WMK_BITS=32 WMK_THREADS=128);;
      w128) cfg=(WMK_BITS=128);;
      w256) cfg=(WMK_BITS=256);;
    esac
    WMK_TRIAL=$name WMK_PRESET=portable env -u WMK_BITS -u WMK_THREADS -u WMK_TILE "${cfg[@]}" scripts/build.sh
    echo "built $name"
done
