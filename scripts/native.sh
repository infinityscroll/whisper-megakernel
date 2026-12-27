#!/usr/bin/env bash
# Verify SASS for the exact binary, not PTX compatibility or a driver banner.
source "$(dirname "$0")/env.sh"
build=${1:?build directory}
[[ $(uname -s) = Linux ]] || exit 1
"$PYTHON" -c 'from wmk.environment import require_device; require_device()'
so=("$build"/_wmk*.so)
[[ ${#so[@]} -eq 1 && -f ${so[0]} ]]
cuobjdump --list-elf "${so[0]}" > "$build/elf.txt"
cuobjdump --dump-sass "${so[0]}" > "$build/release.sass"
cuobjdump --dump-resource-usage "${so[0]}" > "$build/resources.txt"
grep -q 'sm_120\b' "$build/elf.txt"
grep -q 'sm_120\b' "$build/release.sass"
grep -q 'wmk_decoder_range' "$build/release.sass"
if grep 'sm_[0-9]' "$build/elf.txt" | grep -v 'sm_120\b'; then echo 'unexpected non-native code' >&2; exit 1; fi
for i in 1 2 3; do
  if nvcc -arch=sm_120 -cubin -Xptxas=-v -DWMK_PROBE=$i csrc/isa_probe.cu -o "$build/probe$i.cubin" >"$build/probe$i.log" 2>&1; then
      cuobjdump --dump-sass "$build/probe$i.cubin" > "$build/probe$i.sass"
      echo "probe $i: accepted by assembler, not enabled"
  else
      echo "probe $i: unsupported or build failed; inspect probe$i.log"
  fi
done
