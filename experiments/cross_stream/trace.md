# Physical launch smoke for the ordered Whisper screen

This is a **separate, untimed** process. It tests one forced cached step at
position 32 with synthetic data, full shape `(32,1280,20,448,1500,51866)` and
no layer capture. It does not profile a file, a sequence, the application or
the timed process. It says nothing about speed, WER or a release device.

## Run

From the checkout root, using the same source tree as [the screen](synth.md).
The standalone CPU tests need Python 3.12 only. Compile once with a Linux
x86-64 C++17 compiler and CUDA 13.2 headers/libraries; no GPU or `nvcc` is
needed to build this observer. `WMK_THREADS` and `WMK_CLOCKS` match the
ordered ABI in `csrc/decoder.h`. Do **not** relink the screened extensions.

```bash
set -eu
D="$PWD/experiments/cross_stream"
python -BS "$D/test_trace.py" -v
C=${CUDA_HOME:-/usr/local/cuda}
L="$C/lib64"; test -d "$L" || L="$C/lib"
g++ -O2 -std=c++17 -fPIC -shared -Wall -Wextra -Werror \
    -DWMK_THREADS=256 -DWMK_CLOCKS=0 -I"$C/include" "$D/trace_counter.cpp" \
    -L"$L" -lcupti -ldl -pthread -o "$D/trace_counter.so"
```

When compiling elsewhere, stage the resulting `trace_counter.so` beside
`trace.py`, `trace_counter.cpp`, `build.py` and `synth.py`. Use a fresh
process on the **same development stack** as `synth.py` (one visible RTX PRO
6000 Blackwell Server Edition). Make CUDA 13.2 `libcupti.so.13` and
`libcudart.so.13` available. No Nsight, sanitizer or other profiler attached.
`B` and `R` below must be real absolute paths, not symlinks. Use only a trusted
build and the original completed full screen, not `--smoke`.

```bash
D="$PWD/experiments/cross_stream"
C=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$C/lib64:$C/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -Bu "$D/trace.py" --build "$B" --screen "$R/full" --out "$R/trace"
(cd "$R/trace" && sha256sum -c SHA256SUMS)
```

The default covers `base` and **every** parity-eligible trial, so it includes
the arm used by `speech.py` without selecting a winner here. Append `--arm NAME`
to restrict the smoke to `base` and one eligible trial. `--out` must be new.

## Evidence and rejection rules

* Re-audit the screen and rehash the actual extensions before and after.
  Verify the pinned ordered base, arm ABI, exact imported file and all live
  plan attributes. Regenerate and fingerprint the same synthetic inputs. Each
  call gets fresh poisoned outputs and caches on the current non-default stream.
* Synchronize the device and flush CUPTI at both boundaries. Within each drain
  join runtime API activity, the cooperative API-entry callback and **physical
  kernel activity** by unique correlation. The callback checks the launch
  stub's DSO via `dladdr`, the stream, shape, position and no-capture flag, and
  reads `(first,count)` from the real launch arguments. Require `(0,32)` once
  for `direct` or `(0,1)` through `(31,1)` for `layerwise`, in order.
* Require one successful `cudaLaunchCooperativeKernel` and one single-device
  cooperative `wmk_decoder_range<1280,64>` GPU record per range. Verify launch
  dimensions, stream, order and context. Counts must be **1 vs 32**. Use CUPTI
  node-level records, never graph-level replay counts. Reject graph launches
  or node flags, copies (including peer copies), memsets, orphaned or extra
  kernels, unknown runtime work, invalid intervals, buffer overflow or drops.
* A third drain per arm must show one direct decoder **plus** one correlated
  regular kernel from `sentinel.add_(1.)`. Verify the sentinel after the drain
  and require the normal direct checker to reject the extra launch. For all
  three drains match appended K, V, final hidden and full logits hashes to the
  screen outside the drain. No warmup or latency measurement.

Keep `trace.json` and `SHA256SUMS` with the screen. A successful receipt records
scope, source/build/binary/plan hashes, CUPTI API version, per-arm positive and
negative counts and the extra-kernel rejection. No raw traces, timestamps,
process, device, stream or correlation IDs are retained. The checksum detects
file corruption; it cannot independently replay the in-memory joins or establish
authenticity. A nonzero exit or missing receipt is not launch evidence.
