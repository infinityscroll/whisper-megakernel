# Ordered cross-attention: prefetch and probability layout

Development experiment, not an installed preset. Use the [checked client](../../docs/resident.md) for ordinary inference. This is a fresh six-arm comparison, **not** the [earlier three-arm speech protocol](../ordered/README.md), its binary, the 27-speaker comparison, or desktop qualification. No checkpoint or recording is distributed here.

[Results: 2.19% less warm file time on two development clips](RESULTS.md) · [Raw visits and checks](../../results/cross_stream/) · [Try a locally qualified build](try_file.md)

## Quick reproduction

Check the published CPU-readable records, including the separate CUPTI receipt and the layer-zero sanitizer logs. No model, CUDA, NumPy, or Torch needed:

```bash
bash scripts/cross-stream.sh --verify
```

For a **new** run on an authorized Linux x86-64 RTX PRO 6000 Blackwell Server Edition, use the [pinned development setup](../../docs/install.md), Python 3.12 with `torch==2.15.0+cu132` and the [locked packages](../../manifests/gpu.lock) in the environment itself, CUDA 13.2.86 including NVTX, CUPTI and Compute Sanitizer. Use a clean trusted Git checkout and a fresh external directory. The [model manifest](../../manifests/models.json) identifies `models/large-v3.pt`. Supply **both** original `debug` files from the [audio manifest](../../manifests/audio.json) under `audio/`, not only the first install example. The script downloads nothing and never changes the production extension.

```bash
export PYTHON=/absolute/venv/bin/python CUDA_HOME=/usr/local/cuda
export WMK_DATA=/absolute/verified-data WMK_ROLE=development
T=/absolute/new-trial
bash scripts/cross-stream.sh --prepare "$T"  # off-device compile, no model or GPU
bash scripts/cross-stream.sh --study "$T"    # fresh six-arm device run, no reuse of results
```

`--prepare` exports the **committed** tree at HEAD and writes its real revision to `$T/source/.revision`. It checks the generated sources, resources, instruction bytes, each `.so` against its own device-link image, and hashes the entire workspace. If moving a trusted prepared build to a compatible machine, copy the complete directory with modes intact. `--study` checks that manifest, runs smoke → full → observer → file study → four tools, and retains `$T/receipts`. Check `speech/summary.json` for selection and effects; successful execution alone does not select a winner. Do not use the historical reader on new results. The independent stage commands below remain available. [File example](try_file.md) and combined wrapper were added **after** the device visit. The wrapper's preparation and offline checks ran on CPU; its component studies ran on the GPU, not the new wrapper end to end.

## What is being tested?

On the [earlier PRO diagnostic](../ordered/EVIDENCE.md), the largest measured CTA 0 region at all four positions included cross V, its local softmax and synchronization. At p=32 that region was 16.91% of observed cycles. It is not pure memory traffic, grid slack or a prediction of speedup. We test two ways of feeding the same ordered FP32 multiply-add recurrence:

* Use the [existing proposal](../ordered/packed.patch) to transpose groups of 64 probabilities **only in shared memory**, leaving the final 28 rows natural. The values are already FP16; don't move their rounding. Each warp then has one aligned shared vector load per eight values. Broadcast behavior could erase this advantage.
* [Stream values](stream.cuh) into a private per-thread ring. Preissue four or six 16-byte `cp.async.cg` copies before the local softmax. Each issuing thread commits one group per chunk; it waits for all but the newest `depth−1` groups before reading the oldest slot. On reaching chunk `23−depth`, wait for **all** groups; don't depend on empty groups. The shared read precedes a refill of the same slot. No other lane consumes it, so the existing CTA probability barrier is not a substitute for copy completion. See the [PTX completion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-wait-group).

With a lane's column `c` and warp index `g`, vector `((chunk*8+g)*1280+c)` contains rows `64*chunk+g+8*i`, `i=0..7` in that order. Twenty-three chunks cover rows 0–1471; then scalar reads cover 1472–1499. The original group-reduction order, rounded probabilities, cross projections, all other layers, logits, one cooperative launch and 32-launch control are unchanged. See the [overlay](stream_patch.py) and [symbolic queue and offset tests](test_stream.py). Async arms use one copy of the retire/refill loop instead of the original three-way unroll; this is a **schedule** comparison, not a pure instruction substitution. A six-stage packed compile with unroll 2, 3 or 4 needed 84 registers instead of 68, so all four async arms use unroll 1. There is no grid reduction to accommodate a failed trial.

## Frozen arms and static screen

[Offline compiler receipt](codegen.json) for the large `wmk_decoder_range<1280,64>` on Linux x86-64, CUDA 13.2.86, `sm_120`. Counts are static instruction sites, not dynamic traffic, performance or evidence of execution. `SHARED` is `cuobjdump -res-usage` including the CUDA reservation, **not** the runtime user allocation. All six had zero spills and 11 `MEMBAR.ALL.GPU` sites.

The historical histograms omit `@!PT LDS RZ, [RZ]` (a permanently false predicate). The instruction column below follows that convention. Adding all encoded slots gives 5,736 / 5,752 / 5,672 / 5,680 / 5,720 / 5,720 words respectively. [Check every word](native.py) with `python -BS experiments/cross_stream/native.py --build "$B"` on a trusted full build with `cuobjdump` on PATH.

| Arm | Probability layout | Stages | Instructions (old convention) | Registers/thread | SHARED bytes | LDS.U16 / LDS.128 | LDGSTS.128 |
|---|---|---:|---:|---:|---:|---:|---:|
| base | natural | – | 5,692 | 70 | 8,504 | 72 / 0 | 0 |
| packed | transposed | – | 5,708 | 70 | 8,504 | 32 / 5 | 0 |
| async4 | natural | 4 | 5,622 | 72 | 24,896 | 40 / 1 | 5 |
| async6 | natural | 6 | 5,630 | 72 | 33,088 | 40 / 1 | 7 |
| pipe4 | transposed | 4 | 5,670 | 68 | 24,896 | 32 / 2 | 5 |
| pipe6 | transposed | 6 | 5,670 | 68 | 33,088 | 32 / 2 | 7 |

The unmodified control's opcode histogram matches the historical one. Each loaded extension's extracted cubin is compared byte-for-byte by digest with its own device-link output. **Not** a claim that the new host library is the historical binary. `Plan` must still admit three 256-thread blocks per SM from actual cooperative occupancy and the actual SM count. The ordered `WMK_BITS=32` with striped half2 storage is intentional: it is not the reassociated `WMK_BITS=128` trial.

## Reproduce from the repository root

Use a trusted, fresh build root outside this checkout and Python 3.12. For the host bindings use a C++17 compiler, matching Python development headers and `pybind11==3.1.0`; set `CUDA_HOME` to CUDA 13.2.86 including NVTX headers. `--device-only` omits the host extension and cannot be timed. No production `.build` link is created.

```bash
set -euo pipefail
D=$PWD/experiments/cross_stream
python3 -BS experiments/ordered/prove.py
python3 -BS "$D/test_stream.py" -v
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
T=$(mktemp -d); B=$T/build; R=$T/receipts
python -Bu "$D/build.py" --build "$B"
```

On one authorized RTX PRO 6000 Blackwell Server Edition with the pinned CUDA PyTorch stack, use the **same binaries** throughout:

1. [Synthetic steps](synth.md): smoke at p=4, then only parity-admitted trials; full shape, p=4, 32, 128, 447, two rounds. Check `eligible` and `excluded`, not only the process exit. Each optional arm must independently match the base before timing. The states are forced continuations, not speech.
2. [Separate physical proof](trace.md): validate 1 versus 32 kernel records and reject an injected extra launch. No profiler is enabled for latency.
3. [Two-file 2×2](speech.md): select by the frozen synthetic rule **before** speech. A failed effect gate retains only a clearly marked rejected diagnostic. Compare decoder and [CPU mel](../mel_exact) changes separately and together in a shared resident process. Require new host mel parity, real own-cache state and stop checks before timing. Twelve balanced blocks, 96 warm file calls on the two public debug files. Do not select from those latencies, pool with other visits, or infer corpus accuracy or a faster-whisper speedup.

All trials are opt-in. The original checked preset and all historical readers remain unchanged. A successful screen does not replace Compute Sanitizer, independent speaker tests or a new GeForce qualification starting from `portable`.

### Optional Compute Sanitizer smoke

`probe.cpp` is separate from CUPTI and timing. It loads the extracted, already hashed SM120 image, calls the actual `wmk_decoder_range<1280,64>` symbol for **layer 0 only** at synthetic p=32 and rechecks legal residency. It supplies zero Q/K and all-one cross V, with each cross projection output taking component zero. The sum of the 1,500 FP16 probabilities in the fixed FP32 recurrence is `0.9999275207519531`, rounding to one. Both residual copies must consist entirely of 1,280 exact ones. This covers the asynchronous pipeline and scalar tail but **not** vocabulary projection, later layers or real speech. Use a trusted local build only.

```bash
C=$CUDA_HOME
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DWMK_THREADS=256 -DWMK_CLOCKS=0 \
  -I"$C/include" -I"$C/include/cccl" "$D/probe.cpp" -L"$C/lib64/stubs" -lcuda -o "$T/probe"
images=()
for arm in base packed async4 async6 pipe4 pipe6; do  # only full-screen survivors
  file="$B/$arm/link.1.sm_120.cubin"
  printf '%s  %s\n' "$(python -BS -c 'import json,sys;print(json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["cubin_sha256"])' "$B/build.json" "$arm")" "$file" | sha256sum -c -
  images+=("$file")
done
"$T/probe" "${images[@]}"
for tool in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$T/probe" "${images[@]}" 2>&1 | tee "$R/$tool.log"
done
```
