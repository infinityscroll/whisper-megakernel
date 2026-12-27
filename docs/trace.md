# What counts as one cached launch?

The verifier checks **submissions and their GPU activities**, not how many GPU rectangles fit under a CPU range. A kernel may finish long after the NVTX range closes. A passing CPU test or tiny scheduling probe is not a transcription result. See `VALIDATION.md` for hardware evidence.

## Capture and recheck

On the configured Linux GPU host, with the release extension built, Nsight Systems on `PATH`, and the debug clip and weights prepared, run from the repository root:

```bash
export WMK_RUN="$PWD/.runs/trace-check"  # use a fresh directory
scripts/trace.sh positive
scripts/trace.sh negative  # succeeds only if the verifier rejects the deliberate extra launch
scripts/trace.sh reference
scripts/trace.sh full
scripts/trace.sh layerwise
```

The script profiles one marked pass with CUDA and NVTX, graph-node tracing and a CUDA profiler API capture range. It exports the `.nsys-rep` to SQLite and saves the token log alongside it under `$WMK_RUN/traces/`. Run unprofiled timing separately. Keep the three input files together and out of Git. On a CPU machine with those files, repeat verification without importing CUDA or PyTorch:

```bash
stem="$WMK_RUN/traces/full"
PYTHONPATH=python:. .venv/bin/python -m wmk.trace \
  --sqlite "$stem.sqlite" --raw "$stem.nsys-rep" --mode full \
  --log "$stem.json" --out "$WMK_RUN/trace-full-recheck.json"
PYTHONPATH=python:. .venv/bin/python -m pytest tests/cpu/test_trace.py
```

`--mode` is required, not inferred. The CLI writes `status: PASS` or `status: FAIL` with an error and exits nonzero on failure. `wmk.trace.verify(sqlite, mode, log, raw)` takes three `pathlib.Path` objects and the mode string; it returns a dict or raises. Success records SHA-256 of the raw report, export and token log, plus revision, extension binary hash, device, clip hash, tool and schema versions. `kernels` counts cached steps' GPU kernels only. `launches_per_step` is the checked constant for a CUDA mode and the measured list for `reference`. Reference is a diagnostic, not a cooperative launch proof.

## Evidence checked

1. The flat JSON log supplies `mode`, `selected_ids`, `input_ids`, `positions`, `stop_reason`, `revision` (full Git SHA), `binary_sha256`, `device`, `clip_sha256` and `nsys_version`. For `D` actual selections including sampled EOT (50257), require `2 ≤ D ≤ 224`, `S = D − 1` positive steps, inputs equal to the first `S` selections, positions starting at 4, no EOT feedback and a matching `eot` or `length` stop. For example, `[A, B, EOT]` needs two steps; a cap after `[A, B]` needs one.
2. On one thread the exact top-level order is `prefill`, `filter:0`, `select:0`, then `decoder_step:i`, `filter:i+1`, `select:i+1` for `i = 0…S−1` (indices are decimal integers). Each phase needs GPU kernel coverage. The marked interval spans prefill through final selection. Prep and warmup outside it are excluded by **host submission**, never by GPU timestamps.
3. Within each step, `full` has only `layer_range:0:32`. `layerwise` has `layer_range:0:1` through `layer_range:31:1`, ordered and non-overlapping. `reference` has none. Each CUDA range must contain exactly one successful direct `cudaLaunchCooperativeKernel` or driver equivalent and one corresponding single-device cooperative `wmk::wmk_decoder_range` GPU kernel. No per-step allocations, waits, resets, extra copies, memsets or helper kernels. Thus the checked totals are `S` and `32 × S`, respectively. The production specialization is `<1280,64>`; the tiny `<64,16>`/`<64,64>` probes are labeled `scope: fixture` and cannot establish a real-audio result.
4. An API call must be entirely inside its thread's range. Resolve GPU activities by `(globalPid, correlationId)`, retaining the hardware/VM/process bits of `globalTid` and clearing its low 24 thread bits. Collapse only an unambiguous nested runtime/driver pair for the same operation, including wrappers with different correlation IDs. Require one GPU activity across those IDs. Reject orphan, duplicate or missing activities, unexpected threads or work between ranges, graph replay, child/extra activities and unsupported launch APIs. In CUDA modes check one device/context/stream across the pass and execution order on that stream. GPU timestamps are compared **only to other GPU timestamps**.
5. Audit both sides of each CUDA step. Every filter has one FP32 device-to-device scores copy (51,866 elements; 131 for the probe), followed by one indexed suppression kernel, two on the first decision. Every select has one reduction kernel and one 8-byte device-to-host stop check. Different operations, shapes or streams fail. The checks follow PyTorch 2.15.0's [copy](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/Copy.cu), [index fill](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/IndexKernel.cu) and [reduction](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/Reduce.cuh) implementations. Reference may use additional streams and memory operations; its observed stream set and auxiliary counts are reported.

## Schema and limits

The parser targets Nsight Systems 2025/2026 SQLite exports. It accepts the structural contract in `META_DATA_EXPORT.EXPORT_SCHEMA_VERSION` (the row named `EXPORT_SCHEMA_VERSION`, versions `3.18.x`–`3.31.x`), checking columns explicitly. See NVIDIA's [2025.6 guide, schema 3.23.2](https://archive.docs.nvidia.com/nsight-systems/2025.6/AnalysisGuide/index.html), [2026.6 guide, schema 3.31.4](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) and [CUPTI activity types](https://docs.nvidia.com/cupti/13.2.0/api/group__CUPTI__ACTIVITY__API.html). This is not a claim that every tool build has been run.

- Resolve `NVTX_EVENTS` push/pop (59) or same-thread start/end (60) via `text` or `textId` and `StringIds`. Read `CUPTI_ACTIVITY_KIND_RUNTIME` (runtime/driver event classes 0/1), optionally a separate driver table, and `CUPTI_ACTIVITY_KIND_KERNEL` (`shortName`, `demangledName`, `launchType` 1 regular / 2 single-device cooperative per exported `ENUM_CUDA_KERNEL_LAUNCH_TYPE`, not the raw CUPTI enum, `graphNodeId`).
- Nsight lazily creates memory tables. Check `CUPTI_ACTIVITY_KIND_MEMCPY` and `…_MEMSET` when present; an API without its activity fails except for the separately audited zero-byte **prefill** case below. Check graph/parent indicators when available and reject populated unhandled CUPTI or graph tables and diagnostic messages indicating trace loss. If `TARGET_INFO_GPU` is present, compare exported device IDs and names to the log.
- If a tool or library changes these conventions, inspect the export and add an independently checked fixture before extending support. Do not ignore unmatched rows to get a pass. The parser checks the supplied files, not their provenance: checksums identify the inputs but cannot prove that a particular raw file generated a given export. NVTX labels describe intended layer arguments; tracing alone cannot verify decoder arithmetic, cache writes, token correctness or the absence of work the profiler did not record. Those require separate release-binary checks and source review.

### cuBLAS zero-byte calls on Blackwell

The first real capture failed the conservative checker. On the development host, schema 3.24.8 used enum 1 for regular and 2 for single-device cooperative launches. cuBLAS also submitted 224 `cudaMemsetAsync` **host calls in prefill** with no corresponding GPU activities. The API size isn't in this SQLite schema. `bench.prefill_audit` loads a separate CUPTI subscriber (not part of the extension) and observes the same prefill twice: kernel launches, extended launches, copies and zero vs nonzero memset requests. Nsight 2025.6 did not permit a second simultaneous subscriber. The proof log therefore includes the independent repeat's fingerprint and identity, not a claim to have read parameters from Nsight. Only unmatched **prefill** `cudaMemsetAsync` calls at the exact audited zero-byte positions qualify as no-ops. Any sequence change, unmatched launch/copy, wrong clip/device/revision/binary, or any memset submission in a native cached step still fails. The original failed captures remain in the artifact manifest.

In the actual Nsight exports, prefill-internal `cuLaunchKernelEx` / `cudaLaunchKernelExC` GPU intervals overlapped by up to 416 ns. This is upstream prefill, not a cached step. The checker counts such overlaps, requires nondecreasing starts and requires **all** prefill activities to finish by the first filter. It still forbids any overlap throughout the filter/selection/step sequence in the native modes. No inference about why the upstream kernels overlap is needed.

### Offline archive check

On the evidence workstation, extract `.artifacts/optimization/pre-proof.tgz` in a fresh temporary directory. Run `scripts/verify-traces.sh /absolute/path/to/extraction/repo/.runs/ordered results/optimized`. It compares the independently generated summaries byte-for-byte for positive, negative, full, layerwise and reference. The deliberate negative capture logs a parser error; it counts as a successful *test* only for the specific wrong layer-range count. Any other unexpected rejection fails the command.
