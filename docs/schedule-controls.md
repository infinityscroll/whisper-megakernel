# Whisper large-v3: advancing decoder controls

**Opt-in experiment, not a client backend.** CPU tests exercise orchestration and synthetic trace rejection. They cannot establish CUDA capture, correctness or speed. No result from these commands is a file, endpoint, accuracy or release comparison. They use only the two existing `dev-clean` debug clips, not held-out speakers. The [original one-kernel proof](trace.md), `Pipeline`, `State`, bindings, compiler defaults and production kernel are unchanged.

| Schedule | Host submission per cached token | Required decoder kernels |
|---|---|---:|
| `full` | Existing direct `step` | 1 |
| `group8` | Four checked Python range calls: 0–7, 8–15, 16–23, 24–31 | 4 |
| `layerwise` | Existing `_control`: one binding, 32 direct cooperative launches | 32 |
| `graph32` | One CUDA graph replay of `_control` | **32**, not 1 |

The integer position in `wmk::Args` is passed **by value**. `wmk.schedules.Slot` therefore captures a distinct graph per declared absolute position on a dedicated side stream, using a shallow copy of the host cursor. Only the copy advances during capture. Token, packed weights, self KV, native cross KV, workspace and logits keep the same addresses. The measured loop selects the matching executable and advances the real cursor only on success. There is no per-layer Python on replay, dynamic graph patching or capture-on-miss. The bank covers the previously verified greedy positions and fixed probes, **not** arbitrary requests. A missing position, wrong stream, changed storage, unexpected graph node, capture failure or parity failure aborts. The serial slots are private to this benchmark.

## Run on one authorized Linux GPU

Use the [pinned image and prerequisites](reproduction.md) from a clean checkout. Set **one** pair matching the actual SKU. Keep the same device, revision, binary, public cache and environment throughout qualification and profiling. Do not set per-knob overrides, even `WMK_GRID_FACTOR` or `WMK_CLOCKS=OFF`.

```bash
# First desktop qualification: explicitly override build.sh's ordered default.
export WMK_ROLE=release WMK_PRESET=portable WMK_RUN="$PWD/.runs/desktop-portable"
# OR for a development-only run on an RTX PRO 6000 Blackwell Server Edition:
# export WMK_ROLE=development WMK_PRESET=ordered WMK_RUN="$PWD/.runs/pro-ordered"
export WMK_DATA="$PWD/.data"

# Fresh run only. Skip this block if this exact build already passed both sessions.
scripts/setup.sh gpu
scripts/cpu.sh
scripts/build.sh
scripts/run.sh session-a
# Inspect calibration and failures; never relax the frozen gates.
scripts/run.sh session-b

scripts/profile-controls.sh all       # smoke -> trace -> measure, stops at first error
scripts/profile-controls.sh counters  # optional, independent ncu runs, no graph needed
scripts/profile-controls.sh encoder   # optional OpenAI encoder graph parity, no timing arm
```

A completed **same-revision, same-binary** `scripts/pro-study.sh qualify` also supplies the PRO prerequisites. For ordered **desktop** diagnostics only after portable qualification, set `WMK_PORTABLE_RUN="$WMK_RUN"` and export it, set `WMK_PRESET=ordered` and a fresh `WMK_RUN`, then repeat the build and both sessions. The active plan, flags, `.build/current` receipt, native SM120 occupancy and binary digest are checked by `wmk.doctor`. The desktop starts with one CTA per SM; ordered requires exactly three and fresh evidence that the grid fits. The PRO role cannot stand in for either desktop run.

The driver checks the original sanitizer logs, correctness and fusion evidence, re-verifies the five Nsight captures (including the **specific** negative failure), and checks replay hashes and teacher provenance. Keep the complete `traces/` and `replays/` directories; a published summary alone is not enough. Do not run profiles concurrently with benchmarks. No command provisions a machine.

## Gates and records

By default results are under `$WMK_RUN/schedule-controls/`. `smoke`, `trace` and `measure` can be run as separate stages instead of `all`. Use a fresh absolute `WMK_CONTROLS` for a retry; preserve failures, timeouts, partial files and raw traces privately. A successful JSON status is local to that diagnostic (`qualified: false`).

* `smoke` runs the original evidence preflight, then a 32-layer, width-64 fixture with real graph capture, advancing IDs and caches, A–B–A reuse, position 447, guards, wrong-stream and storage rejection. It repeats under Compute Sanitizer `memcheck` and `synccheck`. This fixture alone says nothing about large-v3 arithmetic.
* `trace` uses independent **post-prefill** Nsight Systems runs of `group8` and `graph32` on the short debug utterance. It requires 2025.6.3.541, SQLite schema 3.24.8 and `--cuda-graph-trace=node`. The audit pairs process-scoped CUDA correlations with NVTX submissions, counts device kernels per step, checks distinct ordered graph nodes for each position, validates direct range labels, detects unexpected copies/kernels and reports the union of ordered GPU intervals. A replayed node may export as regular or cooperative; graph provenance is mandatory. An internal graph stream need not equal the staging stream. Unsupported exports fail, not pass by host counts. Recheck offline with `PYTHONPATH=python:. python -m bench.schedule_controls_trace "$WMK_RUN/schedule-controls/graph32"` (or `group8`). Original `wmk.trace` remains direct-only.
* `measure` rechecks both trace exports and all gates in a fresh, unprofiled process. Before measurement it compares the controls to `full` on frozen prefixes at 4, 32, 128 and 447 and on advancing own-cache greedy chains, including A–B–A on the same slots. It checks K and V separately, unchanged earlier/future rows and native cross cache, layer outputs, all 51,866 raw FP32 and filtered scores, feedback IDs, text and stop. Traced-hidden and plain slots must agree on all common outputs. The original manual teacher tolerances still apply; partition comparisons require matching bits. The plain graph executable that passed is the one timed. `forced: true` denotes synthetic continuation, always true at 447. A live decode never exceeds 224 decisions or consumes EOT.
* `measure.json` separates verification, loading, packing, slot setup, capture/inspection, instantiation, file through prefill and staging. `samples[kind=fixed]` has one restored cached invocation per event pair (`stream_us`, plus host-through-sync `wall_us`). These spans can include host launch gaps. `samples[kind=chain]` records prefix/cross staging (`restore_ms`) and synchronized first filter through final text (`decode_ms`) separately. Selection stays outside the decoder: FP32 score copy, suppression, device argmax and one 8-byte host stop check per decision. No extra queued steps to hide EOT. `warm_phases` has separate diagnostic events; `stop_wait` is **inside** `select`. Never add nested or host/stream spans. Four-arm randomized Williams orders use seed 20261227 + case index. Each row has a separately recorded lead-in of its first arm: all 16 predecessor/current pairs occur twice among 32 measured samples per case. These are debug repetitions, not independent speakers.
* `counters` isolates one restored `full` step on `1673-143396-0006` at each requested position; no cache packing inside the profiler range. Inspect `p*.ncu-rep` with Source Counters and `-lineinfo` for barrier/membar PCs, cross K/V reads, MLP and vocabulary projection. `counters.json` binds the raw/CSV/log hashes and required metrics; profiler replay is **not** a timer. `source_model_not_measurement` in `p*.json` reports static job-count → CTA-count histograms, logical bytes and grid waits from `decoder.cu`, not measured DRAM, stall duration or equal work per tile. The last eight-key tile has four keys. Barrier stall share is not removable time.
* `encoder` separately captures only the fixed `[1,128,3000]` FP16 OpenAI encoder. It inventories nodes and tests changed mel inputs A–B–A against eager features, prompt caches, raw logits and full greedy chains. The graph pays a mel staging copy. This is a feasibility check, not node-level trace evidence, a prefill graph or a CTranslate2 change.

Budget the [base installation](reproduction.md) plus space for two new raw traces and four counter reports. Each decoder slot alone needs about 70 MiB self KV and 234 MiB native cross KV, excluding the shared model, retained inputs, observed slot, graph state and allocator overhead. The harness records memory samples and PyTorch peaks and stops above the 30 GiB diagnostic limit. Hardware counter access, cooperative graph capture and profiler schema compatibility remain device checks. CPU-only checks: `PYTHONPATH=python:. .venv/bin/python -m pytest -q tests/cpu/test_schedule_controls*.py`.

[Independent wait-site map and ordered cross-probability trial](../experiments/ordered/README.md): offline source analysis and a CPU-tested operand mapping only. No change to the measured configuration.
