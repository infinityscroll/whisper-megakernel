# Whisper large-v3 · held-out PRO application test

**18.72% lower median file latency than faster-whisper; below the 20% stretch.** The short-tail client also returned text faster than the separate whisper.cpp control, but whisper.cpp made one fewer normalized word error. Neither result is a GeForce RTX 5090 test or a general ranking.

## Use the selected application

From the independently [installed distribution](install.md) on the development GPU, export `WMK_ROLE=development WMK_PRESET=ordered WMK_DATA=/absolute/cache`. The application entry point runs the actual device and extension checks before choosing the default. It is a factory, not another inference implementation:

```python
from whisper_megakernel import load, EndpointSession

client = load()                           # ordered PRO: short CPU frontend, OpenAI encoder, direct full
report = client.transcribe_file_result("example.wav")
print(report.frontend, report.backend, report.mode, report.stop_reason, report.text)
```

For the same explicit configuration use `wmk.transcriber.Transcriber(encoder='openai', frontend='short', decoder='full')`. The research constructor retains its legacy defaults. `load(frontend='eager')`, `load(frontend='graph')`, `load(decoder='graph32')` and `load(encoder='faster-whisper')` are independent overrides; unsupported combinations raise, never switch engines. Use one worker per GPU. A live `EndpointSession` accepts finite 16 kHz mono float32 packets and transcribes **once** on a complete utterance. Over 30 s is an error. [Example and endpoint contract](endpoint.md).

The desktop starts on `WMK_ROLE=release WMK_PRESET=portable`, original frontend, one requested CTA per SM subject to runtime occupancy. No release default is inferred for a 5090. On a different CPU, repeat the [strict mel checks](resident.md#the-shortest-tested-mel-extension-that-passed) before using the shorter extension. A faster four-hop attempt changed FP32 values and was rejected. This build used 56 silent hops and matched all 346 diagnostic arrays. Encoder and prefill graph alternatives did not meet the 1% promotion rule on the two calibration clips. No parameter was tuned on the 27 evaluation speakers.

## Conditions and method

2026-12-27 UTC, **one NVIDIA RTX PRO 6000 Blackwell Server Edition**, Linux x86-64, driver 620.70.10, CUDA 13.2.2, torch 2.15.0+cu132. Original multilingual large-v3, FP16, batch one, English greedy no-timestamps, unchanged prompt/rounding/filters. WMK and the separate whisper.cpp driver enforce a 224-decision ceiling. Stock faster-whisper 1.2.1 uses `max_new_tokens=None`; direct CT2 uses `max_length=448`. With this prompt, [CTranslate2 4.9.5 allows 224 selections](baselines.md), but neither CT2 interface exposes the internal stop reason. All generators consumed. Two separate resident worker processes at a time, one request in flight; no interpreter shared with the control. Each timed visit has a warmup. Each clip had balanced timed arm order and equal counts of same-arm and other-arm predecessors across visits. Process launch order was not necessarily balanced: short/OpenAI launched first on both visits against stock. No slow requests were omitted. The selected client returned EOT for all 270 of its timed short-study requests, with zero observed truncations. No timed arm returned more than 71 output IDs.

[Joint freeze](../results/live/board-b/freeze.json) · [protocol](../manifests/client-study.json) · [host/build](../results/live/board-b/release-qualification/doctor.json) · [on-device correctness](../results/live/board-b/release-qualification/correctness.json) · [trace and binary index](../results/live/board-b/short-index.json).

- Code `70f30488af60a521416114e481a340dfc739c593`, `_wmk` SHA-256 `0b6c69179710169028335d753f71492a5ada67fc7db7915e746e53ed75379bec`.
- [One direct cached-step proof](../results/live/board-b/release-qualification/trace-full.json): 11 kernels for 11 steps, original negative control rejected. Raw trace SHA-256 `65d4d940a6d87d065eadbeeb4ae0bede84821e5f7da8cbba7bd4f0dc6019a7c0`. Not a claim that the application uses one kernel per file.
- All 27 distinct English VoxPopuli speakers in the separately locked AlignBench v1.0 subset, 409.23 s, 11 accent labels. [Attribution, original audio and annotation hashes](../results/live/board-b/short-study/references/live-corpus.json). Descript / Vaidya et al. annotations (CC BY 4.0); VoxPopuli / European Parliament source (CC0). Lexical items preserved and their consensus ends converted to 16 kHz samples. The OpenAI English normalizer yields **945 words** here. Never compare its denominator to Voxtral's different normalization. No audio files in this archive. The original desktop test-clean set was not opened.
- Take the median of the timed observations per clip and arm (two in the short study, four in the separate whisper.cpp comparison), then the ratio of corpus medians. Reduction = `1 − client/control`; speedup = `control/client`. Resample speakers together 10,000 times, seed 20250625. WER is pooled edits / words, counting each reference once, not averaging clip WERs. Clocks and thermal checks passed. Median observed SM and memory clocks in the file comparison with stock were 2415/12481 MHz and median temperature 46°C on both arms.

## Warm results

The headline file comparison is a secondary PRO evaluation, not the registered RTX 5090 primary test. Times in ms to final text inside each worker, excluding IPC. Each pair has its **own** processes and order. The first four rows are the OpenAI encoder with short mel padding, direct decoder. In the direct CT2 file arm the worker uses the common PyAV loader. Native faster-whisper receives the filename. Both PCM arms receive identical sample bytes. The secondary C++ comparison is described below.

| Boundary | Control | Client median | Control median | Reduction, 95% paired interval | Speedup | Client / control edits |
|---|---|---:|---:|---:|---:|---:|
| File | faster-whisper | 142.29 | 175.06 | **18.72% [16.32, 18.89]** | 1.230× | 58 / 59 |
| PCM | faster-whisper | 138.28 | 164.90 | 16.14% [13.97, 17.44] | 1.193× | 58 / 59 |
| File | direct CT2 | 143.25 | 170.31 | 15.88% [14.72, 20.06] | 1.189× | 58 / 59 |
| PCM | direct CT2 | 139.01 | 162.46 | 14.44% [13.33, 17.10] | 1.169× | 58 / 59 |
| File | whisper.cpp, Flash | 143.85 | 165.40 | 13.03% [9.12, 14.69] | 1.150× | 58 / **57** |
| PCM | whisper.cpp, Flash | 139.81 | 165.32 | 15.43% [12.25, 18.69] | 1.182× | 58 / **57** |

**File quality vs faster-whisper.** 6.14% WER vs 6.24%, difference −0.106 percentage points [−0.343, 0.000]. One clip differed after normalization; raw text formatting differed on all 27. The candidate had a lower median on every clip, but the 20% threshold was missed even at the top of the paired interval. File p95 across 27 clip medians: 225.96 vs 262.53 ms. Median real-time factors 0.00975 vs 0.01195. A p99 across 54 requests would be poorly supported and is not reported.

**Secondary C++ control.** [Trial evidence](../results/live/board-b/independent/evidence.json) · [first visit](../results/live/board-b/independent/0.jsonl) · [second visit](../results/live/board-b/independent/1.jsonl). 648 total requests, 432 timed, four pairs per speaker and scope. A GPU-backed C API driver enforces the same 88 + 2 masks, EOT precedence and 224 limit; native file reads must match the common PCM exactly. The 1.9.6 conversion matches the published F16 model checksum; internal arithmetic equivalence is **not** established. The [fastest of three working development settings](whisper-cpp.md#measured-pro-controls-2026-12-27-utc) used Flash, default cuBLAS and four CPU threads. Lower per-file latency on 27/27 but **worse observed WER**: 58/945 vs 57/945 (6.03%); change +0.106 pp [−0.793, +1.018]. This misses the strict no-increase rule. The first debug pilot hit a duplicated JSON field; the controller now compares echoed checksums before merging. That pilot saw no evaluation clips.

**Endpoint.** This is not causal Whisper. The endpoint adapter used accelerated prefix ingestion and paced trailing packets from the last human word end to EOF. Receipt means completion of device synchronization in the worker, not delivery to the parent process. The timer starts just before `finish()`; using the endpoint timestamp inside `finish()` gives the same rounded medians and interval. Median endpoint-to-receipt: 140.10 ms (short/OpenAI) vs 158.52 ms (CT2 encoder + same direct decoder), 11.62% [9.58, 13.91] lower. Median full speech-end-to-receipt 290.59 vs 308.03 ms, including median waits 131.94 and 132.68 ms. Medians of components need not sum to the median total.

**The hybrid and startup.** The hybrid beat direct CT2 by 3.56% on files and 4.40% on PCM in this sample, but was slower than the OpenAI encoder at the endpoint. It holds two model stacks. Median worker launch to first synchronized result on one debug file took about 10.48 s for short/OpenAI vs 3.29 s for faster-whisper; the hybrid took 12.89 s. These medians pool launches across worker pairs (6, 4 and 6 launches, respectively), not a paired cold trial. The process was cold, not the filesystem: the worker verified the file hash before inference. For a single cold request the stock worker has an important advantage. Keep the fast client resident.

## Costs inside the call

[All short-study rows](../results/live/board-b/short-study/accented.jsonl) · [paired timing, quality and profile tables](../results/live/board-b/short-study/accented.json) · [separate activity diagnostic](../results/live/board-b/release-activity/activity.json). The 2,072 short-study records include 972 timed requests, 972 warmups, 108 diagnostic passes and 20 cold calls. Independent reconstruction checked every edit count and interval. On the first instrumentation visit the median summed decoder spans were 109.61 ms, encoder 14.43, audio 3.53, prefill 8.18, filtering 0.18 and selection 1.39. Do not sum the nested cache setup or CPU wait again. These are per-clip medians, not an additive decomposition of the wall median. For one separate 3.1 s warm debug clip, recorded device activity union was 54.52 ms locally vs 67.50 ms for stock. Not a throughput or occupancy claim. [Partition tests](resident.md#decoder-partition-control-b-only) show no basis for crediting the entire package lead to cross-layer fusion.

The separately [installed](../results/live/board-b/short-install/client.json) candidate tarball SHA-256 was `6d3691255a80117c6d4f3e972e2370ab78530f10a5949903af1dd98d042f3f20`. Setup through completed user-level file/PCM/endpoint checks from a separate directory with verified caches: 31.73 s; model init 9.10 s, first file 598 ms. This binary is a rebuild, not the benchmark binary.

## Recheck and reproduce

```bash
# On CPU, in this checkout, with scripts/setup.sh cpu completed:
scripts/client-study.sh check results/live/board-b/short-study
PYTHONPATH=python:. .venv/bin/python -m tools.verify_heldout
python3 -B scripts/check-live.py
```

The [CPU verifier](../tools/verify_heldout.py) runs the original short-study checks and validates the separate whisper.cpp archive, worker configurations, request order and scores. It uses the recorded normalized text; it does not rerun normalization or inference, or authenticate the hardware.

The [full study instructions](client-study.md) require the actual deployment stack, a new output directory, both frozen builds and signed-off **new** speakers before any new evaluation. This cohort is already exposed. Use `WMK_CLIENT_PLAN=short` only for the selected PRO study. Use the raw control settings for the desktop start. The [secondary driver](../bench/cpp_speakers.py) needs `--debug /absolute/prior-client --work /absolute/verified-ggml-build --out /new/path` and either `--smoke` or `--registered /absolute/completed-pro-accented` with its validated freeze. It never replaces a failed primary comparison.
