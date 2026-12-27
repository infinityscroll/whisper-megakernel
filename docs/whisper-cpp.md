# whisper.cpp large-v3 F16: independent PRO debug control

This tests a **raw-logit driver**, not `whisper_full`, the stock CLI, a serving integration or a 5090 release arm. It runs one resident [whisper.cpp v1.9.6](https://github.com/ggml-org/whisper.cpp/tree/96ec4d9823e9d0211944172da35f9f29134af990) context and the resident `wmk-openai` client in **separate processes** on a single RTX PRO 6000 Blackwell Server Edition. Only the two [LibriSpeech dev-clean debug clips](../manifests/audio.json) are allowed. No edits to the [frozen client study](../manifests/client-study.json).

**F16 describes storage, not arithmetic parity.** The [native frontend](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/src/whisper.cpp#L3234-L3312) computes log-mels on padded samples and supplies [F32 mels](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/src/whisper.cpp#L2042); [WMK](../python/wmk/inference.py) trims to content then pads in mel space. ggml's [F16 cuBLAS path](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/ggml/src/ggml-cuda/ggml-cuda.cu#L1816-L1826) can use `CUBLAS_COMPUTE_16F`. [Forcing `f32`](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/ggml/src/ggml-cuda/ggml-cuda.cu#L2044-L2082) can change operand types and is not a global accumulation switch. All outputs set `math_qualified=false`. Even equal text is **not** a matched precision, full-score or quality result.

## Run on an already authorized Linux host

Start in a **full checkout** including `integrations/whisper_cpp/`, not a client-only bundle. Use the [pinned Linux GPU environment](reproduction.md), `scripts/setup.sh gpu` and an already qualified ordered PRO build. Allow roughly 10 GiB extra scratch and 24 GiB free host RAM (estimates). Set `WMK_DATA` to an absolute cache directory containing `models/large-v3.pt`, `audio/174-84280-0009.flac` and `audio/1673-143396-0006.flac`. Neither command fetches a checkpoint or audio.

```bash
export WMK_ROLE=development WMK_PRESET=ordered WMK_DATA="${WMK_DATA:?set the verified cache path}"
source scripts/env.sh
D=$(mktemp -d); echo "$D"
"$PYTHON" -m integrations.whisper_cpp.prepare "$D/work" --jobs 4 2>&1 | tee "$D/build.log"
"$PYTHON" -m integrations.whisper_cpp.run "$D/work" "$D/smoke" --smoke
# Inspect smoke/debug.jsonl, evidence.json and whisper.cpp.log before continuing.
"$PYTHON" -m integrations.whisper_cpp.run "$D/work" "$D/fa"
"$PYTHON" -m integrations.whisper_cpp.run "$D/work" "$D/no-fa" --no-flash
```

[Preparation](../integrations/whisper_cpp/prepare.py) verifies the [original OpenAI checkpoint](../manifests/models.json) before deserialization. It fetches and hashes the [pinned](../manifests/competitors.json) MIT source archive, OpenAI mel filters and multilingual vocabulary. It runs `convert-pt-to-ggml.py` with exactly three arguments, checks the header, mel values, all token ranks and each tensor's name, shape, type and bytes against the checkpoint, then names the local artifact `ggml-large-v3-f16.bin`. The digest comparison to the published GGML file is recorded separately; no substitute is downloaded. [CMake](../integrations/whisper_cpp/CMakeLists.txt) builds Release with CUDA, F16 K/V FlashAttention available and architectures `120` (upstream rewrites to `120a`). Graphs are off. Keep `build.log`, `work/build.json`, `work/build/compile_commands.json`, `work/conversion.log` and the worker binary for auditing; do not publish weights.

Use fresh output directories. `--smoke` exercises only the native worker on the short clip, both boundaries, without scoring. The [paired runner](../integrations/whisper_cpp/run.py) uses four native CPU threads by default. For separate sensitivities pass `--threads 1` or `--cublas f32` to `run`. For a separate graph-capable build pass `--graphs` to `prepare` with a **new work directory**. Check actual replay and kernel arithmetic in a separate trace, never infer either from setup flags. Stop on errors or mismatched inputs; inspect the logs rather than relabeling a fallback.

## What the records mean

- `pcm`: the controller verifies the original FLAC and pins the exact PyAV 15.1.0 mono 16 kHz float32 bytes. The native worker reads each `.f32le` once before timing. WMK verifies the same PCM before starting its clock. `file`: each worker reopens the FLAC **inside** the clock. The [native driver](../integrations/whisper_cpp/driver.cpp) uses the pinned CLI's `read_audio_data` (miniaudio, no FFmpeg fallback), then checks the decoded buffer against the shared PCM after timing.
- Both Linux workers use `CLOCK_MONOTONIC`. Both scopes charge input checks, mel, encode, prefill, cached steps, selection, stop, detokenization and device synchronization. Native `ids_end_ns` marks the final ID on host, not the end of the full interval. `latency_ms` ends at native text completion plus sync; IPC, JSON, validation and normalization are outside. Initialization and model digest scans are separate. CUDA backend and >3,000 MB of CUDA weight placement must be logged; this does not prove every operation ran on GPU.
- [Greedy](../integrations/whisper_cpp/greedy.hpp) reads the last raw row only. Prompt `[50258,50259,50360,50364]` at `n_past=0` resets sequence 0; advancing single-token calls start at 4. Only the [88 permanent masks and first-only blank/EOT](../manifests/tokens.json) apply. No prior text, VAD, timestamp decoding, speech veto or fallback. EOT 50257 takes precedence at decision 224; no further step. `output.selected_ids` includes actual EOT when selected; `output.output_ids` omits it. Native `text` preserves whitespace. Special selections are retained and rejected, not silently masked.
- `debug.jsonl` contains one warmup and five timed pairs per clip and scope, seeded alternating order balanced across the two speakers. `evidence.json` records provenance, worker metadata, failure or completion, sampled clocks/VRAM, per-clip and aggregate medians, normalized WER and disagreements. `COMPLETE` is coverage, not eligibility. There is no confidence interval or release gate for these two speakers.

## Local evidence

`.venv/bin/python -m pytest -q tests/cpu/test_whisper_cpp.py` needs no CUDA, network or weights (the native loop test needs a C++17 compiler). CPU checks included both cap outcomes, stale/incorrect prompt rows, suppression, nonfinite logits, conversion corruption and schedule integrity. Separately, the pinned miniaudio reader and PyAV produced identical float32 SHA-256 values for both public clips (49,600 and 254,720 samples); the actual converter passed a three-tensor synthetic fixture. Host-driver syntax and mock logits are not a real model run. Linux linking, full conversion, CUDA placement, numerical equivalence and latency require the commands above.

## Measured PRO controls, 2026-12-27 UTC

[Conversion](../results/live/board-b/whisper-cpp/build.json) verified 515 F16 and 744 F32 tensors. The GGML binary SHA-256 `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2` matches the published large-v3 file. C++ worker SHA-256 `20eb645486f6756c5a1cdec9dcce220b34a26d75aacd1a83e11edc3c4bf6dec5`. The [independent smoke](../results/live/board-b/whisper-cpp/smoke/) preceded these measurements on one RTX PRO 6000 Blackwell Server Edition, board B. Four host threads for the C++ worker. Batch one, two public debug speakers, five timing pairs per file and scope, no population interval.

| C++ configuration | Identical PCM medians: WMK / C++, ms | File medians: WMK / C++, ms |
|---|---:|---:|
| [Flash, default cuBLAS](../results/live/board-b/whisper-cpp/w-fa/) | 122.93 / 140.99 | 124.72 / 142.29 |
| [Flash off](../results/live/board-b/whisper-cpp/w-no-fa/) | 123.70 / 180.81 | 125.83 / 178.13 |
| [Flash, FP32 cuBLAS requested](../results/live/board-b/whisper-cpp/w-f32/) | 124.10 / 185.89 | 125.01 / 184.74 |

**whisper.cpp had fewer normalized word errors: 1/59 vs 2/59** for each configuration. The decoded IDs differed on one of the two recordings. Stop reasons were the same. No matched-quality win for WMK from this test. The C++ implementation's internal arithmetic is not qualified as equal to the ordered FP16 path. Cold starts, all measured requests and flags are in the linked folders; the graph option on the external build was off, not assumed replayed.
