# Resident Whisper: what to measure next

**Historical** RTX PRO 6000 results below are from the original wrapper, not the new API. [Ordered PRO app and decoder-control checks](resident.md) are now measured on public development clips. The portable RTX 5090 study is **unverified**. No file, endpoint or kernel win follows from the phase breakdown.

## Replay the published evidence on CPU

For the [27-speaker PRO application results](whisper-release.md), run the following after CPU setup. The [verifier](../tools/verify_heldout.py) runs the original short-study source and score checks, then checks the separate whisper.cpp archive, worker configurations, schedule and scores. It reads recorded normalized strings, not audio, and does not verify the physical hardware.

```sh
PYTHONPATH=python:. .venv/bin/python -m tools.verify_heldout
```

For the historical wrapper study:

```sh
scripts/setup.sh cpu                  # separate checkout, if not already set up
scripts/client-study.sh history
.venv/bin/python -m pytest -q tests/cpu/test_client*.py
```

`history` recomputes [the derivation](../results/client-history.json) from all five optimized `pro-*` directories, the two CT2 bridge records and locked manifests. It checks the original sample gates and input SHA-256s without opening audio or rewriting anything. To inspect a fresh copy: `source scripts/env.sh; "$PYTHON" -m bench.client_history --out /tmp/new-history.json` (must not exist).

**Full arm, 32 dev-clean speakers, one instrumented warmup each.** Median per-clip CUDA stream-event sums, milliseconds. Sum repeated events within each clip first; the last column takes the median of the per-clip sums, **not** the sum of column medians.

| Holdout repeat | Audio | Encoder | Prefill | Cached decoder | Filter | Select | Top-level spans |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9.243 | 14.119 | 8.184 | 69.142 | 0.118 | 0.832 | 101.259 |
| 1 | 9.045 | 14.208 | 8.189 | 69.245 | 0.124 | 0.866 | 105.430 |

`cache_setup` is inside prefill and `stop_wait` inside select. Do not add them again, add host time to stream time, or call event spans GPU activity. Host select alone was 72.483/72.618 ms: it waits for preceding work. Instrumentation can change these spans. In the **separate** 320 timed full requests, all selected EOT, none reached the length stop, maximum 77 decisions. Stock returned at most 76 IDs; these APIs do not expose a terminal decision. These files cannot establish behavior at the cap. The historical [isolated check](ct2.md) was 102.11 vs 126.47 ms (+19.26%), not the co-loaded +46.30% and not a desktop result.

## Run on one already authorized, otherwise idle Linux GPU

Start from the [pinned environment](reproduction.md), an absolute `WMK_DATA`, a clean frozen checkout and a fresh absolute `WMK_RUN`. Keep `WMK_PRESET` exported through build **and** measurement. Never reuse output directories. Baseline setup for the desktop:

```sh
export WMK_ROLE=release WMK_PRESET=portable WMK_DATA="$PWD/.data" WMK_RUN="$PWD/.runs/desktop-01"
scripts/setup.sh gpu
scripts/build.sh
scripts/run.sh session-a
scripts/run.sh session-b
scripts/client-study.sh debug "$WMK_RUN/client-debug"     # optional short check, debug speakers only
scripts/client-study.sh profile "$WMK_RUN/client-profile" # separate Nsight run, debug files only
# Freeze all choices before either desktop evaluation. No tuning or edits between them.
scripts/client-study.sh evaluate "$WMK_RUN/clients"       # repeats debug gates, then all 32 test-clean speakers
scripts/client-study.sh check "$WMK_RUN/clients"          # offline, same source, CPU deps only
scripts/client-study.sh check-profile "$WMK_RUN/client-profile"
```

The original desktop command `scripts/run.sh final` remains a **different**, co-loaded experiment with its own frozen order. Session A provisions files; the isolated study does not open any test waveforms until hardware, correctness, traces, termination tests, CT2 controls and debug calls pass. It requires the exact loaded plan, revision and extension digest, the full sanitizer logs and original `traces/{positive,negative,full,layerwise,reference}.{json,sqlite,nsys-rep}`. It re-parses the raw exports. Retain the qualification directory, build, client output and any failure logs together. `check` replays the recorded normalized strings and verifies hashes, schedule, outputs and scores; it does not re-run CUDA or authenticate the origin of the bytes.

**PRO development hardware is explicit and cannot open test-clean.** Use a new directory and `WMK_ROLE=development WMK_PRESET=ordered`. `scripts/pro-study.sh qualify` is the existing development qualification path, not its `pilot` stage. Then:

```sh
scripts/client-study.sh pro-debug "$WMK_RUN/client-pro"
scripts/client-study.sh check "$WMK_RUN/client-pro"
scripts/client-study.sh pro-profile "$WMK_RUN/client-profile"  # optional, not a speed result
```

### Optional protected PRO evaluation, never tuning

The published cohort is already exposed. The commands below document the original procedure, not a fresh holdout. A new evaluation requires newly approved speakers and a new freeze.

Only after **both** engines and all policy choices are frozen. This secondary study uses all 27 distinct [AlignBench VoxPopuli](https://huggingface.co/datasets/descript/alignbench/tree/acd5f1fda6ae5e5da29bf23bba474a0899d6ffb2) accented English speakers, 409.22875 s. No AMI, LibriSpeech or desktop rows enter that estimate. These are also protected Voxtral evaluation speakers. If either project is still tuning, **stop at `pro-debug`**. No cross-project install or model imports. Supply the exact sibling export on the same machine:

```sh
# VOX_ROOT points to the separately qualified, frozen Voxtral checkout.
export WMK_PRO_DEBUG="$WMK_RUN/client-pro" WMK_VOX_DOCTOR="$WMK_RUN/vox-doctor.json"
export WMK_ACCENTED_MANIFEST="$VOX_ROOT/manifests/live-corpus.json" WMK_ACCENTED="$HOME/.cache/vox-live-v1"
# In Voxtral's own configured environment (VOX_DATA, VOX_ROLE=development and vector flags):
(cd "$VOX_ROOT" && scripts/doctor.sh --role development) > "$WMK_VOX_DOCTOR"
(cd "$VOX_ROOT" && python3 -B -m bench.live_corpus --prepare "$WMK_ACCENTED" --group accented)
# Inspect the exact binary_sha256 in client-pro/qualification.json (live) and vox-doctor.json.
# Replace both placeholders manually to acknowledge no further tuning on these speakers.
export WMK_FREEZE_ACK='NO_TUNING:<full Whisper binary SHA-256>:<full Voxtral binary SHA-256>'
scripts/client-study.sh pro-accented "$WMK_RUN/client-accented"
scripts/client-study.sh check "$WMK_RUN/client-accented"
```

The command checks the completed PRO debug run, revalidates both extension files, model identities and the explicit acknowledgment, and creates `freeze.json` **before** accessing protected pairs. It verifies WAVs, float32 PCM and alignment sidecars against the locked export; output includes small references for offline auditing, not audio. Descript/Vaidya et al., *FuseAlign*, AlignBench annotations [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), original words joined with spaces; [per-clip credits](https://huggingface.co/datasets/descript/alignbench/blob/acd5f1fda6ae5e5da29bf23bba474a0899d6ffb2/attribution.csv). VoxPopuli audio, Wang et al./Meta AI [CC0](https://creativecommons.org/publicdomain/zero/1.0/), © European Union, 2009–2020, source European Parliament.

## Boundaries and decision rules

- [New plan](../manifests/client-study.json): FP16 large-v3, greedy English, batch one, no VAD, beam search, fallback, timestamps or conditioning. Fixed prompt and masks; WMK enforces a ceiling of 224 decisions. [Pinned CT2 behavior](baselines.md): stock `max_new_tokens=None`, direct `max_length=448`. Both allow 224 selections with this prompt; setting `max_new_tokens=224` would allow only 114. Log returned IDs verbatim. Never invent external stops. The CUDA debug gate separately forces length and EOT at decision 224 through each encoder.
- Desktop primary: `wmk-openai` vs stock faster-whisper, native **file** through final text. Also test `wmk-ct2` and direct CT2 against the opposite family in paired blocks. Each worker loads its own resident client. PCM is freshly decoded outside the timer, matched by digest and checked for mutation. Files reopen inside the timer; direct CT2 has **no native file API**, so its file row includes `wmk.audio.load_pcm` plus its own feature extraction and generation. The debug `bench.ct2_bridge` check separately preserves the shared CUDA features, zero-copy/lifetime and mutation checks. OpenAI is the debug oracle. Neither whisper.cpp CUDA F16 nor NVIDIA DIN Deploy is part of this protocol. A [separate PRO comparison](whisper-release.md#warm-results) tested whisper.cpp only; no strongest-baseline claim.
- Time the public `transcribe_result` / `transcribe_file_result` calls, not a direct decoder loop. Check the string APIs separately. Time through generator exhaustion, detokenization and device-wide synchronization; exclude IPC, logging, normalization and pre-request synchronization. Startup separates worker creation to first debug result, initialization, actual checksum scans and first inference. No OS cache flush; file SHA verification warms the cache. WMK uses a direct kernel, no graph capture. Dual residency uses both checkpoints. NVML deltas are device samples, not peaks; torch peaks exclude CT2 allocations.
- Endpoint: compare both WMK clients, 320-sample chunks and explicit `finish()` at EOF. No rolling preview. Without alignment the acoustic end is **unknown**, not EOF. The accented diagnostic accelerates only the prefix, then paces every remaining packet from the consensus last-word marker, measuring actual wait to EOF and synchronized receipt inside the worker, excluding IPC. The call timer starts immediately before `finish()`; the endpoint timestamp is taken inside it. This is a trailing-interval replay, not a microphone session, VAD or causal streaming. Raw marker, endpoint, final and receipt times stay separate.
- Two workers resident at once, one request in flight. Seeded pair, launch and clip order. Counterbalance timed arm order, not necessarily process launch order: alternate AB/BA including the warmup and complement in fresh processes. Each measured speaker/contrast balances self and other predecessors exactly. Per clip and arm: one warmup then five timed calls × two fresh runs for desktop; one timed call × two runs for protected PRO (separate whisper.cpp crossover: two timed calls × two runs); one timed call on each of two debug clips for smoke only. The new diagnostic profiles are **after** timing, `file_read` separate from PCM frontend; CT2 encoder spans bracket its API, not its internal stream. `profile` uses a single different capture per worker and unions overlapping kernel, copy and memset intervals. Never mix profiled latency with the uninstrumented table or substitute this for the one-kernel proof.
- Median per speaker first, then median over speakers; reduction `1 − A/B`, speedup `B/A`. Linear p95 of clip medians and descriptive p99 of pooled requests only at ≥20/100 observations. WER counts each transcript once, OpenAI English normalization on both sides, JiWER word edits divided by total reference words. Paired speaker percentile bootstrap, 10,000 draws (seed 20250625), recomputing median ratios and corpus denominators. Exact text, IDs and available stops must remain stable across repeats and input boundaries. `*.jsonl` includes cold, warmup, timed and profile rows; `*.json` includes paired speaker rows, WER, confidence intervals, RTF, phases and telemetry. `*.md` is the compact table.
- Conservative desktop criterion: 95% lower latency reduction ≥20%, upper WER change ≤0 percentage points, no observed truncation, matched median clocks (SM within 5%, memory 1%) and temperature (5 °C). No adjustment or ranking claims across secondary contrasts. Fail on the first invalid call, wrong process count, device sample over 30 GiB or timeout (180 s startup, 60 s request); inspect `evidence.json` and raw rows, never skip a failure or pool retries. `COMPLETE` means collected, not won.

Allow for 5,760 timed desktop requests or 972 timed protected PRO requests, plus warmups, diagnostics and fresh loads, on top of the [base resource requirements](reproduction.md). Use debug to estimate actual wall time and disk before scaling. No command provisions hardware.


## Opt-in development application selection

Keep `WMK_ROLE=development WMK_PRESET=ordered`. No graph is counted as a direct decoder step. The frozen direct `full` proof is required independently, including all original replay, stop, packaging and launch guards. `scripts/profile-controls.sh all` and `encoder` exercise the advancing-node and encoder controls; `bench.graph_front` checks graph prefill/KV parity before the client timing screen. Only the two registered debugging speakers may be used to select options.

```bash
source scripts/env.sh
D="$WMK_RUN/choices"; mkdir "$D"
for decoder in full graph32; do
    "$PYTHON" -m bench.graph_front "$D/$decoder-pilot.json" --pairs 1 --decoder "$decoder"
done
"$PYTHON" -m pytest -q tests/gpu/test_endpoint_cuda.py
"$PYTHON" -m bench.front_comparison --out "$D/pilot" --pilot
"$PYTHON" -m bench.front_comparison --out "$D/screen"
"$PYTHON" -m bench.front_comparison --check "$D/screen"
export WMK_CLIENT_PLAN=$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["selected"])' "$D/screen/summary.json")
scripts/client-study.sh pro-debug "$WMK_RUN/chosen-debug"
scripts/client-study.sh check "$WMK_RUN/chosen-debug"
```

`plain` is the original eager frontend and full decoder. `prefill` captures the fixed encoder and four-token prefill, retaining the direct decoder. `all-graphs` also replays the 32-layer graph corresponding to the exact absolute position. Each trial compares two separate, persistent processes, including API validation, staging, selection and detokenization. Warmup is separate. First try `prefill` vs `plain`, then `all-graphs` vs the retained option. At each step, promotion requires ≥1% lower median file latency, positive lower bound in a 10,000-draw paired timing-block resample, no individual clip median more than 1% slower, no PCM median regression and identical debug decisions, text and stop reasons. Twelve paired blocks of both speakers and both input boundaries are recorded per comparison. These are not population intervals. `WMK_CLIENT_PLAN` is only a study switch; the public Python API takes explicit parameters. CT2 keeps its original view-based frontend in every arm. The desktop protocol refuses the development-only override. Protected evaluation verifies the same schedule as the successful debug preflight.
