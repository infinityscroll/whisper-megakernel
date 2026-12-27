# Completed speech: a resident Whisper large-v3 client

[Later evaluation on 27 held-out development speakers and the selected application default](whisper-release.md). The measurements below describe the earlier two-speaker diagnosis, not the final cohort.

**This is endpointed transcription, not a causal streaming decoder.** Buffer one utterance of 1–480,000 mono float32 samples at 16 kHz. A caller-supplied endpoint triggers a single transcription. Split longer recordings explicitly, or handle the error. There is no rolling preview or invisible repeated inference.

## Try a real recording

For an **installed archive**, use the [outside-checkout commands](install.md#run-the-selected-application). The following commands start at the **full checkout root** in the pinned image. Example for a development RTX PRO 6000 Blackwell Server Edition, not desktop qualification:

```bash
set -euo pipefail
export WMK_DATA=/absolute/path/to/wmk-cache WMK_ROLE=development WMK_PRESET=ordered
scripts/setup.sh gpu && scripts/build.sh
scripts/dist-python.sh -m wmk.models
scripts/dist-python.sh scripts/dist-debug.py --both-debug
scripts/doctor.sh --role development --build-only
# Before using short on a different CPU or math stack, require PASS (346 arrays; new output path).
scripts/dist-python.sh -m bench.short_mel "$PWD/short-mel.json"
scripts/dist-python.sh examples/live_endpoint.py --encoder openai --chunk-samples 317
scripts/dist-python.sh examples/live_endpoint.py --encoder faster-whisper --chunk-samples 317
```

**On a desktop GeForce RTX 5090**, start in a fresh directory with `WMK_ROLE=release WMK_PRESET=portable`, not the build script's ordered default. The portable control requests one CTA per detected SM and still checks cooperative capacity. See [install](install.md) for the driver and full verification. No desktop pass is implied by a working development GPU.

Use `scripts/dist-python.sh` to run the worker. `load()` chooses short for ordered PRO with OpenAI; it checks the build but does not run the [CPU gate](install.md#check-the-short-frontend-on-this-cpu). If unchecked or failed, explicitly request `load(frontend="eager")` or `--frontend eager`. The low-level `Transcriber()` still defaults to eager.

```python
from whisper_megakernel import load, EndpointSession

engine = load(encoder="openai")               # resident; create once
text = engine.transcribe_file("utterance.flac")     # offline string API
report = engine.transcribe_result(pcm, sample_rate=16000)
print(report.text, report.stop_reason, report.decisions, report.truncated,
      report.backend, report.frontend, report.mode, report.timings_ms)

turn = EndpointSession(engine)
for chunk in utterance:
    turn.accept_audio(chunk, sample_rate=16000)
final = turn.finish(speech_end_ns=last_speech_ns)   # same host monotonic clock
print(final.result.text, final.endpoint_wait_ms, final.speech_end_to_final_ms)
turn.reset()                                       # or close() when done
```

`pcm`, `utterance` and `last_speech_ns` come from the caller. Use [the runnable example](../examples/live_endpoint.py) for pacing and [`finish_on_pause`](endpoint.md) for an explicitly marked pause. The `--recorded` option only plays back an old fixture. `--encoder faster-whisper` means CTranslate2 supplies the encoder and **this project's decoder** generates the text. It is not stock faster-whisper, a patched CT2 binary or a lower-memory configuration. A checked zero-copy `StorageView` stays live through the last scalar stop check. `profile=True` enables additional diagnostic spans; do not use them as benchmark timings.

The original multilingual large-v3 checkpoint, English transcription prompt, suppression and FP16 rounding are unchanged. `decisions` includes EOT; `steps = decisions − 1`. A capped final token is not fed back. The structured interface distinguishes natural EOT, EOT at decision 224 and forced length. The string API warns on a length stop. This is one direct cooperative launch per **cached step** in `full` mode, not per file. Selection, frontend, encoder, prefill and host synchronization are separately charged.

## Development results · 2026-12-27 UTC

One physical NVIDIA RTX PRO 6000 Blackwell Server Edition per comparison, driver 620.70.10, CUDA 13.2.2, torch 2.15.0+cu132, large-v3 FP16 batch one. A GPU pause and reallocation separated boards A and B; no pooled timings. See [A checksums](../results/live/board-a/index.json) and [B checksums](../results/live/board-b/index.json) for each retained record. The old [32-speaker measurements](pro-pilot.md) remain historical and are not these clients' benchmark.

**First applications.** On A, the [OpenAI](../results/live/board-a/application/openai.jsonl) and [CT2](../results/live/board-a/application/faster-whisper.jsonl) endpoints returned “We never planned to meet, and when we met...” in 12 decisions with EOT and 11 cached launches. Cold speech-marker to client receipt was 8556.45 ms (351.00 wait + 8205.45 after endpoint) and 1656.75 ms (350.19 + 1306.56). These are separate cold processes, not a warm speed comparison. The marker in the 3.10 s public FLAC is a reproducible RMS estimate, not human annotation. The [CUDA termination tests](../tests/gpu/test_endpoint_cuda.py) also forced both outcomes at 224 without an extra step. The initially tested encoders used the eager frontend.

**Independent install on A.** At `e84ed34b8afd56d342e7c6203706c6989ce9c933`, archive SHA-256 `39460481f2bbaeafa97f8b516a22ec68587121834fa239acdd197dd346ddde86`, a new Linux environment and build ran from a separate caller directory. [Setup through first file check](../results/live/board-a/install/whisper-times.txt) was 29.96 s with caches already provisioned. Doctor entry to first text (includes verification and load) was [10.42 s OpenAI](../results/live/board-a/install/whisper-openai.json) and [12.79 s hybrid](../results/live/board-a/install/whisper-faster-whisper.json). Sampled device peaks 9.85 and 12.88 GiB respectively. File, PCM and endpoint agreed. These receipts cover this archive, not later graph options.

**Warm controls.** Separate long-lived worker processes; both debug utterances only. Every timed path consumed the full result and synchronized. No population intervals or release decision from two speakers. Times in ms; each pair has its own warmups, process launches and order. Both sides had 2 normalized edits / 59 words in all pairs. The endpoint row measures endpoint-to-final, not the 350 ms wait of the example above.

| Boundary | Candidate vs comparator | A medians | B medians |
|---|---|---:|---:|
| Native files | OpenAI encoder + full vs stock faster-whisper | 125.95 / 155.36 (−18.93%) | 125.32 / 157.05 (−20.20%) |
| Identical PCM | Same | 124.65 / 143.57 (−13.18%) | 127.66 / 146.61 (−12.92%) |
| Native files | OpenAI encoder + full vs direct CT2 | 125.88 / 144.30 | 125.36 / 153.00 |
| Identical PCM | Same | 124.03 / 148.97 | 124.39 / 149.28 |
| Native files | Hybrid vs direct CT2 | 138.96 / 144.60 | 137.30 / 145.61 |
| Identical PCM | Same | 137.32 / 142.59 | 140.40 / 147.20 |
| Endpoint | OpenAI encoder + full vs hybrid | 124.85 / 137.55 | 123.87 / 135.85 |

All pairs, raw passes, telemetry, cold timings and same-feature experiments: [A](../results/live/board-a/qualification/client-pro/) and [B](../results/live/board-b/client-pro/). Reduction is `1 − candidate / baseline`. Different devices fall on opposite sides of 20% here. **The frozen 5090 criterion remains unverified.** [A's separate GPU activity](../results/live/board-a/qualification/client-profile/activity.json) and [instrumented historical warmups](../results/client-history.json) are not added to unprofiled wall time. In the A client diagnostic, per-clip median summed decoder spans were about 91.65 ms, encoder 15.09 ms, audio 8.05 ms, prefill 8.40 ms for the two debug clips. Host `stop_wait` includes earlier GPU work; `cache_setup` is inside prefill.

### Decoder partition control, B only

[320 balanced samples](../results/live/board-b/schedule-controls/measure.json) using the ordered build `e1b27e0e566a62b5f32f1faf27dff11b12d70ab7`, binary `93fc3a0487e146353a0af7b5d0988487b67efa480b890b07bb293b9ad3a0806e`. Real own-cache decode incl. selection, **excluding** preprocessing and prefill, milliseconds per chain. Eight observations per arm per row. Paired fixed-state CUDA events are separate in the JSON.

| Debug file | 1 direct | 4 × 8 layers | 32 direct | 32-node graph |
|---|---:|---:|---:|---:|
| 174-84280-0009 | 33.936 | 33.913 | 33.617 | 32.949 |
| 1673-143396-0006 | 157.098 | 156.968 | 155.838 | 152.660 |

The graph beat the direct kernel by 2.91% and 2.83% respectively here. Full cross-layer fusion is **not** the reason for the package lead. [Full](../results/live/board-b/trace-full.json) had 11 physical decoder kernels, [grouped](../results/live/board-b/schedule-controls/group8.audit.json) 44, and [captured](../results/live/board-b/schedule-controls/graph32.audit.json) **352** from 11 position-specific graph launches. Filtering, argmax and D2H are explicitly outside these counts. Earlier on A the control parser rejected `cuKernelGetName` and Nsight Compute prepended its own library path. The reader now validates that the lookup is metadata, never a launch owner; the profiler re-enters the configured Python launcher. No original proof or library gate was bypassed.

| Position on 1673 | Continuation | DRAM read, GB | % sustained DRAM peak | Barrier stall share |
|---|---|---:|---:|---:|
| 4 | natural | 1.850 | 38.57 | 59.79% |
| 32 | natural | 1.854 | 38.66 | 59.69% |
| 128 | forced | 1.871 | 38.73 | 59.57% |
| 447 | forced | 1.922 | 37.97 | 59.51% |

[Nsight Compute counters and raw hashes](../results/live/board-b/schedule-controls/counters.json). Hardware GB are decimal. Stall percentages per active warp are not removable time. No measured counter runtime enters the latency table.

## Host validation

[Real GPU receipts](../results/live/board-b/hosts/) and [pin and output hashes](../results/live/board-b/host-index.json), board B. RealtimeSTT’s proposed completed-utterance engine and the UltraEval registry subprocess matched on both public development clips. The UltraEval worker handled FLAC/WAV/FLAC twice, input PCM hashes agreed, and its English WER was 2/59 (3.39%). The single-clip SpeechRecognition plugin matched the file API with **both** encoders. Separate model loads, no microphone or end-user adoption claim. See [reproduction](host-integrations.md).

## Reproduction and support

From a full checkout with the verified cache above, on an already authorized development card. Use a new `WMK_RUN`. Keep the [desktop study separate](client-study.md).

```bash
export WMK_RUN="$PWD/.runs/new-pro"
scripts/pro-study.sh qualify
scripts/client-study.sh pro-debug "$WMK_RUN/client-pro"
scripts/client-study.sh check "$WMK_RUN/client-pro"
scripts/client-study.sh pro-profile "$WMK_RUN/client-profile"
scripts/profile-controls.sh all
scripts/profile-controls.sh counters
scripts/profile-controls.sh encoder
```

Alternatives are opt-in. `Transcriber(frontend='graph')` keeps the direct decoder; `Transcriber(frontend='graph', decoder='graph32')` uses one real 32-node executable per legal cached position. Both capture encoder and prefill separately. The table above is the diagnostic, not application timing. At `70edf329d8494c40c520cce433760f876e963a3c`, [the two frontend pilots](../results/live/board-b/front-pilot/) reproduced the eager features, raw prompt logits, every prompt and packed cross K/V, IDs, text and stops on A–B–A input. Both graph application paths [passed the CUDA endpoint tests](../results/live/board-b/front-pilot/test-front.log) including forced cap and EOT. Other compilers were active and there was one timing pair; those pilot timings are **not used** for performance. `graph_info` reports construction costs, node counts and replays. Graph options reject the CT2 encoder; the original CT2 view path remains separate. [Schedules](schedule-controls.md) · [Endpoint contract](endpoint.md) · [Other implementations](competitors.md) · [whisper.cpp F16 driver](whisper-cpp.md) · [Shared SpeechRecognition plug-in and host adapters](host-integrations.md).

## What we changed after the initial two-clip profiles

**Balance is not speed.** At p=32 on B, the source assignment in the [counter report](../results/live/board-b/schedule-controls/p32.json) gives 76 CTAs twice as many MLP-up rows as the other 488. A [trial](../results/live/board-b/mlp/order-v-even.json) distributed whole warps evenly using the runtime grid. It matched the retained kernel's bits at eight debug states and dropped register count from 70 to 67, but its median state time increased 1.81% and 1.85% in paired rounds. Rejected. A separate CTA-0 clock diagnostic, not the timing build, estimated shares of 16.91% weighted cross values, 11.33% cross scores, 11.88% MLP up/GELU, 15.08% MLP down and 2.73% vocabulary at p=32. They include local waits; they do not measure uniformly removable time or per-SM utilization.

**A faster isolated decoder did not clear the application rule.** [Separate workers, 192 timed calls](../results/live/board-b/graphs/), `70edf32` with the `e521f4b` driver. Encoder + prefill replay changed native-file latency from 124.94 to 125.68 ms (0.59% slower). Adding 32-node position graphs instead changed 124.48 to 123.35 ms (0.90% faster, paired timing-block interval 0.47–1.15%). Neither achieved the predeclared 1% point reduction, so the direct ordered decoder remained the reference. These are development timing blocks on two utterances, not independent speakers.

For an independent F16 policy check see [whisper.cpp](whisper-cpp.md#measured-pro-controls-2026-12-27-utc). The C++ worker was slower but made one fewer word error in these debug clips. Desktop qualification and comparative quality require separate data.

## The shortest tested mel extension that passed

We tried a simpler way to reduce the initial 8–11 ms audio phase. The reference computes the entire 30 s extension of silence in the STFT. It keeps only `n // 160` log-mel frames and zero-pads that segment in **mel** space. The remaining acoustic frames matter only through the global maximum used to clip the log dynamic range. A shorter zero extension can therefore avoid work if it covers *every* frame touching the input, preserves the reflective boundaries and includes a fully silent frame.

The first four-hop trial was **rejected**. On this Linux host a final impulse in 160 samples changed four retained FP32 values even though all FP16 values matched. [Stage probe](../results/live/board-b/frontend/four-hop-stages.txt): the FFT and magnitudes agreed, then the narrow mel matrix multiply changed 91 bins across the inspected frames. On a Mac CPU the same candidate had passed; a local result is not portable validation.

The [next trial](../python/wmk/short_mel.py) used **56 extra hops = 8,960 samples**, keeping the original extension's `3000 % 64` width residue. No change to the output padding, casts, dynamic range, model, decoding or stop policy. [346/346 FP32 and FP16 arrays](../results/live/board-b/frontend/retained-56-hop.json) were bit-identical to the pinned frontend: two speech recordings, endpoint impulses, silence and noise at all hop remainders. That tests more than the common PCM demo; it is not a universal numerical proof for other CPUs or math libraries.

[Isolated pair](../results/live/board-b/frontend/screen/summary.json), one RTX PRO 6000 Blackwell Server Edition, `70f30488af60a521416114e481a340dfc739c593`. Two development clips, 12 paired timing blocks, 96 timed requests. Full-file median 125.07 → **119.85 ms** (4.17% reduction [3.81, 4.42]); identical-PCM 122.60 → **117.25 ms** (4.36% [3.90, 5.01]). The paired intervals are across timing blocks. They are not the 27-speaker result or the frozen desktop trial.

```bash
# Full checkout only: the comparison harness is not part of the client archive.
# With the prepared development environment and both verified debug clips
source scripts/env.sh
D="$WMK_RUN/short-screen"; mkdir -p "$D"
"$PYTHON" -m bench.short_mel "$D/mels.json"
"$PYTHON" -m bench.front_comparison --short --pilot --out "$D/pilot"
"$PYTHON" -m bench.front_comparison --short --out "$D/paired"
"$PYTHON" -m bench.front_comparison --short --check "$D/paired"
```

`Transcriber(frontend='short')` keeps the original OpenAI encoder and the direct ordered decoder. The explicit experiment selector is `WMK_CLIENT_PLAN=short` for the separate development study. On other CPU stacks repeat the exact mel gate first. CT2 always uses its own existing frontend. No API silently substitutes an alternate backend.

**Published build recheck** on B: [outside-checkout receipts](../results/live/board-b/package/) at `8e24ab582df6c5e24099679027a55a640c4a4856`. A fresh installation took 32.73 s from the beginning of setup through the first file check with local model caches. Both encoder checks, an actual endpoint and both graph combinations completed from the installed package. This first published source predates the additional short-tail candidate.
