# Ordered cross-attention and CPU mel: what changed file latency?

**The six-stage decoder and the new CPU frontend together reduced warm wall time by 2.19% [1.91%, 2.54%] versus our ordered + short path.** The decoder alone cleared the 1% development floor; the frontend alone did not. The joint arm won all 12 two-file blocks. These are repeated observations of two known files on one device, not an independent speech study. Both decoder schedules are already single-launch. This is not a measurement of fusion versus 32 layers.

29 December 2026 UTC · one [NVIDIA RTX PRO 6000 Blackwell Server Edition](../../results/cross_stream/host.json) · [source freeze](https://github.com/infinityscroll/whisper-megakernel/commit/4d0fa991ca7faf82b6fd59533d4dd5ea5559b440) · OpenAI Whisper large-v3, original FP16 boundaries and FP32 accumulation, batch 1, English greedy, 224 decisions maximum. CUDA 13.2.86; driver 620.70.10; Python 3.12.3; PyTorch 2.15.0+cu132. **Not RTX 5090.** No endpoint delay, accuracy ranking, comparison with faster-whisper, whisper.cpp or a graph, or change to defaults. In particular, do not combine these percentages with the [older 27-speaker result](../../docs/whisper-release.md).

## Real speech, file open through final text

Each visit reopens a public FLAC from [LibriSpeech dev-clean](https://www.openslr.org/12) (Panayotov et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The clips are `174-84280-0009` and `1673-143396-0006`. Four variants share one resident model in the same process. Timers include decoding the FLAC, input validation, CPU log-mel, transfer, the OpenAI encoder, prefill and all cached steps, stop checks, text conversion and a final device fence. No initialization, profiler, queue or client lock. The candidate mel also performs its own PCM validation. The **pipeline** was measured, not the installed `Transcriber` distribution. See the [selection and measurement rules](speech.md), [raw visits](../../results/cross_stream/speech/run.json) and [computed summary](../../results/cross_stream/speech/summary.json).

| Decoder | CPU mel | 3.10 s median (ms) | 15.92 s median (ms) | Paired reduction vs base + short, 95% interval |
|---|---|---:|---:|---:|
| base | short | 58.200 | 181.688 | reference |
| pipe6 | short | 57.233 | 178.307 | 1.735% [1.622, 1.893] |
| base | candidate | 57.651 | 180.589 | 0.568% [0.374, 0.722] |
| pipe6 | candidate | **57.032** | **177.444** | **2.192% [1.908, 2.539]** |

On the candidate mel path the decoder saved 1.648% [1.474, 1.821]. On `pipe6` the mel change saved 0.487% [0.210, 0.676]. The standalone [mel pilots](../mel_exact/) are on another CPU and exclude transcription; their savings do not transfer directly.

* **How to read this:** 96 timed visits, 12 per file and configuration. Within each block, average the two file times for each arm, then compute `100 × (1 − trial / control)`. Report the median of those 12 reductions and percentile intervals from 4,096 paired whole-block resamples. The longer file accounts for about 76% of baseline elapsed time; these are not equally weighted file percentages or a ratio of column medians. Order was balanced, with both clip orders and all directed predecessor pairs. Intervals describe repeat variation, not speakers, hosts or uncertainty after model selection.
* **Parity:** both CPU paths matched the full-padding oracle at FP32 and FP16 on 419/419 inputs on the GPU host's CPU. The oracle digest here (`6743143e…`) differs from the separate pilots (`5ec9df5d…`); both were AVX512, so feature bits must be checked locally, not assumed from an instruction set or PyTorch version. Eight untimed own-cache replays matched stock features, both cross-cache layouts, prompt K/V, appended K and V, residuals, final hidden and raw logits at every observed position. All replays, warmups and 96 timed calls matched IDs, text and natural EOT: 12 and 52 decisions, 11 and 51 cached steps. Timed calls did not carry full-state probes. This compares to our base, not an independent numerical reference or WER corpus. Peak reserved memory for the diagnostic process was 10,036,969,472 bytes, not an isolated single-arm footprint.

## Synthetic direct steps, not transcription

Six variants use the [same weights layout and arithmetic](README.md). The code dynamically admitted 3 active 256-thread CTAs per SM on all six, or 564 blocks on the observed 188 SMs. `pipe6` used 68 registers/thread and 32,064 bytes of user static shared memory per CTA. The [build receipt](codegen.json) includes the 1,024-byte reservation in its 33,088-byte total. Each [screen](../../results/cross_stream/full/run.json) checks p=4, 32, 128 and 447 with seeded synthetic tensors, direct and layerwise paths, captured residuals and a repeated step. All six passed. Every timed visit encloses three direct calls at one fixed position, **overwriting the same slot** on preallocated state. Check the final timed state per arm and position after each round, not intermediate writes. No sequential generation or speech is simulated by these timings.

| Arm | Round 1 µs/step | Reduction [95%], % | Round 2 µs/step | Reduction [95%], % |
|---|---:|---:|---:|---:|
| base | 2,987.20 | reference | 2,991.46 | reference |
| packed | 2,946.50 | 1.358 [1.305, 1.386] | 2,952.22 | 1.316 [1.283, 1.345] |
| async4 | 2,929.53 | 1.923 [1.908, 1.932] | 2,934.30 | 1.907 [1.878, 1.922] |
| async6 | 2,916.89 | 2.336 [2.302, 2.363] | 2,923.16 | 2.300 [2.262, 2.309] |
| pipe4 | 2,948.86 | 1.288 [1.269, 1.309] | 2,953.83 | 1.256 [1.229, 1.297] |
| pipe6 | **2,915.35** | **2.407 [2.375, 2.439]** | **2,920.33** | **2.381 [2.335, 2.409]** |

[1,728 calls](../../results/cross_stream/full/summary.json) = 2 rounds × 12 blocks × 4 forced positions × 6 arms × 3 calls. Medians of block means over positions; intervals use 4,096 paired whole-block draws per round. The [frozen rule](speech.md#selection-fixed-before-speech) picks the highest worst-round paired reduction subject to parity and position guards. All five trials passed, `pipe6` narrowly beat `async6` by that rule. It did **not** dominate: `async6` was quicker at p=4 and 32. At depth four the combined changes were slower than prefetch alone. No adjustments for multiple comparisons. A next study should retain both depth-six schedules and compare them to the strongest captured control on new data before promoting one.

## Launch proof and offline verification

[Separate CUPTI smoke](../../results/cross_stream/trace/trace.json), p=32, full width, each arm: **1 physical cooperative kernel vs 32**; no graph nodes, copies, memsets, uncorrelated launches or dropped events in the checked ranges. A deliberate second kernel was detected and rejected on each arm. The [observer](trace.md) joined activity correlations and checked arguments, streams and geometry on the machine; the saved receipt contains the counts and bindings, **not** the raw activity buffers. It is not a trace of timed steps or speech.

**Sanitizer scope:** the [standalone probe](probe.cpp) loaded the six extracted images in [recorded order](../../results/cross_stream/evidence.json). It ran **only layer 0**, synthetic p=32, with all 1,500 V rows active and exactly known residuals. All six checked both 1,280-element outputs. Unfiltered [memcheck](../../results/cross_stream/memcheck.txt), [initcheck](../../results/cross_stream/initcheck.txt), [synccheck](../../results/cross_stream/synccheck.txt) and [racecheck](../../results/cross_stream/racecheck.txt) reported no errors or hazards. The text logs don't independently identify a binary. They do not cover the other 31 layers or the vocabulary projection.

**Rebuild:** a different build path produced different full `.so` and cubin hashes but the same generated source and all 36 [executable section hashes](programs.json) across the six images. The [native checker](native.py) reconstructs the large decoder from the emitted instruction words, including permanently disabled `@!PT` slots. Instruction-byte agreement is not proof of a fresh run's host behavior or timing. The [archived inventory](../../results/cross_stream/INDEX.sha256) still identifies the original run, not a replica.

From the repository root, no model, Torch or CUDA required:

```bash
python3 -BS experiments/cross_stream/verify.py
```

This replays the [smoke](../../results/cross_stream/smoke/summary.json), full screen, CUPTI receipt checks and balanced file analysis including the byte copy of the screen and source hashes. It cannot authenticate hardware or reconstruct tensors from hashes. See [build and execution](README.md) for a fresh, separately named run. The historical archive and existing CPU contract are unchanged.
