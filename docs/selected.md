# Development experiment: Whisper large-v3 on RTX PRO 6000 Blackwell

**Development only.** NVIDIA RTX PRO 6000 Blackwell Server Edition. Native sm_120, batch 1, FP16. Two dev-clean speakers, one file each, five rotated passes per file after one warmup. No held-out test result or release claim. The 5090 stretch goal is **UNVERIFIED**.

Source `86e63ae951060436097edc8a6393a5da58260fb5`; shared extension `88bb1594edf78b477f9c6aca51fa70da23ed393acdea861870669e67d963402e`.

## One full pass through the cached decoder

Each trace is a separate transcription of the short debug clip. Launch counts are measured kernels per cached step (total/steps). Step times are medians of clip medians in µs. File times are unprofiled, in ms. Package controls ran separately from the three-mode crossover; do not use them to infer the incremental effect of fusion.

| Mode | Launches/step | p=4 | p=32 (1/2 synthetic) | p=128 (2/2 synthetic) | p=447 (2/2 synthetic) | File p50 | File p95 | Normalized WER | Dev gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 1 (11/11) | 6,175.9 | 6,206.5 | 6,346.3 | 6,858.8 | 277.95 | 392.69 | 2/59 (3.39%) | PASS |
| layerwise | 32 (352/11) | 6,277.2 | 6,302.4 | 6,437.9 | 6,918.7 | 278.75 | 394.52 | 2/59 (3.39%) | PASS |
| reference | 1321 (14531/11) | 8,824.2 | 8,664.3 | 8,612.5 | 8,674.3 | 348.80 | 504.60 | 2/59 (3.39%) | PASS |
| openai-decode | unobservable | unobservable | unobservable | unobservable | unobservable | 359.71 | 521.00 | 2/59 (3.39%) | PASS |
| openai-transcribe | unobservable | unobservable | unobservable | unobservable | unobservable | 364.32 | 526.37 | 2/59 (3.39%) | PASS |
| faster-whisper | unobservable | unobservable | unobservable | unobservable | unobservable | 210.09 | 271.67 | 2/59 (3.39%) | PASS |

Forced positions are synthetic where indicated. At n=2, p95 is an interpolation, and a clip-bootstrap interval has very few possible values. Neither estimates population performance reliably.

## Incremental effect of crossing layer boundaries

Signed reduction = 1 − median(full) / median(layerwise); positive favors full. 95% paired clip-bootstrap intervals (10,000 draws; seed 20250625). Only common clip/pass pairs enter comparisons.

| Condition | Clips | Pass pairs | Reduction [95% CI] | Speedup |
| --- | --- | --- | --- | --- |
| p=4 | 2 | 10 | +1.61% [+1.54%, +1.68%] | 1.016× |
| p=32 (1/2 synthetic) | 2 | 10 | +1.52% [+1.51%, +1.53%] | 1.015× |
| p=128 (2/2 synthetic) | 2 | 10 | +1.42% [+1.32%, +1.53%] | 1.014× |
| p=447 (2/2 synthetic) | 2 | 10 | +0.87% [+0.77%, +0.96%] | 1.009× |
| File-to-text | 2 | 10 | +0.29% [-0.23%, +0.48%] | 1.003× |

The file-to-text difference is inconclusive; a decoder gain need not persist. This pilot tests one fixed partition, not an optimal fusion strategy.

Same wrapper, full vs reference: +20.31% [+14.35%, +22.32%] reduction, 1.255× speedup. This includes different CUDA arithmetic and cache handling, not just fusion.

## Oracle checks

Two modes, bitwise partition equality required. Errors below are for full vs the SDPA-off teacher. Worst logit index belongs to the largest maximum, not necessarily the largest RMSE.

| State | Steps | KV max | Hidden max | Logit max | Max RMSE | Logit index | Min cosine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| identical | 8 | 0.0078125 | 0.0117188 | 0.0351562 | 0.0092366 | 3497 | 0.99999744 |
| chain | 64 | 0.0078125 | 0.0117188 | 0.0166016 | 0.0070210 | 1556 | 0.99999722 |

See `correctness.json` for every position, row, margin and decision, including the separate synthetic silence and 479,999-sample edge test.

## Development speed budget

Uses the independently timed controls block. The removable cost is a same-clip warmup estimate, not an observed speedup. No faster-whisper overhead is transplanted.

2 clips, 10 paired passes. 0.80 × faster-whisper median = 168.069 ms (matched). Scenarios, not measured speedups.

| Same-wrapper scenario | Median ms | ms above target |
| --- | --- | --- |
| Reference as timed | 353.975 | +185.907 |
| Remove non-overlapped cached work | 62.301 | -105.768 |
| Replace with useful reads at 1510.71 GB/s | 100.278 | -67.791 |

## Denominators and repetitions

| Mode | Clips; passes | Median RTF | Output tokens / file second (passes) | Peak torch MiB (passes) | Warmup cached ms (passes) |
| --- | --- | --- | --- | --- | --- |
| full | 2/2; 10/10 | 0.0370 | 111.53 (10) | 8091.2 (10) | 192.099 (10) |
| layerwise | 2/2; 10/10 | 0.0370 | 111.10 (10) | 8091.2 (10) | 193.751 (10) |
| reference | 2/2; 10/10 | 0.0447 | 88.38 (10) | 8091.2 (10) | 265.072 (10) |
| openai-decode | 2/2; 10/10 | 0.0460 | 85.88 (10) | 7952.7 (10) | unobservable |
| openai-transcribe | 2/2; 10/10 | 0.0468 | 85.37 (10) | 7952.7 (10) | unobservable |
| faster-whisper | 2/2; 10/10 | 0.0316 | 145.64 (10) | unobservable | unobservable |

| Clip | Mode | Median ms | Output tokens | Stop | Output variants |
| --- | --- | --- | --- | --- | --- |
| 174-84280-0009 | full | 150.47 | 11 | eot | 1 |
| 1673-143396-0006 | full | 405.43 | 51 | eot | 1 |
| 174-84280-0009 | layerwise | 150.12 | 11 | eot | 1 |
| 1673-143396-0006 | layerwise | 407.38 | 51 | eot | 1 |
| 174-84280-0009 | reference | 175.68 | 11 | eot | 1 |
| 1673-143396-0006 | reference | 521.91 | 51 | eot | 1 |
| 174-84280-0009 | openai-decode | 180.49 | 11 | unobservable | 1 |
| 1673-143396-0006 | openai-decode | 538.92 | 51 | unobservable | 1 |
| 174-84280-0009 | openai-transcribe | 184.27 | 11 | unobservable | 1 |
| 1673-143396-0006 | openai-transcribe | 544.38 | 51 | unobservable | 1 |
| 174-84280-0009 | faster-whisper | 141.66 | 11 | unobservable | 1 |
| 1673-143396-0006 | faster-whisper | 278.51 | 51 | unobservable | 1 |

See [measurement definitions](baselines.md). Memory is co-resident torch allocation, not a total peak. Power, clocks and device usage snapshots, raw text and normalized text are in the individual timing records.

## Separate untimed warmup diagnostics

Host and CUDA stream intervals overlap. Cache setup is inside prefill and the scalar stop wait is inside selection. First use can include library setup. Do not add these numbers or treat them as warm file time.

| Split | Mode | Warmup phase | Clips | Host ms | Stream ms |
| --- | --- | --- | --- | --- | --- |
| debug | full | <code>audio</code> | 2 | 61.457 | 61.519 |
| debug | full | <code>cache_setup</code> | 2 | 0.926 | 0.589 |
| debug | full | <code>decoder_step</code> | 2 | 0.794 | 192.099 |
| debug | full | <code>encoder</code> | 2 | 34.382 | 42.268 |
| debug | full | <code>filter</code> | 2 | 5.991 | 5.885 |
| debug | full | <code>prefill</code> | 2 | 38.579 | 32.664 |
| debug | full | <code>select</code> | 2 | 194.590 | 2.437 |
| debug | full | <code>stop_wait</code> | 2 | 192.757 | 0.540 |
| debug | layerwise | <code>audio</code> | 2 | 60.245 | 60.307 |
| debug | layerwise | <code>cache_setup</code> | 2 | 0.893 | 0.382 |
| debug | layerwise | <code>decoder_step</code> | 2 | 2.379 | 193.751 |
| debug | layerwise | <code>encoder</code> | 2 | 6.707 | 14.644 |
| debug | layerwise | <code>filter</code> | 2 | 0.273 | 0.185 |
| debug | layerwise | <code>prefill</code> | 2 | 12.035 | 8.046 |
| debug | layerwise | <code>select</code> | 2 | 195.365 | 1.152 |
| debug | layerwise | <code>stop_wait</code> | 2 | 194.825 | 0.542 |
| debug | reference | <code>audio</code> | 2 | 63.678 | 63.740 |
| debug | reference | <code>cache_setup</code> | 2 | 0.960 | 0.382 |
| debug | reference | <code>decoder_step</code> | 2 | 254.915 | 265.072 |
| debug | reference | <code>encoder</code> | 2 | 6.746 | 14.641 |
| debug | reference | <code>filter</code> | 2 | 0.470 | 0.151 |
| debug | reference | <code>prefill</code> | 2 | 12.331 | 8.034 |
| debug | reference | <code>select</code> | 2 | 13.209 | 1.133 |
| debug | reference | <code>stop_wait</code> | 2 | 12.576 | 0.515 |

