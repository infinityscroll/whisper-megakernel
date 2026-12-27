# Development experiment: Whisper large-v3 on RTX PRO 6000 Blackwell

**Development only.** NVIDIA RTX PRO 6000 Blackwell Server Edition. Native sm_120, batch 1, FP16. Two dev-clean speakers, one file each, five rotated passes per file after one warmup. No held-out test result or release claim. The 5090 stretch goal is **UNVERIFIED**.

Source `c8c50b0c8d33d227a2be78e472a2a16a2bb86fdd`; shared extension `950875c955440a40018c6e5662a49816bf678b2e093bd097934af847b7413654`.

## One full pass through the cached decoder

Each trace is a separate transcription of the short debug clip. Launch counts are measured kernels per cached step (total/steps). Step times are medians of clip medians in µs. File times are unprofiled, in ms. Package controls ran separately from the three-mode crossover; do not use them to infer the incremental effect of fusion.

| Mode | Launches/step | p=4 | p=32 (1/2 synthetic) | p=128 (2/2 synthetic) | p=447 (2/2 synthetic) | File p50 | File p95 | Normalized WER | Dev gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 1 (11/11) | 6,190.0 | 6,194.9 | 6,333.0 | 6,853.7 | 279.55 | 392.30 | 2/59 (3.39%) | PASS |
| layerwise | 32 (352/11) | 6,274.5 | 6,288.5 | 6,421.1 | 6,906.4 | 280.41 | 394.26 | 2/59 (3.39%) | PASS |
| reference | 1321 (14531/11) | 9,182.0 | 8,688.5 | 8,654.4 | 8,966.2 | 352.92 | 508.26 | 2/59 (3.39%) | PASS |
| openai-decode | unobservable | unobservable | unobservable | unobservable | unobservable | 365.72 | 522.04 | 2/59 (3.39%) | PASS |
| openai-transcribe | unobservable | unobservable | unobservable | unobservable | unobservable | 361.80 | 518.98 | 2/59 (3.39%) | PASS |
| faster-whisper | unobservable | unobservable | unobservable | unobservable | unobservable | 221.26 | 274.19 | 2/59 (3.39%) | PASS |

Forced positions are synthetic where indicated. At n=2, p95 is an interpolation, and a clip-bootstrap interval has very few possible values. Neither estimates population performance reliably.

## Incremental effect of crossing layer boundaries

Signed reduction = 1 − median(full) / median(layerwise); positive favors full. 95% paired clip-bootstrap intervals (10,000 draws; seed 20250625). Only common clip/pass pairs enter comparisons.

| Condition | Clips | Pass pairs | Reduction [95% CI] | Speedup |
| --- | --- | --- | --- | --- |
| p=4 | 2 | 10 | +1.35% [+1.03%, +1.66%] | 1.014× |
| p=32 (1/2 synthetic) | 2 | 10 | +1.49% [+1.39%, +1.59%] | 1.015× |
| p=128 (2/2 synthetic) | 2 | 10 | +1.37% [+1.33%, +1.41%] | 1.014× |
| p=447 (2/2 synthetic) | 2 | 10 | +0.76% [+0.68%, +0.85%] | 1.008× |
| File-to-text | 2 | 10 | +0.31% [-0.24%, +0.51%] | 1.003× |

The file-to-text difference is inconclusive; a decoder gain need not persist. This pilot tests one fixed partition, not an optimal fusion strategy.

Same wrapper, full vs reference: +20.79% [+14.44%, +22.97%] reduction, 1.262× speedup. This includes different CUDA arithmetic and cache handling, not just fusion.

## Oracle checks

Two modes, bitwise partition equality required. Errors below are for full vs the SDPA-off teacher. Worst logit index belongs to the largest maximum, not necessarily the largest RMSE.

| State | Steps | KV max | Hidden max | Logit max | Max RMSE | Logit index | Min cosine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| identical | 8 | 0.0078125 | 0.0117188 | 0.0351562 | 0.0092366 | 3497 | 0.99999744 |
| chain | 64 | 0.0078125 | 0.0117188 | 0.0166016 | 0.0070210 | 1556 | 0.99999722 |

See `correctness.json` for every position, row, margin and decision, including the separate synthetic silence and 479,999-sample edge test.

## Development speed budget

Uses the independently timed controls block. The removable cost is a same-clip warmup estimate, not an observed speedup. No faster-whisper overhead is transplanted.

2 clips, 10 paired passes. 0.80 × faster-whisper median = 177.006 ms (matched). Scenarios, not measured speedups.

| Same-wrapper scenario | Median ms | ms above target |
| --- | --- | --- |
| Reference as timed | 352.733 | +175.728 |
| Remove non-overlapped cached work | 59.136 | -117.869 |
| Replace with useful reads at 1507.79 GB/s | 97.187 | -79.819 |

## Denominators and repetitions

| Mode | Clips; passes | Median RTF | Output tokens / file second (passes) | Peak torch MiB (passes) | Warmup cached ms (passes) |
| --- | --- | --- | --- | --- | --- |
| full | 2/2; 10/10 | 0.0376 | 110.48 (10) | 8091.2 (10) | 192.344 (10) |
| layerwise | 2/2; 10/10 | 0.0376 | 110.18 (10) | 8091.2 (10) | 193.988 (10) |
| reference | 2/2; 10/10 | 0.0456 | 87.12 (10) | 8091.2 (10) | 267.448 (10) |
| openai-decode | 2/2; 10/10 | 0.0479 | 85.12 (10) | 7952.7 (10) | unobservable |
| openai-transcribe | 2/2; 10/10 | 0.0470 | 85.13 (10) | 7952.7 (10) | unobservable |
| faster-whisper | 2/2; 10/10 | 0.0350 | 137.74 (10) | unobservable | unobservable |

| Clip | Mode | Median ms | Output tokens | Stop | Output variants |
| --- | --- | --- | --- | --- | --- |
| 174-84280-0009 | full | 154.28 | 11 | eot | 1 |
| 1673-143396-0006 | full | 404.82 | 51 | eot | 1 |
| 174-84280-0009 | layerwise | 153.92 | 11 | eot | 1 |
| 1673-143396-0006 | layerwise | 406.91 | 51 | eot | 1 |
| 174-84280-0009 | reference | 180.33 | 11 | eot | 1 |
| 1673-143396-0006 | reference | 525.52 | 51 | eot | 1 |
| 174-84280-0009 | openai-decode | 192.04 | 11 | unobservable | 1 |
| 1673-143396-0006 | openai-decode | 539.41 | 51 | unobservable | 1 |
| 174-84280-0009 | openai-transcribe | 187.16 | 11 | unobservable | 1 |
| 1673-143396-0006 | openai-transcribe | 536.44 | 51 | unobservable | 1 |
| 174-84280-0009 | faster-whisper | 162.44 | 11 | unobservable | 1 |
| 1673-143396-0006 | faster-whisper | 280.07 | 51 | unobservable | 1 |

See [measurement definitions](baselines.md). Memory is co-resident torch allocation, not a total peak. Power, clocks and device usage snapshots, raw text and normalized text are in the individual timing records.

## Separate untimed warmup diagnostics

Host and CUDA stream intervals overlap. Cache setup is inside prefill and the scalar stop wait is inside selection. First use can include library setup. Do not add these numbers or treat them as warm file time.

| Split | Mode | Warmup phase | Clips | Host ms | Stream ms |
| --- | --- | --- | --- | --- | --- |
| debug | full | <code>audio</code> | 2 | 65.455 | 65.516 |
| debug | full | <code>cache_setup</code> | 2 | 1.032 | 0.610 |
| debug | full | <code>decoder_step</code> | 2 | 0.958 | 192.344 |
| debug | full | <code>encoder</code> | 2 | 33.817 | 41.713 |
| debug | full | <code>filter</code> | 2 | 6.298 | 6.088 |
| debug | full | <code>prefill</code> | 2 | 39.246 | 32.990 |
| debug | full | <code>select</code> | 2 | 194.350 | 2.653 |
| debug | full | <code>stop_wait</code> | 2 | 192.381 | 0.741 |
| debug | layerwise | <code>audio</code> | 2 | 61.822 | 61.884 |
| debug | layerwise | <code>cache_setup</code> | 2 | 1.047 | 0.382 |
| debug | layerwise | <code>decoder_step</code> | 2 | 2.447 | 193.988 |
| debug | layerwise | <code>encoder</code> | 2 | 6.701 | 14.628 |
| debug | layerwise | <code>filter</code> | 2 | 0.301 | 0.184 |
| debug | layerwise | <code>prefill</code> | 2 | 12.829 | 8.016 |
| debug | layerwise | <code>select</code> | 2 | 194.478 | 1.147 |
| debug | layerwise | <code>stop_wait</code> | 2 | 193.928 | 0.525 |
| debug | reference | <code>audio</code> | 2 | 68.625 | 68.690 |
| debug | reference | <code>cache_setup</code> | 2 | 0.996 | 0.381 |
| debug | reference | <code>decoder_step</code> | 2 | 257.294 | 267.448 |
| debug | reference | <code>encoder</code> | 2 | 6.759 | 14.658 |
| debug | reference | <code>filter</code> | 2 | 0.508 | 0.151 |
| debug | reference | <code>prefill</code> | 2 | 12.458 | 8.015 |
| debug | reference | <code>select</code> | 2 | 13.004 | 1.188 |
| debug | reference | <code>stop_wait</code> | 2 | 12.326 | 0.563 |

