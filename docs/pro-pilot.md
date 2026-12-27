# Independent development pilot: Whisper large-v3 on RTX PRO 6000

The lowest pooled median was **full**. Round winners: full, full. Full vs faster-whisper: **+46.30%** latency reduction, **1.862×** speedup. Development 20% + WER threshold: **HIT**. Desktop 5090: **UNVERIFIED**.

**This is a co-loaded Python process.** The [separate-worker and identical-reader checks](ct2.md) gave smaller differences. Do not interpret the pooled package difference as a kernel-only result or a standalone 20% win.

NVIDIA RTX PRO 6000 Blackwell Server Edition; FP16, batch 1, English, greedy. Source `f706316601942f55272ca30ac0ec93e519f5085d`; extension `1d8abba8a65e7b359aac52561cf54356c5d5a9339a87a2f9e895833214c0cf69`. 32 previously unused dev-clean speakers, 256.54 seconds. Two fresh processes, each with a warmup and five rotated timed passes per clip and mode. Each pooled value uses a median of ten passes within each clip, then a median or linear p95 across clips. No test-clean data. This study ranks only the named paths on this machine.

![Latency distribution across independent clips](pro-pilot.svg)

## File and decoder comparison

| Mode | Launches (total/steps) | p=4 µs | p=32 µs (1/2 forced) | p=128 µs (2/2 forced) | p=447 µs (2/2 forced) | Median ms | p95 ms | WER | Dev checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 1 (11/11) | 2994.7 | 3010.6 | 3036.7 | 3178.0 | 101.06 | 195.97 | 20/735 (2.72%) | PASS |
| layerwise | 32 (352/11) | 3030.5 | 3050.0 | 3079.7 | 3220.5 | 102.78 | 199.22 | 20/735 (2.72%) | PASS |
| reference | 1321 (14531/11) | 8470.4 | 8420.0 | 8466.2 | 8502.8 | 235.31 | 503.67 | 20/735 (2.72%) | PASS |
| openai-decode | unobservable | unobservable | unobservable | unobservable | unobservable | 243.27 | 516.88 | 20/735 (2.72%) | PASS |
| openai-transcribe | unobservable | unobservable | unobservable | unobservable | unobservable | 298.93 | 574.72 | 20/735 (2.72%) | PASS |
| faster-whisper | unobservable | unobservable | unobservable | unobservable | unobservable | 188.20 | 281.92 | 20/735 (2.72%) | PASS |

Step times use matched-prefix **debug** replays (two clips × five repetitions per position), not the independent validation files. Forced continuations are synthetic. Kernel counts come from the short debug transcription. Package internals are not inferred. WER counts each independent clip once.

## Repeat stability (file medians, ms)

| Repeat | reference | layerwise | full | openai-decode | openai-transcribe | faster-whisper | Lowest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 238.25 | 102.91 | 100.92 | 246.23 | 300.81 | 191.97 | full |
| 2 | 233.80 | 102.61 | 101.07 | 241.55 | 300.03 | 184.94 | full |

## Paired differences

Positive means full was faster. Ratio of pooled clip medians; 10,000 paired speaker bootstrap draws, seed 20250625. Intervals crossing zero are inconclusive, even if one point estimate ranks first.

| Full vs | Clip wins | Reduction [95% paired CI] | Speedup |
| --- | --- | --- | --- |
| layerwise | 30 | +1.67% [+0.71%, +1.87%] | 1.017× |
| reference | 32 | +57.05% [+55.14%, +58.24%] | 2.328× |
| openai-decode | 32 | +58.46% [+56.59%, +59.62%] | 2.407× |
| openai-transcribe | 32 | +66.19% [+65.62%, +67.04%] | 2.958× |
| faster-whisper | 32 | +46.30% [+41.04%, +52.17%] | 1.862× |

Corpus WER change (full − faster-whisper): +0.00 percentage points (95% CI [+0.00, +0.00]; 32 paired clips).

## Incremental effect of crossing layer boundaries

| Replay | Reduction [95% CI] | Speedup |
| --- | --- | --- |
| p=4 µs | +1.18% [+0.88%, +1.49%] | 1.012× |
| p=32 µs (1/2 forced) | +1.29% [+1.01%, +1.58%] | 1.013× |
| p=128 µs (2/2 forced) | +1.40% [+1.03%, +1.77%] | 1.014× |
| p=447 µs (2/2 forced) | +1.32% [+0.83%, +1.82%] | 1.013× |

The only controlled fusion contrast is full vs layerwise. The package difference includes other work. A file-level advantage over the package does not, by itself, establish a decoder-only win.

## Host and quality checks

All ten repetitions had stable per-engine outputs. No full/layerwise token mismatch.

| Mode | Passes | Returned tokens | Tokens/file s | Median RTF | Torch peak MiB | Device sample MiB | EOT/cap (clips) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 320 | 8660 | 243.5 | 0.0154 | 8090.0 | 12630.2 | 32/0 |
| layerwise | 320 | 8660 | 240.3 | 0.0156 | 8090.0 | 12630.2 | 32/0 |
| reference | 320 | 8660 | 103.2 | 0.0341 | 8260.9 | 12630.2 | 32/0 |
| openai-decode | 320 | 8660 | 100.0 | 0.0349 | 7956.6 | 12630.2 | unobservable |
| openai-transcribe | 320 | 8660 | 82.5 | 0.0458 | 7956.6 | 12630.2 | unobservable |
| faster-whisper | 320 | 8660 | 136.5 | 0.0288 | unobservable | 12630.2 | unobservable |

Tokens per file second = all returned text tokens divided by summed file-to-text seconds; RTF is median across clips. Memory refers to this co-resident process: torch allocated peak and maximum post-pass device usage respectively. The latter includes non-torch allocations but can miss peaks. Cold load, per-pass clocks, power, temperature, process counts and raw text are in the evidence/JSONL files.

Disagreements with full, in clips, using one stable output per speaker. Raw whitespace counts. Native package APIs do not expose the complete decision stream.

| Control | Raw text | Normalized text | Sampled sequence |
| --- | --- | --- | --- |
| layerwise | 0 | 0 | 0 |
| reference | 0 | 0 | 0 |
| openai-decode | 0 | 0 | unobservable |
| openai-transcribe | 32 | 0 | unobservable |
| faster-whisper | 32 | 0 | unobservable |

## Process startup and hardware samples

First loads include on-disk SHA-256 verification. Shared OpenAI weights are loaded once per process and shared across OpenAI paths. Packed decoder conversion is additional to that load. A fresh process does not imply a cold disk cache.

| Repeat | OpenAI load ms | Additional pack ms | CT2 model load ms |
| --- | --- | --- | --- |
| 1 | 8681.72 | 175.37 | 2331.53 |
| 2 | 9032.16 | 183.88 | 2622.66 |

Min / median / max sampled immediately before and after file passes. NVML sensors can lag and miss spikes; the process count does not establish exclusive physical tenancy.

| Mode | SM MHz | Memory MHz | °C | Power W | Compute processes |
| --- | --- | --- | --- | --- | --- |
| full | 2280.0 / 2407.0 / 2422.0 | 12481.0 / 12481.0 / 12481.0 | 37.0 / 46.0 / 49.0 | 166.2 / 217.4 / 242.2 | 1.0 / 1.0 / 1.0 |
| layerwise | 2280.0 / 2400.0 / 2422.0 | 12481.0 / 12481.0 / 12481.0 | 37.0 / 45.0 / 49.0 | 156.5 / 214.2 / 241.6 | 1.0 / 1.0 / 1.0 |
| reference | 2280.0 / 2392.0 / 2422.0 | 12481.0 / 12481.0 / 12481.0 | 37.0 / 45.0 / 49.0 | 155.6 / 212.3 / 239.3 | 1.0 / 1.0 / 1.0 |
| openai-decode | 2280.0 / 2415.0 / 2422.0 | 12481.0 / 12481.0 / 12481.0 | 37.0 / 45.0 / 49.0 | 149.1 / 219.7 / 243.9 | 1.0 / 1.0 / 1.0 |
| openai-transcribe | 2272.0 / 2415.0 / 2422.0 | 12481.0 / 12481.0 / 12481.0 | 38.0 / 45.0 / 48.0 | 149.1 / 215.8 / 243.9 | 1.0 / 1.0 / 1.0 |
| faster-whisper | 2272.0 / 2400.0 / 2422.0 | 12481.0 / 12481.0 / 12481.0 | 38.0 / 45.0 / 49.0 | 157.1 / 211.3 / 240.3 | 1.0 / 1.0 / 1.0 |

## Audio sensitivity on two tuning clips

Not the independent result. Both diagnostic paths still open the file inside the timer. `full-cli` uses OpenAI’s FFmpeg subprocess; `faster-shared-audio` gives faster-whisper the same in-process PCM reader as full. This avoids attributing a loader change to the CUDA kernel.

| Mode | File median ms |
| --- | --- |
| reference | 293.63 |
| layerwise | 129.33 |
| full | 127.86 |
| openai-decode | 303.29 |
| openai-transcribe | 357.97 |
| faster-whisper | 209.94 |
| full-cli | 181.46 |
| faster-shared-audio | 148.16 |

| Full vs | Clip wins | Reduction [95% paired CI] | Speedup |
| --- | --- | --- | --- |
| full-cli | 2 | +29.54% [+22.31%, +44.57%] | 1.419× |
| faster-whisper | 2 | +39.10% [+32.36%, +52.80%] | 1.642× |
| faster-shared-audio | 2 | +13.70% [+10.63%, +21.55%] | 1.159× |

## Replaceable-work scenarios

32 clips, 315 paired passes. 0.80 × faster-whisper median = 150.563 ms (matched). Scenarios, not measured speedups.

| Same-wrapper scenario | Median ms | ms above target |
| --- | --- | --- |
| Reference as timed | 235.307 | +84.744 |
| Remove non-overlapped cached work | 30.941 | -119.623 |
| Replace with useful reads at 1505.49 GB/s | 59.916 | -90.647 |

Estimates use same-clip diagnostic warmup event sums when they fit the measured wall time, not directly measured time saved. Never add overlapping host and stream intervals.

## Per-clip file medians (ms)

| ID | reference | layerwise | full | openai-decode | openai-transcribe | faster-whisper | Full output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6295-244435-0015 | 81.91 | 49.38 | 48.79 | 87.60 | 143.91 | 140.57 | 6 |
| 3536-8226-0005 | 409.09 | 167.79 | 165.62 | 418.16 | 475.88 | 253.06 | 44 |
| 8842-302203-0001 | 312.63 | 133.34 | 131.56 | 321.72 | 378.94 | 217.88 | 33 |
| 3170-137482-0036 | 253.58 | 110.90 | 109.46 | 262.53 | 318.43 | 193.86 | 26 |
| 6319-64726-0001 | 493.95 | 195.77 | 192.76 | 506.10 | 565.14 | 278.27 | 54 |
| 7850-281318-0022 | 167.21 | 78.00 | 76.77 | 174.17 | 228.80 | 160.49 | 16 |
| 2035-152373-0004 | 226.64 | 99.98 | 98.35 | 234.31 | 290.97 | 176.74 | 23 |
| 5694-64029-0013 | 184.43 | 84.06 | 82.74 | 190.26 | 248.19 | 160.59 | 18 |
| 2803-161169-0002 | 158.25 | 75.05 | 73.82 | 164.87 | 220.69 | 153.42 | 15 |
| 5895-34629-0003 | 114.56 | 59.39 | 58.66 | 119.80 | 174.71 | 137.84 | 10 |
| 1919-142785-0062 | 132.65 | 65.69 | 65.09 | 139.27 | 195.77 | 145.61 | 12 |
| 3752-4944-0049 | 140.58 | 68.03 | 67.80 | 146.28 | 202.97 | 144.58 | 13 |
| 3853-163249-0008 | 251.43 | 107.96 | 106.72 | 260.22 | 318.43 | 189.03 | 26 |
| 6345-93302-0005 | 320.86 | 133.33 | 131.56 | 332.39 | 388.16 | 218.03 | 34 |
| 7976-105575-0020 | 97.86 | 53.51 | 52.65 | 102.96 | 159.69 | 134.59 | 8 |
| 8297-275154-0019 | 221.35 | 97.34 | 95.52 | 230.10 | 289.80 | 195.57 | 22 |
| 6313-76958-0028 | 184.49 | 83.74 | 82.59 | 191.39 | 250.96 | 179.64 | 18 |
| 2902-9006-0001 | 681.54 | 263.01 | 259.09 | 696.09 | 753.78 | 349.36 | 76 |
| 2412-153954-0022 | 140.78 | 68.71 | 69.31 | 147.85 | 203.59 | 145.11 | 13 |
| 2277-149874-0020 | 243.97 | 105.58 | 103.76 | 252.23 | 306.88 | 194.06 | 25 |
| 6241-61946-0005 | 123.20 | 62.16 | 61.62 | 128.99 | 184.97 | 140.05 | 11 |
| 2078-142845-0010 | 331.48 | 137.41 | 135.52 | 342.17 | 396.52 | 215.93 | 35 |
| 3000-15664-0045 | 389.58 | 157.77 | 155.21 | 400.61 | 452.97 | 239.36 | 42 |
| 1988-24833-0012 | 183.17 | 83.13 | 82.17 | 190.82 | 247.40 | 161.92 | 18 |
| 2086-149220-0012 | 515.54 | 203.44 | 199.89 | 530.06 | 586.44 | 286.39 | 57 |
| 777-126732-0076 | 208.90 | 92.56 | 91.34 | 216.91 | 272.79 | 172.25 | 21 |
| 1272-128104-0011 | 354.56 | 147.50 | 145.29 | 368.55 | 424.56 | 235.15 | 38 |
| 422-122949-0031 | 269.79 | 114.81 | 112.67 | 279.05 | 335.80 | 198.33 | 28 |
| 652-130726-0032 | 250.16 | 108.04 | 107.27 | 260.84 | 317.07 | 187.38 | 26 |
| 5536-43358-0005 | 341.44 | 141.04 | 138.67 | 349.95 | 408.49 | 228.48 | 36 |
| 251-118436-0015 | 157.14 | 75.31 | 76.12 | 165.11 | 221.71 | 153.88 | 15 |
| 3576-138058-0000 | 431.84 | 173.87 | 170.93 | 446.21 | 501.26 | 255.06 | 47 |

## Normalized disagreements with faster-whisper

No normalized transcript disagreement between full and faster-whisper.

## Repeat 1: separate warmup phases

Cache setup is nested in prefill. Stop wait is part of select. Host and GPU intervals can overlap; these are not the primary measurements.

| Split | Mode | Warmup phase | Clips | Host ms | Stream ms |
| --- | --- | --- | --- | --- | --- |
| pro-holdout | full | <code>audio</code> | 32 | 9.200 | 9.243 |
| pro-holdout | full | <code>cache_setup</code> | 32 | 0.932 | 0.783 |
| pro-holdout | full | <code>decoder_step</code> | 32 | 0.613 | 69.142 |
| pro-holdout | full | <code>encoder</code> | 32 | 6.715 | 14.119 |
| pro-holdout | full | <code>filter</code> | 32 | 0.211 | 0.118 |
| pro-holdout | full | <code>prefill</code> | 32 | 11.781 | 8.184 |
| pro-holdout | full | <code>select</code> | 32 | 72.483 | 0.832 |
| pro-holdout | full | <code>stop_wait</code> | 32 | 72.071 | 0.402 |
| pro-holdout | layerwise | <code>audio</code> | 32 | 8.908 | 8.952 |
| pro-holdout | layerwise | <code>cache_setup</code> | 32 | 0.933 | 0.785 |
| pro-holdout | layerwise | <code>decoder_step</code> | 32 | 1.782 | 70.537 |
| pro-holdout | layerwise | <code>encoder</code> | 32 | 6.697 | 14.350 |
| pro-holdout | layerwise | <code>filter</code> | 32 | 0.217 | 0.146 |
| pro-holdout | layerwise | <code>prefill</code> | 32 | 11.749 | 8.311 |
| pro-holdout | layerwise | <code>select</code> | 32 | 72.896 | 0.836 |
| pro-holdout | layerwise | <code>stop_wait</code> | 32 | 72.474 | 0.411 |
| pro-holdout | reference | <code>audio</code> | 32 | 9.283 | 9.329 |
| pro-holdout | reference | <code>cache_setup</code> | 32 | 0.933 | 0.783 |
| pro-holdout | reference | <code>decoder_step</code> | 32 | 197.899 | 205.724 |
| pro-holdout | reference | <code>encoder</code> | 32 | 6.832 | 14.157 |
| pro-holdout | reference | <code>filter</code> | 32 | 0.382 | 0.125 |
| pro-holdout | reference | <code>prefill</code> | 32 | 12.055 | 8.190 |
| pro-holdout | reference | <code>select</code> | 32 | 11.485 | 0.929 |
| pro-holdout | reference | <code>stop_wait</code> | 32 | 10.938 | 0.431 |

## Repeat 2: separate warmup phases

Cache setup is nested in prefill. Stop wait is part of select. Host and GPU intervals can overlap; these are not the primary measurements.

| Split | Mode | Warmup phase | Clips | Host ms | Stream ms |
| --- | --- | --- | --- | --- | --- |
| pro-holdout | full | <code>audio</code> | 32 | 9.004 | 9.045 |
| pro-holdout | full | <code>cache_setup</code> | 32 | 0.925 | 0.781 |
| pro-holdout | full | <code>decoder_step</code> | 32 | 0.600 | 69.245 |
| pro-holdout | full | <code>encoder</code> | 32 | 6.587 | 14.208 |
| pro-holdout | full | <code>filter</code> | 32 | 0.216 | 0.124 |
| pro-holdout | full | <code>prefill</code> | 32 | 11.707 | 8.189 |
| pro-holdout | full | <code>select</code> | 32 | 72.618 | 0.866 |
| pro-holdout | full | <code>stop_wait</code> | 32 | 72.211 | 0.396 |
| pro-holdout | layerwise | <code>audio</code> | 32 | 8.518 | 8.557 |
| pro-holdout | layerwise | <code>cache_setup</code> | 32 | 0.939 | 0.783 |
| pro-holdout | layerwise | <code>decoder_step</code> | 32 | 1.760 | 70.398 |
| pro-holdout | layerwise | <code>encoder</code> | 32 | 6.553 | 14.413 |
| pro-holdout | layerwise | <code>filter</code> | 32 | 0.202 | 0.145 |
| pro-holdout | layerwise | <code>prefill</code> | 32 | 11.986 | 8.253 |
| pro-holdout | layerwise | <code>select</code> | 32 | 72.880 | 0.820 |
| pro-holdout | layerwise | <code>stop_wait</code> | 32 | 72.479 | 0.390 |
| pro-holdout | reference | <code>audio</code> | 32 | 8.707 | 8.753 |
| pro-holdout | reference | <code>cache_setup</code> | 32 | 0.927 | 0.780 |
| pro-holdout | reference | <code>decoder_step</code> | 32 | 194.507 | 202.360 |
| pro-holdout | reference | <code>encoder</code> | 32 | 6.683 | 14.222 |
| pro-holdout | reference | <code>filter</code> | 32 | 0.362 | 0.120 |
| pro-holdout | reference | <code>prefill</code> | 32 | 11.798 | 8.127 |
| pro-holdout | reference | <code>select</code> | 32 | 11.546 | 0.882 |
| pro-holdout | reference | <code>stop_wait</code> | 32 | 11.031 | 0.429 |
