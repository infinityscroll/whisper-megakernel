# Can replacing CT2 generation help faster-whisper?

NVIDIA RTX PRO 6000 Blackwell Server Edition, large-v3, FP16, English, one file/request. This experiment does not patch CT2. It tests the public encoder boundary, not an internal plugin. See [interface and scope](transfer.md) and the [primary file pilot](pro-pilot.md).

## Independent check, 32 speakers

Five paired passes per clip after warmup, alternating order. Medians and p95 of per-clip medians, in ms. Positive reduction favors the candidate. 95% paired speaker bootstrap, 10,000 draws. Errors are normalized word edits / reference words.

| Comparison | Candidate | Control | Cand. p95 | Ctrl. p95 | Reduction [95% CI] | Speedup | Wins | Cand. errors | Ctrl. errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CT2 encoded | 81.12 | 90.33 | 173.29 | 185.47 | +10.20% [+5.17%, +20.69%] | 1.114× | 32 | 20/735 | 20/735 |
| CT2 file | 114.58 | 118.57 | 208.00 | 228.79 | +3.37% [+0.42%, +10.17%] | 1.035× | 30 | 20/735 | 20/735 |
| Shared loader | 101.56 | 117.70 | 196.00 | 217.49 | +13.71% [+11.96%, +20.34%] | 1.159× | 32 | 20/735 | 20/735 |

- **CT2 encoded**: candidate OpenAI prompt + megakernel vs control CT2 `generate`, from the same resident CT2 features, through token selection and detokenization. This is not a cached-step timer.
- **CT2 file**: add the same freshly loaded file, mel and CT2 encoder to both. The candidate is the hybrid. The control is the direct CT2 path, not `WhisperModel.transcribe`.
- **Shared loader**: file through full text with the original OpenAI encoder + megakernel vs faster-whisper’s non-batched API, with the same freshly decoded array in both timers. Unlike the hybrid this uses each engine’s own encoder.

The native direct control reproduced stock token IDs on all clips. The hybrid matched the control’s IDs on 32/32 clips; normalized text on 32/32. Both model implementations are resident; this is not a memory-saving integration.

Hybrid − direct CT2, file: Corpus WER change (bridge − native): +0.00 percentage points (95% CI [+0.00, +0.00]; 32 paired clips).

Shared loader: Corpus WER change (full − faster-whisper): +0.00 percentage points (95% CI [+0.00, +0.00]; 32 paired clips).

## Earlier debug measurements, not part of that estimate

Two tuning clips. Ten alternating paired timed passes per clip / implementation. Separate processes and different binaries; compare within a row.

| Build | Clip | Native encoded ms | Bridge encoded ms | Native file ms | Bridge file ms |
| --- | --- | --- | --- | --- | --- |
| Ordered V | 174-84280-0009 | 47.10 | 64.26 | 77.16 | 94.31 |
| Ordered V | 1673-143396-0006 | 177.65 | 259.63 | 213.93 | 296.99 |
| Fused probabilities | 174-84280-0009 | 46.86 | 55.17 | 83.90 | 86.05 |
| Fused probabilities | 1673-143396-0006 | 176.60 | 215.20 | 216.74 | 254.46 |
| Local norm | 174-84280-0009 | 46.86 | 44.20 | 78.25 | 74.48 |
| Local norm | 1673-143396-0006 | 183.11 | 164.52 | 217.06 | 206.10 |
| Frozen rebuild | 174-84280-0009 | 49.12 | 44.02 | 77.10 | 74.03 |
| Frozen rebuild | 1673-143396-0006 | 176.63 | 164.58 | 211.79 | 198.74 |

## Post-hoc sensitivity: separate Python workers

Added after the first repeat to check whether co-loading both packages in one Python process mattered. One long-lived worker per engine, one inference at a time on the same GPU, five paired file passes on each of the same 32 clips. Each worker synchronizes and times its own inference. The comparison uses stock file loading for faster-whisper, not shared PCM. Every returned text and token list matched the corresponding primary output. This does not isolate a particular garbage-collection call.

| Comparison | Full ms | Stock ms | Full p95 | Stock p95 | Reduction [95% CI] | Speedup | Wins | Full errors | Stock errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full vs stock | 102.11 | 126.47 | 199.06 | 228.70 | +19.26% [+16.88%, +22.79%] | 1.239× | 32 | 20/735 | 20/735 |

| Process | GC-tracked objects after loading | Relevant imports present |
| --- | --- | --- |
| full | 270901 | torch, whisper |
| faster-whisper | 35286 | faster_whisper, ctranslate2 |
