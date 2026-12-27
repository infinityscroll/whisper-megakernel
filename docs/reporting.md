# Reading and regenerating the pilot report

From the repository root after CPU setup, point at **one** run. Do not pool devices, binaries or profile sessions.

```bash
PYTHONPATH=python:. .venv/bin/python -m bench.report \
  --results results/one_run --manifest manifests/audio.json --out docs/report.md
PYTHONPATH=python:. .venv/bin/python -m pytest tests/cpu/test_report.py
```

Omit `--out` for stdout. The command needs NumPy and jiwer, not Whisper, audio, weights, Torch or CUDA. Empty inputs produce **not run**, never zero-valued measurements. A report is a summary of evidence, not a new validation run or a v1 release decision.

## Inputs and scope

See the [frozen experiment](../manifests/experiment.json), [audio manifest](../manifests/audio.json) and [split policy](data.md). Only the held-out test-clean split enters the audio summary. Replay uses dev-clean debug clips. Calibration and generated edge cases are not substitutes. Any non-test transcription rows appear in the per-clip appendix only.

| File under `--results` | Contract |
|---|---|
| `timings.jsonl` | One **warm, unprofiled** file-to-text pass per `(mode, clip_id, rep)`. Include `latency_ms`, `duration_s`, `text`, `normalized_text`, `normalized_reference`, `selected_ids`, `stop_reason`, `tokens`, `peak_mib`. Use null for unavailable package internals, not guessed values. Optional `cached_ms` is a **same-clip warmup event estimate** of non-overlapped cached work, not a direct observation inside each timed pass. |
| `phases.jsonl` | One instrumented, untimed warmup per `(mode, clip_id)` for the three wrapper modes. Each object in `phases` has `phase`, `host_ms`, `stream_ms`. Sum occurrences of each phase per clip, then take the median over clips. Do not add across columns or nested regions: cache setup is part of prefill and the stop wait is part of selection. |
| `replay.jsonl` | One identical-prefix replay per `(mode, clip_id, position, rep)`: `us` for the entire cached step between same-stream events, excluding restoration, and Boolean `forced`. Positions 4, 32, 128, 447; forced prefixes are synthetic. |
| `evidence.json` | Run identity (`device`, `revision`, `binary_sha256`), `validation` mapping modes to release check statuses, Boolean `matched` and `comparable`. Optional `cold_ms` by mode, `memory_source`, `bandwidth_gbs`, `bottlenecks`, `failed_ideas`. Do not mark a mode PASS if a required check was skipped. |
| `trace-{full,layerwise,reference}.json` | Parser summaries with `scope: "transcription"` (never fixture probes), `status`, `mode`, `steps`, `kernels` and `launches_per_step` (constant or a list). The report cross-checks the counts and run identity. It does **not** parse GPU activities or certify the parser's inputs. Keep the trace checksums and token log. |

Each successful timing, replay and trace must repeat the run identity. Carry the actual clip SHA-256 when available. Preserve raw rows, including failures (`status: "FAIL"`, `error` with a reason). Missing and failed passes do not become zeros. The report lists failures, counts successful passes against planned denominators, and shows each distinct transcript/decision variant with its repetition IDs. Duplicate successful keys, bad durations, unknown IDs and invalid measurements stop regeneration instead of silently choosing a row.

## Estimands

- Five rotated timed passes (`rep` 0–4) follow warmup. First take the median within each clip and condition, then the median and linearly interpolated p95 over clips. An observation with fewer passes is shown only as a diagnostic. RTF is the median across clips of warm seconds divided by audio seconds. Tokens/s uses the **sum of reported tokens divided by the sum of file-to-text seconds** on the same reporting passes. It is not an isolated decoder rate. Peak MiB is the maximum reported value; the memory source determines whether non-framework allocations are visible. Never add overlapping phase medians.
- Compare using the intersection of repetition IDs within each common clip. For each condition, reduction is `1 − median(full) / median(control)` and speedup is `median(control) / median(full)`. These are not medians of per-clip ratios. Positive reduction favors full. The layerwise contrast isolates this one boundary change. The external faster-whisper baseline does not.
- The runner applies the same pinned Whisper English normalizer to both strings. The report uses those fields directly, never normalizes twice. jiwer aligns each utterance independently. Corpus WER divides **total substitutions + deletions + insertions** by total reference words. Use the lowest numbered successful repetition once per clip; use the earliest common pass for paired disagreements and WER change. A repeat disagreement blocks a verified result for the affected comparison. No best-of-five selection.
- Resample whole paired clips (one test speaker per clip), **not** timing passes or tokens. Recompute the ratio of medians, or the difference in total edits divided by total words, for 10,000 draws with replacement (NumPy `default_rng`, seed 20250625). Report 2.5th and 97.5th percentiles. A single clip has no interval. These pilot intervals describe variability across the sampled clips, not across independent devices, binaries or runs. With only two debug clips, replay intervals are especially coarse. An interval crossing zero leaves the direction unresolved, not proof of equivalence.

## Decision rules

Only one desktop `NVIDIA GeForce RTX 5090` with `compute_capability` set to `"12.0"` or `[12, 0]` is eligible. A comparison needs at least 32 distinct held-out speakers with one test clip each, every planned pass, stable outputs, identical normalized references, bound evidence and PASS validation for the modes it uses. The wrapper's selected IDs include sampled EOT; never infer another package's launch count from its token count. Launch proof must have positive coverage and exactly 1 kernel per `full` step or 32 per `layerwise` step. Reference counts are measured, not prescribed.

- **Stretch:** compare `full` only with `faster-whisper`. Require the full launch proof and explicit attestations that settings are matched and outputs are comparable. **HIT** means the observed candidate median is at most 0.80 times the baseline median (at least 1.25×) and the observed normalized corpus WER did not increase. **MISSED** means adequate evidence but at least one threshold missed. Otherwise **UNVERIFIED**. This is a point-estimate criterion, not a claim of statistical superiority or equal population WER.
- **Three modes:** separately require `full`, `layerwise` and `reference` validation, traces, test audio and every paired debug replay. Different CUDA-mode decisions or contradictory forced labels block interpretation. Report **COMPLETE**, **BLOCKED**, or **NOT RUN**. A slowdown is a valid result. Do not use this comparison to select a new partition on test data.

## Speed budget

On paired reference/package passes, subtract **only** `reference.cached_ms` from that wrapper's latency. The warmup event sum is reused across timed passes of the same clip. This assumes the cached work does not overlap other critical-path work and generalizes to warmed runs. If it exceeds a paired wall time, the report withholds the scenario instead of clipping it. The replacement scenario adds the [useful-read model](roofline.md) for each actual cached position, starting at 4 for `max(len(selected_ids) − 1, 0)` steps. Divide the sum of `1,846,543,360 + 163,840 × p` bytes by the measured decimal GB/s times 10⁶ to get ms. Use `evidence.json`'s `bandwidth_gbs` or the same run's `bandwidth.json`. Recompute within-clip and across-clip medians **after** replacement and compare with 80% of the paired faster-whisper median. Do not subtract summary medians, transplant package overhead, or treat either scenario as a measured kernel speedup.
