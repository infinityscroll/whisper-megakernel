# Validation ledger · 27–28 Dec 2026 UTC

[Checked factory, independent Linux source install](docs/installed.md): **PASS on RTX PRO 6000**, not desktop validation. Both encoders: real CUDA file, PCM and 317-sample endpoint checks agreed on all decisions and stopped at EOT. The new build hashes and cache conditions are separate from the benchmark.

## Resident application follow-up

**PRO evaluation measured, 20% target missed.** [Paired results](docs/whisper-release.md) · [2,072 primary request records](results/live/board-b/short-study/accented.jsonl) · [separate whisper.cpp comparison](results/live/board-b/independent/evidence.json). No further selection on these speakers. The tested `70f3048` short client was chosen before evaluation. The thin `whisper_megakernel.load` entry point selects that application configuration, not a different decoder.

[Measurements, commands, failures and limits](docs/resident.md) · [Board A](results/live/board-a/index.json) · [Board B](results/live/board-b/index.json). Two physical RTX PRO 6000 Blackwell Server Edition GPUs used **sequentially**. Keep the visits separate. Neither is an RTX 5090. A completed application smoke is not a release pass.

**Not run on GPU:** the [checked WAV study](experiments/input/README.md) and [packed-probability trial](experiments/ordered/README.md). The observation window closed while preserving prior results. Only CPU input, layout and control tests are reported. The 32-reader supplemental list has no inference results. Neither trial changes the selected schedule, the original 27-speaker scores or the separate untouched desktop `test-clean` test.

## Historical studies

**PRO 6000 comparison COMPLETE.** Full ranked first among the six measured paths in both independent-speaker repeats, same normalized outputs. **20% development criterion:** HIT in the primary shared interpreter (46.30% lower median), MISSED by the post-hoc independent workers (19.26%) and shared input loader (13.71%). **Desktop RTX 5090 comparison BLOCKED, stretch UNVERIFIED, v1 unverified.** No 5090, 4090 or Ada timings. The original study ended after off-host verification.

`D` = one NVIDIA RTX PRO 6000 Blackwell Server Edition, Linux x86-64, driver 620.70.10, SM 120, CUDA 13.2.2, PyTorch 2.15.0+cu132, Nsight Systems 2025.6.3.541. `O` = `results/optimized/`. Frozen implementation `f706316601942f55272ca30ac0ec93e519f5085d`, shared binary `1d8abba8a65e7b359aac52561cf54356c5d5a9339a87a2f9e895833214c0cf69`. Later report/analysis commits do not change this binary.

| Gate | Status | Revision / environment | Command → evidence | Next blocker |
|---|---|---|---|---|
| Original math, API, replay and release limits | PASS | aa3c475 → d90834f / CPU, D | `scripts/cpu.sh`, `python -m bench.golden --calibrate` with run path → `tests/tolerances.json`, `results/development/calibration.json` | no gate widening |
| Original wide-order candidate | FAIL | 49bc792 / D | `python -m bench.verify` → `results/development/failed/w128-chain.json`; hidden error 0.0234375 > 0.02 | rejected |
| First implementation, controls, repeat | PASS | 86e63ae / D | [first ledger](docs/first-validation.md), [initial loss](docs/first-study.md) | superseded |
| Ordered study freeze | PASS | 455a6a6 → 2b6fab8 / Mac, D | `python -m wmk.holdout --include-debug`, `python -m bench.audio_check --holdout` → `manifests/pro-holdout.json`, `results/optimization/pcm.json` | no holdout tuning |
| One-factor development trials | PASS | ce9aef1 → 5ad5367 / D | `scripts/schedule.sh`, `python -m bench.ladder` with named builds → `docs/schedule-trials.md`, `results/optimization/` | rejected trials retained |
| Clean native build, device and sanitizer | PASS | f706316 / D | `scripts/build.sh; scripts/gpu.sh` → O `environment.json`, `pre-proof.tgz`; 6 GPU tests, 3 cases per tool, 0 errors | none |
| Replays, cache chains, edge and free greedy | PASS | f706316 / D | `python -m bench.verify --run "$WMK_RUN"` → O `correctness.json`; manual teacher captured at ce9aef1, `gold.tgz` | none |
| Demo, ± probes and actual launch proofs | PASS | f706316 / D + Mac reparse | `scripts/demo.sh`, `scripts/trace.sh MODE`, `scripts/verify-traces.sh` → O `demo.json`, `trace-*.json`; 11 vs 352 vs 14,531 | none |
| Same-state timing and hardware counters | PASS | f706316 / D | `scripts/benchmark.sh --plan fusion; scripts/profile.sh` → O `fusion/`, `counters.json`, `sass.json` | none |
| Independent 32-speaker PRO pilot | PASS | f706316 / D | `scripts/benchmark.sh --plan pro-holdout --repeat 0` and `1` → O `pro-holdout-*`, `docs/pro-pilot.md`; 1,920 timed passes | dev only |
| CT2 substitution, shared PCM, worker isolation | PASS | f706316 and isolated harness ef6a329 / D | `bench.ct2_bridge`, `--plan pro-audio`, `bench.isolated` → O `bridge.json`, `pro-audio-0/`, `isolation.json`, `docs/ct2.md` | diagnostic only |
| Off-machine transfer and shutdown | PASS | D → Mac | SHA-256 matched 611/611 first and 1,940/1,940 second build/run files; `scripts/check_artifacts.py`, `results/artifacts.json` | VMs deleted |
| Desktop session A | BLOCKED | NVIDIA GeForce RTX 5090 | `WMK_ROLE=release WMK_PRESET=portable scripts/run.sh session-a` after setup and portable build | separate spend approval, host, session limits |
| Desktop B, held-out pilot, clean repeat | NOT RUN | desktop only | `scripts/reproduce.sh` → `docs/report.md` via `scripts/report.sh RUN` | session A |

Local CPU recheck: clean checkout on macOS arm64 / Python 3.12, `scripts/setup.sh cpu && scripts/cpu.sh && scripts/report.sh` (196 CPU tests). GPU commands were tested in stages; no claim of an uninterrupted desktop reproduction. Scripts and data locations: [reproduction](docs/reproduction.md).

**Resume:** Use a separate desktop GPU for release validation. Do not tune on the 32 PRO speakers or the frozen test-clean manifest.
