# First allocation · superseded validation ledger · 2026-12-27 UTC

**v1 unverified.** Development comparison **COMPLETE** on RTX PRO 6000 Blackwell Server Edition. Final desktop RTX 5090 comparison **BLOCKED**, stretch **UNVERIFIED**. No test-clean timing, no RunPod provisioning, no 4090/Ada measurements. Commands were run in stages, with fixes; not claiming a one-command clean desktop reproduction.

`D` = Linux x86-64, one Lor RTX PRO 6000 Blackwell Server Edition, driver 620.70.10, SM 120, CUDA 13.2.2, PyTorch 2.15.0+cu132, Nsight Systems 2025.6.3.541. `R` = `results/selected/` (retained). All native modes in R share source `86e63ae951060436097edc8a6393a5da58260fb5`, binary `88bb1594edf78b477f9c6aca51fa70da23ed393acdea861870669e67d963402e`.

| Gate | Status | Revision / environment | Command → evidence | Next blocker |
|---|---|---|---|---|
| Contract, CPU and filters | PASS | aa3c475 → 5c7b3aa / macOS arm64 Python 3.12 | `scripts/setup.sh cpu && scripts/cpu.sh` (183), `python -m bench.check_openai_cpu --out results/cpu-integration.json` | none |
| Frozen 37 clips, model hashes | PASS | 1464746 / Mac audio, D both | `scripts/data.sh; python -m wmk.models` → `manifests/`, `first.tgz`, `calibration.tgz` | none |
| Calibration | PASS | 6940723 → d90834f / D | `python -m bench.golden --run "$WMK_RUN" --calibrate` → `results/development/calibration.json`, `tests/tolerances.json` | keep gates frozen |
| First crossover | PASS | c8c50b0 / D, parser 0dd6acc | `scripts/trace.sh` per mode, `scripts/benchmark.sh --plan fusion` → `docs/development.md` | superseded by repeat |
| Profile and bounded trials | PASS | 64afe68 → 9962615 / D | `scripts/profile.sh; scripts/trials.sh; python -m bench.trials` with paths per `docs/tuning.md` → `docs/trials.md` | screen only |
| Wide-load candidate | FAIL | 49bc792 / D | `python -m bench.verify --run "$WMK_RUN"` → `results/development/failed/w128-chain.json` | rejected: hidden 0.0234375 > 0.02 |
| Native rebuild, sanitizer | PASS | 86e63ae / D | `scripts/build.sh; scripts/gpu.sh` → R `environment.json`, `retained.tgz`; five GPU tests, two cases/tool, zero memcheck/synccheck errors | none |
| Real replays, independent chains, edge/greedy | PASS | 86e63ae / D | `python -m bench.verify --run "$WMK_RUN"` → R `correctness.json`; reused frozen debug inputs from d90834f | none |
| Demo, ± probes, all launch counts | PASS | 86e63ae / D | `scripts/demo.sh --out ...; scripts/trace.sh MODE` → R `demo.json`, `trace-*.json`, `traces/`; CPU reparse matched | none |
| Paired repeat, profiling | PASS | 86e63ae / D | `scripts/benchmark.sh --plan fusion` and `--plan controls`, `scripts/profile.sh` → `docs/selected.md`, R raw rows | dev only |
| Durable transfer / shutdown | PASS | D → Mac | 611/611 remote files matched SHA-256, `scripts/check_artifacts.py`, `results/artifacts.json`; VM deleted 03:12:36 UTC | no instance running |
| Desktop session A | BLOCKED | NVIDIA GeForce RTX 5090 | `WMK_ROLE=release scripts/run.sh session-a` after setup/build | separate spend authorization, session limits and host |
| Desktop B, held-out benchmark, clean repeat | NOT RUN | desktop only | `scripts/reproduce.sh` → `docs/report.md` via `scripts/report.sh RUN` | session A |

No automatic rental or billing action is part of these scripts.

**Resume:** first obtain explicit 5090 access and a session spending/time limit; recheck the live hourly and storage quote. See [reproduction](reproduction.md). Do not rent while waiting or infer a desktop result from D. No work is scheduled.
