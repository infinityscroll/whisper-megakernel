# Validation ledger

Target: one L40S (user-approved change from RTX 4090), SM 8.9. v1 unverified. Comparison NOT RUN. Stretch UNVERIFIED.

| Milestone | Status | Revision / environment | Command → evidence | Next blocker |
|---|---|---|---|---|
| Source and option freeze | PASS | initial contract / macOS arm64 | upstream inspection → `manifests/{models,tokens,experiment}.json` | runtime API check |
| CPU, fixtures, data | NOT RUN | local | `scripts/cpu.sh` | integration |
| A: toolchain, trace fixture, controls, calibration | NOT RUN | Linux L40S | `scripts/run.sh session-a` | CPU gates |
| B: candidate, controls, demo, proof | NOT RUN | Linux L40S | `scripts/run.sh session-b` | calibration |
| Pilot, clean rerun | NOT RUN | Linux L40S | `scripts/reproduce.sh` | proof |
