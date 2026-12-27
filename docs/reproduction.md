# Reproduce without mixing machines

The billable session used for development was one **NVIDIA RTX PRO 6000 Blackwell Server Edition**, not a GeForce. One visible GPU only. `role()` checks the actual SKU and capability; the run identity includes SKU, role, visible count, source revision and binary SHA-256. A separate `NVIDIA GeForce RTX 5090` **desktop** validation and clean repeat are required. Do not change an evidence file to relabel a machine. Staging an experiment does not grant permission to rent a GPU.

## Environment

Use a clean Linux x86-64 host with NVIDIA container support. The resolved Docker Hub linux/amd64 base is `docker.io/pytorch/pytorch@sha256:3878fcd85c416d8a837aca22f6b3382a4dd9e77111da4ad6d3612fc354912321` (`2.15.0-cuda13.2-cudnn9-devel`). See `manifests/gpu.json`, `manifests/gpu.lock`, and the [actual development inventory](../results/development/environment.json). The [CUDA 13.2 Update 2 table](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html) pins compiler 13.2.86 and Nsight Systems 2025.6.3.541. The proposed desktop [595.71.05 Linux driver](https://download.nvidia.com/XFree86/Linux-x86_64/595.71.05/README/supportedchips.html) lists the exact SKU. This is a proposed, **untested desktop stack**. Do not infer toolkit compatibility from `nvidia-smi`. If the provider cannot offer this driver, resolve and document the substitute before a release run; the desktop gate currently requires this pin. Never install a host driver into the pod.

Use Python 3.12, system PyTorch from the image, `uv`, GNU C++, `ffmpeg`, `git`, `timeout`, `cuobjdump`, `nsys`, `compute-sanitizer`, optionally `ncu`. In a fresh disposable Ubuntu container only, if needed:

```bash
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg git g++ python3-venv
command -v uv || python3 -m pip install --break-system-packages uv
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nvcc --version; cuobjdump --version; nsys --version; compute-sanitizer --version
```

Allow **at least 45 GB free after the image**, 32 GiB host RAM recommended: 6.2 GB checkpoints, ~0.7 GB public archives, Python dependencies, replay archives, separate builds, raw traces and transfer headroom. The application does not size allocations to fill VRAM. The full data download command only fetches public data. No HF token is required. `scripts/setup.sh gpu` creates `.venv` exposing the image's torch, constrains the framework and installs locked add-ons without replacing it. Use a **fresh checkout** rather than upgrading a Mac/CPU virtualenv. The CPU dependency lock is separate and hash-pinned.

## Already-authorized Lor development VM

This repo does not create paid machines. After authorization, choose `RTX-PRO-6000`, one GPU, 8 vCPU, 32 GiB host RAM, hard expiry at the approved session end. Check live rates with `lor vm limits` before requesting a session. Check the actual name, expiration and cost before running. The source-only staging script requires an existing running VM and a clean commit. Do not transfer the home directory, credentials, existing audio or cache files.

```bash
scripts/stage-lor.sh --local       # inspect the printed archive with tar tzf
scripts/stage-lor.sh "$VM_ID"      # uploads whitelisted committed inputs only
rev=$(git rev-parse HEAD)
lor vm exec --vm-id "$VM_ID" --no-with-connections --command "cd wmk-$rev && nvidia-smi && nvcc -V"
```

On that machine, `cd` to the printed revision's fresh `wmk-…` directory, install missing system prerequisites, then use the commands below. VM staging writes `.revision` instead of shipping `.git` history. `WMK_DATA` may point at a previously populated, verified, public cache. `scripts/build.sh` always uses a fresh directory and switches `.build/current` only after binary validation. It never erases an old build or run. All paths below are relative to the repo root unless exported as absolute paths.

```bash
export WMK_ROLE=development WMK_RUN="$PWD/.runs/first-dev"
scripts/setup.sh gpu
scripts/cpu.sh
scripts/build.sh
scripts/run.sh session-a   # GPU tests, sanitizer, +/- probes, read probe, data, weights, real smoke, controls, calibration
# Inspect calibration, header and failures before going on. Never rewrite the tolerances.
scripts/run.sh session-b   # debug recordings, verify, demo, proof, crossover
scripts/profile.sh         # separate, no clock lock; counters never used as timings
# Optional gated trials only after the above; see tuning.md.
```

The real experiments were staged incrementally including repairs and rechecks, not an uninterrupted invocation of the combined script. For an isolated command after setup: `source scripts/env.sh; python -m wmk.models`; `scripts/data.sh`; `scripts/gpu.sh`; `scripts/demo.sh --mode full --audio "$WMK_DATA/audio/174-84280-0009.flac" --out "$WMK_RUN/one.json"`; `scripts/trace.sh full`; `scripts/benchmark.sh --plan fusion`. Use distinct output paths and fresh trace directories. The full probe, not a positive toy probe, is required for a real result. To recheck SQLite offline see [trace.md](trace.md).

## Desktop validation and clean repeat

No RunPod reservation is authorized by the repository. On 2026-12-27 the [5090 listing](https://www.runpod.io/gpu-models/rtx-5090) advertised **from $1.39/GPU-hour**; [billing](https://docs.runpod.io/pods/pricing) also charges storage, including stopped volume disks. Recheck current pricing and availability before running. Do not assume a listing guarantees availability or tracing privileges.

Repeat session A and B on the actual desktop SKU with `WMK_ROLE=release` and a new directory. Recheck occupancy, all calibration and debug checks, real launches and file controls. Tune only on development clips if justified, with the same acceptance rules. Freeze code, flags and gates before any test-clean timing. After prerequisites, the clean, one-command release path is:

```bash
WMK_RUN="$PWD/.runs/release-01" scripts/reproduce.sh
```

This is intentionally gated: a PRO 6000 cannot enter the final test stage. A clean second checkout with a distinct run directory, no edits, the pinned environment and verified artifacts is required for v1. Compare build identities per run; fresh links may yield different hashes. Do not combine timing rows from one build with a trace from another. Keep the original run as well. Regenerate from **one** complete run with `scripts/report.sh "$WMK_RUN"`. No release run has been performed yet.

Before stopping any rental, copy **all** required `.runs` evidence, build logs, extension, resource dumps, session logs and public input checksums off the VM. Include the underlying files if replay paths are symlinks. Example inside one throwaway VM: `tar czf /root/evidence.tgz .runs .build && sha256sum /root/evidence.tgz`; locally `lor vm cp "$VM_ID:evidence.tgz" .artifacts/evidence.tgz && shasum -a 256 .artifacts/evidence.tgz`. Verify the digest and tar listing first. Do not publish the archives or include weights in Git. Stop the authorized machine promptly; temporary storage is destroyed at teardown.

### Transfer without a Git remote

`scripts/bundle.sh` emits a tracked, allowlisted checkout snapshot with `.revision` and an adjacent SHA-256 file. No weights, audio or owner-only archive is included. After authorization, copy only the bundle and checksum to a clean GPU directory, run `sha256sum -c whisper-megakernel-*.tar.gz.sha256` and `tar xzf whisper-megakernel-*.tar.gz`, then `cd whisper-megakernel`. See NVIDIA’s [Blackwell compatibility guidance](https://docs.nvidia.com/cuda/blackwell-compatibility-guide) and `scripts/native.sh` for why the build checks actual machine code. The portable archive does not replace the toolchain requirements above.

## Second PRO 6000 study

This is an independent development experiment, **not** the desktop release command. Run ID `f706316` produced the measured binary. The matching public checkout is `1fb992cd73d52509989b7600da2a8252dae6521f` ([revision map](source-map.md)); use the current checkout for the report generators. On an authorized single PRO 6000 from a clean checkout with the same prerequisites above:

```bash
export WMK_RUN="$PWD/.runs/pro-study"   # must not already exist
scripts/pro-study.sh qualify            # includes positive and negative trace tests
scripts/profile.sh                      # optional, not overlapped with any measurements
# Inspect the checks. Freeze this build, options and dataset before opening the holdout.
scripts/pro-study.sh pilot
PYTHONPATH=python:. .venv/bin/python -m bench.pro_report --results "$WMK_RUN" --out "$WMK_RUN/pilot.md"
```

The actual run staged the same commands incrementally. It reused manual-teacher replays generated before choosing the optimized binary, with hashes and source metadata inside the archives. **No calibration threshold was changed.** On the final build, `scripts/gpu.sh` additionally exercised production-size first and last ranges at position 447 under both sanitizer tools. The portable build uses `WMK_PRESET=portable scripts/build.sh`; the second-round optimized candidate is `WMK_PRESET=ordered scripts/build.sh` (default). No trial can switch mode at runtime.

To repeat individual ablations on a qualifying host, use e.g. `scripts/schedule.sh portable wave3 paired`, then `source scripts/env.sh` and `python -m bench.ladder --run "$WMK_RUN" --out "$WMK_RUN/my-down.json" portable wave3 paired`. Use `python -m bench.compare_schedules "$WMK_RUN/my-down.json" --parent paired:wave3`. The example compares an earlier production schedule with paired down enabled/disabled. The build aliases require unused names; never overwrite an earlier measurement. `scripts/trials.sh` is the separate first-round screen. See [the decision protocol](round2.md), [schedule trials](schedule-trials.md) and [private evidence map](../results/README.md).

The desktop command does not silently use this study's results. Begin with one CTA per SM there, remeasure legal occupancy and compare schedules on *debug* data, then qualify the selected build from scratch. Preserve 5090 measurements under new paths. Do not change the test-clean manifest or tune after evaluating it.

### Checks at the native generation boundary

After successful PRO qualification, `scripts/pro-study.sh pilot` includes the two primary repetitions, `--plan pro-audio`, and `python -m bench.ct2_bridge --holdout "$WMK_RUN" --out "$WMK_RUN/bridge.json"` under the configured shell. For the additional post-hoc process check, `source scripts/env.sh; python -m bench.isolated --run "$WMK_RUN" --out "$WMK_RUN/isolation.json"`. The controller launches two workers in series for each matched pair; they import different libraries. `scripts/report.sh` expects the published folder layout; to regenerate an additional study rather than the included one, point `bench.pro_report` at its run directory, and use `bench.bridge_report.report(run, trials)` with `pathlib.Path` arguments pointing at the run and `results/optimization` (only used to show explicitly historical debug results).

The recorded VM snapshot at `f706316` predates the extra worker script and reporting code. For a provenance-exact replay of the post-hoc check against that checkout, use the separately hashed `bench/isolated.py` from `ef6a329` on `PYTHONPATH` with `python /path/to/isolated.py --run "$WMK_RUN" --out "$WMK_RUN/isolation.json"`. Do not edit `.revision` to make different binaries look identical. When reproducing from the current checkout instead, all records should name your own revision.
