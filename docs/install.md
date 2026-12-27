# Use Whisper from outside a checkout

Ship **source**, not a standalone Python wheel. Build on the target host. Keep `python/wmk/`, `manifests/`, the C++/CUDA build inputs, launchers and notices together. `scripts/dist.py` reads a literal allowlist of regular Git blobs at one `HEAD`, not your working files. It adds `.revision`; no Git history, checkpoints, audio, credentials, environment or binaries travel with it. The only historical output included is `results/optimized/demo.json` for the optional `examples/live_endpoint.py --recorded` CPU replay, **not inference**. Do not move the installation **after** setup: the venv, build link and library paths are host-local.

For measured Linux installation receipts and first transcripts, see `docs/resident.md` in the full checkout at the revision in `.revision`. The receipts identify the exact archives tested, not every subsequent commit.

## Make the archive

From the desired committed revision, in Bash:

```bash
set -euo pipefail
work=$(mktemp -d)
python3.12 scripts/dist.py "$work/wmk.tar.gz" > "$work/wmk.tar.gz.sha256"
cd "$work"
```

For another machine transfer just those two files and start in their new, empty directory. Check the checksum against a trusted copy. Use `shasum -a 256 -c` on macOS.

```bash
sha256sum -c wmk.tar.gz.sha256
tar xzf wmk.tar.gz
app="$PWD/whisper-megakernel"
export WMK_DATA="$PWD/wmk-cache" WMK_ROLE=release WMK_PRESET=portable
mkdir caller && cd caller
```

**CPU import only**, in a disposable extraction: create an isolated Python 3.12 venv with only NumPy. The last command imports the resident and endpointed APIs, reads manifests and prints their locations without torch, CUDA or models. `--offline` needs a cached wheel; alternatively install NumPy 2.2.6 from a local wheelhouse. Do not reuse this venv for GPU setup.

```bash
python3.12 -m venv --without-pip "$app/.venv"
uv pip install --python "$app/.venv/bin/python" --offline --no-deps numpy==2.2.6
"$app/scripts/doctor.sh" --import-only
```

For an optional **recorded** CPU replay, also install `av==15.1.0` in that venv and run the following. The first command downloads public dev-clean only if the clip is absent. The second decodes real audio but replays archived IDs; it never runs inference.

```bash
"$app/scripts/dist-python.sh" "$app/scripts/dist-debug.py"
"$app/scripts/dist-python.sh" "$app/examples/live_endpoint.py" --recorded
```

**CPU evidence (2026-12-27):** the source layout imported from a separate caller directory in a new Python 3.12.7 venv with only NumPy 2.2.6 on macOS arm64. Adding PyAV 15.1.0 exercised the recorded replay on the 49,600-sample fixture. `python -m pytest -q tests/cpu/test_doctor.py` covers offline relocation, library lookup and rejection cases. This is not Linux or CUDA evidence.

## Build and check on an authorized desktop 5090

Use a **fresh extraction**, one visible `NVIDIA GeForce RTX 5090`, Linux x86-64, proposed driver 595.71.05. The [pinned stack](../manifests/gpu.json) uses `docker.io/pytorch/pytorch@sha256:3878fcd85c416d8a837aca22f6b3382a4dd9e77111da4ad6d3612fc354912321` (`2.15.0-cuda13.2-cudnn9-devel`, linux/amd64). No Docker CLI is needed inside it. Provide Python 3.12 with the image's torch 2.15.0+cu132, CUDA 13.2.2 (nvcc 13.2.86), cuDNN 9, `nvidia-smi`, CUPTI, `cuobjdump`, `nsys` 2025.6.3.541, GNU C++, `ffmpeg` and `uv`. Budget 32 GiB host RAM and 45 GB free after the image as planning allowances. Use a writable path without spaces, no activated environment and no `PYTHON` override.

```bash
# Still in caller/, after extracting on the target. Keep the exports above.
"$app/scripts/setup.sh" gpu
"$app/scripts/build.sh"
"$app/scripts/doctor.sh" --build-only > build.json
"$app/scripts/dist-python.sh" -m wmk.models
"$app/scripts/dist-python.sh" "$app/scripts/dist-debug.py"
"$app/scripts/doctor.sh" > doctor.json
"$app/scripts/doctor.sh" --transcribe openai | tee first-openai.json
"$app/scripts/doctor.sh" --transcribe faster-whisper | tee first-ct2.json
```

`--build-only` checks the actual production `_wmk.Plan` and residency before weights. The ordinary doctor also hashes all pinned files in `$WMK_DATA/models`. Setup installs `manifests/gpu.lock`; the launcher reuses `.build/libs` for CTranslate2's separate cuBLAS 12, not just PyTorch's CUDA 13 libraries. The debug fetch verifies a public dev-clean archive and saves only `174-84280-0009.flac` (3.1 s). It does not fetch test-clean. Each encoder runs in a **fresh process**. Both use the direct full decoder; `faster-whisper` here supplies the CTranslate2 encoder, not the stock recognizer. Each checks the first file transcript against the public words ignoring case and punctuation, then requires identical PCM and endpointed text, the requested backend and natural EOT.

`doctor_to_first_text_ms` runs from diagnostic entry through synchronized first file text, including preflight and model verification, excluding interpreter startup, installation and downloads. `load_verify_ms` and `first_file_ms` are subintervals. Peak PyTorch allocated/reserved bytes and process RSS include the parity checks. CT2 allocations are **outside** PyTorch's allocator. The smoke test also samples whole-device NVML usage with a 10 ms wait between polls; this high-water estimate includes other processes and may miss brief spikes. It is distinct from the final CUDA memory snapshot. Keep the JSON with build logs. No import or single-clip check proves release eligibility, WER or a speed advantage.

## Separate PRO development checks

Only for an authorized **RTX PRO 6000 Blackwell Server Edition**, in another fresh extraction and output directory. Use the same Linux image and tools, but record the observed host driver instead of applying the 5090 driver pin. Change both the exported role and the requested doctor role. Do **not** reuse these results as desktop qualification. If planning to check short mel, append `--both-debug` to the `dist-debug.py` command below to avoid fetching dev-clean twice.

```bash
export WMK_ROLE=development WMK_PRESET=ordered  # retain the absolute WMK_DATA above
"$app/scripts/setup.sh" gpu
"$app/scripts/build.sh"
"$app/scripts/doctor.sh" --role development --build-only > pro-build.json
"$app/scripts/dist-python.sh" -m wmk.models
"$app/scripts/dist-python.sh" "$app/scripts/dist-debug.py"
for encoder in openai faster-whisper; do
    "$app/scripts/doctor.sh" --role development --transcribe "$encoder" | tee "pro-$encoder.json"
done
```

## Check the short frontend on this CPU

Before using the ordered PRO OpenAI default on a different CPU or math stack, run this check from `caller/` after the pinned `setup.sh gpu`, **not** in the NumPy-only import environment. Use the same installation and interpreter as the worker. No additional packages, model weights, GPU execution or test-clean data are needed for this check.

```bash
"$app/scripts/dist-python.sh" "$app/scripts/dist-debug.py" --both-debug
"$app/scripts/dist-python.sh" -m bench.short_mel "$PWD/short-mel.json"
```

The first command prepares just the two frozen dev-clean debug clips, fetching the verified dev-clean archive once if either is missing. Without `--both-debug` it still prepares only the doctor's short clip. The second command requires a **new** output path. Require exit zero, `status: PASS` and 346 matched arrays (both FP32 and FP16). This checks mel parity, not recognition. `load()` does not run this gate. If unchecked or failed, explicitly use `load(frontend='eager')` or `--frontend eager` instead of short; do not treat that as a short-path result.

## Run the selected application

`from whisper_megakernel import load; engine = load()` performs an explicit build check. The qualified ordered PRO path selects `frontend='short'` with the OpenAI encoder. The release role starts with the unmodified `frontend='eager'` and portable control. Explicit overrides are not retried as another backend. See `docs/whisper-release.md` in the full checkout for the population and quality limits.

From `caller/`, keep the absolute `WMK_DATA` and the paired exports used to build (`WMK_ROLE=development WMK_PRESET=ordered` on PRO or `WMK_ROLE=release WMK_PRESET=portable` on desktop). After the checks above, try the paced endpoint example or run your own script through the launcher, not plain venv Python:

```bash
"$app/scripts/dist-python.sh" "$app/examples/live_endpoint.py" --encoder openai --chunk-samples 317
# For your own Python file: "$app/scripts/dist-python.sh" /absolute/path/to/your_worker.py
```

## Run your own worker on the desktop build

```bash
"$app/scripts/dist-python.sh" - <<'PY'
from wmk.doctor import diagnose
from wmk.contract import clips
from wmk.transcriber import Transcriber
diagnose()  # strict build gate, once outside the hot path
engine = Transcriber(encoder='openai')
clip, path = next(clips('debug'))
print(clip['id'], engine.transcribe_file(path))
PY
```

The same launcher accepts `/absolute/path/to/your_worker.py`. It keeps the caller's working directory, uses the local interpreter and `.build/current`, and ignores caller `PYTHONPATH`, cwd imports and the user site. Keep `WMK_DATA` absolute. For endpointed PCM use `wmk.endpoint.EndpointSession(engine)`; Whisper is not causal word streaming.

**If it stops:** missing weights or clip → run the two explicit fetch steps; checksum mismatch → move the bad file aside first. The desktop gate rejects PRO boards, laptops, extra devices, trial aliases, phase builds and digest mismatches. The underlying build defaults to `ordered`; desktop qualification starts with explicit `portable`, **one CTA per SM**. Remove individual `WMK_*` tuning flags and rebuild in a new extraction. Never relabel an ordered build or edit the archive evidence to pass. The desktop build and real transcripts remain unverified until run on that hardware.
