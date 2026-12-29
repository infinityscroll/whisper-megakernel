# Exact short log-mel experiment · CPU only

[Opt-in function](frontend.py) · [bit gate and paired runner](probe.py) · [tests](test_frontend.py) · [CPU-wheel pilot](cpu-pilot.json) · [deployment-wheel CPU pilot](cu132-cpu-pilot.json)

This is **not** a client default, installed backend, model change or transcription result. The only admitted torch builds are `2.15.0+cpu` and `2.15.0+cu132`, with Python 3.12, NumPy 2.2.6 and openai-whisper 20250625. Both pilots use **CPU tensors only**, with CUDA hidden. A wheel match alone does not establish numerical parity on a different CPU or math stack.

## What changes

- Cache the CPU Hann window. Keep OpenAI's existing cached 128-bin filters. No input, FFT, mel result or mutable workspace is cached.
- Make one private buffer for the incoming mono float32 samples, 8,960 appended zeros and both 200-sample STFT margins. Reflect **the extended signal** on the left (indices 200 through 1), including for one sample; the right reflection is all zeros. Call `torch.stft(center=False)` on that already-centered buffer and remove the extra frame as before.
- Compute `hypot(real, imag)` on contiguous FP32 planes and **then** square, rather than adding squared components. On this build the AVX512 torch headers use the same `Sleef_hypotf16_u05` for vector float hypot and vector complex abs; complex abs duplicates lanes. This is a reason to test, not a cross-platform equivalence guarantee. The [tests](test_frontend.py) also compare the padded samples and power bins directly.
- Preserve the projection width, clamp at `1e-10`, `log10`, maximum over **all** frames, floor at peak minus 8, add 4 and divide by 4 in that order, using private intermediates in place. Reject nonfinite PCM and a nonfinite log peak. Copy only the content frames into a fresh `128 × 3000` CPU FP32 result, writing positive zeros to the remainder in **mel** space.

For `n = 160c + r`, `0 ≤ r < 160`, the kept width is `c`, and the projection still has `c + 56` frames. Frame `c + 3` spans `[160c + 280, 160c + 680)`, wholly inside the appended zeros for every legal `n`. Thus a full silent frame follows every frame touching PCM. The discarded acoustic tail can still set the maximum. The 56-hop choice also preserves the full path's width modulo 64; that alone does **not** establish numerical parity.

## Reproduce from the checkout root

Use a fresh private target with the existing Python 3.12 CPU environment (torch 2.15.0+cpu, NumPy 2.2.6, requests, regex and tqdm already present). This example reads the two existing manifest-checked `debug` FLACs under `$WMK_DATA/audio`. Only the package installation uses public package sources. No checkpoints, ASR, model downloads or other recordings are needed.

```bash
set -euo pipefail
# Set PY to your Python executable with torch 2.15.0+cpu already installed.
PY=${PY:-python3.12}
D=$(mktemp -d)
export UV_CACHE_DIR="$D/uv-cache" TMPDIR="$D" XDG_CACHE_HOME="$D/cache" NUMBA_CACHE_DIR="$D/numba"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export WMK_DATA=/absolute/verified-data   # see manifests/audio.json
grep -E '^(openai-whisper|tiktoken|numba|llvmlite|more-itertools|av|pytest|iniconfig|pluggy|pygments)==' \
  manifests/gpu.lock > "$D/extra.txt"
uv pip install --python "$PY" --target "$D/pkg" --no-deps -r "$D/extra.txt"
export PYTHONPATH="$D/pkg:$PWD/python:$PWD"
"$PY" -m pytest -p no:cacheprovider -q experiments/mel_exact/test_frontend.py
"$PY" -m experiments.mel_exact.probe "$D/repeat.json" --blocks 32
```

To repeat with the **already installed** deployment wheel, reuse the above private target and run the following in the same shell. Set GPU_PY to the absolute Python executable in a separate venv with the matching deployment wheel and the same prerequisites. No GPU is needed.

```bash
(
  : "${GPU_PY:?set the deployment Python path}"
  export CUDA_VISIBLE_DEVICES=''
  "$GPU_PY" -B -m pytest -p no:cacheprovider -q experiments/mel_exact/test_frontend.py
  "$GPU_PY" -B -m experiments.mel_exact.probe "$D/repeat-cu132.json" --blocks 32
)
```

Require 31 passing tests, zero exit, the expected `context.versions.torch`, `status: PASS` and `gate.matched: 419` **on the intended host** before explicitly importing `from experiments.mel_exact.frontend import segment` and calling `segment(pcm, sample_rate=16000)`. The function does not run this gate. If unchecked or failed, do not use it. `--blocks 0` runs only the gate. A new JSON path is required; errors stop the run and are recorded rather than silently falling back.

## Protocol and pilot · 2026-12-29 UTC

The [full oracle](../../bench/short_mel.py) uses OpenAI's 480,000-sample extension and subsequent crop and mel pad. The gate compares integer views of every output, including signed zeros. It retains the original 346 cases (two debug clips, endpoint impulses, silence and seeded noise at all hop residues), adds 64 discarded-peak cases across all frame-width residues mod 64, five gains, signed zeros, strided, reversed and read-only input. The digest covers the PCM, oracle FP32 and oracle FP16 bytes in C order for each case in sequence. Tests separately enumerate the frame geometry for all 1–480,000 sample counts and exercise rejection, storage isolation and a deliberately wrong zero sign.

**Both wheels passed 31 tests and matched 419/419 cases.** On this Linux Xeon VM (AVX512, one torch intra-op thread) the candidate and [existing short path](../../python/wmk/short_mel.py) matched full-padding OpenAI at every FP32 and CPU-converted FP16 bit. The two gate digests are identical.

**Shared-host CPU pilots, not isolated service latency.** Time just one CPU call on resident PCM under `torch.inference_mode()` with `perf_counter_ns`, including output allocation and release. The candidate also runs its input checks. Exclude file read, gate checks, FP16 conversion, transfers, encoder, decoder and model setup. Per wheel: eight warmups per clip and path, then 32 blocks (both clips × both paths, 128 timed calls), balancing clip and path order every four blocks. Raw order and nanoseconds are in `pilot.pairs`; a PASS tests correctness, never a speed threshold.

| Torch wheel (CPU execution) | Debug FLAC (duration) | Existing short median | Candidate median | Median paired short − candidate |
|---|---|---:|---:|---:|
| `2.15.0+cpu` | 174-84280-0009 (3.10 s) | 2.331 ms | 1.630 ms | 0.687 ms |
| `2.15.0+cpu` | 1673-143396-0006 (15.92 s) | 8.032 ms | 4.972 ms | 3.001 ms |
| `2.15.0+cu132` | 174-84280-0009 (3.10 s) | 2.293 ms | 1.535 ms | 0.739 ms |
| `2.15.0+cu132` | 1673-143396-0006 (15.92 s) | 7.652 ms | 4.535 ms | 3.026 ms |

These are per-call observations on two clips. The two processes ran sequentially, not as a paired comparison of wheels. Repeat on an isolated host before making a performance decision. No GPU, transcript or end-to-end outcome is inferred.
