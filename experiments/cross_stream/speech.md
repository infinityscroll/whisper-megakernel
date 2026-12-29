# Ordered Whisper: two-file development diagnostic

This is an opt-in continuation of the [synthetic cached-step screen](synth.md), **not** an installed frontend, an official checked release API, a primary benchmark or an accuracy result. It tests whether the two screened changes preserve the stock ordered + short outputs on two public debug files. It does not promote a binary, choose by speech timing, score WER, exercise a holdout, compare other ASR implementations or qualify a desktop GPU.

## Selection fixed before speech

1. Recheck the full synthetic receipt with `synth.read`, including the qualification rows, post-round checks, complete visits, recomputed summary, build manifest and all actual binary SHA-256s. A smoke-only run, missing round, invalid base or no parity-qualified trial stops here. Only known `build.py` ordered arms are allowed.
2. Per trial, round and position (4, 32, 128, 447), pair each visit to base in the same block. Require **all eight** median time ratios to be ≤1.01. Among surviving trials, maximize the smaller of the two round-level `median_reduction_pct` values from `synth.py`; break ties by ascending arm name.
3. The chosen trial must also have median reduction ≥1% **and** lower paired 95% bound >0 in **each** synthetic round for `selected`. If no position-safe trial exists, measure the same maximin choice among parity-qualified trials as `rejected_diagnostic`. Also use this rejected label if the chosen trial misses either effect/interval gate. Never substitute a different trial based on file times. `selected` means repeatable *within the synthetic screen* only.

## Run

Use the same trusted build and full synthetic receipt, Linux x86-64, CPython 3.12, one visible NVIDIA RTX PRO 6000 Blackwell Server Edition, Torch `2.15.0+cu132` and the checkout-pinned Whisper dependencies. Stage `.revision`, `python/`, `manifests/`, `experiments/cross_stream/`, `experiments/mel_exact/`. The local data root must contain the **original pinned OpenAI large-v3** file under `models/` and only the two original `debug` FLACs under `audio/`. Nothing is downloaded. Use absolute paths and a new output directory.

```bash
set -eu
W=/absolute/committed-export  # use the source directory from scripts/cross-stream.sh --prepare
# For a manual export, first archive the entire committed tree with git archive,
# and run: git rev-parse HEAD > "$W/.revision"  (from the original checkout).
B=/absolute/ordered-build
R=/absolute/results
D="$W/experiments/cross_stream"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export WMK_ROLE=development WMK_PRESET=ordered WMK_DATA=/absolute/data
PYTHONPATH="$B/base:$W/python:$W" python -BuP "$D/speech.py" \
    --build "$B" --screen "$R/full" --out "$R/speech"
# Same source checkout; standard library only. No checkpoint, FLAC, Torch or device needed.
python -BS "$D/speech.py" --check --out "$R/speech"
# Optionally also compare with the original screen and rehash the build files.
python -BS "$D/speech.py" --check --out "$R/speech" --screen "$R/full" --build "$B"
```

Allow only an explicitly authorized development device visit. A failure (including CPU parity) stops the experiment rather than silently replacing an arm. `incomplete.json`, if present, is not a result. The exits test protocol completion and parity, **not** whether anything got faster.

## Gates and timing

- Verify the pinned manifests, installed Whisper source, tokenizer, mel assets and versions. Run [`probe.verify`](../mel_exact/probe.py) on the actual host CPU at one thread under inference mode. Both stock short and the [candidate](../mel_exact/frontend.py) must match OpenAI at FP32 and FP16 on all 419 inputs, including the two checksum-verified files. The CPU oracle digest is recorded, not assumed identical across CPUs.
- Import the ordinary `_wmk` from the screened `base` directory, and load the trial extension separately. Verify both binary hashes and every plan attribute against the screen. Call `wmk.models.load_openai()` once. Pack once using stock `Pipeline`; only a shallow copy of `Weights` gets the isolated trial plan. Both use the same striped/paired weights and VALUES8 layout. Hash all packed tensors before and after. No installed module, default, or stock plan is replaced.
- Four fixed arms: `base_short`, `{selected|rejected_diagnostic}_short`, `base_candidate`, `{selected|rejected_diagnostic}_candidate`. All use the same full `Pipeline.transcribe` loop, stock attention, English prompt, 224-decision cap, real PyAV `load_pcm`, input checks, CPU segment, CUDA transfer, FP16 conversion, encoder, dynamic prefill/KV setup and greedy direct cached steps. The 3.10 s and 15.92 s files are `174-84280-0009` and `1673-143396-0006`. Every call reopens a file. No feature, KV, output or transcript cache.
- First replay each file on each arm outside timing. A private observer on `Pipeline.filter` records all pre-filter logits including prefill and the EOT decision; for each cached position it records all 32 residuals, final hidden and appended K and V. Check cursor, unaliased scratch, freshly allocated capture, removed hooks, finite outputs, unchanged prefix/cross caches, unused NaN tail, exact feedback and last-layer identity. Compare integer byte views to the base replay, including encoder features, prompt K/V and both native and canonical cross K/V. Hash each replay separately. A second no-capture warmup requests the stock filter audit. Every replay, warmup and measured file must agree in actual IDs, decoded text, EOT, decision positions, steps and synchronous stop counts. These are stock-relative checks, **not** a separate mathematical oracle.
- Measure 12 blocks × 2 clips × 4 arms = **96** visits. Alternate clip order. Within each four-block group and clip, use a seeded Williams square: each arm occupies each rank once, each directed adjacent pair occurs once, and every pair is equally often first. Each arm has a separate visit; there is no subtraction of staged timings. Synchronize before starting `perf_counter_ns`, call the same noninstrumented `full` loop (including the scalar stop wait per decision and text decoding), synchronize, then stop the clock. Hooks and return values are checked outside timing. Setup, replay, warmup and hashing are excluded. This is a serial file diagnostic, not a server or a lock/queue measurement.

## Receipt and interpretation

Keep `run.json`, `summary.json`, `SHA256SUMS` **and** the byte copy of those three synthetic files under `screen/`. `--check` verifies both sets of checksums, the exact nested screen digests, source identities, selection, gate inventory, replay and decision hashes, count/order of all visits and the regenerated summary. Adding `--screen` compares the three original files byte-for-byte. A checksum detects changed or inconsistent receipts, not fabrication of a whole new run. Only SHA-256s and counts for speech outputs are saved, never raw audio, model tensors, prompts, IDs, transcripts or private host identities. ID hashes use `synth.encoded`; text uses UTF-8; tensor hashes use contiguous native bytes.

`clip_median_ms` is per-file wall time. For each arm and block, average the two file times. Contrast the trial with base at both frontends, candidate with short at both plans, and the joint change with stock. Paired block reduction is `100 × (1 − trial_mean/base_mean)`; positive is faster. Report all block reductions, the median, and a descriptive 95% percentile interval from 4,096 seeded resamples of the **12 paired blocks**. `clears_descriptive_floor` requires ≥1% median and strictly positive lower bound; it never reverses synthetic rejection. These are repeated diagnostics on two known files and one shared host. They provide neither independent speed evidence nor an estimate for other recordings or hardware.

## CPU tests

With the Python dependencies available, no checkpoint or audio is needed for these tests:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$W/python:$W" python -B "$D/test_speech.py" -v
```

The fixtures drive `Pipeline._run`, request state, feedback and the real receipt check with CPU tensors and fake plans, inputs, transfer, model and device fences. They exercise selection, balance, the isolated `-BIS` reader, corruption (including signed-zero logits), leaks, aliasing, stale summaries and replacement by another valid synthetic receipt. They cannot validate CUDA execution or real transcription.
