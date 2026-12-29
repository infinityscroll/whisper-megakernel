# Synthetic ordered Whisper cached-step comparison

This development screen compares **one forced cached decoder step**, not a
sequence or a transcription. No checkpoint, recording, encoder, prefill, token
selection or end-to-end client is involved. No inference about WER, file speed,
a desktop 5090, or release selection follows from these measurements.

## Run

From the checkout root, with Python 3.12. Tests use CPU Torch; `--check` uses
only the standard library. For actual execution use one visible NVIDIA RTX PRO
6000 Blackwell Server Edition, Linux x86-64 and Torch `2.15.0+cu132`. Set `B`
to the **trusted, completed** `build.py` directory including `build.json` and
one `_wmk.cpython-312-x86_64-linux-gnu.so` per requested arm, not a device-only
build. Use fresh output directories. `base` must come first on the command line.

```bash
set -eu
D="$PWD/experiments/cross_stream"
python -B "$D/test_synth.py" -v
B=/absolute/build
O=/absolute/results
arms=(base packed async4 async6 pipe4 pipe6)
python -Bu "$D/synth.py" --build "$B" --out "$O/smoke" --arms "${arms[@]}" --smoke
python -BS "$D/synth.py" --check --out "$O/smoke" --build "$B"
# Keep all smoke receipts. Repeat p=4 in the full run only for admitted arms.
read -ra arms <<<"$(python -BS -c 'import json,sys; print(*json.load(open(sys.argv[1]))["eligible"])' "$O/smoke/summary.json")"
python -Bu "$D/synth.py" --build "$B" --out "$O/full" --arms "${arms[@]}"
python -BS "$D/synth.py" --check --out "$O/full"
```

## Gates and scope

* Check the binary digests against the manifest, the trial label against the
  requested name (none for `base`), all ordered schedule flags, cooperative
  SM120 and plan capacity ≥3 CTAs/SM. Grid = 3 × the device-reported SM count.
  Load each extension separately and call its real `Plan.step` on the current
  non-default Torch stream. Bad position and truncated logits must be rejected.
* Shape `(32,1280,20,448,1500,51866)`. A seeded CUDA generator fills bounded
  uniform weights directly in striped/paired native storage (fan-in-scaled
  projections), packed cross K/V and self slots. This is equivalent in law to
  packing independent samples. The tied FP16 matrix is the actual striped token
  embedding; norm scales are one. Templates and parameters are hashed before
  and after. The prior is synthetic, not produced by the decoder.
* At p=4 (smoke), then 32, 128, 447 (full only), request a direct range and a
  32-way layerwise control, each with and without capture on fresh copies.
  Poison outputs and the new cache slot with NaNs. Against captured direct
  `base`, require finite and byte-identical final hidden, all 51,866 logits,
  appended K and V separately, and in capture runs all 32 layer residuals.
  Compare the prefix, future slots and cross K/V bitwise to untouched copies.
  Repeat the direct no-capture state and verify it again: the fixed token
  `1234+p` overwrites only slot `p`. Launch counts here describe the requested
  binding paths, **not** a measured physical launch trace.
* A nonresident or mismatching trial is excluded, never timed. Check `excluded`
  even on exit 0; `eligible` means parity, **not** speed. Baseline failure,
  identity drift, post-round corruption or no surviving trial exits nonzero.
  `incomplete.json`, if present, is diagnostic only. No sanitizer, internal
  attention-context comparison or external numerical reference is implied.

## Event measurement and receipts

Two rounds, each with two untimed sweeps then 12 paired blocks. Every block
visits all four positions. At each position every eligible arm gets one event
pair around three direct no-capture calls with preallocated state. Rotate arm
order and reverse adjacent blocks: every pair runs in each relative order six
times per position per round. No tensor creation, cache reset, host copy or
synchronization between event markers. Check each state's last output after
each round; intermediate timed calls are not separately inspected.

`run.json` records identities, guards, output hashes and every ordered visit
(total event ms). `summary.json` gives each arm's block means (µs/step, equal
position weights), medians and median paired reduction `100×(1−trial/base)`;
positive is faster. Each round has its own descriptive 95% percentile interval
from 4,096 seeded resamples of its 12 paired blocks. Positions and repeated
calls are not independent draws. Serial effects, shared device and multiple
comparisons limit inference. No warm-up extrapolation or winner gate.

Keep both JSON files and `SHA256SUMS`. `--check` with the same script validates
checksums, identity, qualification and visit completeness, and recomputes the
summary. Add `--build "$B"` to rehash the actual files. This detects corruption
and inconsistent receipts, not deliberate fabrication of a complete run.
