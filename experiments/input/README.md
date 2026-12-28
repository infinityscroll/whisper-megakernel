# Single-window CPU input experiment

`from whisper_pcm import read_native` (with `PYTHONPATH=python:.`). Pass a trusted, stable local audio path, not a URL, playlist, pipe or file-like object. Returns `(samples, reader)` with one-dimensional float32 mono audio at 16 kHz, 1–480,000 samples. No result cache or change to the package reader. The opt-in adapter and separate comparison below do not alter `wmk` or either original client study.

- `wav`: 44-byte RIFF/WAVE header, 16-byte PCM `fmt ` then `data`, mono s16le at 16 kHz, no other chunks. Check packing, file and chunk sizes and frame bound before reading PCM. Convert int16 to float32 and multiply by `1/32768`, as in `wmk.audio.load_pcm`.
- `soundfile`: opt in with `read_native(path, flac=True)` and an available SoundFile/libsndfile. Only native FLAC, 16 kHz mono PCM_16. Check STREAMINFO against decoder metadata and require a bounded, nonzero declared frame count and nonzero PCM checksum. Decode exactly that many int16 samples and verify shape and the FLAC MD5 of little-endian PCM. A length-only check can miss a falsely small count because libsndfile can stop at the declared count. This checksum checks consistency, not authenticity; this is not a validator for forged headers or appended streams.
- `pyav`: return `wmk.audio.load_pcm(path)` unchanged for other layouts, disabled FLAC, or missing optional SoundFile. Recognized native packing, length, checksum or decode failures raise instead of retrying. In particular, opted-in matching FLAC with unknown length or absent checksum fails closed; use the default reader for those files.

Run synthetic tests from the repository root:

```sh
PYTHONPATH=python:. python -m pytest -q tests/cpu/test_pcm_reader.py
```

NumPy and pytest suffice for WAV and dispatch checks. Optional cases use SoundFile for synthetic FLAC and PyAV for little-endian float32 byte comparisons. Passing these checks does not establish performance or end-to-end ASR equivalence. Keep FLAC opt-in pending separate measurement, including checksum cost.

## Separate PRO experiment · not the desktop gate

**Status, 28 Dec 2026: prepared, no GPU requests.** Remaining time was reserved for archiving other comparisons. No inference was run on the independent 32-reader set. Neither the CPU timings nor the input hashes below establish the latency of a complete transcription.

The reader above is a diagnostic dispatcher. The new **strict WAV adapter** has no fallback. It accepts only the conventional 44-byte header described above. It passes exactly the decoded samples to the already-loaded client, retains all result fields and returns `file_read` and `total` including the open. No new decoder, endpoint or quantization. Use it in a full checkout with `python/` importable:

```python
from whisper_megakernel import load
from whisper_pcm import Wave16
client = load()  # original selected client; needs the appropriate installed GPU stack
result = Wave16(client).transcribe_file_result("turn.wav")
print(result.text, result.stop_reason, result.truncated)
```

On the two public debug clips, [new local CPU measurements](cpu-wave.jsonl), the conventional WAV opening and conversion alone took median 2.468 / 3.812 ms via PyAV vs 0.049 / 0.121 ms via the direct parser (twenty paired reads per clip, alternating order, float32 bytes identical). On [native FLAC](cpu-flac.jsonl) the optional soundfile path with integrity checking was **slower** on both clips (0.539 / 2.634 vs 0.509 / 2.306 ms, six paired reads each). It stays disabled. macOS arm64, Python 3.12.7, NumPy 2.2.6, PyAV 15.1.0, SoundFile 0.13.1 with libsndfile 1.2.2. No ASR, model, GPU or timing claim beyond file reading in these measurements.

The [separate registration](protocol.json) predates acquiring the untouched [32-speaker roster](roster.json). This is **LibriSpeech test-other** (211.990 s), not the desktop test-clean cohort, the 27-speaker accented evaluation or the original development selection. No exclusions after recognition. The primary question is the incremental effect of the WAV path **on the same W9 decoder**. Comparison to stock is secondary. Different file formats are never pooled. Warmup makes disk cache likely; neither reader caches any inference output or imported audio. An I/O improvement does not measure the contribution of decoder fusion.

### Reproduce

The controller requires the original qualified W9 checkout (see [its proof](../../docs/whisper-release.md)) and the exact binary named in the protocol. It never substitutes a trial extension. For a replication with a different build freeze a new plan and use new output locations; do not edit the original checksums. The extra Python files live in this separate checkout so the original source and extension paths stay intact. `EXTRA` is the absolute root of this checkout, `W9` is the original qualification checkout. The waveform preparation requires ~330 MB host memory and ~11 MB disk beyond the installed dependencies, no model. Use an already activated pinned Python with PyAV and NumPy. All data and run destinations must be new, private and outside the checkout.

```bash
cd "$W9"
export WMK_DATA=/absolute/verified-cache WMK_ROLE=development WMK_PRESET=ordered WMK_CLIENT_PLAN=short
export WMK_RUN="$W9/.runs/q-frozen"
source scripts/env.sh
export PYTHONPATH="$EXTRA/python:$PYTHONPATH"
D="$EXTRA/experiments/input"
root=$(mktemp -d)
"$PYTHON" -B "$D/recordings.py" debug --out "$root/debug-files"
# Downloads and verifies the pinned public archive or pass --archive /path/to/test-other.tar.gz
"$PYTHON" -B "$D/recordings.py" test-other --out "$root/other-files"
# Only on authorized, idle PRO hardware with all prerequisites and time to archive:
"$PYTHON" -B "$D/study.py" smoke --debug "$root/debug-files" --run "$WMK_RUN" --out "$root/pilot"
"$PYTHON" -B "$D/study.py" confirm --debug "$root/debug-files" --cohort "$root/other-files" \
    --prior "$root/pilot" --run "$WMK_RUN" --out "$root/result"
"$PYTHON" -B "$D/study.py" check "$root/result"
```

The original application/extension is qualified in a fresh process. A separate preflight checks that PyAV, the original stock file conversion and the checked WAV parser all return identical PCM on each relevant input. Native file times start before opening, end after all generator work, text and equivalent synchronization inside each worker; PCM times exclude opening and conversion. Each file's digest is checked outside timing for both arms. Two independent process pairs in reverse startup order; within each clip one warmup per arm and boundary, then three timed visits per arm. Across both rounds, every permutation of the three WAV arms occurs once per clip. PCM and FLAC have complementary AB/BA order. The two WMK readers share one resident model; stock runs in the other long-lived process. All 1,344 timed, 448 warm and four cold requests are retained on a complete run. No internal stop reason is inferred for faster-whisper. No population result if the run fails.

Attribution: LibriSpeech (c) 2014 Vassil Panayotov, [OpenSLR 12](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original transcripts, named subset and lossless PCM16 WAV repack without resampling or gain. No recordings in the checkout. The upstream archive is checked [before parsing](https://github.com/pytorch/audio/blob/v2.8.0/src/torchaudio/datasets/librispeech.py#L28).
