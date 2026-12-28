# Single-window CPU input experiment

`from whisper_pcm import read_native` (with `PYTHONPATH=python:.`). Pass a trusted, stable local audio path, not a URL, playlist, pipe or file-like object. Returns `(samples, reader)` with one-dimensional float32 mono audio at 16 kHz, 1–480,000 samples. No result cache, inference, benchmark integration or change to the package reader.

- `wav`: 44-byte RIFF/WAVE header, 16-byte PCM `fmt ` then `data`, mono s16le at 16 kHz, no other chunks. Check packing, file and chunk sizes and frame bound before reading PCM. Convert int16 to float32 and multiply by `1/32768`, as in `wmk.audio.load_pcm`.
- `soundfile`: opt in with `read_native(path, flac=True)` and an available SoundFile/libsndfile. Only native FLAC, 16 kHz mono PCM_16. Check STREAMINFO against decoder metadata and require a bounded, nonzero declared frame count and nonzero PCM checksum. Decode exactly that many int16 samples and verify shape and the FLAC MD5 of little-endian PCM. A length-only check can miss a falsely small count because libsndfile can stop at the declared count. This checksum checks consistency, not authenticity; this is not a validator for forged headers or appended streams.
- `pyav`: return `wmk.audio.load_pcm(path)` unchanged for other layouts, disabled FLAC, or missing optional SoundFile. Recognized native packing, length, checksum or decode failures raise instead of retrying. In particular, opted-in matching FLAC with unknown length or absent checksum fails closed; use the default reader for those files.

Run synthetic tests from the repository root:

```sh
PYTHONPATH=python:. python -m pytest -q tests/cpu/test_pcm_reader.py
```

NumPy and pytest suffice for WAV and dispatch checks. Optional cases use SoundFile for synthetic FLAC and PyAV for little-endian float32 byte comparisons. Passing these checks does not establish performance or end-to-end ASR equivalence. Keep FLAC opt-in pending separate measurement, including checksum cost.
