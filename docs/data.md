# Frozen audio pilot

Run from the repository root after setup. The preparation step uses only Python 3.12's standard library. Tests do not fetch data.

```bash
scripts/data.sh
# Or use both original .tar.gz files already on disk:
scripts/data.sh --archives /path/to/archives
PYTHONPATH=python:. .venv/bin/python -m pytest tests/cpu/test_data.py
```

`PYTHON` defaults to `.venv/bin/python`; `WMK_DATA` defaults to `.data`. Set `WMK_DATA` consistently for preparation and evaluation. Each `file` in [the manifest](../manifests/audio.json) is relative to that directory. The default command retrieves the **listed IDs**, not a fresh sample. A second run verifies the cached files. A bad local digest stops the command; move the offending file aside before retrying. No recordings belong in Git.

A cold fetch transfers 684,590,270 bytes. Allow 350 MB of temporary space (set `TMPDIR` if needed) and about 5 MB for the 37 retained clips. The two original OpenSLR archives matched the publisher's [MD5 list](https://www.openslr.org/resources/12/md5sum.txt) at freeze time. The command checks pinned sizes and SHA-256 **before** reading an archive, processes one at a time, and reads only regular files matching the expected layout. It never extracts archive paths to disk. Each clip has its own SHA-256 over the entire encoded file.

## Split and selection

- **Calibration:** `84-121123-0026` from dev-clean. Reserve it for setting numerical gates.
- **Debug:** `174-84280-0009` (short demo/trace) and `1673-143396-0006` (longer chain), both from dev-clean.
- **Held out:** 32 test-clean utterances, one per speaker, no speakers shared with development. Only these enter pilot WER and latency summaries. Do not use them for selection or tuning. This speaker sample is not full test-clean.
- **Edge:** generated `silence` (one second of zeros) and `near30` (479,999 samples, one sample below the 30-second limit). The latter uses a 250 Hz triangle during the final 100 ms of each second, omitting the last sample. Both are non-speech PCM WAVs with empty references. Check behavior separately; neither belongs in WER or timing summaries.

All audio is mono, 16 kHz, 16-bit. For speech, duration is the FLAC STREAMINFO sample count divided by 16,000. Audio is neither clipped nor transcoded. The `text` field holds the original reference, not a normalized or predicted transcript.

Only `scripts/data.sh --freeze` deliberately reselects from the pinned archives and replaces `manifests/audio.json`. Review any diff as a change of experiment. [The selector](../python/wmk/data.py) ranks eligible speaker IDs by ascending SHA-256 of ASCII `20250625/<id>`, then chooses the lowest-ranked eligible utterance ID per speaker by the same rule. Ties use the ID string. In order, dev-clean supplies one 12–30 s calibration clip, one 2–5 s debug clip and one 12–30 s debug clip, excluding speakers already used. Test-clean supplies the first 32 eligible speakers with nonempty utterances up to 30 s. Bounds are inclusive. No model outputs enter sampling.

## Attribution

[LibriSpeech ASR corpus](https://www.openslr.org/12/) © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The manifest selects and reformats transcript records and adds metadata; the selected recordings and reference words are unchanged. See V. Panayotov, G. Chen, D. Povey and S. Khudanpur, “LibriSpeech: an ASR corpus based on public domain audio books,” ICASSP 2015. The generated edge fixtures are original and covered by the repository's MIT license.

## Independent second-session development pilot

The first 37-file manifest and its SHA-256 were **not** changed. To avoid tuning on the 5090 evaluation set, `manifests/pro-holdout.json` freezes 32 additional, previously unused dev-clean speakers (256.54 seconds) under the same CC BY 4.0 terms. `wmk.holdout` removes every speaker in the first manifest before selecting 32 by the same SHA-256 rank rule; it picks one eligible utterance per speaker by that rank. No clip was selected by output, measured speed or quality. The host PCM integrity check is not model inference. To regenerate audio for this study only: `PYTHONPATH=python .venv/bin/python -m wmk.holdout --include-debug`. This downloads only dev-clean. The CLI's `--freeze` is for deliberately re-deriving the manifest, not for normal runs. `--archives DIR` accepts the original `dev-clean.tar.gz`. Never tune on either holdout.
