# Completed utterances in Python hosts

These adapters take one finished clip, not a stream of partials. Keep one transcriber in a dedicated worker and reuse it. Both clients require nonempty, finite mono float32 PCM at 16 kHz, at most 480,000 samples. **Only CPU input paths and host plumbing were exercised here**, not CUDA transcription, microphone capture, WER or latency.

## SpeechRecognition

Install the [optional plugin](../integrations/speech_recognition) separately. This is its sole source for **both** engines; installing the plugin does not install either engine. As [requested by the maintainer](https://github.com/Uberi/speech_recognition/pull/939#issuecomment-8123686924), it lives outside SpeechRecognition. The [original PR](https://github.com/Uberi/speech_recognition/pull/939) was closed, not merged.

### Clean CPU check

From this checkout, with `uv` and Python 3.12:

```bash
plugin="$PWD/integrations/speech_recognition"
work=$(mktemp -d)
uv venv --python 3.12 "$work/env"
py="$work/env/bin/python"
uv pip install --python "$py" "$plugin" numpy==2.2.6 pytest==8.4.2
(cd "$work" && "$py" -I -m pytest -q --import-mode=importlib "$plugin/tests")
```

Tests need no network after install, model, audio download or GPU. To also verify real speech, use the [public debug FLAC](data.md) from either checkout and a working `flac` executable. If needed, `PYTHON="$py" scripts/data.sh` fetches both Whisper archives (~685 MB); Voxtral's `python -m vox.assets audio` fetches just dev-clean. No recording is bundled.

```bash
clip="${WMK_DATA:-$PWD/.data}/audio/174-84280-0009.flac"  # or $VOX_DATA/audio/...
(cd "$work" && "$py" -I "$plugin/check_fixture.py" "$clip")
```

[The check](../integrations/speech_recognition/check_fixture.py) verifies the encoded file hash, then compares little-endian float32 SHA-256s at the transcriber boundary. The original gives 49,600 samples (`3cb0969c…`). Taking alternate samples and feeding them as 8 kHz gives 49,599 after interpolation (`8131677c…`); this is a conversion check, **not** evaluation audio.

### Use either resident client

In a separate, prepared Linux application checkout for [Whisper](clients.md) **or** [Voxtral](https://github.com/infinityscroll/voxtral-megakernel/blob/main/docs/clients.md), set the selected `WMK_DATA` or `VOX_DATA` to an absolute path before sourcing the environment. Keep the original benchmark environment unchanged. Set `plugin` to the absolute directory above, and `clip` to the same verified fixture. This optional GPU check requires the native extension and weights. It rejects empty output or different plugin/file text, with no CPU fallback.

```bash
source scripts/env.sh
uv pip install --python "$(command -v python)" "$plugin" numpy==2.2.6 pluggy==1.7.0 typing-extensions==4.16.0
cd "$(mktemp -d)"
# Pick just one in the matching environment:
python -P "$plugin/check_fixture.py" "$clip" --engine whisper
# python -P "$plugin/check_fixture.py" "$clip" --engine whisper-ct2  # both weight sets
# python -P "$plugin/check_fixture.py" "$clip" --engine voxtral
```

Discovery runs code from **all** installed plugins. Call the experimental loader once at startup in a trusted environment. It loads neither a model nor NumPy for this plugin. SpeechRecognition converts each `AudioData` in memory to 16 kHz signed 16-bit samples; the plugin scales by 1/32768 and passes the whole buffer. Client errors propagate.

```python
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins
from wmk.transcriber import Transcriber  # or: from vox.transcriber import Transcriber

load_recognizer_plugins()
recognizer = sr.Recognizer()
model = Transcriber()  # Whisper also accepts encoder="faster-whisper"
for path in ("first.wav", "second.wav"):
    audio = sr.AudioData.from_file(path)
    print(recognizer.recognize_local_pcm(audio, transcriber=model))
```

**Provenance.** [infinityscroll's original plugin](https://github.com/infinityscroll/speech_recognition/tree/e02a8b61a9f5a657093a82b0b6c5ada94d6d0621/examples/pcm_recognizer) is unchanged (Git blob `5b0733704089a2cea52eb2bb27b9be875b1c9143`). The [two original tests](https://github.com/infinityscroll/speech_recognition/blob/e02a8b61a9f5a657093a82b0b6c5ada94d6d0621/tests/test_pcm_recognizer_example.py) change only the import. The [BSD-3-Clause notice](../integrations/speech_recognition/LICENSE.txt) is preserved in source and wheel. Package `speech-recognition-pcm-example` 0.1.1 pins the experimental API to SpeechRecognition 3.19.0.

## RealtimeSTT and UltraEval-Audio

These are **proposals**, not released integrations. At the 2026-12-27 check, [RealtimeSTT PR 364](https://github.com/KoljaB/RealtimeSTT/pull/364) and [UltraEval-Audio PR 75](https://github.com/OpenBMB/UltraEval-Audio/pull/75) were open. The separate [catalog PR](https://github.com/qhy991/Awesome-MegaKernel/pull/2) was open too; a listing would not establish adoption.

- [RealtimeSTT factory at `7228262`](https://github.com/infinityscroll/RealtimeSTT/blob/7228262e97f30063027695345395497ea49e8013/docs/engines/megakernel.md): select `whisper_megakernel` or `voxtral_megakernel`, beam 1, no backend VAD, no normalization for parity. This PR handles **final utterances only**. The recorder pins SoundFile 0.13.1; Voxtral pins 0.14.0. Those requirements cannot be satisfied together. Keep the recorder separate and pass mono 16 kHz float32 PCM to a long-lived engine process. The factory alone needs no recorder installation. The PR does not supply an IPC bridge.
- [UltraEval-Audio at `af08c09`](https://github.com/infinityscroll/UltraEval-Audio/blob/af08c094711f2bf2f01a58fedf37c27e792ee528/docs/megakernel-asr.md): use `simple-asr`, one worker, `--use_model_pool off`, and a trusted absolute `WMK_ROOT` or `VOX_ROOT`. Its subprocess sources that checkout's `scripts/env.sh` and uses its `.venv/bin/python`. For offline English WER use mono 16 kHz PCM16 WAV or FLAC files, verify decoded samples against the same input hash before scoring, and include failed files. File metadata alone does not prove PCM parity.

Re-run the adapters' own CPU tests from outside either checkout. Set `rt` and `ue` to the absolute paths of the two fork revisions above. These dependencies cover the adapters, not the full recorder or scoring stack.

```bash
sf=0.13.1  # repeat this block with 0.14.0 in another environment
host=$(mktemp -d)
uv venv --python 3.12 "$host/env"
host_python="$host/env/bin/python"
uv pip install --python "$host_python" numpy==2.2.6 "soundfile==$sf" pytest==8.4.2 \
  pandas==2.3.1 requests==2.32.5 huggingface-hub==0.36.0 PyYAML==6.0.1
PYTHONPATH="$rt" "$host_python" -P -m unittest discover -s "$rt/tests/unit" -p test_megakernel_engine.py
PYTHONPATH="$ue" "$host_python" -P -m pytest -q --import-mode=importlib "$ue/tests/test_megakernel_asr.py"
```

### Optional two-process Voxtral check (CUDA)

In the sourced Voxtral shell, set `host_python` to the **0.13.1** host interpreter, `rt` to the RealtimeSTT fork and `clip` as above. This sends two completed buffers through a local pipe (little-endian sample count, then float32 bytes) to one factory instance. It is a fixture check, not a microphone service.

```bash
set -o pipefail
"$host_python" -I -c '
import struct, sys
import soundfile as sf
if sf.__version__ != "0.13.1":
    raise RuntimeError("use the recorder interpreter")
for path in sys.argv[1:]:
    x, rate = sf.read(path, frames=480001, dtype="float32")
    if rate != 16000 or x.ndim != 1 or not 0 < x.size <= 480000:
        raise ValueError("expected mono 16 kHz, up to 30 s")
    sys.stdout.buffer.write(struct.pack("<I", x.size) + x.astype("<f4").tobytes())
' "$clip" "$clip" | PYTHONPATH="$rt:$PYTHONPATH" python -P -c '
import struct, sys
import numpy as np
import soundfile as sf
from RealtimeSTT.transcription_engines import TranscriptionEngineConfig, create_transcription_engine
if sf.__version__ != "0.14.0":
    raise RuntimeError("use the Voxtral interpreter")
cfg = TranscriptionEngineConfig(model="Voxtral-Mini-4B-Realtime-2602", device="cuda", beam_size=1, vad_filter=False)
engine = create_transcription_engine("voxtral_megakernel", cfg)
read = sys.stdin.buffer.read
while header := read(4):
    n, = struct.unpack("<I", header)
    if not 0 < n <= 480000:
        raise ValueError("bad sample count")
    x = np.frombuffer(read(4*n), dtype="<f4", count=n)
    print(engine.transcribe(x, sample_rate=16000).text, flush=True)
'
```

## CPU evidence, 2026-12-27

macOS arm64, Python 3.12.9, NumPy 2.2.6. The isolated plugin wheel (uv 0.6.4, setuptools 84.2.1) passed **8 tests** with pytest 8.4.2 and Pluggy 1.7.0. The real FLAC check passed with `flac` 1.5.0. The host checks used prepared dependencies, not full installs. Per SoundFile environment (libsndfile 1.2.2), **11 RealtimeSTT tests passed** (one GPU test skipped) and **7 UltraEval tests passed**.

Separately, with only the clients' device factories replaced by PCM hash probes, both SoundFile versions and Whisper's PyAV 15.1.0 reader agreed on all 49,600 samples. Both Whisper encoder selections and Voxtral accepted the installed plugin's repeated calls and resampled input; empty and oversized buffers failed. RealtimeSTT's factory, warmup and final executor thread preserved the same PCM. A test-only 0.13.1 → 0.14.0 pipe reused one Voxtral worker twice. Each UltraEval registry model reused one subprocess for FLAC → PCM16 WAV → FLAC with identical hashes, rejecting missing and 8 kHz files before startup. **No decoder, model weights or full quality run** were involved.

## Real GPU check of both proposals

[Host results](../results/live/board-b/hosts/) and [pinned sources](../results/live/board-b/host-index.json) were obtained on one Linux RTX PRO 6000 Blackwell Server Edition. Not a desktop result or a measure of adoption. The worker must have the verified **two** public debugging clips and be built following its own project. The real UltraEval English scorer requires its pinned `sacrebleu==1.5.1`; version 2.5.1 failed to expose `TOKENIZERS`. These commands use the two fork revisions linked above, not whatever an upstream branch now contains.

```bash
# Before sourcing either engine. Set absolute paths to the two prepared checkouts.
export WMK_ROOT=/absolute/whisper-megakernel VOX_ROOT=/absolute/voxtral-megakernel
export WMK_DATA=/absolute/wmk-cache VOX_DATA=/absolute/vox-cache
export WMK_ROLE=development WMK_PRESET=ordered VOX_ROLE=development VOX_FILE_POLICY=3 VOX_FACTOR=3 VOX_PHASES=0
export ULTRAEVAL_ROOT="$ue"    # full checkout of af08c09; rt is the checkout of 7228262
verify="$WMK_ROOT/integrations/verify_hosts.py"
uv pip install --python "$host_python" sacrebleu==1.5.1 editdistance==0.8.1 zhconv==1.4.3 \
    more-itertools==10.7.0 regex 'setuptools==80.9.0'
# host_python here is the separate SoundFile 0.13.1 host from above.
for model in voxtral whisper; do
    PYTHONPATH="$ue" "$host_python" -BP "$verify" "$model" eval "$PWD/$model-eval.json"
done
# Capture absolute output paths before scripts/env.sh changes the directory.
out=$PWD
( source "$VOX_ROOT/scripts/env.sh"; PYTHONPATH="$PYTHONPATH:$rt" python -BP "$verify" voxtral recorder "$out/voxtral-recorder.json" )
# Provide SoundFile in a separate host-only search path when missing from Whisper.
uv pip install --target "$out/host-sf" soundfile==0.13.1 cffi==1.17.1 pycparser==2.22
( source "$WMK_ROOT/scripts/env.sh"; PYTHONPATH="$PYTHONPATH:$rt:$out/host-sf" "$PYTHON" -BP "$verify" whisper recorder "$out/whisper-recorder.json" )
```

`eval` checks each recording against the host PCM digest in a separate interpreter, round-trips WAV/FLAC/WAV-equivalent samples, executes FLAC → WAV → FLAC on the same registered worker and calls UltraEval's `compute_wer`. `recorder` invokes the actual final-utterance factory, not a mocked backend or the full recorder. Compare the `pcm_sha256` and `text` arrays across both JSON files for each engine. Host code used SoundFile 0.13.1 for UltraEval and Whisper; Voxtral used its own 0.14.0 in the final factory. For the separate **live** 0.13.1 → 0.14.0 process boundary see [Voxtral's worker example](https://github.com/infinityscroll/voxtral-megakernel/blob/main/docs/realtime-host.md).
