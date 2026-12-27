# Use the resident Whisper transcriber

This is a source checkout, not a prebuilt wheel. Follow [the Linux GPU prerequisites](reproduction.md#environment). The adapter does not install anything, provision a GPU or download models at import time. It uses the same original OpenAI checkpoint, packet layout, full 32-layer kernel and greedy selection as the study. The client API was added **after** the measurements: the published timings refer to the [recorded revisions](source-map.md), not this adapter or a third-party frontend.

## Setup and file/buffer parity

In a fresh checkout, with one supported GPU visible and the pinned PyTorch base environment:

```bash
export WMK_RUN="$PWD/.runs/client-check"
scripts/setup.sh gpu
WMK_PRESET=ordered scripts/build.sh
source scripts/env.sh
python -m wmk.models
```

The last command downloads and verifies the public OpenAI and SYSTRAN weights. If `WMK_DATA` is overridden, set it to an absolute path before sourcing the environment. Keep this shell's `PYTHONPATH` and `LD_LIBRARY_PATH`. Client code running from another directory needs the same source files, manifests, shared libraries and checkpoint paths. Do not install this as a pure Python wheel.

```bash
python - /absolute/path/to/short.wav <<'PY'
from sys import argv
from wmk.audio import load_pcm
from wmk.transcriber import Transcriber

engine = Transcriber()
path = argv[1]
samples = load_pcm(path)
text = engine.transcribe(samples, sample_rate=16000)
assert text == engine.transcribe_file(path)
print(text)
PY
```

The application supplies one finished utterance at a time. `transcribe_file` uses the same in-process PyAV resampler as the file study. `transcribe` accepts a nonempty, one-dimensional **NumPy float32** array of finite normalized PCM at 16 kHz, at most 480,000 samples. It never silently slices a longer recording. Index 0 is the first sample, not a channel. The return value is text; silence may produce an empty string. Errors propagate. There is no CPU fallback, language detection, timestamp path, VAD, beam or context carried between calls.

## Try a client integration

These examples point to the exact proposed changes. Check each PR for upstream status rather than assuming the published package includes it.

| Host | What to try | Upstream |
|---|---|---|
| RealtimeSTT | [Create `whisper_megakernel` and transcribe the bundled WAV](https://github.com/infinityscroll/RealtimeSTT/blob/7228262e97f30063027695345395497ea49e8013/docs/engines/megakernel.md) | [PR 364](https://github.com/KoljaB/RealtimeSTT/pull/364) |
| UltraEval-Audio | [Evaluate `whisper-large-v3-megakernel` with a local JSONL file and `WMK_ROOT`](https://github.com/infinityscroll/UltraEval-Audio/blob/af08c094711f2bf2f01a58fedf37c27e792ee528/docs/megakernel-asr.md) | [PR 75](https://github.com/OpenBMB/UltraEval-Audio/pull/75) |
| SpeechRecognition | [Install our shared PCM plug-in](host-integrations.md#speechrecognition) | [Upstream requested external distribution](https://github.com/Uberi/speech_recognition/pull/939#issuecomment-8123686924) |

The [isolated GPU checks](../results/live/board-b/hosts/) exercise the two pinned PRs and the separately installed plugin. These upstream proposals are not proof of adoption. Earlier CPU checks used substitute inference. See [application validation](resident.md) for separately labeled CUDA results.

## Use the faster-whisper encoder

Choose `Transcriber(encoder="faster-whisper")` instead of the default. This keeps the original faster-whisper frontend and CTranslate2 encoder, then hands the FP16 GPU storage to the OpenAI prefill and custom cached decoder. The bridge checks shape, dtype and pointer identity. The CTranslate2 `StorageView` lives through synchronous decode. Neither model is patched. Both complete implementations are resident, so this is **not** a way to save GPU memory or replace `WhisperModel.transcribe` for arbitrary options. See [the separate shared-feature A/B](ct2.md) for the measured boundary.

Use one dedicated interpreter and one long-lived `Transcriber` per GPU. Initialization sets process-wide PyTorch precision flags. A lock serializes requests on the instance because prefill installs temporary model hooks. Do not use the same instance across forked processes; initialize inside a spawned worker. The CPU tests use a test double at the device boundary. The above check is opt-in and requires a real supported CUDA host.
