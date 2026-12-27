# Whisper large-v3: one transcript per endpoint

This is a **completed-utterance adapter**, not causal streaming. It accepts live PCM but runs the encoder and greedy decoder **once**, at the endpoint. No rolling previews, previous text, automatic VAD or background queue. The recorded PRO results predate this client; they do not establish its latency.

The application replay now uses `whisper_megakernel.load()`. The matched ordered PRO build selects `short` for the OpenAI frontend; pass `--frontend eager` for the earlier implementation, or `--frontend graph --decoder graph32` for the captured alternative. `--encoder faster-whisper` keeps its own frontend. The [27-speaker study](whisper-release.md) did not use rolling preview.

## Replay a public utterance

Run from this checkout. The [example](../examples/live_endpoint.py) paces packets against a monotonic 16 kHz sample clock and prints `ready` and `final` JSON lines. It uses [LibriSpeech](data.md) `dev-clean` debug clip `174-84280-0009` (CC BY 4.0), not the desktop test split. Set `WMK_DATA` to an absolute path before starting Python.

```bash
export WMK_DATA="${WMK_DATA:-$PWD/.data}"
# Only if the debug clip is missing: verify dev-clean (~338 MB), keep just this clip.
PYTHONPATH=python:. python3.12 scripts/dist-debug.py

# CPU delivery diagnostic only. Or use an existing Python 3.12 with these two packages.
PYTHONPATH=python:. uv run --no-project --python 3.12 --with numpy==2.2.6 --with av==15.1.0 \
  python examples/live_endpoint.py --recorded --chunk-samples 317
```

`--recorded` is **not inference**. It checks the FLAC SHA-256 against the manifest and [archived output](../results/optimized/demo.json), then checks the final buffered float32 PCM digest before returning the archived text (`We never planned to meet, and when we met...`, 12 decisions, EOT). It rejects other audio. Its times include pacing, endpoint handling and fixture verification, **not** model execution.

For real inference, first [prepare and qualify the Linux SM120 checkout](reproduction.md). Start desktop qualification with `WMK_PRESET=portable`, not an assumed winning build. With the extension, debug audio and verified weights available:

```bash
source scripts/env.sh
# python -m wmk.models  # only if the pinned model cache still needs preparation
python examples/live_endpoint.py --encoder openai
python examples/live_endpoint.py --encoder faster-whisper
python -m pytest -q tests/gpu/test_endpoint_cuda.py
```

`--audio /path/to/turn.wav` replays any supported single window. Supply `--speech-end-sample N` for a known exclusive acoustic end offset **after 16 kHz resampling**. The whole file, including any trailing pause, is delivered before explicit finish. Without a marker, speech-end metrics are null, never silently based on EOF.

On the default 49,600-sample fixture, the example uses offset **44,000** and the remaining **350 ms** as a sampled pause. This is an **estimate**: the end of the last nonoverlapping 160-sample frame above −50 dBFS RMS, not human alignment. The source time is `start_ns + offset * 62500`, not the wake-up time of the packet containing the marker (`marker_packet_ns`). This charges packetization and late delivery. Neither the proxy nor a single replay is a release benchmark.

## Resident file, PCM and live API

```python
from time import perf_counter_ns
from wmk.endpoint import EndpointSession
from wmk.transcriber import Transcriber

engine = Transcriber()  # or encoder='faster-whisper'; initialize once per worker
text = engine.transcribe_file('turn.wav')     # unchanged str API
# text = engine.transcribe(samples, sample_rate=16000)
row = engine.transcribe_file_result('turn.wav')  # or transcribe_result(samples)
print(row.text, row.stop_reason, row.decisions, row.truncated, row.timings_ms)

session = EndpointSession(engine)

def deliver_turn(chunks, speech_end_ns=None):
    for packet in chunks:
        session.accept_audio(packet, sample_rate=16000)
    final = session.finish(speech_end_ns=speech_end_ns)  # explicit end signal
    received_ns = perf_counter_ns()  # text in the application, before printing
    session.reset()
    return final, received_ns
```

- Supply nonempty, finite mono NumPy `float32` chunks at 16 kHz. Each is copied immediately. Each session has one 480,000-sample buffer (1.92 MB) and one final result. **30 seconds including pauses** is a hard limit. Overflow rejects the turn, not just the last packet; reset and segment upstream at explicit boundaries. There is no automatic split or silent trimming.
- `finish()` transcribes all accepted PCM, including silence. Alternatively, after each packet with a known speech marker call `session.finish_on_pause(speech_end_sample=N, speech_end_ns=t, pause_ms=350)`. It returns `None` until 5,600 samples have arrived after offset `N`. Update the marker if speech resumes. The caller identifies quiet; a delayed packet does not count as quiet. An endpoint includes its entire last packet. Split packets at turn boundaries before delivery.
- Supply `speech_end_ns` from capture or alignment in the **same `time.perf_counter_ns()` clock**, not the detector notification time. `endpoint_wait_ms` includes the wait to endpoint; `endpoint_to_final_ms` includes validation, lock wait and synchronous inference; `speech_end_to_final_ms` covers both through receipt by the adapter. For application receipt, use `(received_ns - speech_end_ns) / 1e6` when known. The example logs this separately.
- `finish()` is idempotent after success. Empty turns fail; `cancel()` discards an unfinished turn. Reset before reusing a completed, cancelled, overflowed or failed session. `close()` releases the session, not the shared engine. Separate sessions may interleave on one engine; inference is serialized around temporary KV hooks. Concurrent operations on one session fail fast, including cancellation during synchronous decode. No implicit retries.

`backend` is the selected encoder. Both default encoder paths use `mode='full'`, the four-token English prompt and the original filters. The [optional CT2 encoder](clients.md#use-the-faster-whisper-encoder) requires both models resident and checks shape, FP16 dtype and GPU pointer identity. There is no fallback. `selected_ids` includes EOT if selected. `steps == decisions - 1`; a non-EOT 224th decision sets `stop_reason='length'`, `truncated=True` and causes a warning on the string API. EOT on decision 224 is not truncation.

`timings_ms` contains host `file_read` (zero for PCM), `input`, `lock_wait`, `decode` and `total` through the decoder return, excluding initialization and result packaging. Use a separate `profile=True` request for diagnostic `phases`: host spans and PyTorch stream events. Do **not** add nested `cache_setup` to `prefill` or `stop_wait` to `select`. The CT2 encoder span wraps the API, not its internal kernel stream. Do not use instrumented requests for primary wall times.

## Validation scope

`python -m pytest -q tests/cpu/test_endpoint*.py tests/cpu/test_transcriber.py` needs the [CPU test environment](../README.md#offline-checks-and-report), not models, PyAV or a network. Tests drive the real decision loop with synthetic scores for both frontends, including EOT on decision 2 or 224, forced length, step counts and rejected CT2 views. The optional CUDA command above checks real file/PCM/endpoint parity, KV hook cleanup, natural EOT and forced selection through both encoders. Forced rows are control-flow checks only. **CUDA validation of this new client is pending.**
