# Clean install: completed-utterance Whisper on CUDA

**Both encoders returned the same 12 decisions**, including a natural EOT, on the public 3.1 s debug recording. The original multilingual large-v3 FP16 model ran at batch one, English transcription, greedy no-timestamp policy. The file API, identical PCM and 317-sample endpoint adapter agreed within each backend. The default `load()` factory chose the OpenAI encoder, short CPU mel extension and direct decoder. Explicit `encoder="faster-whisper"` used the CTranslate2 encoder, eager frontend and the same custom decoder. This is not a stock faster-whisper run.

> We never planned to meet, and when we met...

[OpenAI results](../results/live/board-b/installed/openai.json) · [hybrid results](../results/live/board-b/installed/faster-whisper.json) · [OpenAI endpoint demo](../results/live/board-b/installed/openai.jsonl) · [hybrid endpoint demo](../results/live/board-b/installed/faster-whisper.jsonl)

## Tested installation

28 Dec 2026 UTC, one NVIDIA RTX PRO 6000 Blackwell Server Edition (board B). Linux x86-64, driver 620.70.10, torch 2.15.0+cu132, CUDA toolkit 13.2.2. New extraction, fresh venv, fresh SM120 build, caller outside the source directory. Dependencies and verified public inputs already cached. The installation ran offline; independent file transfers could affect elapsed times. No download time, performance comparison or desktop result is implied.

- [Tested source](https://github.com/infinityscroll/whisper-megakernel/commit/3099340d995acb7d6a166eb2a24c626f02c93b06) packaged with `scripts/dist.py`, 45 regular members including `.revision`. Archive SHA-256 `b831c5753f610962069f10bd08236c4a03a9bcd5f6e934f4b8a79c75dcfe6d3d`.
- [Loaded plan](../results/live/board-b/installed/doctor.json): ordered, 188 SMs detected, 564 blocks of 256 threads, three legal resident blocks per SM. Rebuilt `_wmk` SHA-256 `ff688b4640ff5b094ccdde592a2e3bae8765ee9f64a61643749dc8dd2f1a7e38`. This is not the binary used in the [held-out study and trace](whisper-release.md). The [CPU mel check](../results/live/board-b/installed/short.json) matched all 346 diagnostic arrays before inference.
- [Cumulative time](../results/live/board-b/installed/times.txt) from immediately before unpacking: setup 11.47 s, compilation 25.50 s, diagnostic 28.08 s, debug inputs and mel gate 36.09 s, first OpenAI process finished **56.55 s**, both backends and separate endpoint examples 121.11 s. The first process checked file, PCM and endpoint before exit: 56.55 s is an upper bound to a working transcript, not the exact instant of first output.

| Encoder | Load / verify (s) | First file (ms) | Pause (ms) | Endpoint → client (ms) | Marked speech end → client (ms) | PyTorch reserved peak (GiB) | Whole device after calls (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenAI | 16.69 | 1,619.58 | 350.32 | 637.01 | 987.34 | 8.40 | 9.28 |
| CTranslate2 | 26.96 | 1,554.70 | 350.95 | 868.14 | 1,219.09 | 8.40 | 12.18 |

Each row contains **one** startup and first-file check plus a **different process** for the endpoint demo. No warm distribution or confidence interval. CT2 memory is outside PyTorch's allocator; the last column is a snapshot, not a transient peak. [LibriSpeech, Vassil Panayotov, CC BY 4.0](https://www.openslr.org/12/), [clip](../manifests/audio.json) `174-84280-0009`, 49,600 samples. The endpoint example paces a recording with a 44,000-sample energy marker and 350 ms pause, not human ground truth or a microphone. It performs one transcription after the boundary, no rolling preview. The [primary application comparison](whisper-release.md) uses other speakers and a different measurement boundary.

## Repeat on an authorized PRO development GPU

Use the [Linux image and caches](install.md). Start in a full checkout. To reproduce the old package use the source revision above in a separate worktree. Each new revision changes `.revision` and therefore the source archive digest. Never relabel a new build with the historical digest.

```bash
set -euo pipefail
export WMK_DATA=/absolute/path/to/verified-whisper-cache
export WMK_ROLE=development WMK_PRESET=ordered
unset PYTHON PYTHONPATH WMK_TRIAL
work=$(mktemp -d)
python3.12 scripts/dist.py "$work/wmk.tgz" > "$work/wmk.sha256"
cd "$work"; sha256sum -c wmk.sha256; tar xzf wmk.tgz
app="$work/whisper-megakernel"; export WMK_RUN="$work/work"
mkdir caller; cd caller
"$app/scripts/setup.sh" gpu
"$app/scripts/build.sh"
"$app/scripts/doctor.sh" --role development --build-only > doctor.json
"$app/scripts/dist-python.sh" "$app/scripts/dist-debug.py" --both-debug
"$app/scripts/dist-python.sh" -m bench.short_mel "$PWD/short.json"
for encoder in openai faster-whisper; do
  "$app/scripts/dist-python.sh" - "$encoder" <<'PY'
import sys
from whisper_megakernel import load, EndpointSession
from wmk.audio import load_pcm
from wmk.contract import clips
model = load(encoder=sys.argv[1])
_, path = next(clips('debug'))
file = model.transcribe_file_result(path)
x = load_pcm(path)
pcm = model.transcribe_result(x)
s = EndpointSession(model)
for i in range(0, len(x), 317):
    s.accept_audio(x[i:i + 317])
turn = s.finish().result
s.close()
assert file.selected_ids == pcm.selected_ids == turn.selected_ids
assert file.text == pcm.text == turn.text and file.text
assert all(r.stop_reason == 'eot' and r.decisions == 12 for r in (file, pcm, turn))
print(turn.text)
PY
  "$app/scripts/dist-python.sh" "$app/examples/live_endpoint.py" \
    --encoder "$encoder" --chunk-samples 317 | tee "$encoder.jsonl"
done
```

The per-encoder snippets check identity, not paced delivery. The example after each snippet exercises pacing. In production load once and reuse the model. Use `load(frontend="eager")` explicitly on an unchecked CPU. The 5090 must start from the [separate portable build](install.md#build-and-check-on-an-authorized-desktop-5090), one requested CTA per SM subject to occupancy. From the full checkout `python3 -BS scripts/check-live.py` verifies [recorded bytes](../results/live/board-b/installed-index.json) without CUDA.
