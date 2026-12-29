# whisper-megakernel

**[New decoder and mel experiment](experiments/cross_stream/RESULTS.md): 2.19% lower warm file latency** vs our ordered + short path on one RTX PRO 6000 Server Edition. Two debug recordings, 96 calls, identical IDs, text and EOT. [Check the data or build a fresh trial](experiments/cross_stream/). This did not rerun the independent comparison below; the percentages cannot be added.

**[27-speaker PRO study](docs/whisper-release.md): 142.29 ms vs 175.06 ms** for stock faster-whisper (18.72% lower, 95% paired interval 16.32–18.89%). One fewer normalized word error than stock, one more than whisper.cpp. The 20% goal was missed here; no RTX 5090 result.

## Use a resident large-v3 worker

[Install on Linux](docs/install.md) · [File, PCM and endpoint example](docs/resident.md) · [Decoder controls](docs/resident.md#decoder-partition-control-b-only) · [Actual clean install](docs/installed.md) · [Raw records](results/live/) · [Host integrations](docs/host-integrations.md)

From a [prepared installation](docs/install.md), use `from whisper_megakernel import load; model = load()` once. Run your worker with `"$app/scripts/dist-python.sh" /absolute/path/to/worker.py`. The checked PRO default uses the short silent extension and the original direct decoder. On a different CPU or math stack, [check mel parity](docs/install.md#check-the-short-frontend-on-this-cpu) first or explicitly use `load(frontend="eager")`. The low-level `wmk.transcriber.Transcriber` keeps its original defaults. Feed `EndpointSession` a completed utterance in arbitrary chunks, or call `transcribe_file_result` directly. Both paths report EOT vs length stops. This is **not** causal streaming. Encoder, prefill and graph replay are separate from the direct cooperative kernel.

**Hardware:** measured on RTX PRO 6000 Blackwell Server Edition. The captured 32-node decoder beat the direct step on two development utterances. The 20% package comparison on an actual desktop RTX 5090 remains unverified.

## Earlier file and decoder study

**One direct cooperative CUDA launch per cached Whisper large-v3 step worked.** On one NVIDIA RTX PRO 6000 Blackwell Server Edition the optimized wrapper beat the stock faster-whisper file API on all 32 independent dev-clean clips. With separate Python workers, warm median file-to-text latency was **102.11 vs 126.47 ms: 19.26% lower (1.239×)**. The 95% paired speaker interval was 16.88–22.79%. Both produced identical normalized transcripts and **20 errors in 735 words (2.72% WER)**. The point estimate misses 20% in this more conservative check.

The [six-mode study](docs/pro-pilot.md) put all engines in one Python process. Full ranked first in both repeats, but the measured lead over the package was much larger there: **101.06 vs 188.20 ms, 46.30% lower** (1.862×). The [separate-worker check](docs/ct2.md) was added after the first repeat to test this sensitivity. The package's file loader explicitly triggers garbage collection. We did not isolate that cost. **No desktop RTX 5090 or test-clean result is claimed.**

![Paired latency reductions and confidence intervals on the same 32 speakers](docs/controls.svg)

**Do not attribute the entire package difference to fusion.** With the same in-process file reader on both sides, the reduction was **13.71%** (101.56 vs 117.70 ms). Changing *only* the partition from 32 cooperative launches to one reduced latency by **1.67%** (95% paired speaker interval 0.71% to 1.87%). That smaller comparison is the direct evidence for fusing across layers. A [separate hybrid](docs/ct2.md) also reduced generation time **10.20%** from identical CTranslate2 encoder outputs and total time **3.37%** with the same loader and CT2 encoder. It uses the public feature interface; it is not a replacement binary for CT2.

- [Primary pilot and all six paths](docs/pro-pilot.md) · [CT2 hybrid and process controls](docs/ct2.md) · [Technical report](docs/technical.md)
- [Measured assembly and stalls](docs/assembly.md) · [Schedule trials](docs/schedule-trials.md) · [What transfers from other models](docs/transfer.md)
- [Validation ledger](VALIDATION.md) · [5090 report](docs/report.md) · [Reproduction](docs/reproduction.md) · [Source revisions](docs/source-map.md) · [Raw evidence map](results/README.md)

The first experiment [lost to faster-whisper](docs/first-study.md). A faster weight mapping also [failed a chain gate](docs/tuning.md). The selected schedule uses an order-preserving permutation instead; no numerical threshold was widened. This is a fixed batch-one research result, not a claim of general superiority or first publication.

## Use from Python

The following is the earlier **checkout** API with the original eager frontend, not the selected resident factory.

After [building the extension and preparing the weights](#real-audio), run `source scripts/env.sh` in the checkout. Load one model per worker, then reuse it:

```python
from wmk.transcriber import Transcriber

asr = Transcriber()  # or Transcriber(encoder="faster-whisper")
text = asr.transcribe_file("clip.wav")
# For an existing mono float32 NumPy array:
# text = asr.transcribe(samples, sample_rate=16000)
```

Both paths use the single-launch decoder. The optional hybrid reads the faster-whisper encoder’s GPU output directly, without replacing the installed CTranslate2 library. It needs **both** weight sets resident. One English clip per request, up to 30 seconds; no chunking, translation, word times or streaming API. [Setup and parity check](docs/clients.md) · [Try RealtimeSTT, UltraEval-Audio or SpeechRecognition](docs/clients.md#try-a-client-integration) · [Voxtral BF16 counterpart](https://github.com/infinityscroll/voxtral-megakernel).

## What is fused?

```text
file -> PyAV, 16 kHz -> mel -> original encoder -> four-token prefill + cross KV
                                                        |
                      +---------------------------------+ first raw scores
                      v
          copy and filter on device -> argmax -> EOT or length? -> text
                      ^                            | no
                      |                            v
            FP32 raw logits      +--- one native sm_120 launch ----------------+
                      |          | token + position -> 32 residual blocks      |
                      |          | each: self KV append, self/cross attn, MLP  |
                      +----------| final LN -> 51,866 tied scores -> half→float |
                                 +---------------------------------------------+
```

One batch, one file of at most 30 seconds, English transcription, multilingual `large-v3` **not Turbo**, FP16 activations, FP32 accumulation. The reference model is not blanket-cast. No encoder rewrite, VAD, timestamps, beams, quantization, serving or dynamic dispatch. A scalar stop check per decision is outside the kernel but inside file time. The first step consumes the first sampled token at position 4. The public interface does not fall back and does not expose partial fusion. [Architecture](docs/architecture.md) · [Schedule](docs/schedule.md) · [Numerics](docs/numerics.md) · [Baselines](docs/baselines.md).

## Offline checks and report

From a fresh checkout, with `uv`, Bash and Python 3.12. CPU tests use no torch, CUDA, model or audio download. An optional separate check uses the installed OpenAI package on CPU; see `bench/check_openai_cpu.py`.

```bash
scripts/setup.sh cpu
scripts/cpu.sh
scripts/report.sh
```

`scripts/report.sh` regenerates the included PRO reports as well as `docs/report.md`. The latter is **only** for the separate 5090 target and correctly says “not run”.

## Real audio

This earlier research workflow is **not** the resident build gate. For a resident worker, use [the installation guide](docs/install.md) instead. Export both settings before setup and keep them through launch: `export WMK_ROLE=development WMK_PRESET=ordered` on PRO, or `export WMK_ROLE=release WMK_PRESET=portable` on desktop. Changing only the role does not change the build preset.

Use a **separate Linux checkout** and the [pinned environment and GPU instructions](docs/reproduction.md). This is a research target, not a portable CUDA wheel. Only one visible desktop GeForce RTX 5090 or one RTX PRO 6000 Blackwell for development. Requires native SM 120, cooperative launch, CUDA 13.2.2 development tools, PyTorch 2.15.0+cu132, FFmpeg and Nsight. Models are downloaded directly to that host and hash-verified before loading. No remote provisioning takes place.

```bash
export WMK_ROLE=development     # use release on the desktop RTX 5090
export WMK_RUN="$PWD/.runs/first"
scripts/setup.sh gpu
scripts/build.sh
scripts/gpu.sh
scripts/trace.sh positive && scripts/trace.sh negative
scripts/data.sh
source scripts/env.sh
python -m wmk.models
scripts/demo.sh --audio "$WMK_DATA/audio/174-84280-0009.flac" --mode full --out "$WMK_RUN/example.json"
```

The demo writes text, token IDs, positions, stop reason, source and binary hashes. On our development machine: `We never planned to meet, and when we met...` ([token log](results/optimized/demo.json)). Use a fresh directory for the [staged workflow](docs/reproduction.md), `scripts/benchmark.sh --plan fusion` for the fixed comparison after goldens, or `WMK_RUN="$PWD/.runs/new-release" scripts/reproduce.sh` for a clean gated **desktop** run. [Trace recheck](docs/trace.md) · [Traffic estimator](docs/roofline.md) · [Development bandwidth](docs/roofline-development.md) · [Data and license](docs/data.md).

[MIT](LICENSE) for original code. [Third-party attributions](THIRD_PARTY.md). No bundled weights, recordings, raw profiler databases or compiled extensions.

## Re-run the PRO experiment

In another fresh Linux GPU checkout, after installing [system prerequisites](docs/reproduction.md):

```bash
export WMK_RUN="$PWD/.runs/replication"
scripts/pro-study.sh qualify
# Check the gates, commit to the binary and leave both holdouts out of tuning.
scripts/pro-study.sh pilot
PYTHONPATH=python:. .venv/bin/python -m bench.pro_report --results "$WMK_RUN" --out "$WMK_RUN/pilot.md"
```

This command never provisions a GPU. It expects one supported device. The separate 5090 protocol starts from `WMK_PRESET=portable`, then requires fresh qualification and authorization, not a hardware-label substitution.
