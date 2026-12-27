# whisper-megakernel

**One launch worked on a development GPU. The desktop RTX 5090 result is unverified.** On one NVIDIA RTX PRO 6000 Blackwell Server Edition, a real Whisper large-v3 transcription took 12 greedy selections including EOT. Nsight Systems linked exactly **11 direct cooperative CUDA kernels to 11 cached steps**, versus 352 kernels for the fixed one-layer-per-launch control. Both produced the same tokens and passed the numerical checks. The held-out 32-speaker evaluation has **not** run; there is no release or 20% speed claim.

The [first controlled comparison](docs/development.md) on **two dev-clean files** found 0.76–1.49% lower isolated step latency from crossing layer boundaries. The file-level difference was only +0.31% reduction (paired interval −0.24% to +0.51%). Median file time was 279.55 ms full, 280.41 ms layerwise, 352.92 ms using the OpenAI decoder in this wrapper, and 221.26 ms for faster-whisper in a separate controls block. Normalized errors were 2/59 words for all four. **Fewer launches did not by themselves establish a meaningful file-level win.** This is a debugging sample, not a population estimate or an RTX 5090 forecast.

A different mapping using wider weight loads ran about 17% faster on fixed prefixes. It failed the own-cache chain with a hidden-state error of 0.0234375 against 0.02, despite a matching token. [Rejected, not shipped as the default](docs/tuning.md). No gate was widened.

[Retained rerun](docs/selected.md) · [Validation ledger](VALIDATION.md) · [Technical report](docs/technical.md) · [Release measurements](docs/report.md) · [Reproduction](docs/reproduction.md) · [Evidence](results/README.md)

## What is fused?

```text
file -> FFmpeg 16 kHz -> mel -> original encoder -> four-token prefill + cross KV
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

## Real audio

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

The demo writes text, token IDs, positions, stop reason, source and binary hashes. On our development machine: `We never planned to meet, and when we met...` ([token log](results/development/demo.json)). Use a fresh directory for the [staged workflow](docs/reproduction.md), `scripts/benchmark.sh --plan fusion` for the fixed comparison after goldens, or `WMK_RUN="$PWD/.runs/new-release" scripts/reproduce.sh` for a clean gated **desktop** run. [Trace recheck](docs/trace.md) · [Traffic estimator](docs/roofline.md) · [Development bandwidth](docs/roofline-development.md) · [Data and license](docs/data.md).

[MIT](LICENSE) for original code. [Third-party attributions](THIRD_PARTY.md). No bundled weights, recordings, raw profiler databases or compiled extensions.
