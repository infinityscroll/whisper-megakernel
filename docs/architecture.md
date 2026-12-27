# What runs in one launch

One English window, batch 1, multilingual **large-v3** only. No timestamp rules, transcription history, VAD, fallback, service or alternate model. The current shared wrapper uses FFmpeg libraries through PyAV (`wmk.audio.load_pcm`); the initial one used OpenAI’s FFmpeg CLI. The input is downmixed and resampled to 16 kHz. Reject zero samples or more than 480,000 after resampling. Add 30 seconds of padding before the 128-bin mel transform and keep only content frames before zero padding the **mel** to 3,000 frames as in OpenAI transcription.

```text
file -> PCM -> mel -> original encoder [1,1500,1280]
                        |
              original prompt decoder, 4 tokens
              hooks save 32 pairs of self KV and cross KV once
                        |
                   raw logits ----------------------+
                        |                           |
                  filter copy, GPU argmax           |
                  one scalar stop check             |
                 /                \                 |
           stop -> text     device int64 token      |
                                   |                |
                 +------ direct CUDA launch -----+  |
                 | FP32 token + position -> half |  |
                 | 32 x [LN, self (append),     |  |
                 |       LN, cross, LN, MLP]     |  |
                 | final LN, tied GEMV, FP16     |  |
                 | round -> FP32[51866] ---------+--+
                 +-------------------------------+
```

There is no in-kernel token loop. In `python/wmk/inference.py`, `Pipeline.prepare` creates fresh cache and workspace even for the same-wrapper reference. `canonical` copies already projected keys and values; it does not evaluate cross projections again. Reference retains the upstream append hooks (and `torch.cat` growth); CUDA paths remove them. Both share the OpenAI encoder, prompt forward, cache preparation, raw/score separation, blank and control masks, device argmax, stop and text conversion. Manual goldens disable SDPA; speed runs leave stock attention enabled where available. `Pipeline.transcribe` rejects `layerwise`. Only test and measurement code reaches `_control`. No algorithm selection or fallback.

## Ownership and lifecycle

* `Weights` owns resident FP32 embedding/positions, FP32 affine pairs in self/cross/MLP order, 14 dense half matrices' worth of data and 10 bias vectors per block, and the tied embedding's half view as materialized for matmul. Pack once outside warm timings; keep the unmodified OpenAI module for encoder, prefill and reference.
* `State` owns `[32,2,448,1280]` self KV and `[32,2,1500,1280]` cross KV, with sequence-major rows, separate K and V. Each native range writes exactly its own layer rows at prior length `p`. The host checks `4 <= p < 448` and range order; it advances the cursor only after successful submission of all layers. Abandon a request after a CUDA error. No per-step device counter.
* `Workspace` owns the hidden vector and phase scratch. The caller retains these tensors, the int64 token, FP32 logits and weights through stream completion. Keep a request on one stream or establish producer dependencies and lifetime explicitly. Independent native states may run on separate streams. The OpenAI hook-based Python wrapper is serial: do not share a model concurrently during prefill, manual attention or reference decode.
* The internal token comes from the device argmax. A corrupt device ID cannot escape the embedding array: the kernel poisons the activation instead of reading out of range. External forced prefixes must use in-range tokenizer IDs. The public audio interface has no forced-token override. No synchronous device read is used to validate metadata or `p`.
* One selected int64 crosses to the host per decision, including the final decision. `D` decisions yield `max(0,D-1)` cached steps. The 224th selection is never fed back. A sampled EOT counts and is excluded from text. A synthetic final EOT does not count. Package baselines expose different observables; don't infer their launch counts.

## Implementation map

`csrc/decoder.cu` is the only decoder implementation. `csrc/bindings.cpp` uses pybind11 and PyTorch metadata, not libtorch ABI types. The binding checks shape, dtype, strides, pointer alignment, non-overlap, device and range bounds. It obtains the **current** CUDA stream, then performs either a single launch or 32 C++ launches. `python/wmk/runtime.py` enforces per-request ordering and preallocation. `bench/golden.py` and `bench/verify.py` hold all teacher and debug instrumentation outside the timing path.

## Same call boundary, new data layout

The ordered build writes an additional, immutable cross-value layout once during prefill, timed in all three wrappers. Canonical K and V stay resident, with no repeated projection. Only the order of bytes in the native copy changes. `State.native_cross` points to that copy; `State.cross_kv` retains raw reference layout. The chosen packed row layout and synchronized phases are specified in [schedule](schedule.md). `bench.ct2_bridge.FromFeatures` is an isolated benchmark subclass that bypasses the OpenAI encoder only to test the CT2 generation boundary. It cannot be selected through the normal CLI.
