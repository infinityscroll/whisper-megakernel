# External controls for Whisper large-v3, English, batch one

**Run stock faster-whisper and direct CT2 first. For a second NVIDIA implementation, prioritize the current TensorRT-LLM API over relabeling DIN's timestamp decoder.** Source review, 2026-12-27. No new 5090 build, conversion, benchmark or failed trial here. The [machine-readable pins](../manifests/competitors.json) include inspected source hashes, exact revisions, distribution/model digests, licenses and admission criteria. The [earlier CT2 experiment](ct2.md) is historical, not a desktop result.

| Control | Desktop status and boundary |
|---|---|
| [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper/releases/tag/v1.2.1) + [CTranslate2 4.9.5](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.5) | Untested on desktop; measured on PRO [in separate processes](resident.md), included in [resident study](../manifests/client-study.json). Native file and PCM for stock; PCM and **shared reader** for direct CT2. |
| [OpenAI v20250625](https://github.com/openai/whisper/tree/31243bad24cc746f07d4c8bfdd2d974872cb1803) | Correctness reference; retain the [original protocol](baselines.md). |
| [whisper.cpp 1.9.6](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6) | Desktop untested. PRO CUDA F16 build and smoke passed with an exact GGML digest; stock CLI policy incompatible, so use the [raw-logit C API](whisper-cpp.md) as a separate control. |
| [NVIDIA DIN Deploy](https://github.com/NVIDIA/din-deploy/blob/6bd9a2a9d7d671b72a37b502ad64ab28fe31cce4/asr/whisper/README.md) | Untested, no tag at review. Full-v3 FP16 export exists; native decoding policy incompatible. Needs a new driver over the graphs. |
| [TensorRT-LLM 1.3.0](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.3.0), [OASR](https://github.com/chiendb97/oasr/blob/5ff1092cce5b0d4c94201dd2637c9314f678a7e3/docs/models.md#L515-L531) | Untested graph candidates. TensorRT-LLM accepts a local path or PCM; OASR accepts waveforms only. |
| [whisper-trt](https://github.com/Wataru-Nakata/whisper-trt/blob/f1b00f8ac3def5ac5f3fb49f09951c6d0fad16cd/src/whisper_trt/pipeline.py#L428-L463) | Untested file/PCM candidate; default pipelining can enqueue work past EOT. [multimodal.cpp's published recipe](https://github.com/KittenML/multimodal.cpp/blob/8f9923b9118e992b9caf550ed80abbc5da94fba2/docs/models/whisper.md) is Turbo, not this checkpoint. |

## Same test, different processes

Use the [frozen release gates](../manifests/experiment.json): **original** multilingual large-v3, mono float32 at 16 kHz, one window ≤480,000 samples, FP16 activations and FP32 accumulation. Reject oversize inputs before calling engines that trim. Greedy English transcription, `[50258,50259,50360,50364]`, [88 always-suppressed IDs](../manifests/tokens.json) plus `220,50257` at the first decision only, EOT 50257 or 224 decisions. No VAD, prior text, timestamps, language detection, fallback or silence veto. Test forced cap and natural EOT. Never invent a stop ID or kernel count from returned text.

After [release qualification](reproduction.md) with `WMK_ROLE=release`, `WMK_PRESET=portable`, `WMK_RUN` pointing at its evidence, and verified audio and [models](../manifests/models.json):

```bash
scripts/client-study.sh debug "$WMK_RUN/clients-debug"
scripts/client-study.sh check "$WMK_RUN/clients-debug"
```

The [workers](../bench/client_worker.py) consume every generated segment and synchronize around complete requests. The [direct options](../bench/client_plan.py) replicate wrapper scoring; the [shared-feature probe](../bench/ct2_bridge.py) keeps the GPU storage alive and checks zero-copy identity and immutability. Do not substitute the development-only `bench.isolated` controller for release qualification.

- Keep `max_new_tokens=None` in [stock](https://github.com/SYSTRAN/faster-whisper/blob/65882eee9f5cdbeeb2d877f1131d48cf241b327d/faster_whisper/transcribe.py#L1416-L1459). [CT2](https://github.com/OpenNMT/CTranslate2/blob/9682411cc1fe1251617838ea02e70fa91112159b/src/models/whisper.cc#L261-L341) uses `min(total // 2, total - 3)` for this prompt; total 448 gives 224, explicitly asking the wrapper for 224 gives **114**. `sequences_ids` excludes EOT. Keep PyAV 15.1.0; an [unreleased loader](https://github.com/SYSTRAN/faster-whisper/blob/619594221564e7928c830db85773aa407a047dcc/faster_whisper/audio.py#L15-L80) changes PyAV compatibility and scaling. Test it separately, not in place of stock.
- Additional development controls, **outside** that frozen study: `fw.model.generate(storage, [prompt], **dict(options, sampling_topk=1, return_scores=False, return_no_speech_prob=False))` for text-only direct CT2. Separately test [constructor `flash_attention=True`](https://github.com/OpenNMT/CTranslate2/blob/9682411cc1fe1251617838ea02e70fa91112159b/python/cpp/whisper.cc#L176-L206) through `WhisperModel` kwargs, if built and supported. Check actual [encoder use](https://github.com/OpenNMT/CTranslate2/blob/9682411cc1fe1251617838ea02e70fa91112159b/src/layers/whisper.cc#L8-L21), kernels, scores, IDs and WER, not just flag acceptance. Do not remove work required by the chosen output contract.

## Stage external sources and inputs

Suggested Bash recipes for an authorized Linux x86-64 RTX 5090 host, **not run**. Start in this checkout with `jq`, `git`, GNU coreutils, `uv`, Python 3.12 and a large scratch disk. Use absolute `WAV` (mono 16 kHz) and `WMK_DATA` paths. Run one backend at a time. `check_src NAME` works offline on existing `$D/NAME` checkouts; it does not certify binaries.

```bash
set -euo pipefail
M=$PWD/manifests/competitors.json; D=$(mktemp -d)
check_src() (
  cd "$D/$1"
  test "$(git rev-parse HEAD)" = "$(jq -er --arg k "$1" '.sources[$k].revision' "$M")"
  git diff --quiet HEAD --
  jq -er --arg k "$1" '.sources[$k].source_sha256 | to_entries[] | "\(.value)  \(.key)"' "$M" | sha256sum -c -
)
fetch_src() {
  local url rev
  read -r url rev < <(jq -er --arg k "$1" '.sources[$k] | [.repo,.revision] | @tsv' "$M")
  mkdir "$D/$1"; git init -q "$D/$1"; git -C "$D/$1" fetch -q --depth=1 "$url.git" "$rev"
  git -C "$D/$1" checkout -q --detach FETCH_HEAD; check_src "$1"
}
# Only for HF-based alternatives. No precision variants, pickles or unpinned remote code.
export HF=$D/hf; mkdir "$HF"
base=$(jq -er '.checkpoints.hf | .repo+"/resolve/"+.revision' "$M")
for f in $(jq -r '.checkpoints.hf.sha256 | keys[]' "$M"); do curl -fL "$base/$f" -o "$HF/$f"; done
(cd "$HF"; jq -r '.checkpoints.hf.sha256 | to_entries[] | "\(.value)  \(.key)"' "$M" | sha256sum -c -)
```

[HF large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) lists Apache-2.0; the OpenAI `.pt` and [SYSTRAN conversion](https://huggingface.co/SYSTRAN/faster-whisper-large-v3/blob/edaa852ec7e145841d8ffdb056a99866b5f0a478/README.md) list MIT. Checked the pinned HF `generation_config.json` and SYSTRAN `config.json`: both suppression arrays match this checkout, including order. This is not a weight-equivalence test. Verify tensor mapping, mel features, tokenizer, prompt, scores and own-cache chains. For a **separate** rebuild, SYSTRAN documents `ct2-transformers-converter --model "$HF" --output_dir "$D/reconverted" --copy_files tokenizer.json preprocessor_config.json --quantization float16`. Pin converter dependencies and hash outputs; do not replace the frozen artifact.

## whisper.cpp: native smoke versus matched driver

```bash
fetch_src openai; fetch_src whisper-cpp
C=$D/whisper-cpp; mkdir "$D/ggml"
PT=${WMK_DATA:-$PWD/.data}/models/large-v3.pt
echo "$(jq -er .openai.sha256 manifests/models.json)  $PT" | sha256sum -c -
.venv/bin/python "$C/models/convert-pt-to-ggml.py" "$PT" "$D/openai" "$D/ggml"
sha256sum "$D/ggml/ggml-model.bin"
cmake -S "$C" -B "$D/wc" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build "$D/wc" --parallel 4 --target whisper-cli
"$D/wc/bin/whisper-cli" -m "$D/ggml/ggml-model.bin" -f "${WAV:?absolute WAV path}" \
  -dev 0 -l en -bs 1 -bo 1 -tp 0 -nf -nt -mc 0 -sns -nth 1 -fa
```

[Conversion](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/models/convert-pt-to-ggml.py#L257-L324) defaults to F16 with selected F32 tensors; **any fourth argument** selects F32. Compare tensor contents with the [published unquantized file](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3.bin), not just filenames. [CMake](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/ggml/src/ggml-cuda/CMakeLists.txt#L87-L136) changes `120` to `120a`. Check CUDA placement and precision; compare `-fa` and `-nfa`, then a separate `-DGGML_CUDA_GRAPHS=ON` build if supported. [Graph eligibility is dynamic](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/ggml/src/ggml-cuda/ggml-cuda.cu#L5369-L5478); require a replay trace. The [native loop](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/src/whisper.cpp#L7392) allows `448/2−4 = 220` choices and [masks extra tokens before the callback](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/src/whisper.cpp#L6380-L6461). For a matched PCM arm, retain a context and use [the C API](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/include/whisper.h#L276-L416): PCM-to-mel, encode, decode the prompt at `n_past=0`, then one selected token at each advancing position, filtering only the last raw row. Charge selection, transfers, stop and detokenization. Do not call that stock `whisper_full`.

## NVIDIA: two different paths

**DIN Deploy.** The [Linux preset](https://github.com/NVIDIA/din-deploy/blob/6bd9a2a9d7d671b72a37b502ad64ab28fe31cce4/CMakePresets.json#L3-L15) uses ONNX Runtime 1.29.0, not the version in its description. Use Clang, Ninja Multi-Config, CMake ≥3.24, CUDA 13.4 and TensorRT RTX 1.7.1.116 (separate SDK terms). Configure may download the SDK and EP; stop on access or driver problems, not CPU fallback. [CI export](https://github.com/NVIDIA/din-deploy/blob/6bd9a2a9d7d671b72a37b502ad64ab28fe31cce4/.github/workflows/export-whisper-model.yml#L183-L217) uses CPU. These proposed dependency pins are not a tested lock.

```bash
fetch_src din
uv venv --python 3.12 "$D/exporter"
py=$D/exporter/bin/python
uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install --python "$py" onnx==1.24.0 onnxscript==0.7.2 safetensors==0.8.0 transformers==5.27.1
(cd "$D/din"
 "$py" asr/whisper/model_export/export_whisper.py --model "$HF" --output "$D/onnx" --device cpu --dtype fp16 --attention sdpa
 cmake --preset linux-x64 -DDIN_BUILD_TESTING=OFF -DDIN_BUILD_TRT_RTX_EP=ON
 cmake --build out/build/linux-x64 --config Release --target din_asr_whisper_cli
 DIN_WHISPER_DEBUG=1 out/build/linux-x64/bin/Release/din_asr_whisper_cli "${WAV:?absolute WAV path}" \
   --model-dir "$D/onnx" --provider trt-rtx --lang-id en --no-context --timestamps none --repeat 2)
```

Verify EP partitioning and CUDA argmax, then disable diagnostics. Test `--attention math` in a separate export for SDPA drift. `--timestamps none` only changes printing: [device and host generation](https://github.com/NVIDIA/din-deploy/blob/6bd9a2a9d7d671b72a37b502ad64ab28fe31cce4/asr/whisper/whisper.cpp#L970-L1108) omit the no-timestamps prompt ID, select timestamps and run to EOT/context; [silence filtering](https://github.com/NVIDIA/din-deploy/blob/6bd9a2a9d7d671b72a37b502ad64ab28fe31cce4/asr/whisper/whisper.cpp#L1234-L1246) remains. A matched bridge must change all three. `validate_whisper.py` checks HF versus ONNX, not a resident native timing harness.

**TensorRT-LLM.** Use the [release LLM API](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tests/integration/defs/llmapi/test_llm_api_pytorch_whisper.py#L112-L194), not an old weight-only example. Follow [Linux prerequisites](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/docs/source/installation/installation-guide.md#L49-L90) including CUDA 13.4 and OpenMPI. [License exceptions](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/LICENSE#L1-L24) apply. Probe both [input forms](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tensorrt_llm/_torch/models/modeling_whisper.py#L707-L762); the [native path uses SoundFile](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tensorrt_llm/inputs/utils.py#L221-L237). This is not a timed run.

```bash
uv venv --python 3.12 --seed "$D/trt"
py=$D/trt/bin/python
"$py" -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu132
wheel=$(jq -er '.sources.trtllm.distribution | .url+"#sha256="+.sha256' "$M")
"$py" -m pip install "$wheel" soundfile==0.14.0
TLLM_WORKER_USE_SINGLE_PROCESS=1 "$py" - "$HF" "${WAV:?absolute WAV path}" <<'PY'
import sys, soundfile as sf
from tensorrt_llm.llmapi import LLM, CudaGraphConfig, EncodeCudaGraphConfig, KvCacheConfig, SamplingParams, SchedulerConfig
x, sr = sf.read(sys.argv[2], dtype='float32')
assert sr == 16000 and x.ndim == 1 and 0 < x.size <= 480000
with LLM(sys.argv[1], backend='pytorch', trust_remote_code=False, attn_backend='TRTLLM',
         dtype='float16', model_kwargs={'torch_dtype':'float16'}, max_batch_size=1, max_beam_width=1,
         max_input_len=1500, max_num_tokens=3000, disable_overlap_scheduler=True, enable_chunked_prefill=False,
         scheduler_config=SchedulerConfig(use_python_scheduler=True), encoder_max_batch_size=1,
         kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=.2, cross_kv_cache_fraction=.5),
         cuda_graph_config=CudaGraphConfig(batch_sizes=[1], enable_padding=True),
         encoder_cuda_graph_config=EncodeCudaGraphConfig(batch_sizes=[1], enable_padding=True)) as llm:
    for scope, item in [('pcm', (x, sr)), ('file', sys.argv[2])]:
        req = {'prompt':'', 'multi_modal_data':{'audio':[item]}}
        out = llm.generate([req], SamplingParams(temperature=0., max_tokens=224))[0].outputs[0]
        print(scope, out.text, out.token_ids)
PY
```

Check [resolved English prefix](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tensorrt_llm/_torch/models/modeling_whisper.py#L651-L666), [both suppression stages](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tensorrt_llm/llmapi/llm.py#L1511-L1536), padded mel tail and KV type. Trace encoder and decoder replay separately against graphs off. A tiny-model upstream test does not qualify this combination.

### NVIDIA preflight on the PRO development host

The [record](../results/live/board-b/trt-preflight.json) checks the 1.3.0 wheel, generation config and all ten other pinned HF input files. The two suppression sets exactly matched. Resolution in a fresh environment with `uv pip install --dry-run --python "$py" "$wheel" soundfile==0.14.0` succeeded with a warning: this release pins [apache-tvm-ffi 0.1.13.post2](https://pypi.org/project/apache-tvm-ffi/0.1.13.post2/), withdrawn on PyPI without a reason in its JSON metadata. The container also lacked the documented CUDA 13.4 toolkit and OpenMPI. **No install, inference or speed result.** Do not silently substitute a different wheel or fabricate a zero baseline. Revisit with a supported pin and image.

The pinned [TRT-LLM input processor](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tensorrt_llm/_torch/models/modeling_whisper.py#L771-L795) pads **waveforms**; the OpenAI transcribe path pads the retained **mel** segment. To isolate padding, `python -m bench.whisper_padding --out new-policy.json` uses one OpenAI implementation on both inputs. In the [CPU probe](../results/live/padding-policy-cpu.json), FP16 content bins agreed on both clips; all 344,320 and 180,224 tail bins differed. This demonstrates a policy difference, not a TRT model result or a prediction about WER. It belongs in a separate native-file comparison unless inputs can be matched.

## Additional development candidates

- `fetch_src whisper-trt`; in that checkout use `uv sync --locked --no-dev`. `whisper_trt.Whisper.from_pretrained(hf_dir, dtype='float16', decoder='triton', fp8=False, max_batch=1, max_rows=1)` builds a TensorRT encoder. Call `decode_windows([path_or_pcm], language='en', beam_size=1, best_of=1, batch_size=1, temperatures=(0.,), compression_ratio_threshold=None, log_prob_threshold=None, no_speech_threshold=None, without_timestamps=True)`. Inspect [queued work](https://github.com/Wataru-Nakata/whisper-trt/blob/f1b00f8ac3def5ac5f3fb49f09951c6d0fad16cd/src/whisper_trt/search.py#L467-L496); qualify `Search.serve(check_every=1, ahead=0, …)` via a separate bridge, never subtract extra steps from stock.
- `fetch_src oasr`; in that checkout and an isolated PyTorch 2.12/CUDA 13 environment follow [source build](https://github.com/chiendb97/oasr/blob/5ff1092cce5b0d4c94201dd2637c9314f678a7e3/README.md#L135-L172): `git submodule update --init && CUDA_ARCHITECTURES=120 python -m pip install -e '.[all]'`. Do not install the unrelated `oasr` package. Use `ASREngine(EngineConfig(ckpt_dir=hf_dir, dtype=torch.float16, max_batch_size=1, max_new_tokens=224, long_form=False, use_cuda_graphs=True))` and [transcribe_outputs](https://github.com/chiendb97/oasr/blob/5ff1092cce5b0d4c94201dd2637c9314f678a7e3/oasr/engine/engine.py#L2875-L2905) with `[pcm]`, `streaming=False`, `decoding={'language':'en','task':'transcribe'}`. Verify actual paged graph use and nonempty results; charge JIT separately.

Freeze any added arms before evaluation. Record resolved dependencies, compiler flags, model and binary hashes, host/device conditions, raw failures, thermal and memory logs. Use paired speaker results at equal normalized WER or better. Report native files, common PCM, shared features and speech-end-to-final separately. No untested path counts as a win.

## Follow-up source audit · 28 Dec 2026

These sources were checked after the original PRO evaluation and are not retroactive benchmark entries.

- **SGLang-Omni**, [Apache-2.0 commit](https://github.com/sgl-project/sglang-omni/tree/1acbd42745ca878c4939d84072b8dfe9c3087021), FP16 large-v3. [Dense prefill](https://github.com/sgl-project/sglang-omni/pull/2901) and [the default-on measurement](https://github.com/sgl-project/sglang-omni/pull/5374) make this the next server candidate. The latter reports higher H100 throughput and three changed punctuation outputs in 200, not a comparable file latency. The [HF generation config](https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/generation_config.json) matches all 88 always-suppressed tokens, first-only pair and English preset. However, in the [request path](https://github.com/sgl-project/sglang-omni/blob/1acbd42745ca878c4939d84072b8dfe9c3087021/sglang_omni/models/whisper_asr/request_builders.py#L478-L540) first-only suppression is passed to beam rules; ordinary greedy execution parity is not established. The [stage default](https://github.com/sgl-project/sglang-omni/blob/1acbd42745ca878c4939d84072b8dfe9c3087021/sglang_omni/models/whisper_asr/stages.py#L15-L30) is 256 new tokens. Require effective 224, first blank/EOT and later EOT probes, zero encoder/radix cache hits and a node trace of each selected graph on this device. A multipart HTTP request is not a PCM comparison. **Not benchmarked.**
- **[Whisper-Flash](https://arxiv.org/html/2609.32869v1)** reports 3.16× / 2.85× on H100 **GPU log-mel to last token** vs its own graph greedy control. It uses an acoustically conditioned two-layer drafter proposing eight tokens and different output budgets. We couldn't verify a public release of that exact drafter. [Whisper DFlash](https://huggingface.co/jburtoft/whisper-large-v3-DFlash/blob/6d4092fe4785f754fd01454944ea2310694d304f/README.md) with [reference code](https://github.com/jimburtoft/whisper-dflash/blob/779b1f49815499744b915afb48091b20b7b39b95/model/dflash.py#L175-L197) is Apache-2.0 but different: five layers, fifteen guesses, BF16, Trainium2 serving. Neither is a verified large-v3 FP16 native-file implementation here. Reproducing training or a new serving-framework port is outside this experiment.
- **Selection vs report boundaries.** The recent [multimodal.cpp encoder](https://github.com/KittenML/multimodal.cpp/pull/441) and [sampling](https://github.com/KittenML/multimodal.cpp/pull/623) gains are on Turbo or beam drawing. Neither one replaces the matched large-v3 greedy comparison. We retained its full vocabulary, first-decision suppression, one-at-a-time stop checks and 224-decision cap.
- **Implementation hypothesis.** [FlashDecoding++](https://arxiv.org/html/2311.01282) explains partial softmax and thin matrix overhead; a unified maximum or different reduction tree would change this workflow's numerical contract. [Cohere's megakernel write-up](https://cohere.com/blog/megakernels) illustrates prefetching across producers. Neither implies a barrier stall share is removable. The [ordered probability experiment](../experiments/ordered/README.md) moves work at the memory layout boundary while keeping each FMA operand and order, and the [reader study](../experiments/input/README.md) checks full file costs separately. Neither can change an earlier score.
