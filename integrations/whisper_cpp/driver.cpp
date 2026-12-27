// Private, serial benchmark worker. Build against the exact upstream checkout in prepare.py.
#include "greedy.hpp"
#include "whisper.h"
#include "common-whisper.h"
#include "json.hpp"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>

using json = nlohmann::json;
using Pcm = std::vector<float>;
static constexpr auto mode = "whisper.cpp";

static int64_t now_ns() {
    // Same clock and epoch as CPython's perf_counter_ns on Linux. A C++
    // steady_clock is monotonic but need not share the other worker's epoch.
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t)) throw std::runtime_error("clock_gettime failed");
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Clip {
    std::string file;
    Pcm pcm;
    explicit Clip(const json& meta) : file(meta.at("path").get<std::string>()) {
        const int n = meta.at("samples");
        check(n > 0 && n <= 480000, "invalid window length");
        pcm.resize(n);
        std::ifstream in(meta.at("pcm").get<std::string>(), std::ios::binary);
        in.read(reinterpret_cast<char*>(pcm.data()), n * sizeof(float));
        check(in && in.peek() == EOF, "missing or wrong length f32le");
    }
};

// use_gpu=true alone permits silent CPU fallback. Check the pinned loader's
// CUDA weight buffer and backend selection, not just device enumeration.
struct Placement {
    bool cuda = false, error = false;
    double cuda_weight_mb = 0;
};

static void on_log(ggml_log_level level, const char* line, void* data) {
    std::fputs(line, stderr);
    auto& p = *static_cast<Placement*>(data);
    if (std::strstr(line, "whisper_backend_init_gpu: using CUDA0 backend")) p.cuda = true;
    if (level == GGML_LOG_LEVEL_ERROR) p.error = true;
    double mb;
    if (std::sscanf(line, "whisper_model_load: CUDA0 total size = %lf MB", &mb) == 1) p.cuda_weight_mb = mb;
}

static json transcribe(whisper_context* ctx, const Greedy& policy, const Clip& clip, int threads, bool file) {
    Pcm decoded;
    std::vector<Pcm> channels;
    cuda_check(cudaDeviceSynchronize());
    const auto start = now_ns();
    if (file) check(read_audio_data(clip.file, decoded, channels, false), "native file decode failed");
    const auto& audio = file ? decoded : clip.pcm;
    check(audio.size() == clip.pcm.size(), "different number of samples");
    check(std::all_of(audio.begin(), audio.end(), [](float v) { return std::isfinite(v); }), "nonfinite PCM");
    check(!whisper_pcm_to_mel(ctx, audio.data(), int(audio.size()), threads), "whisper_pcm_to_mel failed");
    check(!whisper_encode(ctx, 0, threads), "whisper_encode failed");
    auto ids = policy.run([&](const whisper_token* tokens, int n, int past) {
        // The API removes sequence-0 KV at and beyond n_past, starting at zero on every request.
        check(!whisper_decode(ctx, tokens, n, past, threads), "whisper_decode failed");
        return whisper_get_logits(ctx);
    });
    const auto ids_end = now_ns();
    const bool eot = ids.back() == Greedy::eot;
    std::string text;
    for (int id : ids) {
        // As in whisper.cpp with print_special=false. Preserve every selected ID separately.
        if (id < Greedy::eot) text += whisper_token_to_str(ctx, id);
    }
    cuda_check(cudaDeviceSynchronize());
    const auto end = now_ns();
    if (file) check(!std::memcmp(decoded.data(), clip.pcm.data(), decoded.size() * sizeof(float)),
                    "native file reader disagrees with the shared PCM");
    json out = {{"selected_ids", ids}, {"text", text}, {"stop_reason", eot ? "eot" : "length"},
                {"decisions", ids.size()}, {"steps", ids.size() - 1}, {"truncated", !eot},
                {"prompt", Greedy::prompt}, {"cap", Greedy::cap}};
    if (eot) ids.pop_back();
    out["output_ids"] = ids;
    return {{"mode", mode}, {"start_ns", start}, {"ids_end_ns", ids_end}, {"end_ns", end},
            {"latency_ms", (end - start) / 1e6}, {"output", out}};
}

int main() try {
    std::string line;
    check(bool(std::getline(std::cin, line)), "missing worker configuration");
    const auto cfg = json::parse(line);
    const auto& tokens = cfg.at("tokens");
    check(tokens.at("prompt") == Greedy::prompt && tokens.at("eot") == Greedy::eot &&
          tokens.at("always").size() == 88 && tokens.at("first_only") == json::array({220, Greedy::eot}),
          "unexpected token policy");
    Greedy policy(tokens.at("always").get<std::vector<int>>(), tokens.at("first_only").get<std::vector<int>>());
    const int threads = cfg.at("threads");
    check(threads > 0 && threads <= 8, "invalid CPU thread count");
    std::map<std::string, Clip> clips;
    for (const auto& entry : cfg.at("clips").items()) clips.try_emplace(entry.key(), entry.value());

    const auto start = now_ns();
    int count;
    cudaDeviceProp gpu{};
    cuda_check(cudaGetDeviceCount(&count));
    cuda_check(cudaSetDevice(0));
    cuda_check(cudaGetDeviceProperties(&gpu, 0));
    check(count == 1 && gpu.major == 12 && gpu.minor == 0 && cfg.at("device") == gpu.name, "wrong CUDA device");
    auto params = whisper_context_default_params();
    params.use_gpu = true;
    params.gpu_device = 0;
    params.flash_attn = cfg.at("flash_attn");
    params.dtw_token_timestamps = false;
    Placement p;
    whisper_log_set(on_log, &p);
    std::unique_ptr<whisper_context, decltype(&whisper_free)> model(
        whisper_init_from_file_with_params(cfg.at("model").get<std::string>().c_str(), params), whisper_free);
    whisper_log_set(nullptr, nullptr);
    auto* ctx = model.get();
    check(ctx && p.cuda && !p.error && p.cuda_weight_mb > 3000, "CUDA large-v3 load/placement failed; see stderr");
    check(whisper_model_ftype(ctx) == 1 && whisper_is_multilingual(ctx) && whisper_n_vocab(ctx) == Greedy::vocab &&
          whisper_model_n_audio_layer(ctx) == 32 && whisper_model_n_text_layer(ctx) == 32 &&
          whisper_model_n_mels(ctx) == 128 && whisper_n_text_ctx(ctx) == 448, "not multilingual large-v3 F16");
    check(whisper_token_eot(ctx) == Greedy::eot && whisper_token_sot(ctx) == Greedy::prompt[0] &&
          whisper_token_lang(ctx, whisper_lang_id("en")) == Greedy::prompt[1] &&
          whisper_token_transcribe(ctx) == Greedy::prompt[2] && whisper_token_not(ctx) == Greedy::prompt[3],
          "model/prompt mismatch");
    cuda_check(cudaDeviceSynchronize());
    const auto elapsed = now_ns() - start;
    std::cout << json{{"mode", mode}, {"device", gpu.name}, {"init_ms", elapsed / 1e6},
                      {"version", whisper_version()}, {"cuda_weight_mb", p.cuda_weight_mb},
                      {"flash_attn", params.flash_attn}, {"threads", threads}, {"ftype", whisper_model_ftype(ctx)}}
              << std::endl;
    while (std::getline(std::cin, line)) {
        const auto req = json::parse(line);
        const auto scope = req.at("scope").get<std::string>();
        check(req.at("mode") == mode && (scope == "pcm" || scope == "file"), "bad request");
        const auto cid = req.at("clip_id").get<std::string>();
        auto result = transcribe(ctx, policy, clips.at(cid), threads, scope == "file");
        result["clip_id"] = cid;
        result["scope"] = scope;
        std::cout << result.dump() << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    std::cout << json{{"mode", mode}, {"error", e.what()}} << std::endl;
    return 1;
}
