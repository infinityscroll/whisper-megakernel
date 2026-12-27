#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace wmk {
constexpr int kThreads = WMK_THREADS;
constexpr int kDynamic = 0;
struct Shape {
    int layers, width, heads, capacity, audio, vocab;
};
// Each pointer refers to caller-owned memory on the selected device. No device
// pointer array upload, runtime allocation or parameter updates on a step.
struct Args {
    Shape s;
    const float *embedding, *position, *affine;
    const half *weights, *tied, *cross;
    half *self, *hidden, *scratch, *capture;
    const int64_t *token;
    float *logits;
    int p;
#if WMK_CLOCKS
    int64_t *cycles;
#endif
};
struct Limits {
    int device, blocks, active;
    cudaDeviceProp gpu;
    cudaFuncAttributes kernel;
};
inline void check(cudaError_t err, const char *where) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(err));
}
Limits inspect(Shape s);
void launch(Args a, int first, int count, int blocks, cudaStream_t stream);
void read_probe(const float4 *in, float *out, size_t vectors, int blocks, cudaStream_t stream);
} // namespace wmk
