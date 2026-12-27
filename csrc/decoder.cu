#include "decoder.h"
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstring>
#include <math_constants.h>

namespace wmk {
namespace cg = cooperative_groups;
constexpr int kWarps = kThreads / 32;
// Observer in an explicitly separate build. One thread in the same CTA timestamps
// completion boundaries. No timestamps and no writes in evidence builds.
#if WMK_CLOCKS
#define WMK_STAMP(slot) do { if (!blockIdx.x && !threadIdx.x) cycles[slot] = clock64(); } while (false)
#else
#define WMK_STAMP(slot) ((void)0)
#endif

__device__ __forceinline__ float f(half x) { return __half2float(x); }
__device__ __forceinline__ half h(float x) { return __float2half_rn(x); }

template<bool Max = false>
__device__ __forceinline__ float warp_reduce(float x) {
    #pragma unroll
    for (int d = 16; d; d /= 2) {
        float y = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x; // lane zero owns the result
}

template<bool Max = false>
__device__ __forceinline__ float block_reduce(float x, float *buf) {
    const int t = threadIdx.x;
    x = warp_reduce<Max>(x);
    if (t % 32 == 0) buf[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = warp_reduce<Max>(t < kWarps ? buf[t] : (Max ? -CUDART_INF_F : 0.f));
        if (t == 0) buf[0] = x;
    }
    __syncthreads();
    x = buf[0];
    __syncthreads(); // all readers finish before recycling buf
    return x;
}

template<int N>
__device__ __forceinline__ int vector_slot(int j) {
    if constexpr (WMK_PAIR_DOWN && N==5120)
        return (j&1)*2560 + (j/512)*256 + ((j>>1)&31)*8 + ((j>>6)&7);
    if constexpr (WMK_VECTOR_X && N>=1280)
        return (j & ~255) + ((j & 62) << 2) + ((j >> 5) & 6) + (j & 1);
    return j;
}

template<int W, int Jobs = 0>
__device__ void norm(const half *x, const float *affine, half *out, float *buf) {
#if !WMK_LOCAL_NORM
    if (blockIdx.x != 0) return; // helper only; all CTAs still reach grid.sync()
#endif
    if constexpr (WMK_NORM_EARLY && W==1280 && kThreads==256) {
        if constexpr (WMK_LOCAL_NORM && Jobs>0) {
            if (blockIdx.x*kWarps>=Jobs) return;  // block-uniform; no consumer here
        }
        float vals[5], scale[5], shift[5], total=0.f;
        #pragma unroll
        for (int j=0;j<5;++j) {
            int i=threadIdx.x+j*256;
            vals[j]=f(x[i]); scale[j]=affine[i]; shift[j]=affine[W+i];
            total+=vals[j];
        }
        float mu=block_reduce(total,buf)/W, v=0.f;
        #pragma unroll
        for (int j=0;j<5;++j) {
            vals[j]-=mu;
            v=fmaf(vals[j],vals[j],v);
        }
        float inv=rsqrtf(block_reduce(v,buf)/W + 1.e-5f);
        #pragma unroll
        for (int j=0;j<5;++j)
            out[vector_slot<W>(threadIdx.x+j*256)]=h(fmaf(vals[j]*inv,scale[j],shift[j]));
        return;
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < W; i += kThreads) s += f(x[i]);
    float mu = block_reduce(s, buf) / W;
    float v = 0.f;
    for (int i = threadIdx.x; i < W; i += kThreads) {
        float d = f(x[i]) - mu;
        v = fmaf(d, d, v);
    }
    float inv = rsqrtf(block_reduce(v, buf) / W + 1.e-5f);
    for (int i = threadIdx.x; i < W; i += kThreads)
        out[vector_slot<W>(i)] = h(fmaf((f(x[i]) - mu) * inv, affine[i], affine[i + W]));
}

__device__ __forceinline__ void publish_norm(cg::grid_group grid) {
#if WMK_LOCAL_NORM
    __syncthreads();  // next projection reads this CTA's private, identical vector
#else
    grid.sync();
#endif
}

// One warp per row, not one block per row. Every supported leading dimension
// is a multiple of 64. A partial *number* of rows needs no masked lane loads.
template<int N>
__device__ __forceinline__ float dot(const half *m, const half *x) {
#if WMK_BITS != 32
    // Same logical 16-half chunk for both widths. For 1280 columns, the last
    // warp chunk has only 16 active lanes. No inactive lane dereferences m.
    if (N >= 512 && N % 16 == 0 && (reinterpret_cast<uintptr_t>(m) & 31) == 0) {
        float z[8] = {};
        for (int j = (threadIdx.x % 32) * 16; j < N; j += 512) {
            unsigned r[8];
#if WMK_BITS == 256
            asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
                : "l"(m+j) : "memory");
#else
            asm("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]) : "l"(m+j) : "memory");
            asm("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]) : "l"(m+j+8) : "memory");
#endif
            #pragma unroll
            for (int i=0; i<8; ++i) {
                float2 v = __half22float2(reinterpret_cast<const half2*>(x+j)[i]);
                z[i] = fmaf(f(__ushort_as_half(r[i] & 65535)), v.x, z[i]);
                z[i] = fmaf(f(__ushort_as_half(r[i] >> 16)), v.y, z[i]);
            }
        }
        return warp_reduce(((z[0]+z[1])+(z[2]+z[3]))+((z[4]+z[5])+(z[6]+z[7])));
    }
#endif
    float a = 0.f, b = 0.f;
#if WMK_STRIPES
    if constexpr (N >= 1280 && N % 256 == 0) {
        // Source row is reshaped [N/256,4,32,2] -> [N/256,32,4,2].
        // The four pairs stay on exactly the same lane and in the same order.
        const int lane = threadIdx.x & 31;
        constexpr bool staged = WMK_DOWN_LOOKAHEAD && N==5120;
        uint4 ahead{};
        if constexpr (staged) ahead = reinterpret_cast<const uint4*>(m)[lane];
#if WMK_UNROLL == 20
        #pragma unroll 5
#else
        #pragma unroll 1
#endif
        for (int chunk = 0; chunk < N/256; ++chunk) {
            const uint4 *source = reinterpret_cast<const uint4*>(m) + chunk*32 + lane;
#if WMK_NO_ALLOC
            uint4 r;
            asm("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(source));
#else
            uint4 r;
            if constexpr (staged) {
                r = ahead;
                if (chunk+1 < N/256) ahead = source[32];
            } else r = *source;
#endif
            const unsigned pairs[4] = {r.x,r.y,r.z,r.w};
#if WMK_VECTOR_X
            uint4 u = reinterpret_cast<const uint4*>(x)[chunk*32+lane];
            const unsigned xpair[4] = {u.x,u.y,u.z,u.w};
#endif
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
#if WMK_VECTOR_X
                float2 v=make_float2(f(__ushort_as_half(xpair[j] & 65535)), f(__ushort_as_half(xpair[j] >> 16)));
#else
                auto v = __half22float2(reinterpret_cast<const half2*>(x)[chunk*128 + j*32 + lane]);
#endif
                a = fmaf(f(__ushort_as_half(pairs[j] & 65535)), v.x, a);
                b = fmaf(f(__ushort_as_half(pairs[j] >> 16)), v.y, b);
            }
        }
        return warp_reduce(a + b);
    } else
#endif
    {
#if WMK_UNROLL == 20
    #pragma unroll 20
#else
    #pragma unroll 4
#endif
    for (int j = threadIdx.x % 32; j < N / 2; j += 32) {
        auto w = __half22float2(reinterpret_cast<const half2*>(m)[j]);
        auto v = __half22float2(reinterpret_cast<const half2*>(x)[j]);
        a = fmaf(w.x, v.x, a);
        b = fmaf(w.y, v.y, b);
    }
    return warp_reduce(a + b);
    }
}

__device__ __forceinline__ int warp_id() { return blockIdx.x * kWarps + threadIdx.x / 32; }
__device__ __forceinline__ int warps() { return gridDim.x * kWarps; }
__device__ __forceinline__ bool owner() { return (threadIdx.x & 31) == 0; }

// Q/K/V are adjacent matrices. Only Q and V have biases. The cached keys
// remain unscaled. A cross query just uses the first matrix.
template<int W, bool Self>
__device__ void project(const half *m, const half *bias, const half *u, half *q,
                        half *k = nullptr, half *v = nullptr) {
    for (int r = warp_id(); r < (Self ? 3 : 1) * W; r += warps()) {
        float y = dot<W>(m + r * W, u);
        if (owner()) {
            if (r < W) q[r] = h(y + f(bias[r]));
            else if (r < 2 * W) k[r-W] = h(y);
            else v[r-2*W] = h(y + f(bias[r-W]));
        }
    }
}

__device__ __forceinline__ void probabilities(const half *scores, half *out, int length, float *buf) {
    float m = -CUDART_INF_F;
    for (int t = threadIdx.x; t < length; t += kThreads) m = fmaxf(m, f(scores[t]));
    m = block_reduce<true>(m, buf);
    float z = 0.f;
    for (int t = threadIdx.x; t < length; t += kThreads) z += expf(f(scores[t]) - m);
    float inv = 1.f / block_reduce(z, buf);
    for (int t = threadIdx.x; t < length; t += kThreads) out[t] = h(expf(f(scores[t]) - m) * inv);
}

template<int W, int D, bool Cross>
__device__ void attention(cg::grid_group grid, const half *q, const half *k, const half *v,
                          int rows, half *scores, half *context, float *buf,
                          int64_t *cycles, int phase, const half *next) {
    const int length = Cross && WMK_V_UNROLL>1 && W == 1280 ? 1500 : rows;
    constexpr int heads = W / D;
    constexpr float scale = D == 64 ? 0.3535533905932737622f : 0.5f;
    static_assert(D == 64 || D == 16);
    // A different warp for each (head, key). The manual self mask at a single
    // query is a broadcast FP32 zero. Widen the already-rounded dot in softmax.
    constexpr bool private_self=WMK_LOCAL_SELF && !Cross && W==1280;
    if constexpr (private_self) {
        // Scores are computed below; Q/K and the appended row are already published.
    } else if constexpr (Cross && WMK_KEY_TILE && W == 1280) {
        // Keep the same lane's pair of Q terms across eight adjacent keys.
        // Still two FP16 casts per scaled Q/K pair and the identical warp tree.
        constexpr int keys = 8, tiles = (1500 + keys - 1) / keys;
        const int lane = threadIdx.x & 31;
        for (int tile = warp_id(); tile < heads*tiles; tile += warps()) {
            int head = tile / tiles, t = (tile % tiles) * keys;
            int col = head*D + lane;
            float q0 = f(h(f(q[col]) * scale)), q1 = f(h(f(q[col+32]) * scale));
#if WMK_KEYS4
            // One 128-bit transaction per lane contains 4 keys × 2 halves.
            // 1500=375*4. The last logical tile has only one four-key group.
            #pragma unroll
            for (int i = 0; i < keys; i += 4) {
                if (t+i < 1500) {
                    int packet = ((t+i)/4*heads + head)*32 + lane;
                    uint4 v4 = reinterpret_cast<const uint4*>(k)[packet];
                    unsigned bits[4] = {v4.x, v4.y, v4.z, v4.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float lo = f(__ushort_as_half(bits[j] & 65535));
                        float hi = f(__ushort_as_half(bits[j] >> 16));
                        float y = fmaf(q0, f(h(lo * scale)), 0.f);
                        y = fmaf(q1, f(h(hi * scale)), y);
                        y = warp_reduce(y);
                        if (owner()) scores[head*1500 + t+i+j] = h(y);
                    }
                }
            }
#else
            #pragma unroll
            for (int i = 0; i < keys; ++i) {
                if (t+i < 1500) {
                    auto row = k + (t+i)*W + col;
                    float y = fmaf(q0, f(h(f(row[0])*scale)), 0.f);
                    y = fmaf(q1, f(h(f(row[32])*scale)), y);
                    y = warp_reduce(y);
                    if (owner()) scores[head*1500 + t+i] = h(y);
                }
            }
#endif
        }
    } else for (int r = warp_id(); r < heads * length; r += warps()) {
        int base = r / length * D;
        int t = r % length;
        float sum = 0.f;
        for (int i = threadIdx.x % 32; i < D; i += 32) {
            half a = h(f(q[base + i]) * scale);
            half b = h(f(k[t * W + base + i]) * scale);
            sum = fmaf(f(a), f(b), sum);
        }
        sum = warp_reduce(sum);
        if (owner()) scores[r] = h(sum);
    }
    if constexpr (!private_self) grid.sync();
    WMK_STAMP(phase);
    constexpr bool local_probs = WMK_FUSED_PROBS && D >= WMK_TILE;
    if constexpr (!local_probs) {
        for (int head = blockIdx.x; head < heads; head += gridDim.x) {
            half *s = scores + head * length;
            probabilities(s, s, length, buf);
        }
        grid.sync();
    }
    WMK_STAMP(phase+1);
    // A CTA owns a contiguous, compile-time tile. Independent lane groups
    // walk disjoint key positions, and sum rounded probabilities in fixed order.
    constexpr bool spread = WMK_SPLIT_V && W == 1280 && Cross;
    constexpr int cols = spread ? 8 : WMK_TILE, groups = kThreads / WMK_TILE;
    const int lane = threadIdx.x % cols, group = threadIdx.x / cols;
    if constexpr (WMK_HINT && W == 1280) {
        // A bounded, independent hint; no polling, counter or visibility assumption.
        constexpr int active = W / cols;
        if (blockIdx.x >= active) {
            int rank = (blockIdx.x - active) * kThreads + threadIdx.x;
            int workers = (gridDim.x - active) * kThreads;
            for (int line = rank; line < W*W/64; line += workers)
                asm volatile("prefetch.global.L2 [%0];" : : "l"(next + 64*line));
        }
    }
    for (int tile = blockIdx.x; tile < W / cols; tile += gridDim.x) {
        const int col = tile * cols + lane;
        const half *s = scores + (col / D) * length;
        if constexpr (local_probs) {
            __shared__ __align__(16) half probs[Cross ? 1500 : 448];
            // Each tile covers at most one head. Same max, denominator, FP16 casts
            // and V accumulation, computed independently by its two consumer CTAs.
            if constexpr (private_self) {
                const int qcol=col/D*D+(threadIdx.x&31);
                float lo=f(h(f(q[qcol])*scale)), hi=f(h(f(q[qcol+32])*scale));
                #pragma unroll 4
                for(int t=threadIdx.x/32;t<length;t+=kWarps) {
                    float y=fmaf(lo,f(h(f(k[t*W+qcol])*scale)),0.f);
                    y=fmaf(hi,f(h(f(k[t*W+qcol+32])*scale)),y);
                    y=warp_reduce(y);
                    if (owner()) probs[t]=h(y);
                }
                __syncthreads();
                s=probs;
            }
            probabilities(s,probs,length,buf);
            __syncthreads();
            s = probs;
        }
        float a = 0.f;
        if (group < groups) {
        if constexpr (Cross && WMK_VALUES8 && W == 1280) {
            // First 1472 rows: [23,8 iterations,8 groups,W] -> [23,8 groups,W,8 iterations].
            // Only temporal neighbors of this same lane occupy one vector, in order.
            #pragma unroll 3
            for (int chunk = 0; chunk < 23; ++chunk) {
                uint4 r = reinterpret_cast<const uint4*>(v)[(chunk*8 + group)*W + col];
                unsigned pairs[4] = {r.x,r.y,r.z,r.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int t = 64*chunk + group + j*16;
                    a = fmaf(f(s[t]), f(__ushort_as_half(pairs[j] & 65535)), a);
                    a = fmaf(f(s[t+8]), f(__ushort_as_half(pairs[j] >> 16)), a);
                }
            }
            for (int t = 1472 + group; t < 1500; t += 8) a = fmaf(f(s[t]), f(v[t*W+col]), a);
        } else if constexpr (Cross && WMK_V_UNROLL>1 && W == 1280) {
            // Unroll only the loads. One dependency chain per column/group is intentional.
            #pragma unroll 16
            for (int t = group; t < length; t += groups) a = fmaf(f(s[t]), f(v[t * W + col]), a);
        } else {
            for (int t = group; t < length; t += groups) a = fmaf(f(s[t]), f(v[t * W + col]), a);
        }
        buf[threadIdx.x] = a;
        }
        __syncthreads();
        if (group == 0) {
            #pragma unroll
            for (int j = 1; j < groups; ++j) a += buf[cols * j + lane];
            context[vector_slot<W>(col)] = h(a);
        }
        __syncthreads();
    }
    grid.sync();
}

template<int W, int N>
__device__ void residual(const half *m, const half *bias, const half *u, half *x,
                         half *capture = nullptr) {
    for (int r = warp_id(); r < W; r += warps()) {
        float y = dot<N>(m + r * N, u);
        if (owner()) {
            half z = __hadd(x[r], h(y + f(bias[r])));
            x[r] = z;
            if (capture) capture[r] = z;
        }
    }
}

#if WMK_PAIR_DOWN
// Two warps cooperate on each down row. They evaluate exactly the original
// even and odd 80-term recurrence for each lane, before the same warp tree.
__device__ void paired_down(const half *m, const half *bias, const half *input,
                            half *x, half *capture, float *buf) {
    constexpr int rows = kWarps / 2;
    int lane = threadIdx.x & 31;
    int side = (threadIdx.x / 32) & 1;
    for (int base = blockIdx.x*rows; base < 1280; base += gridDim.x*rows) {
        int r = base + threadIdx.x/64;
        float acc = 0.f;
        #pragma unroll 2
        for (int j=0; j<10; ++j) {
            int offset = (side*10+j)*32 + lane;
            uint4 a = reinterpret_cast<const uint4*>(m + r*5120)[offset];
            uint4 b = reinterpret_cast<const uint4*>(input)[offset];
            unsigned u[4]={a.x,a.y,a.z,a.w}, v[4]={b.x,b.y,b.z,b.w};
            #pragma unroll
            for (int k=0;k<4;k++) {
                acc=fmaf(f(__ushort_as_half(u[k]&65535)), f(__ushort_as_half(v[k]&65535)), acc);
                acc=fmaf(f(__ushort_as_half(u[k]>>16)), f(__ushort_as_half(v[k]>>16)), acc);
            }
        }
        buf[threadIdx.x]=acc;
        __syncthreads();
        if (!side) {
            float sum=warp_reduce(acc + buf[threadIdx.x+32]);
            if (!lane) {
                half z=__hadd(x[r], h(sum+f(bias[r])));
                x[r]=z;
                if (capture) capture[r]=z;
            }
        }
        __syncthreads();
    }
}
#endif

template<int W, int D>
__global__ void wmk_decoder_range(Args a, int first, int count) {
    const auto grid = cg::this_grid();
    __shared__ float buf[kThreads];
#if WMK_LOCAL_NORM
    __shared__ __align__(16) half local_u[W];
    half *u = local_u;
#else
    half *u = a.scratch;
#endif
#if WMK_CLOCKS
    auto *cycles = a.cycles;
#else
    int64_t *cycles = nullptr;
#endif
    WMK_STAMP(0);
    half *x = a.hidden, *q = a.scratch + W, *ctx = q + W;
    // The MLP and attention are never live together.
    half *tmp = ctx + W;
    constexpr int M = W * W;
    if (first == 0) {
        const auto id = *a.token;
        for (int j = grid.thread_rank(); j < W; j += grid.size()) {
            // Even a corrupted device ID cannot index outside the vocabulary.
            x[j] = id >= 0 && id < a.s.vocab
                 ? h(a.embedding[id * W + j] + a.position[a.p * W + j]) : h(CUDART_NAN_F);
        }
        grid.sync();
    }
    WMK_STAMP(1);
    for (int l = first; l < first + count; ++l) {
        const int phase = 2 + 15*l;
        const half *w = a.weights + l * (14*M + 10*W), *b = w + 14*M;
        const float *ln = a.affine + l * (6*W);
        half *k = a.self + l * 2 * a.s.capacity * W, *v = k + a.s.capacity * W;
        const half *ck = a.cross + l * 2 * a.s.audio * W, *cv = ck + a.s.audio * W;
        norm<W,3*W>(x, ln, u, buf);
        publish_norm(grid);
        WMK_STAMP(phase+0);
        project<W, true>(w, b, u, q, k + a.p * W, v + a.p * W);
        grid.sync();
        WMK_STAMP(phase+1);
        attention<W,D,false>(grid, q, k, v, a.p+1, tmp, ctx, buf, cycles, phase+2, w + 3*M);
        WMK_STAMP(phase+4);
        residual<W,W>(w + 3*M, b + 2*W, ctx, x);
        grid.sync();
        WMK_STAMP(phase+5);
        norm<W,W>(x, ln + 2*W, u, buf);
        publish_norm(grid);
        WMK_STAMP(phase+6);
        project<W, false>(w + 4*M, b + 3*W, u, q);
        grid.sync();
        WMK_STAMP(phase+7);
        attention<W,D,true>(grid, q, ck, cv, a.s.audio, tmp, ctx, buf, cycles, phase+8, w + 5*M);
        WMK_STAMP(phase+10);
        residual<W,W>(w + 5*M, b + 4*W, ctx, x);
        grid.sync();
        WMK_STAMP(phase+11);
        norm<W,4*W>(x, ln + 4*W, u, buf);
        publish_norm(grid);
        WMK_STAMP(phase+12);
        int up_row = warp_id();
#if WMK_BALANCE_UP
        // A bijection of whole warps; never split or reassociate a dot. If the
        // grid is larger than the job count, retain contiguous ownership so the
        // existing norm fast exit cannot skip a consumer. Otherwise every CTA
        // has a consumer, and its row count differs by at most one from any other.
        if constexpr (W == 1280) {
            if (warps() < 4*W) up_row = (threadIdx.x/32)*gridDim.x + blockIdx.x;
        }
#endif
        for (int r = up_row; r < 4*W; r += warps()) {
            float sum = dot<W>(w + 6*M + r * W, u);
            if (owner()) {
                float y = f(h(sum + f(b[5*W + r])));
                tmp[vector_slot<4*W>(r)] = h(0.5f * y * (1.f + erff(y * 0.7071067811865475f)));
            }
        }
        grid.sync();
        WMK_STAMP(phase+13);
#if WMK_PAIR_DOWN
        if constexpr (W==1280) paired_down(w + 10*M,b + 9*W,tmp,x,a.capture ? a.capture+l*W : nullptr,buf);
        else
#endif
        residual<W,4*W>(w + 10*M, b + 9*W, tmp, x, a.capture ? a.capture + l*W : nullptr);
        // Stream order at a range boundary already publishes the hidden vector.
        if (l+1 < first+count || l+1 == a.s.layers) grid.sync();
        WMK_STAMP(phase+14);
    }
    if (first + count == a.s.layers) {
        norm<W>(x, a.affine + a.s.layers * 6*W, u, buf);
        publish_norm(grid);
        WMK_STAMP(2+15*a.s.layers);
        for (int r = warp_id(); r < a.s.vocab; r += warps()) {
            float y = dot<W>(a.tied + r * W, u);
            if (owner()) a.logits[r] = f(h(y));
        }
        WMK_STAMP(3+15*a.s.layers);
    }
}

static const void *symbol(Shape s) {
    if (s.width == 1280 && s.heads == 20)
        return reinterpret_cast<const void*>(wmk_decoder_range<1280,64>);
    if (s.width == 64 && s.heads == 4)
        return reinterpret_cast<const void*>(wmk_decoder_range<64,16>);
    if (s.width == 64 && s.heads == 1)
        return reinterpret_cast<const void*>(wmk_decoder_range<64,64>);
    throw std::invalid_argument("no such specialization");
}

Limits inspect(Shape s) {
    Limits p{};
    check(cudaGetDevice(&p.device), "current device");
    check(cudaGetDeviceProperties(&p.gpu, p.device), "device properties");
    if (p.gpu.major != 12 || p.gpu.minor != 0 || p.gpu.warpSize != 32 ||
        !p.gpu.cooperativeLaunch ||
        (std::strcmp(p.gpu.name, "NVIDIA GeForce RTX 5090") != 0 &&
         !std::strstr(p.gpu.name, "RTX PRO 6000 Blackwell")))
        throw std::runtime_error("requires a cooperative SM 120 desktop 5090 or development PRO 6000 Blackwell");
    const void *fn = symbol(s);
    check(cudaFuncGetAttributes(&p.kernel, fn), "compiled attributes");
    if (kDynamic + p.kernel.sharedSizeBytes > 48 * 1024) {
        if (kDynamic + p.kernel.sharedSizeBytes > p.gpu.sharedMemPerBlockOptin)
            throw std::runtime_error("insufficient opt-in shared memory");
        check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynamic), "opt-in");
    }
    if (p.kernel.binaryVersion != 120 || p.kernel.maxThreadsPerBlock < kThreads)
        throw std::runtime_error("unsupported cubin or block size");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p.active, fn, kThreads, kDynamic), "occupancy");
    // Fixtures stress the same code but may have different compiled register usage.
    p.blocks = (s.width == 1280 ? WMK_GRID_FACTOR : 1) * p.gpu.multiProcessorCount;
    if (p.active <= 0 || p.blocks <= 0 || p.blocks > p.active * p.gpu.multiProcessorCount)
        throw std::runtime_error("cooperative grid not resident");
    return p;
}

void launch(Args a, int first, int count, int blocks, cudaStream_t stream) {
    void *args[] = {&a, &first, &count};
    check(cudaLaunchCooperativeKernel(symbol(a.s), dim3(blocks), dim3(kThreads), args,
                                      kDynamic, stream), "cooperative range");
    check(cudaGetLastError(), "decoder launch");
}

// Independent streaming read calibration. A small, observable write per warp.
__global__ void stream_read(const float4 *in, float *out, size_t vectors) {
    float4 v = make_float4(0,0,0,0);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
         i += blockDim.x * gridDim.x) {
        float4 x = in[i];
        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
    }
    float s = warp_reduce((v.x + v.y) + (v.z + v.w));
    if (owner()) out[warp_id()] = s;
}
void read_probe(const float4 *in, float *out, size_t vectors, int blocks, cudaStream_t stream) {
    stream_read<<<blocks,kThreads,0,stream>>>(in,out,vectors);
    check(cudaGetLastError(), "read calibration");
}
} // namespace wmk
