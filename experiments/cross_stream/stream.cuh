// Inserted only in a hash-checked development copy of csrc/decoder.cu.
// Each 16-byte slot has a single owner: the issuing AND consuming thread.
// Inputs are immutable for the entire cached step. Unlike the probability
// array, this storage is never a communication channel between threads.
namespace stream_v {
constexpr int Depth = WMK_V_STAGES;
constexpr int Chunks = 1472/64;
static_assert(Depth == 4 || Depth == 6);
static_assert(WMK_THREADS == 256 && WMK_TILE == 32 && WMK_VALUES8 &&
              WMK_FUSED_PROBS && !WMK_SPLIT_V && WMK_GRID_FACTOR == 3);

__device__ __forceinline__ unsigned addr(uint4 *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void issue(uint4 *slot, const half *v, int chunk, int col) {
    const int index = (chunk * 8 + int(threadIdx.x/32)) * 1280 + col;
    const uint4 *source = reinterpret_cast<const uint4*>(v) + index;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n\t"
                 "cp.async.commit_group;" :: "r"(addr(slot)), "l"(source) : "memory");
}

__device__ __forceinline__ uint4 retire(uint4 *slot, const half *v, int chunk, int col) {
    // In steady state the oldest unread chunk is followed by exactly
    // Depth-1 committed groups, so wait_group makes this slot visible.
    // At tail entry don't rely on empty groups counting toward wait_group.
    if (chunk < Chunks - Depth) {
        asm volatile("cp.async.wait_group %0;" :: "n"(Depth-1) : "memory");
    } else if (chunk == Chunks - Depth) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    uint4 r;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr(slot)) : "memory");
    // The load has consumed these bytes. Refill only the slot just read.
    if (chunk + Depth < Chunks) issue(slot, v, chunk + Depth, col);
    return r;
}
} // namespace stream_v
