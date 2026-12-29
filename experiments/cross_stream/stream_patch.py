"""Surgical overlay: keep the archived softmax, FFMA recurrence and tail intact."""

from pathlib import Path

HEADER = Path(__file__).with_name("stream.cuh")
DECL = "template<int W, int D, bool Cross>\n__device__ void attention("
INIT = "        const half *s = scores + (col / D) * length;"
TAKE = """            #pragma unroll 3
            for (int chunk = 0; chunk < 23; ++chunk) {
                uint4 r = reinterpret_cast<const uint4*>(v)[(chunk*8 + group)*W + col];"""
PREFETCH = """
        __shared__ uint4 queued[Cross && W == 1280 ? stream_v::Depth*kThreads : 1];
        if constexpr (Cross && W == 1280) {
            // The first copies can overlap the full local softmax. Existing
            // CTA barriers publish probabilities, not this private pipeline.
            #pragma unroll
            for (int i=0; i<stream_v::Depth; ++i)
                stream_v::issue(queued+i*kThreads+threadIdx.x, v, i, col);
        }"""
CONSUME = """            int slot = 0;
            // Keep a single copy of retire/refill: six-stage packed unrolls
            // 2, 3 and 4 used 84 registers versus 68 with this CUDA build.
            #pragma unroll 1
            for (int chunk = 0; chunk < 23; ++chunk) {
                uint4 r = stream_v::retire(queued+slot*kThreads+threadIdx.x, v, chunk, col);
                if (++slot == stream_v::Depth) slot = 0;"""


def apply(text, packed, depth, phase):
    if type(depth) is not int or depth not in (4, 6) or phase != 1:
        raise ValueError("unregistered schedule")
    if packed != ("probabilities<pack>" in text) or "#define WMK_V_STAGES" in text:
        raise ValueError("incorrect parent")
    for pattern in (DECL, INIT, TAKE):
        if text.count(pattern) != 1:
            raise ValueError("wrong or ambiguous schedule anchor")
    declare = f"#define WMK_V_STAGES {depth}\n" + HEADER.read_text() + "\n"
    return text.replace(DECL, declare + DECL).replace(INIT, INIT + PREFETCH).replace(TAKE, CONSUME)
