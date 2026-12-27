#include "decoder.h"
#include <nvtx3/nvToolsExt.h>
#include <pybind11/pybind11.h>
#include <array>
#include <cstdio>

namespace py = pybind11;
namespace wmk {
using namespace pybind11::literals;

// pybind only uses Tensor metadata. Neither .item() nor a DLPack stream handoff
// is involved. Keep the GIL while inspecting metadata and submitting ranges.
struct Inputs {
    const py::object &torch;
    int device;
    std::array<std::pair<uintptr_t, uintptr_t>, 13> spans{};
    int used = 0;

    template<class T>
    T *tensor(py::handle v, const char *name, const char *dtype,
              std::initializer_list<int64_t> sizes, size_t align = sizeof(T)) {
        auto fail = [&]() { throw py::value_error(std::string("invalid device, shape, dtype, "
                                      "layout, alignment or storage overlap: ") + name); };
        if (!py::isinstance(v, torch.attr("Tensor")) || !v.attr("is_cuda").cast<bool>() ||
            v.attr("get_device")().cast<int>() != device || !v.attr("dtype").is(torch.attr(dtype)) ||
            !v.attr("is_contiguous")().cast<bool>() || v.attr("requires_grad").cast<bool>() ||
            v.attr("is_neg")().cast<bool>()) fail();
        auto size = v.attr("shape").cast<py::tuple>();
        auto stride = v.attr("stride")().cast<py::tuple>();
        if (size.size() != sizes.size()) fail();
        int64_t n = 1;
        for (int j = int(sizes.size())-1; j >= 0; --j) {
            if (size[j].cast<int64_t>() != sizes.begin()[j] || stride[j].cast<int64_t>() != n) fail();
            n *= sizes.begin()[j];
        }
        uintptr_t ptr = v.attr("data_ptr")().cast<uintptr_t>();
        uintptr_t end = ptr + n * sizeof(T);
        if (!ptr || ptr % align || end <= ptr || used == int(spans.size())) fail();
        for (int i=0; i<used; ++i)
            if (ptr < spans[i].second && spans[i].first < end) fail();
        spans[used++] = {ptr, end};
        return reinterpret_cast<T*>(ptr);
    }
};

class Plan {
    Shape s;
    Limits p;
    py::object torch;

    cudaStream_t current() const {
        int d;
        check(cudaGetDevice(&d), "device on entry");
        if (d != p.device) throw py::value_error("plan belongs to another CUDA device");
        auto stream = torch.attr("cuda").attr("current_stream")();
        return reinterpret_cast<cudaStream_t>(stream.attr("cuda_stream").cast<uintptr_t>());
    }
public:
    Plan(int layers, int width, int heads, int capacity, int audio, int vocab)
        : s{layers,width,heads,capacity,audio,vocab}, torch(py::module_::import("torch")) {
        bool production = width == 1280 && layers == 32 && heads == 20 && capacity == 448 &&
                          audio == 1500 && vocab == 51866;
        bool fixture = width == 64 && (heads == 4 || heads == 1) && layers > 0 && layers <= 32 &&
                       capacity >= 5 && capacity <= 448 && audio > 0 && audio <= 1500 &&
                       vocab >= 2 && vocab <= 51866;
        if (!production && !fixture) throw py::value_error("unsupported decoder shape");
        p = inspect(s); // block size, function and dynamic memory immutable for this plan
    }
    py::dict attributes() const {
        auto &g = p.gpu;
        auto &k = p.kernel;
        return py::dict("name"_a=std::string(g.name), "total_memory_bytes"_a=g.totalGlobalMem, "sm_count"_a=g.multiProcessorCount,
            "compute_capability"_a=py::make_tuple(g.major,g.minor), "l2_bytes"_a=g.l2CacheSize,
            "warp_size"_a=g.warpSize, "registers_per_sm"_a=g.regsPerMultiprocessor,
            "registers_per_block"_a=g.regsPerBlock, "shared_bytes_per_sm"_a=g.sharedMemPerMultiprocessor,
            "shared_bytes_per_block"_a=g.sharedMemPerBlock, "shared_optin_bytes"_a=g.sharedMemPerBlockOptin,
            "cooperative"_a=bool(g.cooperativeLaunch), "threads"_a=kThreads, "value_tile"_a=WMK_TILE, "load_bits"_a=(WMK_STRIPES && s.width==1280 ? 128 : WMK_BITS), "grid"_a=p.blocks,
#if WMK_BALANCE_UP
            "trial_balance_up"_a=true,
#endif
            "keys4"_a=bool(WMK_KEYS4), "norm_early"_a=bool(WMK_NORM_EARLY), "local_self"_a=bool(WMK_LOCAL_SELF),
            "paired_down"_a=bool(WMK_PAIR_DOWN), "striped_input"_a=bool(WMK_VECTOR_X), "split_v"_a=bool(WMK_SPLIT_V),
            "fused_probabilities"_a=bool(WMK_FUSED_PROBS), "down_lookahead"_a=bool(WMK_DOWN_LOOKAHEAD),
            "values8"_a=bool(WMK_VALUES8), "grid_factor"_a=WMK_GRID_FACTOR,
            "key_tile"_a=bool(WMK_KEY_TILE), "no_allocate"_a=bool(WMK_NO_ALLOC), "prefetch"_a=bool(WMK_HINT),
            "local_norm"_a=bool(WMK_LOCAL_NORM), "striped"_a=bool(WMK_STRIPES),
            "unroll"_a=WMK_UNROLL, "v_unroll"_a=WMK_V_UNROLL, "clock_probe"_a=bool(WMK_CLOCKS),
            "active_per_sm"_a=p.active, "dynamic_shared_bytes"_a=kDynamic,
            "kernel_max_threads"_a=k.maxThreadsPerBlock, "registers_per_thread"_a=k.numRegs,
            "kernel_shared_bytes"_a=k.sharedSizeBytes, "kernel_local_bytes"_a=k.localSizeBytes,
            "kernel_const_bytes"_a=k.constSizeBytes, "kernel_max_dynamic_bytes"_a=k.maxDynamicSharedSizeBytes,
            "binary_version"_a=k.binaryVersion, "ptx_version"_a=k.ptxVersion);
    }
    void step(py::tuple params, py::handle self, py::handle cross, py::handle hidden,
              py::handle scratch, py::handle token, py::handle logits, py::handle capture,
              int pos, int first, int count, bool layerwise, bool trace) const {
        if (pos < 4 || pos >= s.capacity || first < 0 || count <= 0 || count > s.layers ||
            first > s.layers - count || params.size() != 5+WMK_CLOCKS ||
            (layerwise && (first != 0 || count != s.layers))) throw py::value_error("invalid range or position");
        cudaStream_t stream = current();
        Inputs in{torch,p.device};
        int w = s.width, l = s.layers, n = s.vocab;
        Args a{};
        a.s = s; a.p = pos;
        a.embedding = in.tensor<float>(params[0], "embedding", "float32", {n,w});
        a.position = in.tensor<float>(params[1], "position", "float32", {s.capacity,w});
        a.affine = in.tensor<float>(params[2], "affine", "float32", {6*l+2,w});
        const size_t alignment = WMK_STRIPES && w == 1280 ? 16 : 4;
        a.weights = in.tensor<half>(params[3], "weights", "float16", {l,14*w*w+10*w}, alignment);
        a.tied = in.tensor<half>(params[4], "tied", "float16", {n,w}, alignment);
#if WMK_CLOCKS
        a.cycles = in.tensor<int64_t>(params[5], "cycles", "int64", {l*15+4});
#endif
        a.self = in.tensor<half>(self, "self KV", "float16", {l,2,s.capacity,w});
        a.cross = in.tensor<half>(cross, "cross KV", "float16", {l,2,s.audio,w}, WMK_VALUES8 && w==1280 ? 16 : 2);
        a.hidden = in.tensor<half>(hidden, "hidden", "float16", {w}, 4);
        a.scratch = in.tensor<half>(scratch, "workspace", "float16",
            {3*w + std::max(4*w, s.heads * std::max(s.capacity,s.audio))}, (WMK_VECTOR_X || WMK_PAIR_DOWN) && w==1280 ? 16 : 4);
        a.token = in.tensor<int64_t>(token, "token", "int64", {1});
        a.logits = in.tensor<float>(logits, "logits", "float32", {n});
        if (!capture.is_none()) a.capture = in.tensor<half>(capture, "capture", "float16", {l,w});
        const int span = layerwise ? 1 : count;
        for (int i = first; i < first + count; i += span) {
            char label[48];
            if (trace) {
                std::snprintf(label, sizeof(label), "layer_range:%d:%d", i, span);
                nvtxRangePushA(label);
            }
            try { launch(a, i, span, p.blocks, stream); }
            catch (...) { if (trace) nvtxRangePop(); throw; }
            if (trace) nvtxRangePop();
        }
    }
    void probe(py::handle src, py::handle dst) const {
        auto stream = current();
        Inputs in{torch,p.device};
        constexpr int n = 1<<28; // 1 GiB, far larger than L2
        float *x = in.tensor<float>(src, "probe source", "float32", {n}, 16);
        int blocks = 16 * p.blocks;
        float *y = in.tensor<float>(dst, "probe destination", "float32", {blocks*kThreads/32});
        read_probe(reinterpret_cast<float4*>(x), y, n / 4, blocks, stream);
    }
};
} // namespace wmk

PYBIND11_MODULE(_wmk, m) {
    py::class_<wmk::Plan>(m, "Plan", py::module_local())
        .def(py::init<int,int,int,int,int,int>())
        .def("attributes", &wmk::Plan::attributes)
        .def("step", &wmk::Plan::step)
        .def("probe", &wmk::Plan::probe);
}
