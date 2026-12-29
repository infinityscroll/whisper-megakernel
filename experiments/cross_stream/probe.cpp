// Synthetic p=32, first layer only, for Compute Sanitizer. Feed *trusted*,
// hash-verified cubins extracted from the extensions; never launch unknown code.
// All 1,500 V rows are one. Q,K=0; each cross-output row selects channel zero.
// The FP32 sum of 1,500 rounded half probabilities rounds to one. Everything
// else adds zero, so both the hidden and captured residual must be exactly one.
#include <cuda.h>
#include "../../csrc/decoder.h"
#include <cstdio>
#include <cstring>
#include <vector>

static_assert(WMK_THREADS == 256 && !WMK_CLOCKS && sizeof(half) == 2);

namespace {
void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char *error = nullptr;
    cuGetErrorName(result, &error);
    throw std::runtime_error(error ? error : "driver failure");
}

struct Buffers {
    std::vector<CUdeviceptr> owned;
    template<class T> T *zeros(size_t count) {
        CUdeviceptr addr;
        check(cuMemAlloc(&addr, sizeof(T)*count));
        owned.push_back(addr);
        check(cuMemsetD8(addr, 0, sizeof(T)*count));
        return reinterpret_cast<T*>(addr);
    }
    ~Buffers() { for (auto addr: owned) cuMemFree(addr); }
};

void run(CUdevice dev, const char *path) {
    CUmodule mod;
    CUfunction f;
    check(cuModuleLoad(&mod, path));
    check(cuModuleGetFunction(&f, mod, "_ZN3wmk17wmk_decoder_rangeILi1280ELi64EEEvNS_4ArgsEii"));
    int sms, active, sm;
    check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    check(cuFuncGetAttribute(&sm, CU_FUNC_ATTRIBUTE_BINARY_VERSION, f));
    check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, f, wmk::kThreads, 0));
    if (sms <= 0 || active < 3 || sm != 120) throw std::runtime_error("not resident SM120");
    constexpr int W = 1280, M = W*W, A = 1500, C = 448;
    Buffers b;
    wmk::Args a{};
    a.s = {32, W, 20, C, A, 51866};
    a.p = 32;
    a.token = b.zeros<int64_t>(1);
    a.embedding = b.zeros<float>(W); // token zero; materialize only the accessed data
    a.position = b.zeros<float>(C*W);
    a.affine = b.zeros<float>(6*W);
    a.weights = b.zeros<half>(14*M+10*W);
    a.cross = b.zeros<half>(2*A*W);
    a.self = b.zeros<half>(2*C*W);
    a.hidden = b.zeros<half>(W);
    a.capture = b.zeros<half>(W);
    a.scratch = b.zeros<half>(3*W+20*A);
    // No vocabulary projection: first+count is one, not a.s.layers.
    check(cuMemsetD16(reinterpret_cast<CUdeviceptr>(a.cross+A*W), 0x3c00, A*W));
    check(cuMemsetD2D16(reinterpret_cast<CUdeviceptr>(a.weights+5*M),2*W,0x3c00,1,W));
    int first=0, count=1;
    void *argv[]={&a,&first,&count};
    check(cuLaunchCooperativeKernel(f,3*sms,1,1,wmk::kThreads,1,1,0,nullptr,argv));
    check(cuCtxSynchronize());
    std::vector<unsigned short> values(W);
    for (auto ptr : {a.hidden, a.capture}) {
        check(cuMemcpyDtoH(values.data(), reinterpret_cast<CUdeviceptr>(ptr), 2*W));
        for (auto x: values) if (x != 0x3c00) throw std::runtime_error("wrong first residual");
    }
    check(cuModuleUnload(mod));
    std::printf("PASS range=[0,1) p=32 SMs=%d active=%d grid=%d hidden+capture=2560\n",sms,active,3*sms);
    std::fflush(stdout);
}
} // namespace

int main(int argc, char **argv) {
    if (argc<2) return 1;
    try {
        check(cuInit(0));
        int n, cooperative;
        check(cuDeviceGetCount(&n));
        if (n!=1) return 2;
        CUdevice device;
        CUcontext ctx;
        char name[256]{};
        check(cuDeviceGet(&device,0));
        check(cuDeviceGetName(name,sizeof name,device));
        check(cuDeviceGetAttribute(&cooperative,CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,device));
        if (!cooperative || std::strcmp(name,"NVIDIA RTX PRO 6000 Blackwell Server Edition")) return 3;
        check(cuDevicePrimaryCtxRetain(&ctx,device));
        check(cuCtxSetCurrent(ctx));
        for (int i=1;i<argc;++i) run(device,argv[i]);
        check(cuDevicePrimaryCtxRelease(device));
    } catch(const std::exception &e) {
        std::fprintf(stderr,"FAIL: %s\n",e.what());
        return 4;
    }
}
