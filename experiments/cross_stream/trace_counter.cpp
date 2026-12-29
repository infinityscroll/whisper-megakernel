// Untimed CUPTI observer for one process. Never linked into a decoder.
#include <cupti.h>
#include <dlfcn.h>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "../../csrc/decoder.h"

namespace {
// The only records omitted inside a drain are successful bookkeeping APIs.
enum Kind { Coop=1, Regular, Kernel, Range, Copy, Set, BadApi, Unknown };
struct Event {
    uint64_t kind, correlation, start, end, thread, cbid, device, context, stream,
             graph, node, device_launch, launch_type, decoder, grid, block, simple, first, span;
};
constexpr char symbol[] = "_ZN3wmk17wmk_decoder_rangeILi1280ELi64EEEvNS_4ArgsEii";
constexpr auto coop = CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000;
static_assert(CUPTI_ACTIVITY_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE == 1 && CUPTI_ACTIVITY_LAUNCH_TYPE_REGULAR == 0);
std::array<Event, 256> events;
size_t count, dropped;
int error;
std::mutex lock;
CUpti_SubscriberHandle handle;
const char *image;  // non-null only while collecting; kept alive by Python
cudaStream_t target;

void append(Event e) {
    if (count == events.size()) error = -1;
    else events[count++] = e;
}

// Inspect the real call arguments before the binding's stack goes away. The
// whitelisted decoder DSO uses this API only for (Args, int first, int count).
void CUPTIAPI enter(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *data) {
    auto *cb = static_cast<const CUpti_CallbackData *>(data);
    if (cb->callbackSite != CUPTI_API_ENTER) return;
    std::lock_guard<std::mutex> guard(lock);
    if (!image) return;
    auto *p = static_cast<const cudaLaunchCooperativeKernel_v9000_params *>(cb->functionParams);
    Dl_info info{};
    if (!p || !dladdr(p->func, &info) || !info.dli_fname || std::strcmp(info.dli_fname, image) ||
        p->stream != target || !p->args || !p->args[0] || !p->args[1] || !p->args[2]) {
        error = -2; return;
    }
    const auto &a = *static_cast<const wmk::Args *>(p->args[0]);
    if (a.s.layers!=32 || a.s.width!=1280 || a.s.heads!=20 || a.s.capacity!=448 ||
        a.s.audio!=1500 || a.s.vocab!=51866 || a.p!=32 || a.capture) { error = -3; return; }
    Event e{};
    e.kind = Range; e.correlation = cb->correlationId;
    e.first = *static_cast<const int *>(p->args[1]);
    e.span = *static_cast<const int *>(p->args[2]);
    append(e);
}

void CUPTIAPI allocate(uint8_t **buffer, size_t *bytes, size_t *limit) {
    *bytes = 4 << 20; *limit = 0;
    *buffer = static_cast<uint8_t *>(std::malloc(*bytes));
    if (!*buffer) std::abort();
}

int classify(const CUpti_ActivityAPI &a) {
    if (a.returnValue) return BadApi;
    switch (a.cbid) {
    case coop: return Coop;
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
    case CUPTI_RUNTIME_TRACE_CBID___cudaLaunchKernel_v13000:
    case CUPTI_RUNTIME_TRACE_CBID___cudaLaunchKernel_ptsz_v13000: return Regular;
    case CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaSetDevice_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaGetLastError_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaPeekAtLastError_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaGetDeviceCount_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetAttribute_v5000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaGetDeviceProperties_v12000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaFuncGetAttributes_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyMaxActiveBlocksPerMultiprocessor_v6050:
    case CUPTI_RUNTIME_TRACE_CBID_cudaStreamIsCapturing_v10000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_v2_v11030:
    case CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_v12030:
    case CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020: return 0;
    default: return BadApi;  // including cudaGraphLaunch or a zero-byte copy
    }
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *item = nullptr;
    while (image && valid) {
        auto rc = cuptiActivityGetNextRecord(buf, valid, &item);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (rc != CUPTI_SUCCESS) { error = -4; break; }
        Event e{};
        if (item->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            auto *a = reinterpret_cast<CUpti_ActivityAPI *>(item);
            e.kind = classify(*a);
            if (!e.kind) continue;
            e.correlation = a->correlationId; e.start = a->start; e.end = a->end;
            e.thread = a->threadId; e.cbid = a->cbid;
        } else if (item->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || item->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            auto *k = reinterpret_cast<CUpti_ActivityKernel11 *>(item);
            e.kind = Kernel; e.correlation = k->correlationId; e.start = k->start; e.end = k->end;
            e.device = k->deviceId; e.context = k->contextId; e.stream = k->streamId;
            e.graph = k->graphId; e.node = k->graphNodeId; e.device_launch = k->isDeviceLaunched;
            e.launch_type = k->launchType;
            e.decoder = !k->name ? 2 : !std::strcmp(k->name, symbol);
            e.grid = k->gridX; e.block = k->blockX;
            e.simple = k->gridY==1 && k->gridZ==1 && k->blockY==1 && k->blockZ==1 && !k->dynamicSharedMemory;
        } else if (item->kind == CUPTI_ACTIVITY_KIND_MEMCPY || item->kind == CUPTI_ACTIVITY_KIND_MEMCPY2) e.kind = Copy;
        else if (item->kind == CUPTI_ACTIVITY_KIND_MEMSET) e.kind = Set;
        else e.kind = Unknown;
        append(e);
    }
    size_t lost = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, stream, &lost)) error = -5;
    dropped += lost;
    std::free(buf);
}
} // namespace

extern "C" int initialize(size_t event_size, uint32_t *version) {
    if (event_size != sizeof(Event)) return -6;
    auto rc = cuptiGetVersion(version);
    if (rc) return rc;
    if (*version / 100 != CUPTI_API_VERSION / 100) return -7;
    if ((rc = cuptiSubscribe(&handle, enter, nullptr))) return rc;
    if ((rc = cuptiEnableCallback(1, handle, CUPTI_CB_DOMAIN_RUNTIME_API, coop))) return rc;
    if ((rc = cuptiActivityRegisterCallbacks(allocate, complete))) return rc;
    for (auto kind : {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_RUNTIME,
                      CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMCPY2, CUPTI_ACTIVITY_KIND_MEMSET})
        if ((rc = cuptiActivityEnable(kind))) return rc;
    return 0;
}

// Caller synchronizes the whole device before BOTH boundaries. Force delivery
// even of incomplete buffers; invalid launch/kernel timestamps fail the check.
extern "C" int begin_step(const char *path, cudaStream_t stream, uint32_t *stream_id) {
    if (auto rc = cuptiGetStreamIdEx(nullptr, stream, 0, stream_id)) return rc;
    if (auto rc = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED)) return rc;
    std::lock_guard<std::mutex> guard(lock);
    if (image || !path || !stream || dropped || error) return error ? error : -8;
    count = 0; target = stream; image = path;
    return 0;
}

extern "C" int end_step(Event *dst, size_t capacity, size_t *n, size_t *drops) {
    if (auto rc = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED)) return rc;
    std::lock_guard<std::mutex> guard(lock);
    if (!image || count > capacity || error) return error ? error : -9;
    image = nullptr;
    size_t lost = 0;
    if (auto rc = cuptiActivityGetNumDroppedRecords(nullptr, 0, &lost)) return rc;
    *n = count; *drops = dropped + lost;
    std::memcpy(dst, events.data(), count*sizeof(Event));
    return 0;
}
