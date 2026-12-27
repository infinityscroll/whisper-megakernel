// Diagnostic only. This separate process is never loaded in a timing/proof run.
// CUPTI and Nsight 2025.6 cannot both subscribe. Record a deterministic API
// sequence during the shared prefill only; include zero-size memset requests.
#include <cupti.h>
#include <atomic>
#include <cstring>

static CUpti_SubscriberHandle handle;
static std::atomic<bool> recording{false};
static std::atomic<unsigned> cursor{0};
static char pattern[32768];
static void CUPTIAPI observe(void*, CUpti_CallbackDomain, CUpti_CallbackId id, const void* input) {
    if (!recording.load()) return;
    const auto* cb=static_cast<const CUpti_CallbackData*>(input);
    if (cb->callbackSite!=CUPTI_API_ENTER) return;
    unsigned i=cursor.fetch_add(1);
    if (i>=sizeof(pattern)-1) return;
    switch (id) {
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000: pattern[i]='K'; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060: pattern[i]='X'; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020: pattern[i]='C'; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020: {
            auto* params=static_cast<const cudaMemsetAsync_v3020_params*>(cb->functionParams);
            pattern[i]=params->count==0?'0':'S'; break;
        }
        default: pattern[i]='?';
    }
}
extern "C" int subscribe() {
    auto rc=cuptiSubscribe(&handle,observe,nullptr);
    if(rc) return rc;
    const CUpti_CallbackId ids[]={CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,
        CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060,CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020,
        CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020};
    for (auto id:ids) if ((rc=cuptiEnableCallback(1,handle,CUPTI_CB_DOMAIN_RUNTIME_API,id))) return rc;
    return 0;
}
extern "C" void begin_recording(){ cursor.store(0); recording.store(true); }
extern "C" const char* finish_recording(){
    recording.store(false);
    if(cursor.load()>=sizeof(pattern)-1) return nullptr;
    pattern[cursor.load()]=0;
    return pattern;
}
