// ze_memtest.cpp - H2D/D2H per Level Zero host-allocation type and queue group.
// Every driver-facing struct is passed as a 1 KiB zeroed buffer (L0 appends fields between versions; a
// header-sized struct is too small and the driver's writes smash the stack).
#include <level_zero/ze_api.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
static double now_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
template <class T> struct Buf {
    alignas(64) unsigned char b[1024];
    Buf(ze_structure_type_t st){ std::memset(b,0,sizeof b); *(int32_t*)b = (int32_t)st; }
    T* operator()(){ return reinterpret_cast<T*>(b); }
};
static size_t GB_bytes = 256u<<20;
static ze_context_handle_t ctx; static ze_device_handle_t dev; static ze_driver_handle_t g_drv;
static ze_command_queue_handle_t q; static ze_command_list_handle_t cl; static ze_fence_handle_t fen;

static int setup(uint32_t ordinal){
    Buf<ze_command_queue_desc_t> qd(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC); qd()->ordinal=ordinal; qd()->index=0;
    if(zeCommandQueueCreate(ctx,dev,qd(),&q)!=ZE_RESULT_SUCCESS) return -1;
    Buf<ze_command_list_desc_t> ld(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC); ld()->commandQueueGroupOrdinal=ordinal;
    if(zeCommandListCreate(ctx,dev,ld(),&cl)!=ZE_RESULT_SUCCESS) return -1;
    Buf<ze_fence_desc_t> fd(ZE_STRUCTURE_TYPE_FENCE_DESC);
    if(zeFenceCreate(q,fd(),&fen)!=ZE_RESULT_SUCCESS) return -1;
    return 0;
}
static void teardown(){ zeFenceDestroy(fen); zeCommandListDestroy(cl); zeCommandQueueDestroy(q); }

static double timed(void* dst, void* src, int reps){
    if(zeCommandListReset(cl)!=ZE_RESULT_SUCCESS) return -1;
    if(zeCommandListAppendMemoryCopy(cl,dst,src,GB_bytes,nullptr,0,nullptr)!=ZE_RESULT_SUCCESS) return -1;
    if(zeCommandListClose(cl)!=ZE_RESULT_SUCCESS) return -1;
    std::vector<double> t;
    for(int i=0;i<reps;++i){
        zeFenceReset(fen);
        double a=now_s();
        if(zeCommandQueueExecuteCommandLists(q,1,&cl,fen)!=ZE_RESULT_SUCCESS) return -1;
        if(zeFenceHostSynchronize(fen,uint64_t(-1))!=ZE_RESULT_SUCCESS) return -1;
        t.push_back(now_s()-a);
    }
    std::sort(t.begin(),t.end());
    return t[t.size()/2];
}
struct V { const char* n; uint32_t f; };
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    size_t mb=256; int reps=5;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--mb"&&i+1<argc) mb=std::atoll(argv[++i]);
        else if(a=="--reps"&&i+1<argc) reps=std::atoi(argv[++i]); }
    GB_bytes=mb<<20;
    if(zeInit(0)!=ZE_RESULT_SUCCESS){ std::printf("zeInit failed\n"); return 1; }
    uint32_t nd=0; zeDriverGet(&nd,nullptr);
    std::vector<ze_driver_handle_t> drv(nd); zeDriverGet(&nd,drv.data());
    bool found=false;
    for(auto d:drv){
        uint32_t nc=0; if(zeDeviceGet(d,&nc,nullptr)!=ZE_RESULT_SUCCESS||!nc) continue;
        std::vector<ze_device_handle_t> dv(nc); zeDeviceGet(d,&nc,dv.data());
        for(auto x:dv){
            Buf<ze_device_properties_t> dp(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            if(zeDeviceGetProperties(x,dp())!=ZE_RESULT_SUCCESS) continue;
            if(dp()->type==ZE_DEVICE_TYPE_GPU && !found){ dev=x; g_drv=d; found=true;
                std::printf("device: %s (vendor 0x%x device 0x%x)\n",dp()->name,dp()->vendorId,dp()->deviceId); }
        }
    }
    if(!found){ std::printf("no GPU device found\n"); return 1; }
    Buf<ze_context_desc_t> cd(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
    if(zeContextCreate(g_drv,cd(),&ctx)!=ZE_RESULT_SUCCESS){ std::printf("context failed\n"); return 1; }
    Buf<ze_device_mem_alloc_desc_t> dd(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC); dd()->ordinal=0;
    void* dptr=nullptr;
    if(zeMemAllocDevice(ctx,dd(),GB_bytes,4096,dev,&dptr)!=ZE_RESULT_SUCCESS){ std::printf("device alloc %zu MiB failed\n",mb); return 1; }
    V vs[]={ {"default(0)",0},
             {"BIAS_CACHED",ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED},
             {"BIAS_UNCACHED",ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED},
             {"WRITE_COMBINED",ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED},
             {"WC|MEM_READ_ONLY",ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED|ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY} };
    for(int ord=0;ord<6;++ord){
        if(setup((uint32_t)ord)!=0){ std::printf("queue setup at ordinal %d failed\n",ord); continue; }
        std::printf("\n== queue ordinal %d ==\n",ord);
        for(auto&v:vs){
            Buf<ze_host_mem_alloc_desc_t> hd(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC); hd()->flags=v.f;
            void* h=nullptr; ze_result_t rr=zeMemAllocHost(ctx,hd(),GB_bytes,4096,&h);
            if(rr!=ZE_RESULT_SUCCESS){ std::printf("  %-18s alloc failed 0x%x\n",v.n,rr); continue; }
            double t0=now_s(); std::memset(h,0x5a,GB_bytes); double tw=now_s()-t0;
            double d2h=timed(h,dptr,reps), h2d=timed(dptr,h,reps);
            std::printf("  %-18s cpu-write %5.1f | H2D %5.1f | D2H %5.1f GB/s\n",v.n,
                (double)GB_bytes/1e9/tw, h2d>0?(double)GB_bytes/1e9/h2d:0.0, d2h>0?(double)GB_bytes/1e9/d2h:0.0);
            zeMemFree(ctx,h);
        }
        teardown();
    }
    zeMemFree(ctx,dptr); zeContextDestroy(ctx);
    return 0;
}
