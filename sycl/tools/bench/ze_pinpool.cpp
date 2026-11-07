// ze_pinpool.cpp - the proposed fix, measured before touching the engine:
//   a pinned host pool (zeMemAllocHost) of N GB holding expert blobs, and the copy engine DMA'ing
//   random blobs straight out of it to VRAM. No CPU copy in the path at all.
#include <level_zero/ze_api.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
static double now_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
template <class T> struct Buf { alignas(64) unsigned char b[1024];
    Buf(ze_structure_type_t st){ std::memset(b,0,sizeof b); *(int32_t*)b=(int32_t)st; }
    T* operator()(){ return reinterpret_cast<T*>(b); } };
static long long memavail_kb(){ FILE*f=fopen("/proc/meminfo","r"); if(!f) return -1; char line[256]; long long out=-1;
    while(fgets(line,sizeof line,f)) if(!strncmp(line,"MemAvailable:",13)){ out=atoll(line+13); break; }
    fclose(f); return out; }
static long long vmlck_kb(){ FILE*f=fopen("/proc/self/status","r"); if(!f) return -1; char line[256]; long long out=-1;
    while(fgets(line,sizeof line,f)) if(!strncmp(line,"VmLck:",6)){ out=atoll(line+6); break; }
    fclose(f); return out; }
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    double gb=10.0; int rounds=5, inflight=16;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--gb"&&i+1<argc) gb=std::atof(argv[++i]);
        else if(a=="--rounds"&&i+1<argc) rounds=std::atoi(argv[++i]);
        else if(a=="--inflight"&&i+1<argc) inflight=std::atoi(argv[++i]); }
    const size_t BLOB=7740000ULL;                       /* one expert's three roles */
    const double need=gb*1e9/BLOB;
    const size_t nblob=(size_t)need;
    const size_t pool=nblob*BLOB;
    long long av0=memavail_kb();
    std::printf("requesting %.1f GB pinned (%zu blobs of %.1f MB) | MemAvailable before: %.1f GB\n",
                pool/1e9, nblob, BLOB/1e6, av0/1048576.0);
    if(av0 < 46000000LL){ std::printf("REFUSING: MemAvailable under 44 GB, not pinning anything\n"); return 1; }
    if(zeInit(0)!=ZE_RESULT_SUCCESS){ std::printf("zeInit failed\n"); return 1; }
    uint32_t nd=0; zeDriverGet(&nd,nullptr); std::vector<ze_driver_handle_t> drv(nd); zeDriverGet(&nd,drv.data());
    ze_device_handle_t dev=nullptr; ze_driver_handle_t dr=nullptr;
    for(auto d:drv){ uint32_t nc=0; if(zeDeviceGet(d,&nc,nullptr)!=ZE_RESULT_SUCCESS||!nc) continue;
        std::vector<ze_device_handle_t> dv(nc); zeDeviceGet(d,&nc,dv.data());
        for(auto x:dv){ Buf<ze_device_properties_t> dp(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            if(zeDeviceGetProperties(x,dp())==ZE_RESULT_SUCCESS && dp()->type==ZE_DEVICE_TYPE_GPU){ dev=x; dr=d; break; } }
        if(dev) break; }
    if(!dev){ std::printf("no GPU\n"); return 1; }
    ze_context_handle_t ctx; Buf<ze_context_desc_t> cd(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
    if(zeContextCreate(dr,cd(),&ctx)!=ZE_RESULT_SUCCESS){ std::printf("context failed\n"); return 1; }
    /* 1. the pinned pool */
    double t0=now_s();
    Buf<ze_host_mem_alloc_desc_t> hd(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
    void* hp=nullptr; ze_result_t rr=zeMemAllocHost(ctx,hd(),pool,4096,&hp);
    double talloc=now_s()-t0;
    if(rr!=ZE_RESULT_SUCCESS){ std::printf("zeMemAllocHost(%.1f GB) FAILED 0x%x\n",pool/1e9,rr); return 2; }
    t0=now_s(); std::memset(hp,0x5a,pool); double tfill=now_s()-t0;   /* fault it all in */
    long long av1=memavail_kb();
    std::printf("pinned pool OK: alloc %.2fs, first-touch %.2fs (%.1f GB/s) | VmLck %.2f GB | MemAvailable now %.1f GB (delta %.1f)\n",
                talloc,tfill,pool/1e9/tfill,vmlck_kb()/1048576.0,av1/1048576.0,(av0-av1)/1048576.0);
    /* 2. DMA random blobs from the pool to VRAM, `inflight` queues deep */
    ze_command_queue_handle_t q[32]; ze_command_list_handle_t cl[32]; ze_fence_handle_t fn[32];
    int ORD=-1;
    for(int cand=1; cand>=0 && ORD<0; --cand){          /* pick one ordinal the driver accepts, use it throughout */
        Buf<ze_command_queue_desc_t> qd(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC); qd()->ordinal=(uint32_t)cand; qd()->index=0;
        ze_command_queue_handle_t probe=nullptr;
        if(zeCommandQueueCreate(ctx,dev,qd(),&probe)==ZE_RESULT_SUCCESS){ zeCommandQueueDestroy(probe); ORD=cand; }
    }
    if(ORD<0){ std::printf("no usable queue ordinal\n"); return 3; }
    std::printf("using queue group ordinal %d, %d queues in flight\n",ORD,inflight);
    for(int i=0;i<inflight;++i){
        Buf<ze_command_queue_desc_t> qd(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC); qd()->ordinal=(uint32_t)ORD; qd()->index=0;
        if(zeCommandQueueCreate(ctx,dev,qd(),&q[i])!=ZE_RESULT_SUCCESS){ std::printf("queue %d failed\n",i); return 3; }
        Buf<ze_command_list_desc_t> ld(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC); ld()->commandQueueGroupOrdinal=(uint32_t)ORD;
        if(zeCommandListCreate(ctx,dev,ld(),&cl[i])!=ZE_RESULT_SUCCESS){ std::printf("list %d failed\n",i); return 3; }
        Buf<ze_fence_desc_t> fd(ZE_STRUCTURE_TYPE_FENCE_DESC); zeFenceCreate(q[i],fd(),&fn[i]);
    }
    Buf<ze_device_mem_alloc_desc_t> dd(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
    void* dv=nullptr;
    const size_t devbytes=inflight*BLOB;
    if(zeMemAllocDevice(ctx,dd(),devbytes,4096,dev,&dv)!=ZE_RESULT_SUCCESS){ std::printf("VRAM alloc %.0f MB failed\n",devbytes/1e6); return 3; }
    std::vector<size_t> order(nblob); for(size_t i=0;i<nblob;++i) order[i]=i;
    std::srand(12345);
    std::vector<double> rates;
    for(int r=0;r<rounds;++r){
        std::random_shuffle(order.begin(),order.end());
        for(int i=0;i<inflight;++i){
            zeCommandListReset(cl[i]);
            size_t b=order[(size_t)((r*inflight+i)%nblob)];
            zeCommandListAppendMemoryCopy(cl[i],(char*)dv+(size_t)i*BLOB,(char*)hp+b*BLOB,BLOB,nullptr,0,nullptr);
            zeCommandListClose(cl[i]);
        }
        double a=now_s();
        for(int i=0;i<inflight;++i){ zeFenceReset(fn[i]); zeCommandQueueExecuteCommandLists(q[i],1,&cl[i],fn[i]); }
        for(int i=0;i<inflight;++i) zeFenceHostSynchronize(fn[i],uint64_t(-1));
        double dt=now_s()-a;
        rates.push_back(devbytes/1e9/dt);
    }
    std::sort(rates.begin(),rates.end());
    std::printf("DMA random blobs pinned->VRAM: %zu blobs/%d queues, median %.2f GB/s (min %.2f, max %.2f)\n",
                (size_t)inflight, inflight, rates[rates.size()/2], rates.front(), rates.back());
    std::printf("=> a token's expert traffic of 1.08 GB would take %.1f ms at this rate\n", 1.08*1000/rates[rates.size()/2]);
    std::printf("MemAvailable after: %.1f GB | VmLck %.2f GB\n", memavail_kb()/1048576.0, vmlck_kb()/1048576.0);
    return 0;
}
