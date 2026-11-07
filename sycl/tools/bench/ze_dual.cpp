// ze_dual.cpp - can two different command-queue ordinals stream host->device at the same time,
// and do their rates add up? (one engine at ~35 GB/s would be the ceiling; two engines could double it)
#include <level_zero/ze_api.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
template <class T> struct Buf { alignas(64) unsigned char b[1024];
    Buf(ze_structure_type_t st){ std::memset(b,0,sizeof b); *(int32_t*)b=(int32_t)st; }
    T* operator()(){ return reinterpret_cast<T*>(b); } };
static double now_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static ze_context_handle_t ctx; static ze_device_handle_t dev;
struct Eng { ze_command_queue_handle_t q=nullptr; ze_command_list_handle_t cl=nullptr; ze_fence_handle_t f=nullptr; };
static int mk(Eng& e,uint32_t ord){
    Buf<ze_command_queue_desc_t> qd(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC); qd()->ordinal=ord; qd()->index=0;
    if(zeCommandQueueCreate(ctx,dev,qd(),&e.q)!=ZE_RESULT_SUCCESS) return -1;
    Buf<ze_command_list_desc_t> ld(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC); ld()->commandQueueGroupOrdinal=ord;
    if(zeCommandListCreate(ctx,dev,ld(),&e.cl)!=ZE_RESULT_SUCCESS) return -1;
    Buf<ze_fence_desc_t> fd(ZE_STRUCTURE_TYPE_FENCE_DESC);
    if(zeFenceCreate(e.q,fd(),&e.f)!=ZE_RESULT_SUCCESS) return -1;
    return 0;
}
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    size_t mb=1024; int reps=5;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--mb"&&i+1<argc) mb=std::atoll(argv[++i]);
        else if(a=="--reps"&&i+1<argc) reps=std::atoi(argv[++i]); }
    if(zeInit(0)!=ZE_RESULT_SUCCESS) return 1;
    uint32_t nd=0; zeDriverGet(&nd,nullptr); std::vector<ze_driver_handle_t> drv(nd); zeDriverGet(&nd,drv.data());
    ze_driver_handle_t dr=nullptr;
    for(auto d:drv){ uint32_t nc=0; if(zeDeviceGet(d,&nc,nullptr)!=ZE_RESULT_SUCCESS||!nc) continue;
        std::vector<ze_device_handle_t> dv(nc); zeDeviceGet(d,&nc,dv.data());
        for(auto x:dv){ Buf<ze_device_properties_t> dp(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            if(zeDeviceGetProperties(x,dp())==ZE_RESULT_SUCCESS && dp()->type==ZE_DEVICE_TYPE_GPU){ dev=x; dr=d;
                std::printf("device: %s\n",dp()->name); break; } }
        if(dev) break; }
    if(!dev) return 1;
    Buf<ze_context_desc_t> cd(ZE_STRUCTURE_TYPE_CONTEXT_DESC); zeContextCreate(dr,cd(),&ctx);
    Buf<ze_device_mem_alloc_desc_t> dd(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
    void* d=nullptr; if(zeMemAllocDevice(ctx,dd(),mb<<20,4096,dev,&d)!=ZE_RESULT_SUCCESS){ std::printf("dev alloc failed\n"); return 1; }
    Buf<ze_host_mem_alloc_desc_t> hd(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
    void* h=nullptr; if(zeMemAllocHost(ctx,hd(),mb<<20,4096,&h)!=ZE_RESULT_SUCCESS){ std::printf("host alloc failed\n"); return 1; }
    std::memset(h,0x5a,mb<<20);
    Eng e[2]; int ords[2]={0,1}; int n=0;
    for(int i=0;i<2;++i) if(mk(e[i],(uint32_t)ords[i])==0) n++;
    if(n<2){ std::printf("need two ordinals, got %d\n",n); return 1; }
    const size_t half=((mb<<20)/2)&~4095ull;
    auto arm=[&](int i,size_t off,size_t len){
        zeCommandListReset(e[i].cl);
        zeCommandListAppendMemoryCopy(e[i].cl,(char*)d+off,(char*)h+off,len,nullptr,0,nullptr);
        zeCommandListClose(e[i].cl);
    };
    std::printf("\n%zu MiB, half per engine\n",mb);
    // single engine, whole buffer
    for(int i=0;i<2;++i){ size_t best_s=0; double bt=1e9;
        for(int r=0;r<reps;++r){ arm(i,0,mb<<20); zeFenceReset(e[i].f); double a=now_s();
            zeCommandQueueExecuteCommandLists(e[i].q,1,&e[i].cl,e[i].f); zeFenceHostSynchronize(e[i].f,uint64_t(-1));
            double t=now_s()-a; if(t<bt){bt=t; best_s=mb<<20;} }
        std::printf("  ordinal %d alone : %6.1f ms  %6.2f GB/s\n",i,bt*1e3,(double)best_s/1e9/bt); }
    // both engines at once
    { double best=1e9;
      for(int r=0;r<reps;++r){
        arm(0,0,half); arm(1,half,half);
        zeFenceReset(e[0].f); zeFenceReset(e[1].f); double a=now_s();
        zeCommandQueueExecuteCommandLists(e[0].q,1,&e[0].cl,e[0].f);
        zeCommandQueueExecuteCommandLists(e[1].q,1,&e[1].cl,e[1].f);
        zeFenceHostSynchronize(e[0].f,uint64_t(-1)); zeFenceHostSynchronize(e[1].f,uint64_t(-1));
        double t=now_s()-a; if(t<best) best=t; }
      std::printf("  ordinals 0+1    : %6.1f ms  %6.2f GB/s aggregate\n",best*1e3,(double)(half*2)/1e9/best); }
    return 0;
}
