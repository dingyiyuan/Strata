// ze_bw_compress.cpp - is VRAM compression real? measure effective device->device bandwidth for
// incompressible (random) vs compressible (zeros) contents, with and without the compression hint.
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <ctime>
#include <algorithm>
static double now_s(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}
template <class T> struct Buf { alignas(64) unsigned char b[2048];
    Buf(ze_structure_type_t st){ std::memset(b,0,sizeof b); *(int32_t*)b=(int32_t)st; }
    T* operator()(){ return reinterpret_cast<T*>(b); } };
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    size_t mb=256; int reps=5;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--mb"&&i+1<argc) mb=(size_t)std::atoll(argv[++i]);
        else if(a=="--reps"&&i+1<argc) reps=std::atoi(argv[++i]); }
    const size_t bytes=mb<<20;
    if(zeInit(0)!=ZE_RESULT_SUCCESS) return 1;
    uint32_t nd=0; zeDriverGet(&nd,nullptr); std::vector<ze_driver_handle_t> drv(nd); zeDriverGet(&nd,drv.data());
    ze_device_handle_t dev=nullptr; ze_driver_handle_t dr=nullptr;
    for(auto d:drv){ uint32_t nc=0; if(zeDeviceGet(d,&nc,nullptr)!=ZE_RESULT_SUCCESS||!nc) continue;
        std::vector<ze_device_handle_t> dv(nc); zeDeviceGet(d,&nc,dv.data());
        for(auto x:dv){ Buf<ze_device_properties_t> dp(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            if(zeDeviceGetProperties(x,dp())==ZE_RESULT_SUCCESS && dp()->type==ZE_DEVICE_TYPE_GPU){ dev=x; dr=d; break; } }
        if(dev) break; }
    if(!dev){ std::printf("no GPU\n"); return 1; }
    ze_context_handle_t ctx; Buf<ze_context_desc_t> cd(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
    if(zeContextCreate(dr,cd(),&ctx)!=ZE_RESULT_SUCCESS) return 1;
    // pinned sources: one random, one all-zero
    ze_host_mem_alloc_desc_t hd{}; hd.stype=ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* h_rand=nullptr; void* h_zero=nullptr;
    if(zeMemAllocHost(ctx,&hd,bytes,4096,&h_rand)!=ZE_RESULT_SUCCESS||
       zeMemAllocHost(ctx,&hd,bytes,4096,&h_zero)!=ZE_RESULT_SUCCESS){ std::printf("host alloc failed\n"); return 1; }
    std::srand(12345); for(size_t i=0;i<bytes;++i) ((unsigned char*)h_rand)[i]=(unsigned char)(std::rand()&0xff);
    std::memset(h_zero,0,bytes);
    void* h_expert=nullptr;
    size_t blob_len=0;
    { std::FILE* f=std::fopen("/data/models/dsv41-uncensored-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf","rb");
      if(f && zeMemAllocHost(ctx,&hd,bytes,4096,&h_expert)==ZE_RESULT_SUCCESS){
          const size_t BL=3*2580480; blob_len=BL;
          std::vector<unsigned char> b(BL); std::fseek(f,6291200,SEEK_SET);
          if(std::fread(b.data(),1,BL,f)==BL){
              for(size_t off=0; off<bytes; off+=BL){ size_t n=(bytes-off<BL)?(bytes-off):BL; std::memcpy((unsigned char*)h_expert+off,b.data(),n); }
              std::printf("third pattern: real expert blob %zu bytes repeated\n", BL);
          } else { blob_len=0; std::printf("expert blob read failed\n"); }
          std::fclose(f);
      } }
    ze_command_queue_desc_t qd{}; qd.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC; qd.ordinal=1; qd.index=0;
    ze_command_queue_handle_t q=nullptr;
    if(zeCommandQueueCreate(ctx,dev,&qd,&q)!=ZE_RESULT_SUCCESS){ qd.ordinal=0; zeCommandQueueCreate(ctx,dev,&qd,&q); }
    ze_command_list_desc_t ld{}; ld.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC; ld.commandQueueGroupOrdinal=qd.ordinal;
    ze_command_list_handle_t cl=nullptr; zeCommandListCreate(ctx,dev,&ld,&cl);
    ze_fence_desc_t fd{}; fd.stype=ZE_STRUCTURE_TYPE_FENCE_DESC; ze_fence_handle_t fen=nullptr; zeFenceCreate(q,&fd,&fen);
    auto run=[&]{ zeCommandListClose(cl); zeFenceReset(fen);
        double a=now_s(); zeCommandQueueExecuteCommandLists(q,1,&cl,fen); zeFenceHostSynchronize(fen,uint64_t(-1));
        return now_s()-a; };
    std::printf("buffer %zu MiB per side, %d reps, d2d copy (read+write)\n", mb, reps);
    for(int hinted=0; hinted<2; ++hinted){
        ze_memory_compression_hints_ext_desc_t hint{};
        hint.stype=ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
        hint.flags=ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED;
        Buf<ze_device_mem_alloc_desc_t> dd(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
        if(hinted) dd()->pNext=&hint;
        void* src=nullptr; void* dst=nullptr;
        if(zeMemAllocDevice(ctx,dd(),bytes,4096,dev,&src)!=ZE_RESULT_SUCCESS||
           zeMemAllocDevice(ctx,dd(),bytes,4096,dev,&dst)!=ZE_RESULT_SUCCESS){
            std::printf("%-6s alloc failed\n", hinted?"hinted":"plain"); continue; }
        for(int pat=0; pat<3; ++pat){
            if(pat==2 && blob_len==0) continue;
            void* h = pat==0? h_rand : pat==1? h_zero : h_expert;
            zeCommandListReset(cl);
            zeCommandListAppendMemoryCopy(cl,src,h,bytes,nullptr,0,nullptr);   // fill src
            run();
            std::vector<double> t;
            for(int r=0;r<reps;++r){
                zeCommandListReset(cl);
                zeCommandListAppendMemoryCopy(cl,dst,src,bytes,nullptr,0,nullptr);
                t.push_back(run());
            }
            std::sort(t.begin(),t.end());
            const double med=t[t.size()/2];
            std::printf("%-6s %-8s %7.1f ms  %6.1f GB/s payload  (%6.1f GB/s moved)\n",
                        hinted?"hinted":"plain", pat==0?"random":pat==1?"ZEROS":"EXPERT", med*1e3, bytes/1e9/med, 2.0*bytes/1e9/med);
        }
        zeMemFree(ctx,src); zeMemFree(ctx,dst);
    }
    return 0;
}
