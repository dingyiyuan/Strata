// ze_compress_test.cpp - does ZE_MEMORY_COMPRESSION_HINTS_EXT actually save VRAM on this driver?
// Measures drm-total-vram0 / drm-resident-vram0 from our own fdinfo, before and after writing real bytes.
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unistd.h>
#include <ctime>
static double now_s(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}
template <class T> struct Buf { alignas(64) unsigned char b[2048];
    Buf(ze_structure_type_t st){ std::memset(b,0,sizeof b); *(int32_t*)b=(int32_t)st; }
    T* operator()(){ return reinterpret_cast<T*>(b); } };
struct Vram { long long total=-1, resident=-1, active=-1; };
static Vram vram_now(){
    Vram v; char path[64];
    for(int fd=0; fd<4096; ++fd){
        char link[128]; std::snprintf(path,sizeof path,"/proc/self/fd/%d",fd);
        ssize_t n=readlink(path,link,sizeof link-1); if(n<=0) continue; link[n]=0;
        if(!std::strstr(link,"renderD129")) continue;
        char fi[64]; std::snprintf(fi,sizeof fi,"/proc/self/fdinfo/%d",fd);
        std::FILE* f=std::fopen(fi,"r"); if(!f) continue;
        char line[256];
        while(std::fgets(line,sizeof line,f)){
            long long kb=0;
            if(std::strstr(line,"drm-total-vram0:") && std::sscanf(line,"%*s %lld",&kb)==1) v.total=kb;
            else if(std::strstr(line,"drm-resident-vram0:") && std::sscanf(line,"%*s %lld",&kb)==1) v.resident=kb;
            else if(std::strstr(line,"drm-active-vram0:") && std::sscanf(line,"%*s %lld",&kb)==1) v.active=kb;
        }
        std::fclose(f); break;
    }
    return v;
}
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    size_t gb=4; std::string blob_path="/data/models/dsv41-uncensored-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf";
    long long blob_off=6291200; size_t blob_len=3*2580480;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--gb"&&i+1<argc) gb=std::atoll(argv[++i]);
        else if(a=="--zero") blob_path.clear(); }
    const size_t bytes=gb<<30;
    std::vector<unsigned char> src(blob_len);
    if(!blob_path.empty()){
        std::FILE* f=std::fopen(blob_path.c_str(),"rb");
        if(!f){ std::printf("cannot open blob, using zeros\n"); blob_path.clear(); }
        else { std::fseek(f,(long)blob_off,SEEK_SET); size_t got=std::fread(src.data(),1,blob_len,f); std::fclose(f);
               std::printf("source: real expert blob %zu bytes (read %zu)\n",blob_len,got); }
    }
    if(blob_path.empty()){ std::printf("source: ZEROS (best case)\n"); }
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
    if(zeContextCreate(dr,cd(),&ctx)!=ZE_RESULT_SUCCESS){ std::printf("context failed\n"); return 1; }
    Vram base=vram_now();
    std::printf("baseline vram: total %.2f GB, resident %.2f GB\n", base.total/1048576.0, base.resident/1048576.0);
    for(int hinted=0; hinted<2; ++hinted){
        // the compression-hints descriptor, chained into the allocation's pNext
        Buf<ze_device_mem_alloc_desc_t> dd(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
        ze_memory_compression_hints_ext_desc_t hint{};
        hint.stype = ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
        hint.flags = ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED;
        if(hinted) dd()->pNext = &hint;
        std::printf("  [phase %d] allocating %zu GB...\n", hinted, gb);
        void* p=nullptr; ze_result_t r=zeMemAllocDevice(ctx,dd(),bytes,4096,dev,&p);
        std::printf("  [phase %d] alloc rc=0x%x p=%p\n", hinted, r, p);
        if(r!=ZE_RESULT_SUCCESS){ std::printf("%s alloc %zu GB FAILED 0x%x\n", hinted?"hinted":"plain", gb, r); continue; }
        // fill it with the copy engine: a 64 MiB pinned source, written `bytes/64MiB` times
        const size_t SRC=64u<<20;
        ze_host_mem_alloc_desc_t hd{}; hd.stype=ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        void* src_host=nullptr;
        ze_result_t rh=zeMemAllocHost(ctx,&hd,SRC,4096,&src_host);
        std::printf("  [phase %d] host alloc rc=0x%x\n", hinted, rh);
        if(rh!=ZE_RESULT_SUCCESS){ zeMemFree(ctx,p); continue; }
        for(size_t off=0; off<SRC; off+=blob_len){
            size_t n=(SRC-off<blob_len)?(SRC-off):blob_len;   // (never past the source buffer)
            if(src.empty()) std::memset((unsigned char*)src_host+off,0,n);
            else std::memcpy((unsigned char*)src_host+off, src.data(), n);
        }
        ze_command_queue_desc_t qd{}; qd.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC; qd.ordinal=1; qd.index=0;
        ze_command_queue_handle_t q=nullptr;
        if(zeCommandQueueCreate(ctx,dev,&qd,&q)!=ZE_RESULT_SUCCESS){ qd.ordinal=0; zeCommandQueueCreate(ctx,dev,&qd,&q); }
        ze_command_list_desc_t ld{}; ld.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC; ld.commandQueueGroupOrdinal=qd.ordinal;
        ze_command_list_handle_t cl=nullptr; zeCommandListCreate(ctx,dev,&ld,&cl);
        double t0=now_s();
        for(size_t off=0; off<bytes; off+=SRC){
            size_t n=(bytes-off<SRC)?(bytes-off):SRC;
            zeCommandListAppendMemoryCopy(cl,(unsigned char*)p+off,src_host,n,nullptr,0,nullptr);
        }
        zeCommandListClose(cl);
        ze_fence_desc_t fd{}; fd.stype=ZE_STRUCTURE_TYPE_FENCE_DESC; ze_fence_handle_t fen=nullptr; zeFenceCreate(q,&fd,&fen);
        zeCommandQueueExecuteCommandLists(q,1,&cl,fen); zeFenceHostSynchronize(fen,uint64_t(-1));
        double dt=now_s()-t0;
        Vram now=vram_now();
        std::printf("%-6s %zu GB filled in %.1f s (%.1f GB/s) | vram total %+.2f GB, resident %+.2f GB\n",
                    hinted?"hinted":"plain", gb, dt, (double)gb/dt, (now.total-base.total)/1048576.0, (now.resident-base.resident)/1048576.0);
        zeFenceDestroy(fen); zeCommandListDestroy(cl); zeCommandQueueDestroy(q); zeMemFree(ctx,src_host);
        zeMemFree(ctx,p);
        base=vram_now();
    }
    return 0;
}
