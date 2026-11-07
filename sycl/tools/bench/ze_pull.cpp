// ze_pull.cpp - a device kernel reading host memory (the "GPU pulls from RAM" path) vs device memory.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
struct alignas(16) V16 { unsigned a,b,c,d; };
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    size_t mb=256; int reps=5;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--mb"&&i+1<argc) mb=std::atoll(argv[++i]);
        else if(a=="--reps"&&i+1<argc) reps=std::atoi(argv[++i]); }
    const size_t bytes=mb<<20, CHUNK=1u<<16;             // 64 KiB per work item
    const size_t items=bytes/CHUNK, vecs=CHUNK/16;
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s | %zu MiB, %zu items\n",q.get_device().get_info<sycl::info::device::name>().c_str(),mb,items);
    char* hh=sycl::malloc_host<char>(bytes,q);
    char* hd=sycl::malloc_device<char>(bytes,q);
    unsigned* out=sycl::malloc_device<unsigned>(items,q);
    std::memset(hh,0x33,bytes);
    std::memset(hd,0x44,bytes);
    auto bench=[&](const char* name, char* src){
        std::vector<double> t;
        for(int r=0;r<reps;++r){
            auto a=std::chrono::steady_clock::now();
            q.submit([&](sycl::handler&h){
                const char* p=src;
                h.parallel_for(sycl::range<1>(items),[=](sycl::id<1> i){
                    const V16* v=reinterpret_cast<const V16*>(p+i*CHUNK);
                    unsigned s=0;
                    for(size_t k=0;k<vecs;++k){ V16 x=v[k]; s+=x.a^x.b^x.c^x.d; }
                    out[i]=s;
                });
            }).wait();
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count());
        }
        std::sort(t.begin(),t.end());
        std::printf("  %-22s %7.1f ms  %6.2f GB/s\n",name,t[t.size()/2]*1e3,(double)bytes/1e9/t[t.size()/2]);
    };
    bench("kernel reads device",hd);
    bench("kernel reads host",hh);   /* if this is >> link speed, the driver migrated the pages */
    sycl::free(hh,q); sycl::free(hd,q); sycl::free(out,q);
    return 0;
}
