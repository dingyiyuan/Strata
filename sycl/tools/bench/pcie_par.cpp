// pcie_par.cpp - can N parallel queues fill the link where one memcpy does not?
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
static double now_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
    size_t mb=1024; int nq=4, reps=3;
    for(int i=1;i<argc;++i){ std::string a=argv[i];
        if(a=="--mb"&&i+1<argc) mb=std::atoll(argv[++i]);
        else if(a=="--queues"&&i+1<argc) nq=std::atoi(argv[++i]);
        else if(a=="--reps"&&i+1<argc) reps=std::atoi(argv[++i]); }
    sycl::device dev{sycl::gpu_selector_v};
    sycl::context ctx{dev};
    const size_t bytes=mb<<20, slice=bytes/(size_t)nq;
    void* d=sycl::malloc_device(bytes,dev,ctx);
    std::vector<void*> h; std::vector<sycl::queue*> q;
    for(int i=0;i<nq;++i){ h.push_back(sycl::malloc_host(slice,ctx)); std::memset(h[i],i+1,slice);
                           q.push_back(new sycl::queue(ctx,dev)); }
    std::printf("device: %s | %zu MiB / %d queues (%zu MiB each)\n",
                dev.get_info<sycl::info::device::name>().c_str(),mb,nq,slice>>20);
    for(int dir=0;dir<2;++dir){
        std::vector<double> t;
        for(int r=0;r<reps;++r){
            double a=now_s();
            for(int i=0;i<nq;++i){
                auto off=(char*)d+i*slice;
                if(dir==0) q[i]->memcpy(off,h[i],slice);
                else       q[i]->memcpy(h[i],off,slice);
            }
            for(int i=0;i<nq;++i) q[i]->wait();
            t.push_back(now_s()-a);
        }
        std::sort(t.begin(),t.end());
        const double ms=t[t.size()/2]*1e3;
        std::printf("  %-28s %8.1f ms  %7.2f GB/s\n", dir? "device -> pinned host":"pinned host -> device", ms, (double)bytes/1e9/(ms/1e3));
    }
    return 0;
}
