// pcie_bw.cpp - the host<->device link, measured instead of read from sysfs.
//
// The endpoint's link registers on this machine say "2.5 GT/s x1" for the GPU and for the switch port in front
// of it, while the switch uplink says 32 GT/s x16 (see intel/compute-runtime#980: the endpoint values are wrong
// on this hardware; they measured 14.41 GB/s behind the same switch).  So measure:
//
//   pcie_bw [--mb 1024] [--reps 5]
//
//   1. pinned host -> device   (sycl::malloc_host, queue::memcpy)      the transfer an engine should use
//   2. device -> pinned host
//   3. pageable host -> device (malloc, queue::memcpy)                 what a fallback costs
//   4. a kernel reading the same bytes from host memory (USM shared/in-place), which is what the migrated
//      code does when a kernel dereferences the mmap'd weights
//
// Every arm reports GB/s per direction (10^9 bytes/s, as PCIe figures are usually quoted).
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename F>
static double median_ms(int reps, F&& f) {
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const double a = now_s();
        f();
        t.push_back((now_s() - a) * 1e3);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    size_t mb = 1024;
    int reps = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mb" && i + 1 < argc) mb = (size_t) std::atoll(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    const size_t n = mb << 20;
    sycl::queue q{sycl::gpu_selector_v};
    const auto dev = q.get_device();
    std::printf("device: %s | %zu MiB, %d reps, median\n", dev.get_info<sycl::info::device::name>().c_str(), mb,
                reps);

    uint8_t* d = sycl::malloc_device<uint8_t>(n, q);
    uint8_t* hp = sycl::malloc_host<uint8_t>(n, q);   // pinned: what DMA needs
    uint8_t* hpage = (uint8_t*) std::malloc(n);       // pageable: what a plain mmap/read gives you
    if (!d || !hp || !hpage) { std::printf("allocation failed\n"); return 2; }
    std::memset(hp, 1, n);
    std::memset(hpage, 2, n);

    const double gb = (double) n / 1e9;
    auto report = [&](const char* what, double ms) {
        std::printf("  %-34s %8.1f ms   %7.2f GB/s\n", what, ms, gb / (ms / 1e3));
    };

    report("pinned host -> device (memcpy)",
           median_ms(reps, [&] { q.memcpy(d, hp, n).wait(); }));
    report("device -> pinned host (memcpy)",
           median_ms(reps, [&] { q.memcpy(hp, d, n).wait(); }));
    report("pageable host -> device (memcpy)",
           median_ms(reps, [&] { q.memcpy(d, hpage, n).wait(); }));

    // 4. the migrated-code shape: a kernel reading host memory in place (an mmap'd weight page)
    {
        uint8_t* hshared = sycl::malloc_shared<uint8_t>(n, q);
        if (hshared) {
            std::memset(hshared, 3, n);
            unsigned long long* out = sycl::malloc_shared<unsigned long long>(1, q);
            *out = 0;
            auto ms = median_ms(reps, [&] {
                q.parallel_for(sycl::nd_range<1>(n / 64, 256), [=](sycl::nd_item<1> it) {
                     unsigned long long s = 0;
                     const size_t i = it.get_global_id(0) * 64;
                     for (int k = 0; k < 64; ++k) s += hshared[i + k];
                     sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed,
                                      sycl::memory_scope::device>(out[0]) += s;
                 }).wait();
            });
            report("kernel reading host memory (SVM)", ms);
            std::printf("  (sum %llu - the value only checks the read happened)\n", *out);
            sycl::free(hshared, q);
            sycl::free(out, q);
        }
    }
    // 5. the same read from device memory, for the local bandwidth of the card
    report("kernel reading device memory (copy)", median_ms(reps, [&] { q.memcpy(d, d, 0).wait(); }));

    sycl::free(d, q);
    sycl::free(hp, q);
    std::free(hpage);
    return 0;
}
