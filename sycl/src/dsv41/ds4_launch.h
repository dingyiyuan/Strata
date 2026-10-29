// strata_ds4_launch(kernel, grid, block, shared, stream, args...): the engine's one spelling of a kernel launch.  On CUDA it is
// kernel<<<grid, block, shared, stream>>>(args...); on Metal metal/include/metal_compat/cuda_launch.h maps the same call onto
// a dispatch.  (Every file that launches kernels includes this header.)
//
// [Intel port] The SYCL branch is the port's own: dpct turned every kernel into a plain function (and every launch site into
// a call to a generated wrapper that submits its own parallel_for), so a launch here goes through dpct::kernel_launcher,
// which hands the wrapper the queue and the nd_range.
#pragma once

#if defined(STRATA_METAL)
// the Mac port provides strata_ds4_launch / ds4_metal_flush / host_view (metal/include/metal_compat/cuda_launch.h)
#elif defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Launch diagnostics for a card that resets: a hung kernel cannot be cancelled (the process turns into a zombie and the
// driver wedges), so the line printed BEFORE the launch is what names the kernel that hung.  Run with DS4_LAUNCH_LOG=1
// and read the last "ds4 launch" line after a reset; DS4_SKIP_LAUNCH="<text>[,...]" turns a launch whose "file:line"
// contains that text into a no-op, which lets a bisect continue without another reboot (the numbers are then wrong: for
// finding a hang, not for answers).
namespace ds4_port {
inline bool launch_log() {
    static const bool v = std::getenv("DS4_LAUNCH_LOG") != nullptr;
    return v;
}
inline const char *skip_list() {
    static const char *v = std::getenv("DS4_SKIP_LAUNCH");
    return v;
}
inline bool launch_skipped(const char *file, int line) {
    const char *want = skip_list();
    if (want == nullptr || *want == static_cast<char>(0)) return false;
    char here[512];
    std::snprintf(here, sizeof(here), "%s:%d", file, line);
    for (const char *p = want; *p != static_cast<char>(0);) {
        const char *comma = std::strchr(p, ',');
        const size_t n = comma ? (size_t)(comma - p) : std::strlen(p);
        if (n > 0) {
            if (std::strncmp(p, here, n) == 0) return true;        // a prefix of "file:line"
            for (const char *h = here; *h != static_cast<char>(0); ++h)   // or that text anywhere in it
                if (std::strncmp(h, p, n) == 0) return true;
        }
        p += n + (comma ? 1 : 0);
    }
    return false;
}
}  // namespace ds4_port

template <class... KA, class... CA>
inline void strata_ds4_launch_at(const char *file, int line,
                                 void (*kernel)(KA...), dpct::dim3 grid,
                                 dpct::dim3 block, size_t shared,
                                 dpct::queue_ptr stream, CA &&...args) {
    // the generated wrapper reads kernel_launcher's thread_local queue and nd_range and submits the parallel_for itself;
    // the shared-memory size it asks for is always 0 (dpct moved the block tables to group_local_memory).
    auto &q = stream ? *stream : dpct::get_in_order_queue();
    if (ds4_port::launch_log()) {
        std::fprintf(stderr, "ds4 launch %s:%d grid=%u,%u,%u block=%u,%u,%u shared=%zu", file, line, grid.x, grid.y,
                     grid.z, block.x, block.y, block.z, shared);
        std::fputc('\n', stderr);
        std::fflush(stderr);
    }
    if (ds4_port::launch_skipped(file, line)) {
        std::fprintf(stderr, "ds4 launch SKIPPED at %s:%d (DS4_SKIP_LAUNCH)", file, line);
        std::fputc('\n', stderr);
        return;
    }
    dpct::kernel_launcher::launch(kernel, grid, block, (unsigned int)shared, stream,
                                  static_cast<KA>(args)...);
    if (std::getenv("DS4_LAUNCH_CHECK") != nullptr) std::fflush(stderr);   // a failing launch raises in the queue anyway
    // DS4_SYNC_LAUNCH=1: wait on every launch and name the one that failed
    if (std::getenv("DS4_SYNC_LAUNCH") != nullptr) {
        try {
            q.wait_and_throw();
        } catch (const sycl::exception &e) {
            std::fprintf(stderr, "ds4 launch failed at %s:%d: %s", file, line, e.what());
            std::fputc('\n', stderr);
            std::exit(3);
        }
    }
}
#define strata_ds4_launch(...) strata_ds4_launch_at(__FILE__, __LINE__, __VA_ARGS__)

// [port] CUDA's __nanosleep has no SYCL counterpart: a relaxed device-scope fence keeps the spin loops that call it (they
// re-read a USM flag right after) honest without stalling the sub-group.
inline void ds4_nanosleep(unsigned) {
    sycl::atomic_fence(sycl::memory_order::relaxed, sycl::memory_scope::device);
}

// (the Metal debug dumps in ds4_model.cu name these; on CUDA there is no deferred queue and a device pointer is not a host view)
inline void ds4_metal_flush() {}
namespace strata::gpu {
inline void* host_view(const void* p) { return const_cast<void*>(p); }
}

// [port] ggml-common.h's codebooks are `static const` HOST arrays.  Their address is not a device pointer: dpct wrapped
// them in dpct::global_memory and initialised them on the queue; passing &array[0] instead read host memory from the
// kernel (wrong sums on the iGPU, a hang and an engine reset on the B70).  One device copy per (type, size), filled once.
template <typename T, size_t N>
inline T *ds4_dev_table(const T (&host)[N]) {
    static T *dev = [&host] {
        auto *buf = new dpct::global_memory<T, 1>(sycl::range<1>(N));
        auto &q = dpct::get_in_order_queue();
        buf->init(q);   // (allocates on the device)
        q.memcpy(buf->get_ptr(), host, sizeof(T) * N).wait();
        return buf->get_ptr();
    }();
    return dev;
}
#else
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
template <class... KA, class... CA>
inline void strata_ds4_launch_at(const char* file, int line, void (*kernel)(KA...), dim3 grid, dim3 block, size_t shared,
                                 cudaStream_t stream, CA&&... args) {
    kernel<<<grid, block, shared, stream>>>(static_cast<KA>(args)...);
    static const bool check = std::getenv("DS4_LAUNCH_CHECK") != nullptr;   // report the launch that failed (not a later call)
    if (check) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            std::fprintf(stderr, "ds4 launch failed at %s:%d: %s (grid %u,%u,%u block %u,%u,%u shared %zu)\n", file, line,
                         cudaGetErrorString(e), grid.x, grid.y, grid.z, block.x, block.y, block.z, shared);
    }
}
#define strata_ds4_launch(...) strata_ds4_launch_at(__FILE__, __LINE__, __VA_ARGS__)

// (the Metal debug dumps in ds4_model.cu name these; on CUDA there is no deferred queue and a device pointer is not a host view)
inline void ds4_metal_flush() {}
namespace strata::gpu {
inline void* host_view(const void* p) { return const_cast<void*>(p); }
}
#endif

// ds4_dbg("NAME"): the Mac engine's opt-in diagnostics (DS4_DBG_*, DS4_CPU_LOG, DS4_TLOG, ...).  On Metal it is an environment
// lookup; everywhere else it is the constant false, so the CUDA and HIP engines carry none of those checks on their hot paths.
#if defined(STRATA_METAL)
#include <cstdlib>
inline bool ds4_dbg(const char* name) { return std::getenv(name) != nullptr; }
#else
constexpr bool ds4_dbg(const char*) { return false; }
#endif
