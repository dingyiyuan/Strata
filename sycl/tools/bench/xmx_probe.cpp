// xmx_probe.cpp - which joint_matrix (XMX / DPAS) form does this Xe2 card + toolchain actually run, and how fast?
//
// dpct's migrated *packed-int* form is rejected by the backend ("__builtin_spriv_OpJointMatrixLoadINTEL_PackedA_
// RowMajor_SG16_16x16_i16_8_generic_v8i8_pi32_i32 ... backend compiler failed build"), but the same dpct output
// also uses an fp16 form that the port compiles today (ds4_gguf.dp.cpp, the expert kernels' T.x/T.wg tiles):
//
//   dpct::experimental::matrix::joint_matrix<dpct::experimental::matrix::a, 16,16,16, sycl::half, row_major>
//   dpct::experimental::matrix::joint_matrix<dpct::experimental::matrix::b, 16,16,16, sycl::half, col_major>
//   dpct::experimental::matrix::joint_matrix<accumulator, 16,16,16, float>
//
// This probe times that form, so a number in the tens of TFLOPS says DPAS is real here and an XMX attention /
// expert kernel can be built on it.  Usage: xmx_probe [--reps N] [--wg N]
#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace dm = dpct::experimental::matrix;

int main(int argc, char** argv) {
    int reps = 2000, n_wg = 512;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--wg" && i + 1 < argc) n_wg = std::atoi(argv[++i]);
    }
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s | %d work-groups x 16 lanes, %d mads each\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), n_wg, reps);

    sycl::half* A = sycl::malloc_shared<sycl::half>(256, q);
    sycl::half* B = sycl::malloc_shared<sycl::half>(256, q);
    float* C = sycl::malloc_shared<float>(256, q);
    for (int i = 0; i < 256; ++i) { A[i] = sycl::half(0.01f); B[i] = sycl::half(0.02f); C[i] = 0.0f; }

    auto run = [&](int r) {
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * 16), sycl::range<1>(16)),
                           [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                dm::joint_matrix<dm::a, 16, 16, 16, sycl::half, dm::row_major> fa;
                dm::joint_matrix<dm::b, 16, 16, 16, sycl::half, dm::col_major> fb;
                dm::joint_matrix<dm::accumulator, 16, 16, 16, float> fc;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sg, fa.get(),
                    A, 16);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sg, fb.get(),
                    B, 16);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(sg, fc.get(), 0.0f);
                for (int i = 0; i < r; ++i)
                    sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(sg, fc.get(), fa.get(), fb.get(),
                                                                             fc.get());
                sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                    sg, fc.get(),
                    C, 16, dm::row_major);
            });
        });
    };
    run(100).wait();   // warm / JIT
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    run(reps).wait();
    const double ms = (std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0) * 1e3;
    const double mads = (double) reps * n_wg;
    const double flop = 2.0 * 16 * 16 * 16 * mads;
    std::printf("16x16x16 fp16 mad x %.0f: %.1f ms -> %.1f TFLOPS   (C[0] = %.4f)\n", mads, ms, flop / (ms / 1e3) / 1e12,
                (double) C[0]);
    sycl::free(A, q); sycl::free(B, q); sycl::free(C, q);
    return 0;
}
