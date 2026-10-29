// gemm_tf.cpp - is oneMKL's fp16 GEMM reaching XMX (dpas) on this card, or falling back to SP?
//
// The engine's dense half is gg::rows (dequantize to F16) + dpct::blas::gemm, which calls
// oneapi::mkl::blas::column_major::gemm with compute_type::f32 - so the multiply-accumulate may be done in SP,
// i.e. without the matrix engines.  This measures the same shape both ways:
//
//   gemm_tf [--m 2048] [--n 2048] [--k 5120] [--reps 20]
//
//   A/B fp16, C fp32, compute f32    (what the engine asks for today)
//   A/B fp16, C fp16, compute f16    (the XMX shape)
//
// Xe2 (BMG) fp16 XMX peak is order 100 TFLOPS; an SP-FMA path lands near 10-20.  A number in the 50-100 range
// means the matrix engines are in use.
#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
    long m = 2048, n = 2048, k = 5120;
    int reps = 20;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--m" && i + 1 < argc) m = std::atoll(argv[++i]);
        else if (a == "--n" && i + 1 < argc) n = std::atoll(argv[++i]);
        else if (a == "--k" && i + 1 < argc) k = std::atoll(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s | C[%ld x %ld] = A[%ld x %ld] * B[%ld x %ld], %d reps, median\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), n, m, k, m, n, k, reps);
    const double flop = 2.0 * (double) m * (double) n * (double) k;

    sycl::half* A = sycl::malloc_device<sycl::half>((size_t) m * k, q);
    sycl::half* B = sycl::malloc_device<sycl::half>((size_t) n * k, q);
    float* Cf = sycl::malloc_device<float>((size_t) m * n, q);
    sycl::half* Ch = sycl::malloc_device<sycl::half>((size_t) m * n, q);
    if (!A || !B || !Cf || !Ch) { std::printf("allocation failed\n"); return 2; }
    q.fill(A, sycl::half(0.01f), (size_t) m * k).wait();
    q.fill(B, sycl::half(0.02f), (size_t) n * k).wait();

    const float one = 1.0f;
    auto arm = [&](const char* what, auto&& run) {
        double ms = median_ms(reps, run);
        std::printf("  %-40s %8.3f ms   %7.1f TFLOPS\n", what, ms, flop / (ms / 1e3) / 1e12);
    };

    // (a) what the engine does: fp16 operands, fp32 readout, compute f32
    oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, n, m,
                                         k, 1.0f, A, k, B, k, 0.0f, Cf, n).wait();
    arm("fp16 in, fp32 out, compute f32 (engine)", [&] {
        oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                                             n, m, k, 1.0f, A, k, B, k, 0.0f, Cf, n).wait();
    });
    // (b) the XMX shape: fp16 everywhere
    oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, n, m,
                                         k, sycl::half(1.0f), A, k, B, k, sycl::half(0.0f), Ch, n).wait();
    arm("fp16 in, fp16 out, compute f16 (XMX)", [&] {
        oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                                             n, m, k, sycl::half(1.0f), A, k, B, k, sycl::half(0.0f), Ch, n).wait();
    });
    sycl::free(A, q);
    sycl::free(B, q);
    sycl::free(Cf, q);
    sycl::free(Ch, q);
    return 0;
}
