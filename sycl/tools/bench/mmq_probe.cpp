// mmq_probe - llama.cpp's SYCL MMQ Q2_K kernel on this card, timed against the dp4a expert path's rate.
//
//   mmq_probe [act_rows] [reps]        (defaults: 128 20)
//
// One synthetic Q2_K expert (2304 rows x 5120 values) x `act_rows` q8_1 activation rows, which is the shape run_set
// hands the expert path at a 8K chunk's rows-per-expert, and the same at a 2K chunk's ~30.  TFLOPS = 2*m*n*k/t.
#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>

#include <chrono>
#include <string>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml.h"

namespace strata::ds4::mmq_port {   // (the entry mmq_entry.dp.cpp exposes; declared here so the probe needs no header)
int pad512(int k);
size_t q8_row_bytes(int k);
void quantize_rows(const float* x, void* xq, int rows, int kx, dpct::queue_ptr q);
bool mat_q2k(const void* weights, const void* xq, float* dst, int ncols_x, int nrows_x, int n, dpct::queue_ptr q);
}  // namespace strata::ds4::mmq_port
namespace mmq = strata::ds4::mmq_port;

namespace {

constexpr int64_t K = 5120, M = 2304;   // one expert's gate matrix ([M, K] in Q2_K)

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int n = argc > 1 ? std::atoi(argv[1]) : 128;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    // the device by name: with no ONEAPI_DEVICE_SELECTOR the list starts with the integrated GPU, and dpct's dev_mgr
    // came up empty on some runs
    sycl::device dev;
    for (const auto& d : sycl::device::get_devices()) {
        if (!d.is_gpu()) continue;
        const std::string nm = d.get_info<sycl::info::device::name>();
        if (nm.find("B70") != std::string::npos && nm.find("level-zero") == std::string::npos) { dev = d; break; }
    }
    if (!dev.is_gpu()) {
        std::printf("no Arc Pro B70 among %zu devices\n", sycl::device::get_devices().size());
        return 2;
    }
    sycl::queue q{dev};
    std::printf("device: %s   acts %d   reps %d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), n, reps);

    // the weights: a deterministic pattern, quantized to Q2_K by ggml itself
    std::vector<float> wf((size_t) M * K);
    unsigned s0 = 12345u;
    for (size_t i = 0; i < wf.size(); ++i) { s0 = s0 * 1664525u + 1013904223u; wf[i] = ((float) (s0 >> 8) / 16777216.0f - 0.5f) * 0.2f; }
    const size_t rb = ggml_row_size(GGML_TYPE_Q2_K, K);
    std::vector<uint8_t> hw(rb * M + (1u << 20));   // slack: a quantizer that writes past its row shows up as corruption here
    if (ggml_quantize_chunk(GGML_TYPE_Q2_K, wf.data(), hw.data(), 0, M, K, nullptr) != rb * M) {
        std::printf("quantize to Q2_K failed\n");
        return 2;
    }
    // the activations
    std::vector<float> xf((size_t) n * K);
    for (size_t i = 0; i < xf.size(); ++i)   // (size_t arithmetic would wrap: subtract as int)
        xf[i] = 0.01f * (float) ((int) ((i * 17) % 89) - 44);
    {
        double mn = 1e30, mx = -1e30;
        for (float v : xf) { mn = std::min(mn, (double) v); mx = std::max(mx, (double) v); }
        std::printf("activations as built: min %.4g max %.4g\n", mn, mx);
        if (mx > 1.0 || mn < -1.0) { std::printf("activation buffer corrupted before any launch\n"); return 2; }
    }

    void* dw = sycl::malloc_device(rb * M, q);
    void* dx = sycl::malloc_device(xf.size() * 4, q);
    const size_t xq_bytes = mmq::q8_row_bytes((int) K) * (size_t) n;
    void* dxq = sycl::malloc_device(xq_bytes, q);
    float* ddst = (float*) sycl::malloc_device((size_t) n * M * 4, q);
    if (!dw || !dx || !dxq || !ddst) {
        std::printf("device allocation failed (weights %zu MB, x %zu MB, xq %zu MB, dst %zu MB)\n", (size_t) (rb * M) >> 20,
                    (size_t) (xf.size() * 4) >> 20, xq_bytes >> 20, (size_t) (n * M * 4) >> 20);
        return 2;
    }
    q.memcpy(dw, hw.data(), rb * M).wait();
    q.memcpy(dx, xf.data(), xf.size() * 4).wait();
    std::printf("weights %zu MB, xq %zu MB, dst %zu MB\n", (size_t) (rb * M) >> 20, xq_bytes >> 20,
                (size_t) ((size_t) n * M * 4) >> 20);

    mmq::quantize_rows((const float*) dx, dxq, n, (int) K, &q);
    q.wait_and_throw();
    std::printf("q8_1 activation rows: ok\n");

    if (!mmq::mat_q2k(dw, dxq, ddst, (int) K, (int) M, n, &q)) {
        std::printf("mat_q2k refused the shape\n");
        return 2;
    }
    q.wait_and_throw();
    std::printf("first launch: ok\n");

    // correctness of one output element against a CPU dot (ggml decodes the Q2_K row)
    {
        std::vector<float> row((size_t) K);
        const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_Q2_K);
        tr->to_float(hw.data(), row.data(), K);
        {
            double mn = 1e30, mx = -1e30;
            long nan = 0;
            for (float v : row) { if (!std::isfinite(v)) { ++nan; continue; } mn = std::min(mn, (double) v); mx = std::max(mx, (double) v); }
            std::printf("dequantized row: min %.4g max %.4g nonfinite %ld  (w[0..2] %.4g %.4g %.4g)\n", mn, mx, nan,
                        row[0], row[1], row[2]);
        }
        double ref = 0, scale = 0;
        for (int64_t k = 0; k < K; ++k) ref += (double) row[(size_t) k] * (double) xf[(size_t) k];
        (void) scale;
        {
            double mn = 1e30, mx = -1e30, sum = 0;
            long nan = 0;
            for (float v : xf) { if (!std::isfinite(v)) { ++nan; continue; } mn = std::min(mn, (double) v); mx = std::max(mx, (double) v); sum += v; }
            std::printf("activations: min %.4g max %.4g mean %.4g nonfinite %ld\n", mn, mx, sum / xf.size(), nan);
        }
        std::vector<float> out((size_t) n * M);
        q.memcpy(out.data(), ddst, out.size() * 4).wait();
        // (the kernel writes dst[col_dst * nrows_dst + row_dst]: col = activation, row = weight row)
        double nan = 0;
        for (float v : out) if (!std::isfinite(v)) ++nan;
        std::printf("dst: nonfinite %ld of %zu, first %.6g, [1] %.6g, [M] %.6g\n", (long) nan, out.size(), out[0],
                    out[1], out[(size_t) M]);
        std::printf("cpu ref for (act0,row0) %.6g\n", ref);
    }

    // the timing: reps launches, all rows at once
    q.wait_and_throw();
    const double t0 = now_ms();
    for (int r = 0; r < reps; ++r) mmq::mat_q2k(dw, dxq, ddst, (int) K, (int) M, n, &q);
    q.wait_and_throw();
    const double ms = (now_ms() - t0) / reps;
    const double flop = 2.0 * (double) M * (double) K * (double) n;
    std::printf("%.3f ms a launch -> %.1f TFLOPS (%.1f GFLOP a launch)\n", ms, flop / (ms / 1e3) / 1e12,
                flop / 1e9);
    std::printf("dp4a reference on this pack: 3.8-4.2 TFLOPS (gate+up), 5.6-6.6 (down)\n");
    sycl::free(dw, q), sycl::free(dx, q), sycl::free(dxq, q), sycl::free(ddst, q);
    return 0;
}
