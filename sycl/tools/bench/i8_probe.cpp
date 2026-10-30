// i8_probe - the port's int8 DPAS expert kernels on a synthetic 2-expert layout, no model: a fast loop for the call
// sequence expert_i8.dp.cpp uses (available/workspace/quantize_rows/gate_up/swiglu_quantize/down), and small enough
// that a crash cannot leave the card unusable.
//
//   i8_probe [rows0 rows1]      (defaults: 16 17)
#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "strata/prefill/esimd_moe.hpp"

namespace i8 = strata::prefill::i8;

namespace {

constexpr int K = 5120, FF = 2304;   // DeepSeek-V4.1's ffn geometry

int qtype(const char* name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t)
        if (strcasecmp(name, ggml_type_name((enum ggml_type) t)) == 0) return t;
    return -1;
}

// a valid quantized blob of (rows x cols) from a simple deterministic pattern
std::vector<uint8_t> blob(int type, int64_t rows, int64_t cols, float scale) {
    std::vector<float> f((size_t) rows * cols);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c)
            f[(size_t) r * cols + c] = scale * ((((r * 131 + c * 17) % 97) - 48) / 48.0f);
    const size_t rb = ggml_row_size((enum ggml_type) type, cols);
    std::vector<uint8_t> out(rb * rows);
    // (one call for the whole matrix: ggml_quantize_chunk offsets both pointers from `start`)
    const size_t got = ggml_quantize_chunk((enum ggml_type) type, f.data(), out.data(), 0, rows, cols, nullptr);
    if (got != rb * rows) {
        std::fprintf(stderr, "quantize wrote %zu of %zu\n", got, rb * rows);
        std::exit(2);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // (a crash must not swallow the steps it got through)
    const int r0 = argc > 1 ? std::atoi(argv[1]) : 16;
    const int r1 = argc > 2 ? std::atoi(argv[2]) : 17;
    const int nexp = r1 > 0 ? 2 : 1;   // (a second argument of 0: one expert, the simplest group the kernels get)
    const int tgu = qtype("IQ2_S"), tdn = qtype("IQ4_NL");
    std::printf("types: IQ2_S=%d IQ4_NL=%d, rows %d + %d\n", tgu, tdn, r0, r1);
    if (tgu < 0 || tdn < 0) return 2;

    // the engine's own queue selection (ONEAPI_DEVICE_SELECTOR decides): a bare gpu_selector_v found no device here
    sycl::queue q = dpct::get_in_order_queue();
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    void* stream = &q;
    std::printf("available: %d  battlemage: %d\n", (int) i8::available(stream), (int) i8::battlemage(stream));

    // the weights, one blob with gate | up | down, and the layout the kernels want
    const int64_t gb = (int64_t) ggml_row_size((enum ggml_type) tgu, K) * FF;      // gate: [FF, K]
    const int64_t ub = gb;                                                        // up:   [FF, K]
    const int64_t db = (int64_t) ggml_row_size((enum ggml_type) tdn, FF) * K;      // down: [K, FF]
    const int64_t stride = gb + ub + db;
    std::vector<uint8_t> hblob((size_t) stride * 2);                               // two experts, gate at 0
    {
        auto g = blob(tgu, FF, K, 0.05f), u = blob(tgu, FF, K, 0.05f), d = blob(tdn, K, FF, 0.05f);
        for (int e = 0; e < 2; ++e) {
            std::memcpy(hblob.data() + (size_t) e * stride, g.data(), (size_t) gb);
            std::memcpy(hblob.data() + (size_t) e * stride + gb, u.data(), (size_t) ub);
            std::memcpy(hblob.data() + (size_t) e * stride + gb + ub, d.data(), (size_t) db);
        }
    }
    std::printf("blob: stride %lld MB, gate/up %lld MB each, down %lld MB\n", (long long) (stride >> 20),
                (long long) (gb >> 20), (long long) (db >> 20));

    uint8_t* dblob = sycl::malloc_device<uint8_t>((size_t) stride * 2, q);
    if (!dblob) { std::printf("blob alloc failed\n"); return 1; }
    q.memcpy(dblob, hblob.data(), (size_t) stride * 2).wait();
    const uint8_t* hblob_p[2] = {dblob, nexp > 1 ? dblob + stride : dblob};
    const uint8_t** dblob_p = sycl::malloc_device<const uint8_t*>(2, q);
    if (!dblob_p) { std::printf("pointer table alloc failed\n"); return 1; }
    q.memcpy(dblob_p, hblob_p, sizeof(void*) * (size_t) nexp).wait();

    i8::Layout lo{};
    int32_t cnt[2] = {r0, r1};
    i8::make_layout(lo, cnt, nexp);
    const int64_t rows = r0 + r1;
    std::printf("layout: row0 %d,%d tiles %d,%d (rows %lld, tiles %d)\n", lo.row0[0], lo.row0[1], lo.tile0[0],
                lo.tile0[1], (long long) rows, lo.tile0[2]);
    i8::Workspace ws{};
    if (!i8::workspace(lo, K, FF, ws, stream)) { std::printf("workspace failed\n"); return 1; }
    std::printf("workspace: xq %p dx %p hq %p dh %p\n", (void*) ws.xq, (void*) ws.dx, (void*) ws.hq, (void*) ws.dh);

    // activations: FP16 rows (what the engine's c.x16 holds)
    std::vector<sycl::half> hx((size_t) rows * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = sycl::half(0.01f * (float) ((i * 37 % 101) - 50));
    sycl::half* dx = sycl::malloc_device<sycl::half>((size_t) rows * K, q);
    if (!dx) { std::printf("activation alloc failed\n"); return 1; }
    q.memcpy(dx, hx.data(), hx.size() * sizeof(sycl::half)).wait();
    float* dgu = sycl::malloc_device<float>((size_t) rows * 2 * FF, q);
    float* ddm = sycl::malloc_device<float>((size_t) rows * K, q);
    if (!dgu || !ddm) { std::printf("scratch alloc failed\n"); return 1; }

    std::printf("step 1: quantize_rows\n");
    i8::quantize_rows((const uint16_t*) dx, lo, K, ws.xq, ws.dx, stream);
    q.wait_and_throw();
    std::printf("step 2: gate_up\n");
    if (!i8::gate_up(tgu, dblob_p, (size_t) gb, FF, lo, K, ws.xq, ws.dx, dgu, stream)) {
        std::printf("gate_up refused the type/shape\n");
        return 1;
    }
    q.wait_and_throw();
    std::printf("step 3: swiglu_quantize\n");
    i8::swiglu_quantize(dgu, lo, FF, ws.hq, ws.dh, stream);
    q.wait_and_throw();
    std::printf("step 4: down\n");
    if (!i8::down(tdn, dblob_p, (size_t) (gb + ub), K, lo, FF, ws.hq, ws.dh, ddm, stream)) {
        std::printf("down refused the type/shape\n");
        return 1;
    }
    q.wait_and_throw();
    std::printf("step 5: read back\n");
    std::vector<float> gu((size_t) rows * 2 * FF), dm((size_t) rows * K);
    q.memcpy(gu.data(), dgu, gu.size() * 4).wait();
    q.memcpy(dm.data(), ddm, dm.size() * 4).wait();
    auto stats = [](const char* what, const std::vector<float>& v) {
        double mn = 1e30, mx = -1e30, sum = 0;
        long nan = 0;
        for (float x : v) {
            if (!std::isfinite(x)) { ++nan; continue; }
            mn = std::min<double>(mn, x), mx = std::max<double>(mx, x), sum += x;
        }
        std::printf("  %-4s n=%zu min %.4g max %.4g mean %.4g nonfinite %ld\n", what, v.size(), mn, mx, sum / v.size(), nan);
    };
    stats("GU", gu);
    stats("Dm", dm);
    std::printf("OK\n");
    sycl::free(dblob, q);
    sycl::free((void*) dblob_p, q);
    sycl::free(dx, q);
    sycl::free(dgu, q);
    sycl::free(ddm, q);
    return 0;
}
