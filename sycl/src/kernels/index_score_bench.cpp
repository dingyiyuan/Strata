// index_score 微基准：把 DeepSeek-V4.1 的 lightning indexer 内核单独拎出来量，
// 并且对比一个「一个 work-item 吃 2 个上下文位置」的写法。
//
// 为什么要有它：两段式把专家阶段从 132K 预填充的 257 s 压到 45 s 之后，第一瓶颈变成
// compressor + indexer（82 s / 30%），而其中 index_score 是唯一按 T×clen×4096 MAC 增长的部分。
// 拿整机 271 s 的 132K 去迭代太慢，所以这里做一个不依赖引擎、不加载模型、几秒钟出数的靶子。
//
// 参考内核是 ds4_kernels.dp.cpp:1216 index_score_kernel 的逐行复制（同一份解码、同一份累加顺序），
// 只把 cand 路径去掉（本基准不测候选裁剪）。因此两者的输出应当**逐位相等**，脚本会自己验。
//
// 用法：
//   ./index_score_bench                 # 默认扫 T=16, n = 4096/16384/66034
//   ./index_score_bench 16384 20        # 只跑 n=16384，各 20 轮
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <chrono>
#include <vector>

namespace {

constexpr int HD = 128;      // indexer.key_length
constexpr int HEADS = 32;    // indexer.head_count
constexpr size_t ROWB = 96;  // kv_row_bytes(kKvFp4p, 128) = (128/2 + 128/32 + 31)/32*32（已改成 32 B 对齐）

inline float e2m1_val14(uint32_t c) {   // ds4_kernels.dp.cpp:194
    return sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                        (unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))))
        .convert<float, sycl::rounding_mode::automatic>()[0];
}
inline float ue8m0_val(uint32_t b) { return sycl::bit_cast<float>(b << 23); }
inline float h2f(uint16_t b) {   // 与引擎 ds4_iq.dp.cpp:110 h2f 同形
    return sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(b))
        .convert<float, sycl::rounding_mode::automatic>()[0];
}

// ---------------------------------------------------------------- 参考：1 个位置 / work-item
struct KRef {
    const float *q;
    const float *w;
    const uint8_t *kc;
    int heads, n;
    float *out;
    long long ss;
    void operator()(sycl::nd_item<2> it) const {
        auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HEADS * HD + HEADS]>(it.get_group());
        const int t = (int) it.get_group(1);
        const int lr = (int) it.get_local_range(0), lid = (int) it.get_local_id(0);
        for (int i = lid; i < HEADS * HD; i += lr) qs[i] = q[(size_t) t * HEADS * HD + i];
        for (int i = lid; i < HEADS; i += lr) qs[HEADS * HD + i] = w[(size_t) t * 64 + i];
        it.barrier(sycl::access::fence_space::local_space);
        const int i = (int) it.get_group(0) * lr + lid;
        if (i >= n) return;
        const uint8_t *kr = kc + (size_t) i * ROWB;
        float acc[32];
#pragma unroll
        for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
        for (int c = 0; c < HD; c += 8) {
            const uint32_t cw = *(const uint32_t *) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
            float kv[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                if (h >= heads) break;
                const float *qh = qs + h * HD + c;
#pragma unroll
                for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            s += sycl::fmax(acc[h], 0.0f) * qs[HEADS * HD + h];
        }
        out[(size_t) t * ss + i] = s;
    }
};

// ---------------------------------------------------------------- 诊断：到底是哪一侧限制
// MODE 0：和参考一样读 fp4 键（80 B/行）
// MODE 1：**不读键**，kv 用一组常量 -> 量的是「FMA + 共享内存」这个内环本身的天花板
// MODE 2：键预先转成 f16（256 B/行）-> 去掉解码 ALU，但读的字节多 3.2 倍
template <int MODE>
struct KDiag {
    const float *q;
    const float *w;
    const uint8_t *kc;
    const uint16_t *k16;
    int heads, n;
    int rs;   // 键行跨距（字节）
    float *out;
    long long ss;
    void operator()(sycl::nd_item<2> it) const {
        auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HEADS * HD + HEADS]>(it.get_group());
        const int t = (int) it.get_group(1);
        const int lr = (int) it.get_local_range(0), lid = (int) it.get_local_id(0);
        for (int i = lid; i < HEADS * HD; i += lr) qs[i] = q[(size_t) t * HEADS * HD + i];
        for (int i = lid; i < HEADS; i += lr) qs[HEADS * HD + i] = w[(size_t) t * 64 + i];
        it.barrier(sycl::access::fence_space::local_space);
        const int i = (int) it.get_group(0) * lr + lid;
        if (i >= n) return;
        // MODE 4：引擎在 candidates 模式下的真实取法 —— 每个位置来自一个“块”里的偏移，
        // 块号是 top-k 出来的、不保证按位置排序，所以访问是散的。
        const int pos = (MODE == 4) ? ((int) (((long long) ((i >> 3) * 7919) % (long long) (n >> 3)) * 8 + (i & 7)))
                                    : i;
        const uint8_t *kr = kc + (size_t) pos * (size_t) (MODE == 3 ? rs : (int) ROWB);
        const uint16_t *k16r = k16 + (size_t) i * HD;
        float acc[32];
#pragma unroll
        for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
        for (int c = 0; c < HD; c += 8) {
            float kv[8];
            if (MODE == 1) {
#pragma unroll
                for (int x = 0; x < 8; ++x) kv[x] = 0.5f + 0.125f * (float) ((c + x) & 7);
            } else if (MODE == 2) {
                const sycl::uint4 raw = *(const sycl::uint4 *) (k16r + c);
                const uint16_t *b = (const uint16_t *) &raw;
#pragma unroll
                for (int x = 0; x < 8; ++x) kv[x] = h2f(b[x]);
            } else {
                const uint32_t cw = *(const uint32_t *) (kr + c / 2);
                const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
                for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
            }
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                const float *qh = qs + h * HD + c;
#pragma unroll
                for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; ++h) s += sycl::fmax(acc[h], 0.0f) * qs[HEADS * HD + h];
        out[(size_t) t * ss + i] = s;
    }
};

// ---------------------------------------------------------------- 原型：2 个位置 / work-item
// q 从共享内存里取一次、给两个位置复用 -> 「每次 FMA 伴随的 SLM load 数」从 1 降到 0.5，
// 而键的解码次数不变（仍然每个位置一份）。逐位置的累加顺序与参考完全一致，所以结果应当逐位相等。
struct KP2 {
    const float *q;
    const float *w;
    const uint8_t *kc;
    int heads, n;
    float *out;
    long long ss;
    static inline void dot_row(const uint8_t *kr, const float *qs, int heads, float *acc) {
#pragma unroll 2
        for (int c = 0; c < HD; c += 8) {
            const uint32_t cw = *(const uint32_t *) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
            float kv[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                if (h >= heads) break;
                const float *qh = qs + h * HD + c;
#pragma unroll
                for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
            }
        }
    }
    static inline float reduce(const float *acc, const float *qs, int heads) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            s += sycl::fmax(acc[h], 0.0f) * qs[HEADS * HD + h];
        }
        return s;
    }
    void operator()(sycl::nd_item<2> it) const {
        auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HEADS * HD + HEADS]>(it.get_group());
        const int t = (int) it.get_group(1);
        const int lr = (int) it.get_local_range(0), lid = (int) it.get_local_id(0);
        for (int i = lid; i < HEADS * HD; i += lr) qs[i] = q[(size_t) t * HEADS * HD + i];
        for (int i = lid; i < HEADS; i += lr) qs[HEADS * HD + i] = w[(size_t) t * 64 + i];
        it.barrier(sycl::access::fence_space::local_space);
        const int base = (int) it.get_group(0) * lr * 2;
        const int i0 = base + lid, i1 = i0 + lr;
        if (i0 >= n) return;
        float a0[32], a1[32];
#pragma unroll
        for (int h = 0; h < 32; ++h) a0[h] = a1[h] = 0.0f;
        dot_row(kc + (size_t) i0 * ROWB, qs, heads, a0);
        if (i1 < n) dot_row(kc + (size_t) i1 * ROWB, qs, heads, a1);
        out[(size_t) t * ss + i0] = reduce(a0, qs, heads);
        if (i1 < n) out[(size_t) t * ss + i1] = reduce(a1, qs, heads);
    }
};

double bench(std::function<void()> run, int reps) {
    run();   // 预热
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) run();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

}  // namespace

int main(int argc, char **argv) {
    std::vector<int> ns;
    int reps = 10;
    if (argc >= 2) ns.push_back(std::atoi(argv[1]));
    else ns = {4096, 16384, 66034};
    if (argc >= 3) reps = std::max(1, std::atoi(argv[2]));

    const int T = 16;                  // kWin：prompt chunk 路径的 query slab 上限
    const long long ss = 393280;       // max_context + 64：引擎真实的 out 行步长

    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::printf("indexer shape: T=%d queries, heads=%d, hd=%d, fp4 keys 80 B/row, out stride %lld\n\n", T, HEADS, HD,
                ss);

    float *dq = sycl::malloc_device<float>((size_t) T * HEADS * HD, q);
    float *dw = sycl::malloc_device<float>((size_t) T * 64, q);
    float *dout_r = sycl::malloc_device<float>((size_t) T * ss, q);
    float *dout_p = sycl::malloc_device<float>((size_t) T * ss, q);
    float *dout_n = sycl::malloc_device<float>((size_t) T * ss, q);
    float *dout_h = sycl::malloc_device<float>((size_t) T * ss, q);

    // 合成数据：合法的 UE8M0 scale（不能是 0/NaN）
    std::vector<float> hq((size_t) T * HEADS * HD), hw((size_t) T * 64);
    for (auto &v : hq) v = (float) (rand() % 2001 - 1000) / 1000.0f;
    for (auto &v : hw) v = (float) (rand() % 1001) / 1000.0f;
    q.memcpy(dq, hq.data(), hq.size() * 4).wait();
    q.memcpy(dw, hw.data(), hw.size() * 4).wait();

    std::printf("%-9s %-23s %-23s %-10s\n", "n", "ref (T=1/wi)", "P2 (T=2/wi)", "speedup");
    std::printf("%-9s %-23s %-23s %-10s\n", "", "ms      GFLOP/s", "ms      GFLOP/s", "");
    for (int n : ns) {
        uint8_t *dk = sycl::malloc_device<uint8_t>((size_t) n * ROWB, q);
        {
            std::vector<uint8_t> hk((size_t) n * ROWB);
            for (auto &v : hk) v = (uint8_t) (rand() & 0xff);
            for (int i = 0; i < n; ++i)   // 每行最后 4 B 是 UE8M0 scale：0 = 0，别用随机值
                for (int s = 0; s < 4; ++s) hk[(size_t) i * ROWB + HD / 2 + s] = (uint8_t) (120 + (i & 7));
            q.memcpy(dk, hk.data(), hk.size()).wait();
        }
        // f16 键（MODE 2 用）：每行 128 个 half
        uint16_t *dk16 = sycl::malloc_device<uint16_t>((size_t) n * HD, q);
        {
            std::vector<uint16_t> hk16((size_t) n * HD);
            for (size_t v = 0; v < hk16.size(); ++v)
                hk16[v] = sycl::bit_cast<unsigned short, sycl::half>(sycl::half(0.25f + (float) (v % 13) * 0.0625f));
            q.memcpy(dk16, hk16.data(), hk16.size() * 2).wait();
        }
        const int lr = 256;
        const int nb1 = (n + lr - 1) / lr, nb2 = (n + lr * 2 - 1) / (lr * 2);

        auto run_ref = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb1 * lr, T), sycl::range<2>(lr, 1)),
                           KRef{dq, dw, dk, HEADS, n, dout_r, ss})
                .wait();
        };
        auto run_p2 = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb2 * lr, T), sycl::range<2>(lr, 1)),
                           KP2{dq, dw, dk, HEADS, n, dout_p, ss})
                .wait();
        };
        auto run_noload = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb1 * lr, T), sycl::range<2>(lr, 1)),
                           KDiag<1>{dq, dw, dk, dk16, HEADS, n, (int) ROWB, dout_n, ss})
                .wait();
        };
        auto run_f16 = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb1 * lr, T), sycl::range<2>(lr, 1)),
                           KDiag<2>{dq, dw, dk, dk16, HEADS, n, (int) ROWB, dout_h, ss})
                .wait();
        };
        // 对齐跨距的 fp4 行（数据完全相同，只是每行占 stride 字节）
        auto pad_buf = [&](int stride) {
            uint8_t *dkp = sycl::malloc_device<uint8_t>((size_t) n * stride, q);
            std::vector<uint8_t> hkp((size_t) n * stride, 0);
            std::vector<uint8_t> src((size_t) n * ROWB);
            q.memcpy(src.data(), dk, src.size()).wait();
            for (int i = 0; i < n; ++i) std::memcpy(&hkp[(size_t) i * stride], &src[(size_t) i * ROWB], ROWB);
            q.memcpy(dkp, hkp.data(), hkp.size()).wait();
            return dkp;
        };
        uint8_t *dkp96 = pad_buf(96), *dkp128 = pad_buf(128);
        auto run_gather = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb1 * lr, T), sycl::range<2>(lr, 1)),
                           KDiag<4>{dq, dw, dk, dk16, HEADS, n, (int) ROWB, dout_n, ss})
                .wait();
        };
        auto run_pad96 = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb1 * lr, T), sycl::range<2>(lr, 1)),
                           KDiag<3>{dq, dw, dkp96, dk16, HEADS, n, 96, dout_n, ss})
                .wait();
        };
        auto run_pad = [&] {
            q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nb1 * lr, T), sycl::range<2>(lr, 1)),
                           KDiag<3>{dq, dw, dkp128, dk16, HEADS, n, 128, dout_n, ss})
                .wait();
        };
        const double mr = bench(run_ref, reps), mp = bench(run_p2, reps);
        const double mn = bench(run_noload, reps), mh = bench(run_f16, reps), md = bench(run_pad, reps),
                     md96 = bench(run_pad96, reps), mg = bench(run_gather, reps);
        // 逐位校验（两者的累加顺序相同，应当完全相等）
        {
            auto run_all = [&] {
                run_ref();
                run_p2();
            };
            run_all();
            std::vector<float> a((size_t) T * n), b((size_t) T * n);
            for (int t = 0; t < T; ++t) {
                q.memcpy(a.data() + (size_t) t * n, dout_r + (size_t) t * ss, (size_t) n * 4).wait();
                q.memcpy(b.data() + (size_t) t * n, dout_p + (size_t) t * ss, (size_t) n * 4).wait();
            }
            size_t diff = 0;
            float mx = 0;
            for (size_t i = 0; i < a.size(); ++i)
                if (std::memcmp(&a[i], &b[i], 4) != 0) {
                    ++diff;
                    mx = std::max(mx, std::fabs(a[i] - b[i]));
                }
            std::printf("   bit-exact: %zu / %zu differ, max|err| = %g\n", diff, a.size(), mx);
        }
        const double macs = (double) T * n * HEADS * HD;
        std::printf("%-9d %8.2f  %10.1f        %8.2f  %10.1f        %.2fx\n", n, mr, 2 * macs / mr / 1e6, mp,
                    2 * macs / mp / 1e6, mr / mp);
        std::printf("          diag: noload %6.2f (%7.1f)  f16 %6.2f (%7.1f)  fp4@96B %6.2f (%7.1f)  fp4@128B %6.2f (%7.1f)\n",
                    mn, 2 * macs / mn / 1e6, mh, 2 * macs / mh / 1e6, md96, 2 * macs / md96 / 1e6, md,
                    2 * macs / md / 1e6);
        std::printf("          gather(散取, 引擎 candidates 模式) %6.2f ms (%7.1f GFLOP/s) = 连取的 %.2fx\n", mg,
                    2 * macs / mg / 1e6, mr / mg);
        sycl::free(dkp96, q);
        sycl::free(dkp128, q);
        sycl::free(dk, q);
        sycl::free(dk16, q);
    }
    std::printf("\n（GFLOP/s 按 2 FLOP/MAC 计；候选裁剪在 clen>16384 生效，所以 16384 那一行才是 132K 的真实单 query 成本）\n");
    sycl::free(dq, q);
    sycl::free(dw, q);
    sycl::free(dout_r, q);
    sycl::free(dout_p, q);
    sycl::free(dout_n, q);
    sycl::free(dout_h, q);
    return 0;
}
