// tests/models/mistral5/prompt_v70_parity.cpp - (Lapilli, V100) a prompt chunk's steps between its products (kernels/prompt_v70.hpp).
// Synthetic rows, no model.
//
// (1) rows_f16: fp16 to nearest even, held to +-65504, nothing below its normal numbers; rows_rest: with it, a value's first 22 bits.
// (2) gdp_gate_norm_f16, latent_sum with latent_norm_f16, and stream_step's fp16 reads: the fp32 kernels' values, rounded by that rule, to the bit.
// (3) latent_sum with the experts' rows in another order, and with some of them summed on the second card.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "models/mistral5/kernels/prompt_v70.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::models::mistral5;
using basalt::prefill::v70::rows_f16;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
void judge(int64_t wrong, int64_t of, const char* what) {
    std::printf("  %s %s: %lld of %lld wrong\n", wrong ? "FAIL" : "ok  ", what, (long long) wrong, (long long) of);
    g_fail += wrong != 0;
}
constexpr size_t kGuard = 64;   // values past an output, which stay as they were

template <class T>
struct Buf {   // a card's array, with a guard past its end
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t count) : n(count) {
        ck(cudaMalloc(&p, (n + kGuard) * sizeof(T)), "malloc");
        ck(cudaMemset(p, 0xA5, (n + kGuard) * sizeof(T)), "memset");
    }
    explicit Buf(const std::vector<T>& v) : Buf(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "up"); }
    Buf(const Buf&) = delete;
    ~Buf() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n + kGuard);
        ck(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost), "down");
        const auto* const b = reinterpret_cast<const unsigned char*>(v.data() + n);
        if (std::any_of(b, b + kGuard * sizeof(T), [](unsigned char c) { return c != 0xA5; })) {
            std::printf("  FAIL written past the end of an output\n");
            ++g_fail;
        }
        v.resize(n);
        return v;
    }
};

double value(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const double v = e == 31 ? (m ? std::numeric_limits<double>::quiet_NaN() : HUGE_VAL) : e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
    return h >> 15 ? -v : v;
}
double nearest(double v) {   // the rule of (1), from its definition
    if (std::fabs(v) >= 65504.0) return std::copysign(65504.0, v);
    const int e = (v == 0.0 ? -14 : std::max(std::ilogb(v), -14)) - 10;
    const double r = std::ldexp(std::nearbyint(std::ldexp(v, -e)), e);
    return std::fabs(r) < std::ldexp(1.0, -14) ? 0.0 : r;
}
int64_t differ(const std::vector<uint16_t>& h, const std::vector<float>& x) {
    int64_t n = 0;
    for (size_t i = 0; i < h.size(); ++i) n += !(value(h[i]) == nearest(x[i]));
    return n;
}
std::vector<float> normal(size_t n, float mean, float dev, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(mean, dev);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

void rows() {
    const int n = 256 * 700 + 77;
    std::vector<float> x = normal((size_t) n, 0.f, 1.f, 1);
    std::mt19937 rng(2);
    for (float& v : x) v = std::ldexp(v, (int) (rng() % 40) - 22);
    const float edges[] = {0.f,        65504.f,     65519.9f, 65520.f,     1e30f,          -1e30f,        6.103515625e-05f,
                           6.1035e-05f, 6.1005e-05f, 1e-40f,   0.33325195f, 1.00048828125f, 1.00146484375f};
    std::copy(std::begin(edges), std::end(edges), x.begin());
    Buf<float> dx(x);
    Buf<uint16_t> h((size_t) n);
    rows_f16(dx.p, h.p, n, nullptr);
    const std::vector<uint16_t> hi = h.host();
    judge(differ(hi, x), n, "rows_f16");
    rows_rest(dx.p, h.p, n, nullptr);
    const std::vector<uint16_t> lo = h.host();
    int64_t wrong = 0;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(x[(size_t) i]) > 1500.f) continue;   // past any row's values: 4,096 times the rest passes 65504
        const double both = value(hi[(size_t) i]) + value(lo[(size_t) i]) / kRestTimes;
        wrong += !(std::fabs(both - x[(size_t) i]) <= std::ldexp(std::fabs((double) x[(size_t) i]), -22) + std::ldexp(1.0, -26));
    }
    judge(wrong, n, "rows_rest, 22 bits");
    float nan = std::numeric_limits<float>::quiet_NaN();
    Buf<float> dn(std::vector<float>{nan});
    Buf<uint16_t> hn(1);
    rows_f16(dn.p, hn.p, 1, nullptr);
    judge(!std::isnan(value(hn.host()[0])), 1, "rows_f16, a NaN");
}

void gate_norm() {
    const int R = 700;
    const GdpShape s{24, 3, 4};
    const int64_t C = (int64_t) s.heads * kGdpV, ld = C + 128;
    Buf<float> x(normal((size_t) (R * C), 0.f, 3.f, 3)), gate(normal((size_t) (R * ld), 0.f, 2.f, 4)), w(normal((size_t) C, 1.f, 0.3f, 5));
    Buf<float> y((size_t) (R * C));
    Buf<uint16_t> h((size_t) (R * C));
    Buf<uint8_t> codes((size_t) (R * C / 32 * 36));
    gdp_gate_norm(x.p, gate.p, ld, w.p, 1e-5f, R, s, y.p, codes.p, GdpCodes::Q8_1, nullptr);
    gdp_gate_norm_f16(x.p, gate.p, ld, w.p, 1e-5f, R, s, h.p, nullptr);
    judge(differ(h.host(), y.host()), R * C, "gdp_gate_norm_f16 is gdp_gate_norm");
}

void combine() {
    const int T = 900, K = 10, W = 768;
    const size_t P = (size_t) T * K;
    const std::vector<float> e = normal(P * W, 0.f, 1.f, 6), away = normal((size_t) T * W, 0.f, 1.f, 8);
    std::vector<float> w = normal(P, 0.f, 0.3f, 7), norm = normal(W, 1.5f, 0.3f, 9);
    for (float& v : w) v = std::fabs(v);
    std::vector<int32_t> same(P);
    std::iota(same.begin(), same.end(), 0);
    Buf<float> de(e), dw(w), da(away), dn(norm), y((size_t) T * W);
    Buf<int32_t> ds(same);
    Buf<float> sum((size_t) T * W);
    Buf<uint16_t> h((size_t) T * W);
    const auto both = [&](const float* rows, const int32_t* map, const float* other) {
        latent_sum(rows, map, dw.p, T, K, W, sum.p, nullptr);
        latent_norm_f16(sum.p, other, T, W, dn.p, 1e-5f, h.p, nullptr);
        sum.host();   // (its guard)
        return h.host();
    };
    latent_combine(de.p, dw.p, T, K, W, dn.p, 1e-5f, y.p, nullptr);
    const std::vector<uint16_t> want = both(de.p, ds.p, nullptr);
    judge(differ(want, y.host()), (int64_t) T * W, "latent_sum and latent_norm_f16 are latent_combine");

    std::mt19937 rng(10);
    std::vector<int32_t> at = same;
    std::shuffle(at.begin(), at.end(), rng);
    std::vector<float> moved(e.size());
    for (size_t p = 0; p < P; ++p) std::copy_n(e.begin() + (ptrdiff_t) (p * W), W, moved.begin() + (ptrdiff_t) ((size_t) at[p] * W));
    Buf<float> dm(moved);
    Buf<int32_t> dt(at);
    const std::vector<uint16_t> got = both(dm.p, dt.p, nullptr);
    judge((int64_t) std::inner_product(got.begin(), got.end(), want.begin(), 0LL, std::plus<>(), std::not_equal_to<>()), (int64_t) T * W,
          "latent_sum, rows in expert order");

    for (size_t p = 0; p < P; ++p)
        if (rng() % 3 != 0 || p / K == 2) at[p] = -1;   // a second card's; all of the third token's
    Buf<int32_t> dl(at);
    const std::vector<uint16_t> two = both(dm.p, dl.p, da.p);
    int64_t wrong = 0;
    std::vector<double> v(W);
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            v[(size_t) i] = away[(size_t) t * W + i];
            for (int k = 0; k < K; ++k)
                if (const int32_t r = at[(size_t) t * K + k]; r >= 0) v[(size_t) i] += (double) w[(size_t) t * K + k] * moved[(size_t) r * W + i];
            ss += v[(size_t) i] * v[(size_t) i];
        }
        for (int i = 0; i < W; ++i) {
            const double q = v[(size_t) i] / std::sqrt(ss / W + 1e-5) * norm[(size_t) i];
            wrong += !(std::fabs(value(two[(size_t) t * W + i]) - q) <= std::fabs(q) / 2048 + 7.2e-5);
        }
    }
    judge(wrong, (int64_t) T * W, "latent_norm_f16, two cards");
}

void reads() {
    const int R = 200, E = 3072;
    const size_t n = (size_t) R * E;
    const std::vector<float> streams = normal(n * kStreams, 0.f, 1.f, 11);
    Buf<float> u(normal(n, 0.f, 1.f, 12)), u2(normal(n, 0.f, 1.f, 13)), n1(normal(E, 0.5f, 0.1f, 14)), n2(normal(E, 0.4f, 0.1f, 15));
    Buf<float> write(std::vector<float>{0.3f, -1.f, 2.f}), retain(std::vector<float>{1.f, 0.2f, -0.5f});
    Buf<float> l1(std::vector<float>{0.1f, 2.f, -1.f}), l2(std::vector<float>{-0.7f, 0.f, 1.f});
    Buf<float> s1(streams), s2(streams), s3(streams), a(n), b(n), c(n);
    Buf<uint16_t> h(n), h1(n);
    StreamRead one{l1.p, n1.p, a.p}, two{l2.p, n2.p, b.p};
    const StreamRead both[2] = {one, two};
    stream_step(s1.p, u.p, u2.p, write.p, retain.p, 0.5f, both, 2, 1e-5f, R, E, nullptr);
    StreamRead mixed[2] = {{l1.p, n1.p, c.p}, {l2.p, n2.p}};
    mixed[1].out_f16 = h.p;
    stream_step(s2.p, u.p, u2.p, write.p, retain.p, 0.5f, mixed, 2, 1e-5f, R, E, nullptr);
    StreamRead alone{l1.p, n1.p};
    alone.out_f16 = h1.p;
    stream_step(s3.p, u.p, u2.p, write.p, retain.p, 0.5f, &alone, 1, 1e-5f, R, E, nullptr);
    const auto same = [](const std::vector<float>& x, const std::vector<float>& y) { return std::memcmp(x.data(), y.data(), x.size() * 4) == 0; };
    const std::vector<float> ya = a.host(), ys = s1.host();
    judge(!same(ys, s2.host()) + !same(ys, s3.host()) + !same(ya, c.host()), 3, "stream_step, the streams and an fp32 read beside an fp16 one");
    judge(differ(h.host(), b.host()) + differ(h1.host(), ya), (int64_t) (2 * n), "stream_step, fp16 reads");
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("no card: skipped\n");
        return 77;
    }
    rows();
    gate_norm();
    combine();
    reads();
    ck(cudaGetLastError(), "the kernels");
    std::printf("%s\n", g_fail ? "FAILED" : "all good");
    return g_fail != 0;
}
