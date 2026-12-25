// src/prefill/peer_share_parts.hpp - (Lapilli) how a layer's activations and sums cross the two links of a second card's share
// (peer_share.cpp): in what form, and in how many parts.
#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace basalt::prefill::peer_parts {

// The main card quantizes a layer's activations this many rows at a time into its own memory and its copy engine moves
// them to the host: a kernel writing to mapped host memory would hold the main card's SMs for the whole transfer.
constexpr int64_t kQuantRows = 2048;
// (Lapilli) blocks of the kernel that reads the sums out of mapped host memory while the main card's other kernels run: enough to
// fill a x16 link, some 16 KB on their way, and no more. Every request past that waits in the card's memory system, and all the
// other kernels' behind it: beside 1,600 blocks a product took twice its time, a pass over memory four times.
constexpr int kReadBlocks = 16;
// (Lapilli) The activations cross two links on their way to the second card, the sums two on their way back: in up to this many
// parts, of kPartTokens tokens at least, the second link carries one while the first brings the next. Whole, each link waited for the
// other to be done. BASALT_PEER_PARTS sets the most (1: whole).
constexpr int kMaxParts = 8, kPartTokens = 64;
inline int link_parts(int n_tokens) {
    static const int most = [] {
        const char* e = std::getenv("BASALT_PEER_PARTS");
        return e != nullptr ? std::clamp(std::atoi(e), 1, kMaxParts) : kMaxParts;
    }();
    return std::clamp(n_tokens / kPartTokens, 1, most);
}

// the type a layer's activations cross for
inline int act_type(const PeerShare::Layer& L) { return L.v70 ? v70::kActType : L.gu_type; }

// the sums of `n` tokens as they cross: FP32, FP16 rows with a power of two each, or 10 bits a value
inline bool packed(const PeerShare::Dims& d) { return d.sums16 || d.sums10; }
inline size_t sums_bytes(const PeerShare::Dims& d, int n) {
    return (size_t) n * (d.sums10 ? kernels::b10_row_bytes(d.n_embd) : (size_t) d.n_embd * (d.sums16 ? 2 : 4) + (d.sums16 ? 4 : 0));
}
inline void pack_sums(const PeerShare::Dims& d, const float* acc, void* out, int n, void* s) {
    if (d.sums10) kernels::rows_to_b10(acc, out, n, d.n_embd, s);
    else kernels::rows_to_f16_scaled(acc, (uint16_t*) out, (float*) ((uint8_t*) out + (size_t) n * (size_t) d.n_embd * 2), n, d.n_embd, s);
}
inline void unpack_sums(const PeerShare::Dims& d, float* dst, const void* src, int n, void* s, int max_blocks) {
    if (d.sums10) kernels::rows_from_b10_mapped(dst, src, n, d.n_embd, s, max_blocks);
    else
        kernels::rows_from_f16_scaled_mapped(dst, src, (const float*) ((const uint8_t*) src + (size_t) n * (size_t) d.n_embd * 2), n, d.n_embd,
                                             s, max_blocks);
}

// The bytes of a launch's hidden row, and of the main card's buffer for kQuantRows rows of activations on their way to the host.
inline size_t hidden_row(const PeerShare::Dims& d) { return (size_t) d.n_ff * (d.f16 ? 2 : 4); }
inline size_t outgoing_bytes(const PeerShare::Dims& d) {
    return d.f16 ? (size_t) kQuantRows * (size_t) d.n_embd * 2 : mmq::q8_bytes(kQuantRows, d.n_embd);
}

// (V100) Activations that cross as rows of fp16 (Dims::f16), some rows a part: where part k of n rows starts, in bytes.
inline size_t f16_part(const PeerShare::Dims& d, int n, int k, int parts) {
    return (size_t) ((int64_t) n * k / parts) * (size_t) d.n_embd * 2;
}
// The rows x [n][n_embd] through the main card's `out` to the host's `to`, on `s`: an event of `part` behind each part, `all` behind them.  Returns
// how many parts.
inline int f16_out(const PeerShare::Dims& d, const float* x, int n, void* out, void* to, const cudaEvent_t* part, cudaEvent_t all, cudaStream_t s,
                   cudaError_t& e) {
    const auto take = [&](cudaError_t r) { if (e == cudaSuccess) e = r; };
    const int parts = link_parts(n);
    const size_t row = (size_t) d.n_embd * 2;
    for (int k = 0; k < parts; ++k) {
        const int64_t z = (int64_t) n * (k + 1) / parts;
        for (int64_t a = (int64_t) n * k / parts, m = 0; a < z; a += m) {
            m = std::min(kQuantRows, z - a);
            v70::rows_f16(x + (size_t) a * (size_t) d.n_embd, (uint16_t*) out, m * d.n_embd, s);
            take(cudaMemcpyAsync((uint8_t*) to + (size_t) a * row, out, (size_t) m * row, cudaMemcpyDeviceToHost, s));
        }
        take(cudaEventRecord(part[k], s));
    }
    take(cudaEventRecord(all, s));
    const cudaError_t q = cudaStreamQuery(s);
    if (q != cudaErrorNotReady) take(q);
    return parts;
}
inline bool f16_fits(const PeerShare::Dims& d, std::string& err) {
    if (!d.f16 || (d.v70 && d.pieces <= 1 && d.act_bytes >= (size_t) d.max_tokens * (size_t) d.n_embd * 2)) return true;
    err = "peer share: rows of fp16 are for a V100's own products, in one piece, two bytes a value";
    return false;
}

}  // namespace basalt::prefill::peer_parts
