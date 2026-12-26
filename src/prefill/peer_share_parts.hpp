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

// The bytes of a launch's hidden row, and of the main card's buffer for kQuantRows rows of activations on their way to the host (rows of
// fp16 leave from the caller's: none).
inline size_t hidden_row(const PeerShare::Dims& d) { return (size_t) d.n_ff * (d.f16 ? 2 : 4); }
inline size_t outgoing_bytes(const PeerShare::Dims& d) {
    return d.f16 ? 0 : mmq::q8_bytes(kQuantRows, d.n_embd);
}

// (V100) Activations that cross as rows of fp16 (Dims::f16), some rows a part: where part k of n rows starts, in bytes.
inline size_t f16_part(const PeerShare::Dims& d, int n, int k, int parts) {
    return (size_t) ((int64_t) n * k / parts) * (size_t) d.n_embd * 2;
}
// The rows x [n][n_embd] to the host's `to`, on `s`: an event of `part` behind each part, `all` behind them.  Returns how many parts.  `back`, the
// sums' stream, comes after them: once `join` has waited for it x is the caller's again, even when nothing on the second card read these rows.
inline int f16_out(const PeerShare::Dims& d, const void* x, int n, void* to, const cudaEvent_t* part, cudaEvent_t all, cudaStream_t s,
                   cudaStream_t back, cudaError_t& e) {
    const auto take = [&](cudaError_t r) { if (e == cudaSuccess) e = r; };
    const int parts = link_parts(n);
    for (int k = 0; k < parts; ++k) {
        const size_t a = f16_part(d, n, k, parts), z = f16_part(d, n, k + 1, parts);
        take(cudaMemcpyAsync((uint8_t*) to + a, (const uint8_t*) x + a, z - a, cudaMemcpyDeviceToHost, s));
        take(cudaEventRecord(part[k], s));
    }
    take(cudaEventRecord(all, s));
    take(cudaStreamWaitEvent(back, all, 0));
    const cudaError_t q = cudaStreamQuery(s);
    if (q != cudaErrorNotReady) take(q);
    return parts;
}
// The FP32 sums of `n` tokens from mapped host memory into the caller's rows, on the main card's `s`: by a kernel, which does not queue behind the
// experts' copies on a copy engine.  With Dims::f16 none are copied there, and the engine leaves the multiprocessors to the caller's kernels.
inline cudaError_t sums_back(const PeerShare::Dims& d, float* to, const float* from, int n, cudaStream_t s) {
    const int64_t values = (int64_t) n * d.n_embd;
    if (d.f16) return cudaMemcpyAsync(to, from, (size_t) values * 4, cudaMemcpyHostToDevice, s);
    kernels::copy_from_mapped(to, from, values, s);
    return cudaSuccess;   // (a launch's error is the caller's to read)
}
inline bool f16_fits(const PeerShare::Dims& d, std::string& err) {
    if (!d.f16 || (d.v70 && d.combine && d.pieces <= 1 && d.act_bytes >= (size_t) d.max_tokens * (size_t) d.n_embd * 2)) return true;
    err = "peer share: rows of fp16 are for a V100's own products and their sums, in one piece, two bytes a value";
    return false;
}

}  // namespace basalt::prefill::peer_parts
