// src/models/gemma4/card_bytes.hpp - (Lapilli) the device memory a Gemma 4 pack's tensors take, one allocation each: what the
// start asks the card for (Gemma4Model::mat, small and the drafter's index) and what the dry run adds up, by one rule.
#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/head_index_build.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "models/gemma4/pack.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::gemma4 {

constexpr int kTypeF8 = 44;

/// The bytes the start asks the card for tensor `t`: its own, or for an F8 matrix with `q8` (a card without FP8 tensor cores)
/// its codes and after them the scales of its Q8 form (Gemma4Model::to_q8).
inline uint64_t card_bytes(const TensorRef& t, bool q8) {
    if (!q8 || t.type != kTypeF8 || t.shape.size() != 2 || t.shape[0] == 0) return t.bytes;
    const int64_t K = (int64_t) t.shape[0], rows = (int64_t) (t.bytes / t.shape[0]);
    return ((uint64_t) basalt::kernels::wgemm::q8_cols_bytes(rows, K) + 255) & ~(uint64_t) 255;
}

/// The bytes of the index of the drafter's head, which the start builds with `q8`; 0: a head of these sizes has none.
inline uint64_t draft_index_bytes(const Geometry& g, bool q8) {
    const int64_t V = g.n_vocab, DE = g.drafter.n_embd;
    return q8 && basalt::kernels::head_index_fits(V, DE) ? basalt::kernels::head_index_bytes(V, DE) : 0;
}

/// The device memory tensor `name` of the pack's table takes at the start: none for the token embedding (host memory), nor
/// for the assistant's when it does not draft.
inline uint64_t table_bytes(const std::string& name, const TensorRef& t, bool drafter, bool q8) {
    if (name == "token_embd.weight" || (name.starts_with("assistant.") && !drafter)) return 0;
    return core::cuda_malloc_bytes(card_bytes(t, q8));
}

}  // namespace basalt::models::gemma4
