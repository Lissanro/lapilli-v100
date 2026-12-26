// src/prefill/peer_share_cuts.hpp - (Lapilli) how a layer of a second card's share is cut (peer_share.cpp): the parts its bytes cross the
// links in, the bytes of its sums, the groups of its experts, a long run's pieces. Numbers alone, no call to a card.
#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace basalt::prefill::peer_parts {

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

// the sums of `n` tokens as they cross: FP32, FP16 rows with a power of two each, or 10 bits a value
inline bool packed(const PeerShare::Dims& d) { return d.sums16 || d.sums10; }
inline size_t sums_bytes(const PeerShare::Dims& d, int n) {
    return (size_t) n * (d.sums10 ? kernels::b10_row_bytes(d.n_embd) : (size_t) d.n_embd * (d.sums16 ? 2 : 4) + (d.sums16 ? 4 : 0));
}

// The parts the sums of a run leave in, each read by the main card while the next ones cross: whole rows of 10 bits a value, FP32 rows with
// Dims::f16, and those of Dims::lean, packed in `slots` places of `slot` bytes over the activations. The others leave whole.
struct SumParts {
    int tokens = 0, each = 0, parts = 1, slots = 0;
    size_t slot = 0;
    // the most tokens a lean part has: sixteen rows and their scales at a time, so that every part starts 16-byte aligned
    static int most(const PeerShare::Dims& d) { return (int) (d.act_bytes / sums_bytes(d, 16)) * 16; }
    static bool fit(const PeerShare::Dims& d) { return (int64_t) most(d) * kMaxParts >= (int64_t) d.max_tokens; }
    SumParts(const PeerShare::Dims& d, int n_tokens) : tokens(n_tokens) {
        if (d.sums10 || d.lean || (d.f16 && !packed(d))) parts = link_parts(n_tokens);
        if (!d.lean) return;
        each = std::min(((n_tokens + parts - 1) / parts + 15) / 16 * 16, most(d));
        parts = (n_tokens + each - 1) / each;
        slot = sums_bytes(d, each);
        slots = (int) (d.act_bytes / slot);
    }
    int first(int k) const { return each > 0 ? std::min(k * each, tokens) : (int) ((int64_t) tokens * k / parts); }
};

inline int64_t max_launches(const PeerShare::Dims& d) {
    // a launch closes at its rows, at its experts, or splits an expert: at most one launch more per expert
    return (d.max_rows + d.launch_rows - 1) / d.launch_rows + d.n_expert + 1;
}

// A long run's pieces, as their first tokens and the end: equal ones of at most `most` tokens, but for the first and the last,
// which are halves: the first sums leave sooner, and fewer are read after the last ones came.
inline std::vector<int> piece_cuts(int n_tokens, int most) {
    const int whole = (n_tokens + most - 1) / most, len = (n_tokens + whole - 1) / whole;
    std::vector<int> cut{0};
    for (int t = whole > 1 ? (len + 1) / 2 : len; t < n_tokens; t += len) cut.push_back(t);
    cut.push_back(n_tokens);
    return cut;
}

// The groups of `experts`: [first, end) runs of at most `per` experts, a new one also at an expert that starts one.
inline std::vector<std::pair<size_t, size_t>> cut_groups(const std::vector<PeerShare::Expert>& experts, int per) {
    std::vector<std::pair<size_t, size_t>> g;
    for (size_t i = 0; i < experts.size(); ++i)
        if (g.empty() || experts[i].group || i - g.back().first == (size_t) per) g.push_back({i, i + 1});
        else g.back().second = i + 1;
    return g;
}

}  // namespace basalt::prefill::peer_parts
