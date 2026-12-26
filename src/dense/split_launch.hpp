// src/dense/split_launch.hpp - the order a layer split's cards are launched in for one window (forward_window, forward_batch).
//
// (Lapilli) A card's graph waits, on the card, for the rows of the card before it, and a card before the last waits again for the rows
// that come back. With every graph there the later cards go first. A card with no memory for its graph has its kernels launched one by
// one, and a kernel's first launch can wait for its card to idle: for ever, behind a wait for work that is not launched yet. The cards then
// go in their order, each right after the hand-off of the card before it.
#pragma once

#include <functional>

namespace basalt::dense {

/// `graphs[c]`: whether card c's graph is there (the caller has made the missing ones, before any card is launched). `replay(c)` launches
/// it; `direct(c, next)` launches card c's kernels, calling `next` right after its hand-off (the last card has none). `release` ends every
/// wait: a window that fails leaves no card waiting, which the engine's teardown would wait for.
template <class Replay, class Direct, class Release>
bool launch_split(int cards, const bool* graphs, Replay&& replay, Direct&& direct, Release&& release) {
    bool all = true;
    for (int c = 0; c < cards; ++c) all = all && graphs[c];
    bool ok = true;
    if (all) {
        for (int c = cards - 1; ok && c >= 0; --c) ok = replay(c);
        if (!ok) release();
        return ok;
    }
    const std::function<void(int)> from = [&](int c) {
        if (c == cards || !ok) return;
        const std::function<void()> next = [&] { from(c + 1); };
        const bool ran = graphs[c] ? replay(c) : direct(c, next);
        ok = ok && ran;
        if (graphs[c]) next();
        if (!ok) release();   // before the rest of an earlier card's kernels, which wait for this one's rows
    };
    from(0);
    return ok;
}

}  // namespace basalt::dense
