// src/dense/window_graphs.hpp - the graphs of the dense stack's windows: a window captured for the next ones of its shape, and the cards
// of a layer split, whose graphs wait for each other (split_launch.hpp).
#pragma once

#include "forward_ops.hpp"
#include "split_launch.hpp"

namespace basalt::dense {
namespace forward_detail {

// (Lapilli) What `body` launches, captured as `exec` for the next windows of its shape: nothing of it runs. With no device memory left for
// the graph, `exec` stays null and the windows go on as launched, st.graph_pause of them before the capture is tried again.
template <class Body>
static inline bool capture_next(SessionState& st, cudaGraphExec_t& exec, cudaStream_t s, Body&& body, const char* what, std::string& err) {
    if (st.graph_pause.take()) return true;
    core::ExecCapture graph(exec);
    std::string why;
    const core::CaptureRun made = core::capture_only(graph, s, body, [&](std::string&) {
        (void) cudaGetLastError();
        if (st.graph_pause.start())
            basalt::log::warn("basalt dense", "no device memory for a window's graph: its kernels are launched one by one");
        return true;
    }, why);
    if (made != core::CaptureRun::Failed) return cuda_ok(what, err);
    (void) cudaGetLastError();
    err = std::string(what) + ": " + why;
    return false;
}

// The split's flags lowered for the next window: both cards are past the last one's (the main card's stream has met the
// second card's flag, and the second card met the main card's before raising it).
static inline void lower_flags(SplitHand& h) {
    volatile uint32_t* f = h.flag;
    f[0] = 0;
    f[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// (Lapilli) The cards of a layer split from the main one on: each one's model, and the device made current for it (-1: as it is).
struct SplitCards {
    static constexpr int kMost = 8;   // as Session::each_later_card
    Model* m[kMost] = {};
    int dev[kMost] = {};
    int n = 0;
    bool list(Model& main, std::string& err) {
        for (Model* c = &main; c != nullptr; c = c->split ? c->split_model : nullptr) {
            if (n == kMost) return err = main.o.arch + ": a layer split runs on at most 8 cards", false;
            dev[n] = n == 0 ? -1 : m[n - 1]->split_dev;
            m[n++] = c;
        }
        return true;
    }
    // each card's hand is the one it takes its rows from: the first card has none of its own
    void lower() const {
        for (int c = 1; c < n; ++c) lower_flags(*m[c]->hand);
    }
    // every wait of the window ends (launch_split): the window failed
    void release() const {
        for (int c = 1; c < n; ++c)
            for (int i = 0; i < 2; ++i) ((volatile uint32_t*) m[c]->hand->flag)[i] = ~0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
};

}  // namespace forward_detail
}  // namespace basalt::dense
