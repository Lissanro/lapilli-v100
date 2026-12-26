// tests/models/qwen4exp/batch_graph_room_test.cpp - (Lapilli) a batch window whose graphs have no room beside the expert cache: the
// graphs that go to make some, and the window that has none to give up. Nothing reaches a card: it plays without one too.
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::core {
struct VerifierDiskTestAccess {   // (the name the verifier befriends)
    static void slot(Verifier& v, ModelGeometry& g, SessionState& s) {
        v.g_ = &g;
        v.max_t_ = 8;
        v.slots_ = {&s};
    }
    static void hold(Verifier& v, int rows, bool doorbell, cudaGraphExec_t exec) {
        const bool now = v.ar_off_;
        v.ar_off_ = doorbell;
        v.exec_bm_[v.bkey(rows)] = exec;
        v.ar_off_ = now;
    }
    static bool evict(Verifier& v, int keep) { return v.evict_batch_graph(keep); }
    static size_t held(const Verifier& v) { return v.exec_bm_.size(); }
    static bool stage(Verifier& v, std::string& err) {   // a window of one row, the first slot's
        const int slot = 0, rows = 1;
        const int32_t token = 1;
        const int64_t pos = 0;
        return v.stage_batch(&slot, &rows, 1, &token, &pos, err);
    }
};
}  // namespace basalt::core

namespace {

using Access = basalt::core::VerifierDiskTestAccess;

int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("qwen4exp_batch_graph_room_test: FAIL %s\n", what);
    ++fails;
}

// A graph to give up: an empty one where a card is; without a card the runtime refuses the call before it reads the handle.
cudaGraphExec_t graph() {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t e = nullptr;
    if (cudaGraphCreate(&g, 0) == cudaSuccess && cudaGraphInstantiate(&e, g, 0) == cudaSuccess) {
        cudaGraphDestroy(g);
        return e;
    }
    static int none;
    return (cudaGraphExec_t) &none;
}

// The experts have left the card, so the windows run the doorbell graphs; a row count's graph of before holds memory all the same.
void every_variant_goes() {
    basalt::core::Verifier v;
    Access::hold(v, 4, false, graph());
    Access::hold(v, 5, false, graph());
    Access::hold(v, 5, true, graph());
    check(Access::evict(v, 2), "a row count is given up");
    check(Access::evict(v, 2), "then the other one");
    check(Access::held(v) == 0, "with the graphs of both variants");
    check(!Access::evict(v, 2), "then none is left, and it says so");
}

// The cache cannot give the room and no other row count holds graphs: the room asked for is above the reserve, which can still hold them.
void none_to_give_up() {
    basalt::core::Verifier v;
    basalt::core::ModelGeometry g{};
    basalt::core::SessionState s{};
    s.max_cells = 64;
    Access::slot(v, g, s);
    int asked = 0;
    v.graph_room = [&](uint64_t, std::string& err) {
        ++asked;
        err = "no room";
        return false;
    };
    std::string err;
    check(!Access::stage(v, err), "a verifier without a stream captures nothing");
    check(asked > 0, "the room is asked for first");
    check(err.find("capture") != std::string::npos, "the window goes as far as its capture, and its failure has a reason");
    if (err.find("capture") == std::string::npos) std::printf("  the reason given: \"%s\"\n", err.c_str());
}

}  // namespace

int main() {
    every_variant_goes();
    none_to_give_up();
    if (fails == 0) std::printf("qwen4exp_batch_graph_room_test: ok\n");
    return fails == 0 ? 0 : 1;
}
