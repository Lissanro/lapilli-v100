// tests/program/ram_stop_test.cpp - (Lapilli) a request the RAM stops while its prompt is read, with the RAM back at once
// (CPU only): the read that broke off does not pass for whole, no token is written from it, and the next request of the
// conversation reads the tokens it left out. The next request itself runs.
#include "session_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int kPiece = 64;

/// Reads a prompt a piece at a time and asks for a stop between two; a stopped read ends without an error, as the models' do.
struct PieceSession final : basalt::model::ModelSession {
    SessionRuntime* rt = nullptr;
    bool ram_dips = false;   // RAM is critical when the read asks after its first piece, and no longer when its caller does
    int64_t rows = 0;
    int windows = 0;

    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& d) override {
        ++windows;
        if (d.next_token) *d.next_token = 42;
        return {};
    }
    basalt::model::Result decode_kept(basalt::model::ModelSession* const*, const int*, int) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        for (int t0 = 0; t0 < r.n_tokens; t0 += kPiece) {
            if (t0 > 0 && ram_dips) {   // what halted() does when it finds the RAM critical: it answers true, and the read stops
                ram_dips = false;
                const std::lock_guard<std::mutex> lock(rt->ram_stop_mu);
                rt->stop_for_ram("RAM critical: request stopped");
                break;
            }
            if (r.stop && r.stop()) break;
            rows += std::min(kPiece, r.n_tokens - t0);
        }
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

void test_a_read_the_ram_stopped_is_not_taken_for_whole() {
    basalt::program::CommonOptions opts;
    opts.batch = 0;
    opts.max_context = 4096;
    opts.grammar = false;
    opts.suffix_draft = 0;
    opts.conversation_cache_mib = 0;
    opts.conversation_cache_slots = 0;
    opts.conversation_cache_disk_mib = 0;
    basalt::core::ModelFile file;
    std::string err;
    basalt::model::Started started;
    auto model = std::make_unique<FakeModel>();
    model->d.n_vocab = 1000;
    started.model = std::move(model);
    auto owned = std::make_unique<PieceSession>();
    PieceSession& s = *owned;
    started.sessions.push_back(std::move(owned));
    SessionRuntime rt(opts, file, err, started);
    s.rt = &rt;
    CHECK(rt.init_before_input() == 0);
    rt.solo_slot = rt.admit_slot = -1;

    std::string ids = "1";
    for (int i = 2; i <= 600; ++i) ids += "," + std::to_string(i);
    s.ram_dips = true;
    rt.line = "GEN 4 " + ids;
    CHECK(rt.run_request() == Flow::next);
    CHECK(s.rows == kPiece);
    CHECK(s.windows == 0);
    CHECK(!rt.live_ok || rt.live.size() <= (size_t) kPiece);

    // the conversation's next turn, the RAM fine: every token of it is read, and it is answered
    s.rows = 0;
    rt.line = "GEN 4 " + ids + ",42,42,42,42,700,701";
    CHECK(rt.run_request() == Flow::next);
    CHECK(s.rows == 605);
    CHECK(s.windows == 4);
    CHECK(rt.live_ok);
}

}  // namespace

int main() {
    test_a_read_the_ram_stopped_is_not_taken_for_whole();
    if (g_fail) return 1;
    std::printf("ram_stop_test: ok\n");
    return 0;
}
