// tests/models/mistral5/sizing_test.cpp - (Lapilli, V100) the memory a start of the release keeps beside its experts (size_start,
// tier_reserve), on a card with the driver's virtual memory management and on one without (a V100 under Windows).
//
// With it a slot's cells are backed as its conversation grows: the pool holds one whole context whatever the slots, a tier that
// learns keeps one slot's state free, and one card's copies use the context's unbacked tail. Without it core::ElasticArray takes
// each array whole when a session opens, after the tier has taken its slots: what the tier leaves has to hold every slot's whole
// context and state, or the start ends out of memory at its second slot.
//
// The bytes are the published pack's (its geometry below), worked out by hand from the caches' rows and the state's arrays. The
// shared scratch follows the card's multiprocessors: read from the model (batch_bytes), not written here.
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/sizing.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

using namespace basalt;
using namespace basalt::models::mistral5;

namespace {

int g_fail = 0, g_checks = 0;
std::string g_case;
void check(bool ok, const char* what, uint64_t got, uint64_t want) {
    ++g_checks;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s: %.2f MiB, want %.2f\n", g_case.c_str(), what, (double) got / 1048576.0, (double) want / 1048576.0);
}
void same(const char* what, uint64_t got, uint64_t want) { check(got == want, what, got, want); }

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGraphs = 64 * kMiB;    // a slot's window graphs, in its state
constexpr uint64_t kModules = 256 * kMiB;  // the kernel modules' room

// Mistral 5 Nano as published: the pack's mistral5.* metadata.
bool release(Geometry& g) {
    std::string err;
    g.pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    if (!parse_pattern(g.pattern, g.blocks, g.n_moe, err)) return false;
    g.n_embd = 3072, g.n_ff = 12288, g.n_vocab = 262144, g.context_length = 1048576;
    g.n_head = 16, g.head_dim = 256, g.idx_heads = 4, g.idx_dim = 128, g.top_k = 2048;
    g.gdp.heads = 24, g.gdp.n = 3, g.gdp.conv = 4;
    g.n_expert = 512, g.n_used = 10, g.n_ff_exp = 4096, g.n_latent = 768;
    g.mtp_layers = 1, g.mtp_depth = 3;
    return g.n_moe == 28 && g.sdsa_layers() == 8 && g.gdp_layers() == 32;
}

// One context's length: its cells with a slot's 4 MiB of allocation granules, for one slot and for four, in half MiB. `grown`:
// backed as the conversations grow. `whole`: every slot's from its start.
struct Row {
    bool mtp;
    int64_t context;
    uint64_t one, four_grown, four_whole, tail;
};
// 5,376 bytes a position (8 layers of a 528-byte FP8 row and a 144-byte index row), 6,544 with the drafter's layer
constexpr Row kRowsWant[] = {
    {false, 32768, 344, 368, 1376, 0},
    {false, 262144, 2696, 2720, 10784, 2352},
    {false, 1048576, 10760, 10784, 43040, 10416},
    {true, 32768, 417, 441, 1668, 0},
    {true, 262144, 3280, 3304, 13120, 2863},
    {true, 1048576, 13096, 13120, 52384, 12679},
};
// A slot's fixed region: the DeltaProduct states and records, the logits, the last states, the picks (and the drafter's own rows).
constexpr uint64_t state_bytes(bool mtp, int rows) { return (rows == kSoloRows ? 229585152ull : 143208704ull) + (mtp ? 2048 : 0); }

void run(const Geometry& g, const Row& r, int slots, program::GpuMode mode, bool vmm) {
    const int drafts = r.mtp ? kMaxDrafts : 0;
    g_case = std::string(r.mtp ? "drafter, " : "no drafter, ") + std::to_string(r.context) + " tokens, " + std::to_string(slots) +
             (slots > 1 ? " slots, " : " slot, ") + (mode == program::GpuMode::One ? "one card" : "peer") + (vmm ? "" : ", no virtual memory");
    model::LoadRequest req;
    req.sessions = slots;
    req.gpus.mode = mode;
    const Sizing z = size_start(g, KvFmt::Fp8, r.mtp, drafts, r.context, req, vmm);
    const int rows = slots == 1 && r.mtp && mode == program::GpuMode::One ? kSoloRows : kRows;
    same("rows of a window", (uint64_t) z.verify_rows * kMiB, (uint64_t) rows * kMiB);
    const uint64_t half = kMiB / 2, state = state_bytes(r.mtp, rows) + kGraphs;
    const uint64_t cells = (slots == 1 ? r.one : vmm ? r.four_grown : r.four_whole) * half;
    const uint64_t scratch = batch_bytes(g, z.batch_rows, z.verify_rows, r.context);
    same("cells", z.cells, cells);
    same("pool", z.pool, cells + (uint64_t) slots * state);
    same("need", z.need, cells + (vmm ? 1 : (uint64_t) slots) * state + scratch + kModules);
    const uint64_t tail = vmm && slots == 1 && mode == program::GpuMode::One ? r.tail * half : 0;
    same("lendable", z.lendable, tail);

    // what the tier keeps free (tier_reserve): the copies' and the homes' reserve
    const uint64_t slot = 3342336;   // a 768 x 4,096 MXFP4 expert
    const core::ExpertTier::Reserve res = tier_reserve(g, z, r.context, slot);
    same("free beside copies", res.copies, z.need - tail);
    same("free beside homes", res.homes, z.need + PromptPath::reserve_bytes(g, r.context));

    // the sessions' own cudaMallocs without virtual memory (Session::init: the cells of every position, then the fixed region)
    // fit what either arrangement leaves them, the shared scratch and the kernel modules aside
    if (!vmm) {
        const uint64_t taken = (uint64_t) slots * (core::cuda_malloc_bytes(cell_bytes(g, KvFmt::Fp8, r.mtp) * (uint64_t) r.context) +
                                                   core::cuda_malloc_bytes(state_bytes(r.mtp, rows)) + kGraphs);
        const uint64_t left = res.copies - std::min(res.copies, scratch + kModules);
        check(left >= taken, "room left for the sessions' arrays", left, taken);
    }
}

}  // namespace

int main() {
    Geometry g;
    if (!release(g)) {
        std::printf("FAIL: the release's layer pattern\n");
        return 1;
    }
    for (const Row& r : kRowsWant)
        for (const int slots : {1, 4})
            for (const program::GpuMode mode : {program::GpuMode::One, program::GpuMode::Peer})
                for (const bool vmm : {true, false}) run(g, r, slots, mode, vmm);

    // a frozen tier gives nothing up later: every slot's state is left free with virtual memory too
    {
        g_case = "frozen tier, four slots";
        model::LoadRequest req;
        req.sessions = 4;
        req.gpus.mode = program::GpuMode::Peer;
        const Sizing learns = size_start(g, KvFmt::Fp8, false, 0, 32768, req, true);
        req.diag_tier_frozen = true;
        const Sizing frozen = size_start(g, KvFmt::Fp8, false, 0, 32768, req, true), whole = size_start(g, KvFmt::Fp8, false, 0, 32768, req, false);
        same("need", frozen.need, learns.need + 3 * (state_bytes(false, kRows) + kGraphs));
        same("cells without virtual memory", whole.cells, 4 * 172 * kMiB);
    }
    // the start and its dry run ask the card
    {
        g_case = "the card's own answer";
        model::LoadRequest req;
        req.sessions = 4;
        req.gpus.mode = program::GpuMode::Peer;
        const Sizing asked = size_start(g, KvFmt::Fp8, false, 0, 32768, req);
        same("need", asked.need, size_start(g, KvFmt::Fp8, false, 0, 32768, req, core::vmm::supported()).need);
    }
    std::printf("%s (%d checks, %d failed)\n", g_fail ? "FAILURES" : "ok", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
