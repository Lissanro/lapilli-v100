// tests/core/expert_tier_loan_test.cpp - (Lapilli) the end of an expert tier's arena lent as one block (ExpertTier::lend_block): the experts
// in front keep the pack's bytes and go on working, nothing of the tier writes in the loan, and it comes back when its owner or the tier asks.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 24, kDim = 512, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

struct Case {
    const std::vector<uint8_t>& data;   // the pack's experts, [layer][expert][blob]
    uint64_t blob;
    core::ExpertTier& tier;
    Lcg r{4321};
    int32_t last[kLayers] = {};
    std::string err{};

    int held(int l) const {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) n += tier.locate(l, e).dev != nullptr;
        return n;
    }
    bool bytes_right() const {
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                if (cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) != 0)
                    return false;
            }
        return true;
    }
    // a stream of single tokens over all the experts: the slots churn
    void run(int tokens) {
        for (int t = 0; t < tokens; ++t) {
            tier.begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                const int32_t id = last[l] = (int32_t) (r.next() % kExperts);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, &id, 1, lk, err));
                tier.promote(l, lk);
                tier.pump(-1, core::ExpertTier::kAllPieces);
            }
        }
        tier.settle();
    }
    bool loan_is(uint8_t v) const {
        std::vector<uint8_t> back((size_t) tier.lent_bytes());
        if (back.empty() || cudaMemcpy(back.data(), tier.lent_data(), back.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return std::all_of(back.begin(), back.end(), [&](uint8_t b) { return b == v; });
    }
    void fill_loan(uint8_t v) {
        CHECK(tier.lent_data() && cudaMemset(tier.lent_data(), v, (size_t) tier.lent_bytes()) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
    }
};

void loans(Case& c) {
    core::ExpertTier& tier = c.tier;
    CHECK(tier.block_loans() && !tier.partial_lend());
    c.run(400);
    const int64_t full = tier.slots();
    const uint64_t arena = (uint64_t) full * c.blob;
    int before[kLayers];
    for (int l = 0; l < kLayers; ++l) before[l] = c.held(l);
    int asked = 0;
    const auto give = [&] { ++asked; tier.end_block(); return true; };

    // what cannot be lent changes nothing, and says why: more than the arena, an owner that cannot give back, too little left beside the arena
    std::string why;
    const auto refused = [&](const char* reason) { return why.find(reason) != std::string::npos; };
    CHECK(!tier.lend_block(2 * arena, 0, give, &why) && refused("in all"));
    CHECK(!tier.lend_block(0, 0, give, &why) && !tier.lend_block(arena / 2, 0, nullptr, &why) && refused("no such loan"));
    CHECK(!tier.lend_block(arena / 2, ~0ull, give, &why) && refused("free beside it"));
    CHECK(tier.slots() == full && tier.lent_bytes() == 0 && tier.lent_data() == nullptr && asked == 0);

    // half the arena: every layer keeps slots in proportion to its share, with its last expert
    CHECK(tier.lend_block(arena / 2, 0, give));
    const int64_t kept = tier.slots();
    const uint64_t lent = tier.lent_bytes();
    std::printf("expert_tier_loan_test: %lld of %lld slots stay beside a loan of %llu bytes (by layer %d/%d, %d/%d, %d/%d)\n", (long long) kept,
                (long long) full, (unsigned long long) lent, c.held(0), before[0], c.held(1), before[1], c.held(2), before[2]);
    CHECK(kept > 0 && kept < full && lent >= arena / 2 && lent < arena / 2 + (4ull << 20) && tier.lent_data() != nullptr);
    CHECK((uint64_t) kept * c.blob + lent <= arena);
    for (int l = 0; l < kLayers; ++l) CHECK(c.held(l) > 0 && c.held(l) <= before[l] && tier.locate(l, c.last[l]).dev != nullptr);
    CHECK(tier.slots_by_card().front().slots == kept);

    // the borrower writes all of it: the experts that stay have their bytes, and the tier goes on beside it without a byte written there
    c.fill_loan(0x5a);
    CHECK(c.bytes_right());
    c.run(400);
    CHECK(c.bytes_right() && c.loan_is(0x5a) && tier.slots() == kept);
    CHECK(tier.reclaim(c.err) && tier.lent_bytes() == lent && tier.slots() == kept);   // not the tier's to take while its owner holds it
    CHECK(asked == 0);

    // the owner ends it: the slots are back, empty, and fill again as the experts are used
    tier.end_block();
    CHECK(tier.reclaim(c.err) && tier.lent_bytes() == 0 && tier.lent_data() == nullptr && tier.slots() == full);
    CHECK(c.bytes_right());
    c.run(600);
    for (int l = 0; l < kLayers; ++l) CHECK(c.held(l) == before[l]);
    CHECK(c.bytes_right());

    // an owner that is reading keeps it: neither the whole arena nor another loan
    bool busy = true;
    const auto guarded = [&] { return !busy && give(); };
    CHECK(tier.lend_block(arena / 4, 0, guarded));
    const int64_t quarter = tier.slots();
    c.fill_loan(0x33);
    tier.lend_all();
    CHECK(!tier.lend_block(arena / 2, 0, give, &why) && refused("another prompt"));
    CHECK(tier.slots() == quarter && quarter > kept && c.loan_is(0x33) && c.bytes_right() && asked == 0);
    // once it can, the next loan takes its place
    busy = false;
    CHECK(tier.lend_block(arena / 2, 0, give) && asked == 1);
    CHECK(tier.slots() > 0 && tier.slots() <= kept && tier.lent_bytes() >= arena / 2);
    c.fill_loan(0x5a);
    CHECK(c.bytes_right());
    // and so does whoever needs the whole arena
    tier.lend_all();
    CHECK(asked == 2 && tier.slots() == 0 && tier.lent_bytes() == 0 && tier.lent_data() == nullptr && !tier.block_loans());
    CHECK(tier.reclaim(c.err) && tier.slots() == full && tier.block_loans());
    c.run(400);
    CHECK(c.bytes_right());

    // a borrower that went away without a reclaim (its session ended): the next loan starts from the whole arena
    CHECK(tier.lend_block(arena / 2, 0, give));
    tier.end_block();
    CHECK(tier.lend_block(arena / 4, 0, give) && asked == 2 && tier.slots() == quarter && c.bytes_right());
    tier.end_block();
    CHECK(tier.reclaim(c.err, /*restore=*/true) && tier.slots() == full);
    for (int l = 0; l < kLayers; ++l) CHECK(c.held(l) == before[l]);   // what the loans took off is back at once
    CHECK(c.bytes_right());
}

// a tier with slots beside its arena: a loan closes them, and they stay closed until it ends, whoever asks for them meanwhile
void slots_beside(Case& c) {
    core::ExpertTier& tier = c.tier;
    c.run(200);
    const int64_t all = tier.slots();
    tier.shrink();
    const int64_t base = tier.slots();
    CHECK(base > 0 && base < all);
    tier.grow();
    CHECK(tier.slots() == all);
    CHECK(tier.lend_block((uint64_t) base * c.blob / 2, 0, [&] { tier.end_block(); return true; }));
    const int64_t kept = tier.slots();
    CHECK(kept > 0 && kept < base);
    c.fill_loan(0x5a);
    CHECK(tier.reclaim(c.err));   // what a picture's end does: the tier comes back, then grows
    tier.grow_start();
    CHECK(tier.grow_finish() && tier.slots() == kept);
    c.run(200);
    CHECK(tier.slots() == kept && c.loan_is(0x5a) && c.bytes_right());
    tier.end_block();
    CHECK(tier.reclaim(c.err));
    tier.grow();
    CHECK(tier.slots() == all && c.bytes_right());
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_loan_test: no GPU, skipped\n");
        return 77;
    }
    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_loan_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{7};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    enum { kAllowed, kNotAllowed, kBeside };
    for (const int kind : {kAllowed, kNotAllowed, kBeside}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = 1;
        if (kind != kBeside) spec.layer_weights = {1.5f, 1.f, 0.5f};
        spec.block_loans = kind != kNotAllowed;
        auto tier = std::make_unique<core::ExpertTier>(spec);
        core::ExpertTier::Reserve reserve;   // copies only: every expert has its home in RAM
        size_t free_b = 0, total_b = 0;
        CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
        reserve.homes = total_b;
        if (kind == kBeside) reserve.copies = free_b - (uint64_t) (kSlots / 2 * kLayers + 1) * ((blob + 255) / 256 * 256);   // half its slots
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        const bool ok = tier->open(reserve, h_rows, plan, err) && loader.run(plan, err) && tier->attach(err);
        if (!ok) std::fprintf(stderr, "expert_tier_loan_test: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) break;
        Case c{data, blob, *tier};
        if (kind == kAllowed) {
            loans(c);
        } else if (kind == kBeside) {
            slots_beside(c);
        } else {   // a model that did not ask for them
            CHECK(!tier->block_loans() && !tier->lend_block(tier->slots() * blob / 2, 0, [] { return true; }));
        }
    }
    cudaFreeHost(h_rows);
    if (g_fail) return 1;
    std::printf("expert_tier_loan_test: ok\n");
    return 0;
}
