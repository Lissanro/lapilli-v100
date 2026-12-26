// tests/prefill/peer_take_test.cpp - the split of a layer's RAM experts between the main card and a second card (host only).
#include "basalt/prefill/peer_share.hpp"
#include "prefill/peer_share_cuts.hpp"

#include <cstdio>

using basalt::prefill::peer_take;
using basalt::prefill::peer_take_sums;
using basalt::prefill::ShareRates;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    const double blob = 8e6, in_row = 4608, out_row = 16384;
    // no rates: everything stays on the main card
    CHECK(peer_take(ShareRates{}, std::vector<int64_t>(100, 40), 0, 0, 0, blob, in_row, out_row) == 0);
    // equal links, products far faster than the bus, few rows: the bytes split about evenly
    {
        const ShareRates r{30e9, 30e9, 1e12, 1e12};
        const int k = peer_take(r, std::vector<int64_t>(300, 4), 0, 0, 0, blob, in_row, out_row);
        CHECK(k >= 140 && k <= 150);
    }
    // a link half as fast takes about a third
    {
        const ShareRates r{30e9, 15e9, 1e12, 1e12};
        const int k = peer_take(r, std::vector<int64_t>(300, 4), 0, 0, 0, blob, in_row, out_row);
        CHECK(k >= 95 && k <= 105);
    }
    // the second card's products bind: it takes what its rows allow, less than the bytes alone would give it
    {
        const ShareRates bus{30e9, 30e9, 1e12, 1e12}, slow{30e9, 30e9, 1e7, 2e5};
        const std::vector<int64_t> rows(300, 250);
        const int kb = peer_take(bus, rows, 0, 0, 0, blob, in_row, out_row);
        const int ks = peer_take(slow, rows, 0, 0, 0, blob, in_row, out_row);
        CHECK(ks < kb);
        CHECK(ks > 0);
    }
    // its own experts' rows already fill the second card: it takes no RAM expert
    {
        const ShareRates r{30e9, 30e9, 1e7, 1e6};
        CHECK(peer_take(r, std::vector<int64_t>(50, 10), 100, 0, 100000, blob, in_row, out_row) == 0);
    }
    // nothing to take
    CHECK(peer_take(ShareRates{30e9, 30e9, 1e12, 1e12}, {}, 10, 0, 10, blob, in_row, out_row) == 0);
    // (Lapilli) the rows sent back summed: 1,000 tokens that pick 6 experts, their activations once and one FP16 row a token back
    {
        const double in = 1000 * in_row, back = 1000 * (out_row / 2 + 4);
        const std::vector<int64_t> ram(98, 31);
        CHECK(peer_take_sums(ShareRates{}, ram, 0, 0, 2914, blob, in, back) == 0);
        CHECK(peer_take_sums(ShareRates{30e9, 30e9, 1e12, 1e12}, {}, 10, 0, 10, blob, in, back) == 0);
        // a second link a quarter as fast: about a fifth of the bytes that are left, and never fewer than when each pair sends its row
        const ShareRates r{16e9, 4e9, 1e12, 1e12};
        const int k = peer_take_sums(r, ram, 0, 0, 2914, blob, in, back), pairs = peer_take(r, ram, 0, 0, 2914, blob, in_row, out_row);
        CHECK(k >= 17 && k <= 20);
        CHECK(k > pairs);
        // the second card's products bind, its own experts' rows already past what the main card takes: none
        CHECK(peer_take_sums(ShareRates{16e9, 4e9, 1e12, 5e4}, ram, 0, 0, 2914, blob, in, back) == 0);
        // the main card's copies wait behind a lead: the second card relieves it of fewer
        CHECK(peer_take_sums(r, ram, 0, 0, 2914, blob, in, back, 0.02) < k);
    }
    // (Lapilli) the parts of the lean sums: they hold every token once, start on sixteens, and each fits its place
    {
        basalt::prefill::PeerShare::Dims d;
        d.n_embd = 4096;
        d.max_tokens = 16384;
        d.act_bytes = (size_t) d.max_tokens * 4608;
        d.combine = d.sums16 = d.lean = true;
        using basalt::prefill::peer_parts::SumParts;
        CHECK(SumParts::fit(d));
        for (const int n : {1, 15, 16, 17, 63, 64, 127, 128, 130, 500, 1000, 1024, 2047, 4096, 7729, 8192, 12345, 16383, 16384}) {
            const SumParts c(d, n);
            CHECK(c.parts >= 1 && c.parts <= basalt::prefill::peer_parts::kMaxParts && c.slots >= 1);
            CHECK(c.first(0) == 0 && c.first(c.parts) == n);
            CHECK((size_t) c.slots * c.slot <= d.act_bytes);
            for (int k = 0; k < c.parts; ++k) {
                CHECK(c.first(k) % 16 == 0 && c.first(k) < c.first(k + 1));
                CHECK(basalt::prefill::peer_parts::sums_bytes(d, c.first(k + 1) - c.first(k)) <= c.slot);
            }
        }
        d.act_bytes = 4096;   // not even sixteen rows
        CHECK(!SumParts::fit(d));
        // the others as before: whole FP16 rows at once, 10-bit rows in even parts
        d.lean = false;
        CHECK(SumParts(d, 4096).parts == 1 && SumParts(d, 4096).first(1) == 4096);
        d.sums16 = false;
        d.sums10 = true;
        CHECK(SumParts(d, 1000).parts == 8 && SumParts(d, 1000).first(3) == 375 && SumParts(d, 1000).first(8) == 1000);
    }
    if (g_fail == 0) std::printf("peer_take_test: ok\n");
    return g_fail ? 1 : 0;
}
