// tests/program/dmtp_gate_test.cpp - (Lapilli) when a pack's DMTP drafter drafts, by the card and the flags (CPU only). A V100 has
// no kernel for its default products: such a pack stopped it at its first prompt, with no flag given.
#include "dmtp_gate.hpp"

#include <cstdio>
#include <cstring>

using namespace basalt::models::qwen4exp::generate;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    const auto start = [](const char* drafter, const char* weights, bool whole_stack, bool v100) {
        return DmtpStart{drafter, weights, whole_stack, v100};
    };
    // a V100, no --drafter: never by itself, whatever its weights; the MTP drafts
    CHECK(!dmtp_wanted(start("", "nvfp4", true, true)));
    CHECK(!dmtp_wanted(start("", "bf16", true, true)));
    CHECK(!dmtp_wanted(start("", "nvfp4", false, true)));
    // asked for by name there: refused in a sentence with the default weights, which names the drafter that runs
    {
        const DmtpStart s = start("dmtp", "nvfp4", true, true);
        const char* why = dmtp_card_refusal(s);
        CHECK(!dmtp_wanted(s) && why != nullptr && std::strstr(why, "--drafter mtp") != nullptr);
    }
    CHECK(dmtp_wanted(start("dmtp", "bf16", true, true)) && dmtp_card_refusal(start("dmtp", "bf16", true, true)) == nullptr);
    // the other drafters stay what they were
    CHECK(!dmtp_wanted(start("mtp", "nvfp4", true, true)) && !dmtp_wanted(start("dflash2", "nvfp4", true, true)));
    // a card with those tensor cores: upstream's rule
    CHECK(dmtp_wanted(start("", "nvfp4", true, false)) && !dmtp_wanted(start("", "nvfp4", false, false)));
    CHECK(dmtp_wanted(start("dmtp", "nvfp4", true, false)) && dmtp_card_refusal(start("dmtp", "nvfp4", true, false)) == nullptr);
    CHECK(!dmtp_wanted(start("mtp", "nvfp4", true, false)) && !dmtp_wanted(start("dflash2", "nvfp4", true, false)));
    if (g_fail != 0) return 1;
    std::printf("dmtp_gate_test: ok\n");
    return 0;
}
