#pragma once
#include <string>

namespace basalt::models::qwen4exp::generate {

/// (Lapilli) What a start knows when it decides whether the pack's DMTP drafter (a dmtp section beside an MTP) drafts.
struct DmtpStart {
    std::string drafter;        ///< --drafter, empty when not given
    std::string weights;        ///< --dmtp-weights
    bool whole_stack = false;   ///< one card runs every layer: alone, or beside a peer
    bool v100 = false;
};

/// Why `--drafter dmtp` cannot run on this card, null when it can. Its products with the default weights are the window gemm's
/// NVFP4 and Q8-plane ones, whose kernels stop a V100 at once (kernels/volta_sm100.hpp); the bf16 ones run there emulated.
inline const char* dmtp_card_refusal(const DmtpStart& s) {
    return s.v100 && s.weights != "bf16" ? "--drafter dmtp: its products (--dmtp-weights nvfp4) need tensor cores a V100 does not "
                                           "have; --drafter mtp drafts with the pack's MTP"
                                         : nullptr;
}

/// True when it drafts: asked for by name, or by itself where one card runs the whole stack. A V100 never takes it by itself:
/// there the MTP drafts, as beside a DFlash 2 section.
inline bool dmtp_wanted(const DmtpStart& s) {
    if (s.drafter == "dmtp") return dmtp_card_refusal(s) == nullptr;
    return s.drafter.empty() && s.whole_stack && !s.v100;
}

}  // namespace basalt::models::qwen4exp::generate
