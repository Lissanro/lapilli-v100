// include/basalt/models/gemma4/context_refusal.hpp - the refusal of a context the card cannot hold, one wording for the
// start and --gpu-plan.
#pragma once

#include "basalt/models/gemma4/kernels.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::gemma4 {

/// `need` bytes, `reserve` of them the VRAM reserve still to be kept free, against the card's `free` bytes.
inline std::string context_refusal(int64_t context, uint64_t need, uint64_t reserve, uint64_t free, KvType kv) {
    return "--max-context " + std::to_string(context) + " needs " + std::to_string(need >> 20) + " MiB (" +
           std::to_string(reserve >> 20) + " MiB of it VRAM reserve), " + std::to_string(free >> 20) +
           " MiB available; lower --max-context" + (kv == KvType::F8 ? "" : " or use --kv fp8");
}

/// (Lapilli, V100) What the start of a card without virtual memory management can give up (model.cpp whole_slots_refusal): there each slot
/// holds its whole context, so fewer slots are a way out too.
inline std::string whole_slots_advice(KvType kv) {
    return std::string("a smaller --max-context") + (kv == KvType::F8 ? "" : ", --kv fp8") + " or a lower --max-running";
}

}  // namespace basalt::models::gemma4
