// src/models/deepseek41/prompt_room.hpp - (Lapilli) a prompt's workspaces taken from the memory lent to it, else allocated.
#pragma once

#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41 {

/// `n` bytes of device memory for p: in the lent room while they fit there, else an allocation of its own, which `owned` frees.
template <class P>
bool room_take(prefillp::PromptRoom* room, P*& p, uint64_t n, std::vector<void*>& owned) {
    void* v = room ? room->take(n) : nullptr;
    if (!v) {
        if (cudaMalloc(&v, n) != cudaSuccess) return false;
        owned.push_back(v);
    }
    p = (P*) v;
    return true;
}

}  // namespace basalt::models::deepseek41
