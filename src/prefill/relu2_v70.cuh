// src/prefill/relu2_v70.cuh - (Lapilli, V100) the hidden values of experts and MLPs without a gate, in fp16 for the tensor cores.
#pragma once

#include <cuda_fp16.h>

namespace basalt::prefill::v70 {
namespace {

// max(cap tanh(u / cap), 0)^2, `times` larger.  Below fp16's normal numbers it is 0: what the tensor cores do with a subnormal one is not
// specified (PTX ISA, mma).
__device__ __forceinline__ __half relu2(float u, float cap, float times) {
    const float c = u > 0.0f ? cap * tanhf(u / cap) : 0.0f, h = c * c * times;
    return __float2half_rn(h < 6.103515625e-05f ? 0.0f : h);
}

}  // namespace
}  // namespace basalt::prefill::v70
