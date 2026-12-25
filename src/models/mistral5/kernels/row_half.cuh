// src/models/mistral5/kernels/row_half.cuh - (Lapilli, V100) a value of the rows Volta's tensor cores multiply: fp16 to nearest, +-65504 past
// it, and zero below its normal numbers (PTX leaves an mma's handling of a subnormal unspecified).  A NaN stays one.
#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>

namespace basalt::models::mistral5 {

F16_HD inline uint16_t row_half(float v) {
    if (v == v) v = fminf(fmaxf(v, -65504.f), 65504.f);
    const uint16_t h = basalt::kernels::f16_from_f32(v);
    return (h & 0x7C00u) != 0 ? h : (uint16_t) (h & 0x8000u);
}

}  // namespace basalt::models::mistral5
