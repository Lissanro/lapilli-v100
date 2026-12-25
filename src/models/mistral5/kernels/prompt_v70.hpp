// src/models/mistral5/kernels/prompt_v70.hpp - (Lapilli, V100) a prompt chunk's steps between its products, which take fp16 rows on a V100.
//
// The rows (row_half.cuh) need no factor: they come out of an rms norm whose gains lie around 1 (each of the official pack's norms has its
// middle one between 0.38 and 4.5, and none past 46), so what fp16 cannot hold is below a ten-thousandth of a row's values, and a row's
// numbers do not depend on the rows beside it.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

/// h[i] = fp16(x[i]) over n values.
void rows_f16(const float* x, uint16_t* h, int64_t n, void* stream);
/// How many times larger than they are rows_rest's values are.
constexpr float kRestTimes = 4096.0f;
/// h[i] = fp16(kRestTimes (x[i] - h[i])) in place over rows_f16's values of the same x: the product of both, the second's divided by
/// kRestTimes, is that of rows of 22 bits.
void rows_rest(const float* x, uint16_t* h, int64_t n, void* stream);

/// gdp_gate_norm (kernels.hpp) with its rows in fp16.
void gdp_gate_norm_f16(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s, uint16_t* out,
                       void* stream);

/// latent_combine (kernels.hpp) of a chunk whose experts' rows lie in expert order: out[t] = fp16(rms(sum_j w[t][j] e[map[t][j]] + away[t]) *
/// norm), j in slot order, a negative map left out; `away` [tokens][width] (or null) is the second card's sum of those.
void latent_combine_f16(const float* e, const int32_t* map, const float* w, const float* away, int tokens, int k, int width, const float* norm,
                        float eps, uint16_t* out, void* stream);

}  // namespace basalt::models::mistral5
