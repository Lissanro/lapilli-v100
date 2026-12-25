// src/models/mistral5/kernels/sdsa_v70.cuh - (Lapilli, V100) the sparse attention without FP8 or int8 tensor cores: the indexer's scores
// as FP32 products, and the launch of a chunk's attention.
// Included inside namespace basalt::models::mistral5's anonymous namespace in sdsa.cu.
//
// A thread takes one key: it reads the key's codes once and, for each query row of the block and each head, adds the 128 products in the
// order of the dimensions, one fused multiply-add each. A score is then what idx_scores_decode_stage makes of it: the heads'
// (0 + 1) + (2 + 3), each its weight times its product above zero, times the key's scale. Nothing in it depends on the rows beside it, on
// how many there are or on how the cache's rows lie. Only the keys a row can see are written.
#pragma once

constexpr int kV70Keys = 128;        // a block's keys at a time, one a thread
constexpr int kV70TilesPerBlock = 8; // tiles of them a block runs, at most, when there are many

// Four E4M3 codes as FP32 values times 2^-8, exactly: a code's exponent and mantissa under the FP16 exponent (bias 15 for 7), subnormals
// included. No code of a cache is a NaN (to_e4m3 saturates), which this would turn into a number.
__device__ __forceinline__ float4 e4m3x4_div256(uint32_t w) {
    const uint32_t o = w >> 8;
    const uint32_t h02 = ((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7);
    const uint32_t h13 = ((o & 0x00800080u) << 8) | ((o & 0x007F007Fu) << 7);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h02)), b = __half22float2(*reinterpret_cast<const __half2*>(&h13));
    return make_float4(a.x, b.x, a.y, b.y);
}

// kRows: the query rows a block holds; kWide: the cache's rows are 16-byte aligned and read by 16 bytes
template <int kRows, bool kWide>
__global__ void __launch_bounds__(kV70Keys) idx_scores_v70_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                  const int32_t* __restrict__ pos, int rows, int top_k,
                                                                  const uint8_t* __restrict__ idx, int64_t cs,
                                                                  float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    __shared__ __align__(16) float q[kRows * kIdxHeads * kIdxDim];
    const int r0 = blockIdx.y * kRows, nr = min(kRows, rows - r0), t = threadIdx.x;
    int n[kRows], most = 0;
    float w[kRows][kIdxHeads];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int have = r < nr ? pos[r0 + r] + 1 : 0;
        n[r] = have > top_k ? have : 0;   // a row that reads all its keys picks none: no scores
        most = max(most, n[r]);
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) w[r][h] = r < nr ? qw[(size_t) (r0 + r) * kIdxHeads + h] : 0.f;
    }
    const int64_t first = (int64_t) blockIdx.x * kV70Keys;
    if (first >= most) return;
    // the queries times 2^8, for the keys' 2^-8: both exact
    for (int i = t; i < kRows * kIdxHeads * kIdxDim; i += kV70Keys)
        q[i] = i < nr * kIdxHeads * kIdxDim ? 256.f * qf[(size_t) r0 * kIdxHeads * kIdxDim + i] : 0.f;
    __syncthreads();
    for (int64_t key = first + t; key < most; key += (int64_t) gridDim.x * kV70Keys) {
        const uint8_t* row = idx + (size_t) key * cs;
        float acc[kRows][kIdxHeads];
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) acc[r][h] = 0.f;
        constexpr int kWords = kWide ? 4 : 1;   // a read's
#pragma unroll 1
        for (int c = 0; c < kIdxDim / 4; c += kWords) {
            uint32_t u[kWords];
            if constexpr (kWide) {
                const uint4 v = *reinterpret_cast<const uint4*>(row + 4 * c);
                u[0] = v.x, u[1] = v.y, u[2] = v.z, u[3] = v.w;
            } else {
                u[0] = reinterpret_cast<const uint32_t*>(row)[c];
            }
#pragma unroll
            for (int j = 0; j < kWords; ++j) {
                const float4 k = e4m3x4_div256(u[j]);
#pragma unroll
                for (int r = 0; r < kRows; ++r)
#pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h) {
                        const float4 a = *reinterpret_cast<const float4*>(&q[(r * kIdxHeads + h) * kIdxDim + 4 * (c + j)]);
                        float s = acc[r][h];
                        s = __fmaf_rn(k.x, a.x, s);
                        s = __fmaf_rn(k.y, a.y, s);
                        s = __fmaf_rn(k.z, a.z, s);
                        acc[r][h] = __fmaf_rn(k.w, a.w, s);
                    }
            }
        }
        const float sk = *reinterpret_cast<const float*>(row + kIdxDim);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (key >= n[r]) continue;
            const float h0 = __fmul_rn(w[r][0], fmaxf(acc[r][0], 0.f)), h1 = __fmul_rn(w[r][1], fmaxf(acc[r][1], 0.f));
            const float h2 = __fmul_rn(w[r][2], fmaxf(acc[r][2], 0.f)), h3 = __fmul_rn(w[r][3], fmaxf(acc[r][3], 0.f));
            scores[(size_t) (r0 + r) * ld + key] = __fmul_rn(__fadd_rn(__fadd_rn(h0, h1), __fadd_rn(h2, h3)), sk);
        }
    }
}

template <int kRows>
void launch_scores_v70(const float* qf, const float* qw, const int32_t* pos, int rows, int top_k, const uint8_t* idx, int64_t cs,
                       int64_t max_keys, float* scores, int64_t ld, int sms, cudaStream_t st) {
    const int64_t tiles = (max_keys + kV70Keys - 1) / kV70Keys, groups = (rows + kRows - 1) / kRows;
    // enough blocks to fill the card's multiprocessors, and no block with more tiles than kV70TilesPerBlock while there are many
    const int64_t fill = (int64_t) sms * (kRows == 8 ? 4 : 8);
    const int64_t wide = std::max<int64_t>((tiles + kV70TilesPerBlock - 1) / kV70TilesPerBlock, (fill + groups - 1) / groups);
    const dim3 grid((unsigned) std::min(tiles, wide), (unsigned) groups);
    if (((cs | (int64_t) (uintptr_t) idx) & 15) == 0)
        idx_scores_v70_kernel<kRows, true><<<grid, kV70Keys, 0, st>>>(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
    else
        idx_scores_v70_kernel<kRows, false><<<grid, kV70Keys, 0, st>>>(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

void idx_scores_v70(const float* qf, const float* qw, const int32_t* pos, int rows, int top_k, const uint8_t* idx, int64_t cs,
                    int64_t max_keys, float* scores, int64_t ld, int sms, cudaStream_t st) {
    const auto go = rows == 1 ? launch_scores_v70<1> : rows == 2 ? launch_scores_v70<2> : rows <= 4 ? launch_scores_v70<4> : launch_scores_v70<8>;
    go(qf, qw, pos, rows, top_k, idx, cs, max_keys, scores, ld, sms, st);
}

/// sdsa_attend_rows on a V100: the bf16 kernel for the three formats of a cache.
void attend_rows_v70(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k, float scale,
                     const SdsaCache& c, int64_t cs, float* out, cudaStream_t st) {
    const auto go = [&](auto kernel) {
        kernel<<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv, cs, out, 0);
    };
    const bool h8 = heads <= 8;
    if (c.fmt == KvFmt::Fp8) h8 ? go(attend_rows_kernel<KvFmt::Fp8, 8>) : go(attend_rows_kernel<KvFmt::Fp8, kSdsaMaxHeads>);
    else if (c.fmt == KvFmt::Int8) h8 ? go(attend_rows_kernel<KvFmt::Int8, 8>) : go(attend_rows_kernel<KvFmt::Int8, kSdsaMaxHeads>);
    else h8 ? go(attend_rows_kernel<KvFmt::Bf16, 8>) : go(attend_rows_kernel<KvFmt::Bf16, kSdsaMaxHeads>);
    check("sdsa_attend_rows");
}
