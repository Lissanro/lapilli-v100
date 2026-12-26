// (Lapilli) What mmq::fits says of MXFP8 matrices, asked without a card. Their prompt products run on FP8 block-scaled tensor cores
// (prefill/moe_mxfp8.hpp), so a V100 build has to say no: a model then takes its other path or refuses the pack. It said yes, and
// the first prompt longer than a window stopped the card (the MX8 pack of Inkling 2 Mini).
#include <cstdio>

#include "basalt/core/cuda_cc.hpp"
#include "basalt/prefill/moe_mmq.hpp"

int main() {
    constexpr int kMxfp8 = 46;
    const bool fp8_cores = basalt::core::kCudaCC != 70;
    int bad = 0;
    for (const int rows : {512, 2048, 2304}) {   // whole blocks of 128 rows, the only counts those products take
        const bool got = basalt::prefill::mmq::fits(kMxfp8, rows);
        if (got != fp8_cores) {
            std::printf("FAIL: fits(MXFP8, %d rows) says %s in a build for %s\n", rows, got ? "yes" : "no", basalt::core::cuda_cc_name().c_str());
            ++bad;
        }
    }
    if (basalt::prefill::mmq::fits(kMxfp8, 2304 + 1)) {
        std::printf("FAIL: fits(MXFP8, 2305 rows) says yes\n");
        ++bad;
    }
    std::printf("mmq_fits_test: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
