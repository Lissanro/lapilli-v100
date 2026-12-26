// tests/kernels/iq_multi_parity_widths.inc - (Lapilli) a gateless MXFP4 expert (768 x 4,096) picked by 1 .. 8 rows of a window: a row's bits
// must not follow how many rows pick it. Included inside iq_multi_parity.cpp's anonymous namespace.
//
// Random rows do not see a rounding that does. Half a block's integer sum times its scale is exact while the sum fits 13 bits (the scale has
// 11), and theirs stay far below 8,192. Here the sums are 9,000 .. 22,000, and an up row keeps nothing but the rounding of its second pass:
// blocks 8..15, added last, take away what blocks 16..23 brought, on the same activations, and blocks 0..7, added first, are worth about a
// unit in the last place of that. A kernel that rounds the second product before it joins the sum gives other rows, from 0 to 127 in the
// codes of the squared ReLU. The host counts the rows it would change: with none the data would check nothing.
void check_gateless_widths(cudaStream_t s, std::mt19937& rng) {
    constexpr int kH = 768, kFF = 4096, kTok = 8, kRow = kH / 32 * 17, kAct = kH / 32 * 36;
    auto L = k::native_expert_layout(39, 39, kH, kFF);
    k::native_expert_gateless(L, 16.0f);
    std::vector<uint8_t> blob((size_t) kFF * kRow), act((size_t) kTok * kAct);
    const auto codes = [&] {   // two weights, mostly 6 (the code 7), all above zero
        constexpr uint8_t c[8] = {7, 7, 7, 7, 7, 6, 3, 1};
        return (uint8_t) (c[rng() % 8] | c[rng() % 8] << 4);
    };
    for (int r = 0; r < kFF; ++r)
        for (int b = 0; b < 8; ++b) {
            uint8_t *first = &blob[(size_t) r * kRow + b * 17], *last = first + 8 * 17, *second = first + 16 * 17;
            first[0] = 112, second[0] = last[0] = 136;   // 2^-24 apart
            for (int j = 1; j < 17; ++j) first[j] = codes(), second[j] = codes(), last[j] = second[j] | 0x88;
        }
    const auto down = random_rows(39, kH, kFF, rng);
    blob.insert(blob.end(), down.begin(), down.end());
    for (int t = 0; t < kTok; ++t) {
        uint8_t* x = &act[(size_t) t * kAct];
        for (int b = 0; b < 24; ++b) {
            const uint16_t d = (uint16_t) (0x3C01 | (rng() & 0x3FE));   // 1 .. 2, all its bits taken
            std::memcpy(x + b * 36, &d, 2);
            for (int j = 4; j < 36; ++j) x[b * 36 + j] = (uint8_t) (96 + rng() % 32);
        }
        std::memcpy(x + 8 * 36, x + 16 * 36, 8 * 36);
    }
    // the first token's rows with the second product rounded once, as it joins the sum, and twice
    int seen = 0;
    for (int r = 0; r < kFF; ++r) {
        float once = 0.0f, twice = 0.0f;
        for (int l = 0; l < 16; ++l) {
            float scale[2], sum[2];
            for (int p = 0; p < 2; ++p) {
                constexpr int value[8] = {0, 1, 2, 3, 4, 6, 8, 12};
                const uint8_t *w = &blob[(size_t) r * kRow + (l / 2 + 16 * p) * 17], *x = &act[(l / 2 + 16 * p) * 36];
                uint16_t d;
                std::memcpy(&d, x, 2);
                scale[p] = std::ldexp(k::f32_from_f16(d), w[0] - 128);
                int v = 0;
                for (int j = l % 2 * 8; j < l % 2 * 8 + 8; ++j) v += value[w[1 + j] & 7] * x[4 + j] + value[w[1 + j] >> 4 & 7] * x[20 + j];
                sum[p] = (float) v;
            }
            const volatile float a = scale[0] * sum[0], b = scale[1] * sum[1], fused = std::fma(scale[1], sum[1], a), apart = a + b;
            once += fused - b, twice += apart - b;
        }
        seen += once != twice;
    }
    uint8_t *dblob = dalloc<uint8_t>(blob.size()), *dact = dalloc<uint8_t>(act.size());
    uint8_t* dscr = dalloc<uint8_t>(k::native_expert_scratch_bytes(kTok, kFF));
    float* dout = dalloc<float>((size_t) kTok * kH);
    auto* dptr = dalloc<unsigned long long>(1);
    int32_t *dstart = dalloc<int32_t>(2), *dn = dalloc<int32_t>(1), *ddst = dalloc<int32_t>(kTok), *dtok = dalloc<int32_t>(kTok);
    ck(cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "widths blob");
    ck(cudaMemcpy(dact, act.data(), act.size(), cudaMemcpyHostToDevice), "widths act");
    const auto at = (unsigned long long) dblob;
    ck(cudaMemcpy(dptr, &at, 8, cudaMemcpyHostToDevice), "widths ptr");
    const auto run = [&](bool fused, int from, int n) {   // the tokens from .. from + n - 1 in one group
        std::vector<int32_t> dst(n), tok(n);
        std::iota(dst.begin(), dst.end(), 0);
        std::iota(tok.begin(), tok.end(), from);
        const int32_t span[2] = {0, n}, one = 1;
        ck(cudaMemcpy(dstart, span, 8, cudaMemcpyHostToDevice), "widths start");
        ck(cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice), "widths n");
        ck(cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "widths dst");
        ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "widths tok");
        const bool before = k::native_grouped_set_relu2_fused(fused);
        k::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, n, dact, dscr, dout, s);
        k::native_grouped_set_relu2_fused(before);
        ck(cudaStreamSynchronize(s), "widths");
        std::vector<float> o((size_t) n * kH);
        ck(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost), "widths out");
        return o;
    };
    // the reference: each token alone, through the gate/up kernel then the squared ReLU
    std::vector<float> want;
    for (int t = 0; t < kTok; ++t) {
        const auto o = run(false, t, 1);
        want.insert(want.end(), o.begin(), o.end());
    }
    const bool some = std::any_of(want.begin(), want.end(), [](float v) { return std::isfinite(v) && v != 0.0f; });
    int bad = seen == 0 || !some;
    for (const bool fused : {false, true})
        for (int n = 1; n <= kTok; ++n) {
            const auto o = run(fused, 0, n);
            size_t diff = 0;
            for (size_t i = 0; i < o.size(); ++i) diff += std::memcmp(&o[i], &want[i], 4) != 0;
            if (!diff) continue;
            std::printf("  gateless MXFP4, sums past 8,192, %d rows, %s: %zu of %zu values are not those of the rows alone\n", n,
                        fused ? "one kernel" : "two kernels", diff, o.size());
            ++bad;
        }
    std::printf("MXFP4    gateless 768 x 4096  sums past 8,192, 1 .. %d rows (%d of %d up rows see one more rounding): %s\n", kTok, seen, kFF,
                bad ? "FAIL" : "each row's bits are its own");
    g_fail += bad;
    for (void* p : {(void*) dblob, (void*) dact, (void*) dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
        cudaFree(p);
}
