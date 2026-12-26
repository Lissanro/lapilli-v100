// tests/models/gemma4/card_bytes_test.cpp - (Lapilli) the device memory of a Gemma 4 pack's tensors (card_bytes.hpp): the dry
// run of a start (--gpu-plan) counts, tensor by tensor, what the start asks the card for. CPU only, no pack.
//
//   gemma4_card_bytes_test
//
// The tensor table of a Gemma 4 26B's pack with its assistant (shapes innermost first). What the start holds of each tensor is
// worked out here from what the kernels read: of an F8 matrix a code a value, and on a card without FP8 tensor cores an FP16
// scale more for every 32 values of a row, a column of scales as long as the rows rounded up to 128 (wgemm::Format::Q8Cols);
// of every other tensor the file's bytes.
#include "models/gemma4/card_bytes.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::gemma4;

namespace {

constexpr int kF32 = 0, kBF16 = 30, kF8 = 44;
constexpr uint64_t kVocab = 262144, kE = 2816, kFF = 2304, kDE = 1024, kDF = 8192;   // (the MLP's 2,112 rows as the pack pads them)

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
}

using Table = std::map<std::string, TensorRef>;

void put(Table& t, const std::string& name, int type, std::vector<uint64_t> shape) {
    TensorRef r;
    r.name = name;
    r.type = type;
    r.bytes = type == kF32 ? 4 : type == kBF16 ? 2 : 1;
    for (uint64_t d : shape) r.bytes *= d;
    r.shape = std::move(shape);
    t.emplace(name, std::move(r));
}

// an F8 matrix [rows][K] and its scale, one or one a row
void mat(Table& t, const std::string& name, uint64_t rows, uint64_t K, bool per_row = false) {
    put(t, name + ".weight", kF8, {K, rows});
    put(t, name + ".scale", kF32, {per_row ? rows : 1});
}

Table table_26b() {
    Table t;
    put(t, "token_embd.weight", kBF16, {kE, kVocab});
    mat(t, "output", kVocab, kE, true);
    put(t, "output_norm.weight", kF32, {kE});
    for (int l = 0; l < 30; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const bool full = l % 6 == 5;
        const uint64_t hd = full ? 512 : 256, qd = 16 * hd, kd = full ? 2 * hd : 8 * hd;
        mat(t, b + "attn_q", qd, kE);
        mat(t, b + "attn_k", kd, kE);
        if (!full) mat(t, b + "attn_v", kd, kE);
        mat(t, b + "attn_output", kE, qd);
        mat(t, b + "ffn_gate", kFF, kE);
        mat(t, b + "ffn_up", kFF, kE);
        mat(t, b + "ffn_down", kE, kFF);
        for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_ffw_norm_1", "post_ffw_norm_2",
                              "pre_ffw_norm_2"})
            put(t, b + n + ".weight", kF32, {kE});
        put(t, b + "attn_q_norm.weight", kF32, {hd});
        put(t, b + "attn_k_norm.weight", kF32, {hd});
        put(t, b + "ffn_gate_inp.weight", kF32, {kE, 128});
        put(t, b + "layer_scalar", kF32, {1});
    }
    const std::string a = "assistant.";
    mat(t, a + "head", kVocab, kDE, true);
    mat(t, a + "pre_proj", kDE, 2 * kE);
    mat(t, a + "post_proj", kE, kDE);
    put(t, a + "output_norm.weight", kF32, {kDE});
    for (int l = 0; l < 4; ++l) {
        const std::string b = a + "blk." + std::to_string(l) + ".";
        const uint64_t hd = l == 3 ? 512 : 256;
        mat(t, b + "attn_q", 4 * hd, kDE);
        mat(t, b + "attn_output", kDE, 4 * hd);
        mat(t, b + "ffn_gate", kDF, kDE);
        mat(t, b + "ffn_up", kDF, kDE);
        mat(t, b + "ffn_down", kDE, kDF);
        for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"}) put(t, b + n + ".weight", kF32, {kDE});
        put(t, b + "attn_q_norm.weight", kF32, {hd});
        put(t, b + "layer_scalar", kF32, {1});
    }
    return t;
}

// what the start holds of the tensor on the card, before the driver's pages
uint64_t held(const TensorRef& t, bool q8) {
    if (t.type != kF8 || !q8) return t.bytes;
    const uint64_t K = t.shape[0], rows = t.shape[1];
    uint64_t n = rows * K;
    for (uint64_t k = 0; k < K; k += 32) n += (rows + 127) / 128 * 128 * 2;
    return (n + 255) / 256 * 256;
}

// the device memory of an allocation: whole pages of 2 MiB past 1 MiB, steps of 512 bytes below
uint64_t mapped(uint64_t n) {
    const uint64_t step = n > (1u << 20) ? 2u << 20 : 512;
    return (n + step - 1) / step * step;
}

}  // namespace

int main() {
    const Table t = table_26b();
    for (const bool q8 : {false, true})
        for (const bool drafter : {false, true}) {
            uint64_t start = 0, dry = 0, files = 0;
            int matrices = 0;
            for (const auto& [name, r] : t) {
                const bool on_card = name != "token_embd.weight" && (drafter || name.rfind("assistant.", 0) != 0);
                const uint64_t want = on_card ? mapped(held(r, q8)) : 0, got = table_bytes(name, r, drafter, q8);
                check(got == want, name + (q8 ? " (Q8)" : " (F8)") + ": the start holds " + std::to_string(want) +
                                       " bytes of the card, the dry run counts " + std::to_string(got));
                start += want, dry += got;
                files += on_card ? mapped(r.bytes) : 0;
                matrices += on_card && r.type == kF8;
            }
            check(start == dry, "the sum");
            check((start > files) == q8, "only the Q8 form takes more than the file's bytes");
            std::printf("%s, %-15s %3d matrices: %5.0f MiB on the card, %3.0f more than the file's bytes\n", q8 ? "Q8" : "F8",
                        drafter ? "with assistant:" : "alone:", matrices, (double) start / 1048576.0, (double) (start - files) / 1048576.0);
        }

    // the index of the drafter's head: beside the Q8 form only, and for a head its picks are compiled for
    Geometry g;
    g.n_vocab = (int) kVocab;
    g.drafter.present = true;
    g.drafter.n_embd = (int) kDE;
    check(draft_index_bytes(g, true) == basalt::kernels::head_index_bytes(kVocab, kDE) && draft_index_bytes(g, true) > (1u << 20),
          "the index of a head of 262,144 x 1,024");
    check(draft_index_bytes(g, false) == 0, "no index beside F8 codes");
    g.drafter.n_embd = 768;
    check(draft_index_bytes(g, true) == 0, "no index of a head of 262,144 x 768");

    // a table that names no shape, or a matrix of no columns: the file's bytes, no division by zero
    TensorRef odd;
    odd.type = kF8;
    odd.bytes = 4096;
    check(card_bytes(odd, true) == 4096, "an F8 tensor without a shape");
    odd.shape = {0, 32};
    check(card_bytes(odd, true) == 4096, "an F8 matrix of no columns");

    std::printf(g_fail ? "%d check(s) FAILED\n" : "gemma4 card bytes: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
