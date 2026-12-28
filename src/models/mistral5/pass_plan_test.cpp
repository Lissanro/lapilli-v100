// src/models/mistral5/pass_plan_test.cpp - the chunks of a prompt pass: a pass handed more rows than its slots hold takes as many
// chunks as it has slots (the rest is the next pass's), the short last chunk takes the stream made for it only when it fits that
// stream, and a window-sized last chunk is left to the window kernels; the slots are those the room beside the buffers holds.
// (Lapilli) And the grid of a V100's read beside other slots: how long they wait for one piece, and that its cuts change no row's path.
#include "models/mistral5/pass_plan.hpp"
#include "program/serve/prompt_window.hpp"

#include <cstdio>

namespace {
using basalt::models::mistral5::chunk_from_v70;
using basalt::models::mistral5::chunk_take_v70;
using basalt::models::mistral5::grid_rows_v70;
using basalt::models::mistral5::kBetweenRowsV70;
using basalt::models::mistral5::kChunkStagedWindowsV70;
using basalt::models::mistral5::kChunkWindowsV70;
using basalt::models::mistral5::pass_chunks;
using basalt::models::mistral5::room_chunks;
using basalt::models::mistral5::staging_need;

int failures = 0;
void expect(int got, int want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: %d chunks, expected %d\n", what, got, want);
        ++failures;
    }
}

void expect_mib(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: %llu MiB, expected %llu\n", what, (unsigned long long) got, (unsigned long long) want);
        ++failures;
    }
}

constexpr int R = 16384, W = 16;

// main's choice, written out (before the short last chunk's stream existed): two lines of Session::prefill_step
int main_chunks(int rows, int chunk, int cap, int window_rows) {
    int chunks = std::max(1, std::min(cap, (rows + chunk - 1) / chunk));
    if (chunks > 1 && rows - (chunks - 1) * chunk <= window_rows) --chunks;
    return chunks;
}
}  // namespace

int main() {
    // no stream for a short chunk
    expect(pass_chunks(R, R, 1, 0, W), 1, "one chunk");
    expect(pass_chunks(2 * R + 3000, R, 1, 0, W), 1, "one slot, more rows: the next pass takes the rest");
    expect(pass_chunks(2 * R, R, 3, 0, W), 2, "three slots, two chunks");
    expect(pass_chunks(3 * R, R, 3, 0, W), 3, "three slots, three chunks");
    expect(pass_chunks(3 * R + 5, R, 3, 0, W), 3, "three slots, more rows than slots hold: all three slots");
    expect(pass_chunks(3 * R + 2847, R, 2, 0, W), 2, "two slots of three chunks and a piece: both slots (a card that can lend one extra stream)");
    expect(pass_chunks(R + W, R, 2, 0, W), 1, "a window-sized last chunk goes to the window kernels");
    expect(pass_chunks(R + W + 1, R, 2, 0, W), 2, "one row over a window");
    // one slot and a stream for the short last chunk
    expect(pass_chunks(R + 4000, R, 1, 4096, W), 2, "a chunk and a piece that fits");
    expect(pass_chunks(R + 4096, R, 1, 4096, W), 2, "the piece is as long as the stream");
    expect(pass_chunks(R + 4097, R, 1, 4096, W), 1, "the piece is one row over the stream");
    expect(pass_chunks(2 * R + 100, R, 1, 4096, W), 1, "two chunks and a bit: the second would go in the short slot, a full chunk does not fit it");
    // three slots and a short one
    expect(pass_chunks(3 * R + 2000, R, 3, 2048, W), 4, "three chunks and a piece that fits");
    expect(pass_chunks(3 * R + 2048, R, 3, 2048, W), 4, "three chunks and a piece as long as the stream");
    expect(pass_chunks(3 * R + 2049, R, 3, 2048, W), 3, "three chunks and a piece one row over the stream");
    expect(pass_chunks(3 * R + W, R, 3, 2048, W), 3, "three chunks and a window-sized piece");
    // fewer full slots than whole chunks, with the short one kept
    expect(pass_chunks(2 * R + 3000, R, 2, 3072, W), 3, "two slots and the short one, two chunks and a piece");
    expect(pass_chunks(3 * R + 3000, R, 2, 3072, W), 2, "two slots and the short one, three chunks and a piece: the short slot would take a full chunk");
    // a short stream that is not used or does not fit
    expect(pass_chunks(R + 4000, R, 2, 4096, W), 2, "a chunk and a piece with two full slots: the short stream is not used");
    expect(pass_chunks(4 * R, R, 3, 4096, W), 3, "four whole chunks, three slots: the remainder is a whole chunk and does not fit the short stream");
    // with no short stream the choice is main's, for every number of rows and slots
    for (int rows = 1; rows <= 6 * R; rows += 331)
        for (int cap = 1; cap <= 3; ++cap)
            if (pass_chunks(rows, R, cap, 0, W) != main_chunks(rows, R, cap, W)) {
                std::printf("FAIL: %d rows, %d slots: %d chunks, main takes %d\n", rows, cap, pass_chunks(rows, R, cap, 0, W), main_chunks(rows, R, cap, W));
                ++failures;
            }
    // at most the full slots and the short one, and the short one only for rows that fit its stream
    for (int rows = 1; rows <= 6 * R; rows += 331)
        for (int cap = 1; cap <= 3; ++cap)
            for (int tail = 0; tail <= 4096; tail += 1024) {
                const int n = pass_chunks(rows, R, cap, tail, W);
                const int last = std::min(R, rows - (n - 1) * R);
                if (n > cap + (tail > 0 ? 1 : 0) || (n > cap && last > tail)) {
                    std::printf("FAIL: %d rows, %d slots, short stream %d: %d chunks, the last holds %d rows\n", rows, cap, tail, n, last);
                    ++failures;
                }
            }
    // every pass takes at least one chunk
    for (int rows = 1; rows <= 5 * R + 5000; rows += 997)
        for (int cap = 1; cap <= 3; ++cap)
            for (int tail = 0; tail <= 4096; tail += 2048)
                if (pass_chunks(rows, R, cap, tail, W) < 1) {
                    std::printf("FAIL: no chunk for %d rows, %d slots, tail %d\n", rows, cap, tail);
                    ++failures;
                }
    // the room beside the buffers (MiB): a floor of 512, buffers that take 1476 of a 3018 budget (their products share 1542) and
    // 1874 of staging leave 1722 of 5584 free, six streams of 288, and four chunks hold the rows. With the budget in full the
    // spare is 179 and every chunk is its own pass.
    constexpr uint64_t M = 1ull << 20;
    expect(room_chunks(5584 * M, (512 + 1476 + 1874) * M, 288 * M, 4, 64), 4, "the buffers as allocated: the four chunks in one pass");
    expect(room_chunks(5584 * M, (512 + 3018 + 1874) * M, 288 * M, 4, 64), 1, "the budget in full: one chunk a pass");
    expect(room_chunks(5584 * M, (512 + 1476 + 1874) * M, 288 * M, 9, 64), 6, "more chunks than the room holds: the streams that fit");
    expect(room_chunks(5584 * M, (512 + 1476 + 1874) * M, 288 * M, 9, 3), 3, "at most `most` chunks");
    expect(room_chunks(100 * M, 200 * M, 288 * M, 4, 64), 1, "less free than held: one chunk");
    expect(room_chunks(287 * M, 0, 288 * M, 4, 64), 1, "a stream short of a second chunk");
    expect(room_chunks(288 * M, 0, 288 * M, 4, 64), 2, "exactly one more stream");
    expect(room_chunks(5584 * M, 0, 288 * M, 0, 64), 1, "no chunk count: one");
    // the staging is one block: a loan and the memory beside it that hold it only together do not fit it (MiB, a floor of 512)
    expect_mib(staging_need(3900, 3950, 2300, 512, 3500), 1650 + 3500, "2.2 GiB lent, 1.6 GiB beside: the loan grows to the staging");
    expect_mib(staging_need(3900, 1650, 0, 512, 3500), 1650 + 3500, "nothing lent yet: the first lend holds the staging");
    expect_mib(staging_need(3900, 5200, 3550, 512, 3500), 5150, "the loan holds the staging: what is there (5200) is enough");
    expect_mib(staging_need(3900, 4000, 0, 512, 3500), 3900, "no loan: free memory holds the staging");
    expect_mib(staging_need(3900, 4100, 1000, 512, 3500), 3900, "the memory beside a small loan holds the staging with the floor's");
    expect_mib(staging_need(7000, 1650, 0, 512, 3500), 7000, "wide buffers ask for more than the staging");
    expect_mib(staging_need(600, 700, 0, 512, 0), 600, "no expert off the card, no staging");
    // a prompt fits when the sum holds the need and one of the two blocks the staging, and only then
    for (uint64_t need = 500; need <= 9000; need += 170)
        for (uint64_t avail = 0; avail <= 9000; avail += 230)
            for (uint64_t loan = 0; loan <= avail; loan += 190)
                for (uint64_t staging = 0; staging <= need; staging += 410) {
                    const bool fits = avail >= staging_need(need, avail, loan, 512, staging);
                    if (fits != (avail >= need && (loan >= staging || avail - loan + 512 >= staging))) {
                        std::printf("FAIL: need %llu, avail %llu, loan %llu, staging %llu: fits %d\n", (unsigned long long) need,
                                    (unsigned long long) avail, (unsigned long long) loan, (unsigned long long) staging, (int) fits);
                        ++failures;
                    }
                }
    // (Lapilli) where a V100 starts to read in chunks: never under a window, never at all when 0 is asked, and far higher while
    // the off-card experts are staged from RAM
    expect(chunk_from_v70(kChunkWindowsV70 * W, W), 48, "a V100's chunks past three windows");
    expect(chunk_from_v70(kChunkWindowsV70 * W, W, true), kChunkStagedWindowsV70 * W, "with experts staged from RAM, the sweep's worth");
    expect(chunk_from_v70(4096, W, true), 4096, "a wider number asked for stays");
    expect(chunk_from_v70(3, W), W, "no chunk narrower than a window");
    expect(chunk_from_v70(2048, W), 2048, "the number asked for");
    expect(chunk_from_v70(0, W), INT_MAX, "windows always (--exp prompt_chunks_v70=0)");
    expect(chunk_from_v70(0, W, true), INT_MAX, "... with experts staged too");
    // (Lapilli) a V100's grid: one chunk where it reads in chunks, else 32 windows; a piece is never more windows than that, and only a read
    // that starts off the grid gets one more window than it would have alone
    expect(grid_rows_v70(true, 8192, W, true), 8192, "a V100 that reads in chunks, no slot writing: one of the widest");
    expect(grid_rows_v70(true, 8192, W, false), kBetweenRowsV70, "... beside slots that write: a shorter one");
    expect(grid_rows_v70(true, 512, W, true), 512, "a narrower chunk (--exp prompt_chunk_rows_v70)");
    expect(grid_rows_v70(true, 512, W, false), 512, "... beside slots that write");
    expect(grid_rows_v70(false, 8192, W, true), 32 * W, "a V100 that reads in windows: 32 of them");
    expect(grid_rows_v70(false, 8192, W, false), 32 * W, "... beside slots that write");
    const int grid = grid_rows_v70(false, 8192, W, false);
    for (int from : {0, 16, 511, 5003, 16384})
        for (int to : {from + 129, from + 32000, 262143}) {
            int windows = 0;
            for (int at = from; at < to;) {
                const int end = std::min(to, (at / grid + 1) * grid), piece = (end - at + W - 1) / W;
                if (piece < 1 || piece > 32) expect(piece, 32, "the windows of a piece");
                windows += piece, at = end;
            }
            const int alone = (to - from + W - 1) / W, more = from % W ? 1 : 0;
            if (windows < alone || windows > alone + more) expect(windows, alone, "the windows of a whole read");
        }
    // (Lapilli) A V100's chunks and windows round differently: the way a row is read may follow its text alone. Whole or cut on a grid, with
    // slots that write or none, in chunks as wide as the card has room for: a text of more than chunk_from rows is chunks to its last row
    const int from48 = chunk_from_v70(kChunkWindowsV70 * W, W);
    int cuts = 0, crumbs = 0;
    for (const int64_t start : {0, 5, 2000, 2040, 2047, 8150, 8191, 8192, 10007})
        for (int len = 1; len <= 34000; len += len < 200 ? 1 : len % 2048 < 60 || len % 2048 > 1990 ? 1 : 97)
            for (const int chunk : {8192, 4096, 512})
                for (int way = 0; way < 5; ++way) {   // one slot; more, none writing; more, some writing; they stop, or start, every other piece
                    const int64_t stop = start + len;
                    bool writing = way == 2 || way == 3;
                    for (int64_t at = start; at < stop;) {
                        const int64_t end = basalt::program::serve::plan_prompt_grid(at, stop, way > 0, writing, grid_rows_v70(true, 8192, W, false),
                                                                                    grid_rows_v70(true, 8192, W, true), INT_MAX, false,
                                                                                    from48 + 1, from48 + 1).end;
                        if (way > 2) writing = !writing;
                        for (int left = (int) (end - at); left > 0;) {   // Session::prefill_chunk
                            const bool windows = left <= from48;
                            const int n = windows ? std::min(W, left) : chunk_take_v70(left, chunk, from48);
                            if (n < 1 || n > chunk) { expect(n, chunk, "the rows of a chunk"); break; }
                            crumbs += windows != (len <= from48);
                            left -= n, ++cuts;
                        }
                        at = end;
                    }
                }
    if (cuts < 100000) expect(cuts, 100000, "the cuts looked at");
    expect(crumbs, 0, "pieces of a long read that go in windows, or of a short one in a chunk");
    expect(chunk_take_v70(600, 512, 512), 512, "windows asked for as wide as a chunk: the chunk is left as it is");
    if (failures == 0) std::printf("mistral5_pass_plan_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
