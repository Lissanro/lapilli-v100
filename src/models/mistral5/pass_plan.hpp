// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>

namespace basalt::models::mistral5 {

/// The full-width chunks a pass's streams can hold: the first one's, and one more per `stream` bytes of the `free` bytes (with what
/// the tier lent) above `held`, at most `chunks` (those the rows take) and `most`.
inline int room_chunks(uint64_t free, uint64_t held, uint64_t stream, int chunks, int most) {
    const uint64_t spare = free > held ? free - held : 0;
    return (int) std::min<uint64_t>({(uint64_t) std::max(1, most), 1 + spare / std::max<uint64_t>(stream, 1),
                                     (uint64_t) std::max(1, chunks)});
}

/// The chunks of a pass over `rows` rows, `chunk` rows each: at most `cap` of the full width and, when the path has a stream for it
/// (`tail_rows` > 0), one more, short chunk of at most `tail_rows` rows after them. A last chunk of at most `window_rows` rows is left
/// to the window kernels. The pass then takes min(rows, chunks * chunk) rows; the rest is the next pass's.
inline int pass_chunks(int rows, int chunk, int cap, int tail_rows, int window_rows) {
    const int slots = cap + (tail_rows > 0 ? 1 : 0);
    int chunks = std::max(1, std::min(slots, (rows + chunk - 1) / chunk));
    if (chunks > 1 && rows - (chunks - 1) * chunk <= window_rows) --chunks;
    // the short slot's chunk is what is left of the pass (at most a full chunk): it has to fit that slot's streams
    if (chunks > cap && std::min(chunk, rows - (chunks - 1) * chunk) > tail_rows) --chunks;
    return chunks;
}

/// The bytes above the floor to ask of the tier for a prompt that needs `need`, `avail` of them there now (`loan` of those the
/// tier's loan, one block). The staging is one block too (`staging` bytes): when the free memory beside the loan, the `floor`
/// included (the prompt leaves as much of the loan unused), cannot hold it, the loan has to hold it whole, however much the two
/// have together. A prompt fits once avail >= the result.
inline uint64_t staging_need(uint64_t need, uint64_t avail, uint64_t loan, uint64_t floor, uint64_t staging) {
    const uint64_t beside = avail > loan ? avail - loan : 0;
    return beside + floor >= staging ? need : std::max(need, beside + staging);
}

/// (Lapilli, V100) The rows from which a read runs as a chunk rather than windows of `window_rows`, no expert being copied in for it. Two V100s read
/// 53 rows in 70 ms as a chunk and in 87 as four windows, about 20 ms a window: at three the two are a tie. `asked`: --exp prompt_chunks_v70, 0
/// for windows always. With experts off the cards, a chunk copies each layer's off-card experts in once a pass (about 2 s a sweep on one V100
/// while windows take 1.3 to 2.1 ms a row): `staged` keeps shorter reads in windows, for about the sweep's worth of them.
constexpr int kChunkWindowsV70 = 3;
constexpr int kChunkStagedWindowsV70 = 80;
inline int chunk_from_v70(int asked, int window_rows, bool staged = false) {
    if (asked <= 0) return INT_MAX;
    const int from = std::max(asked, window_rows);
    return staged ? std::max(from, kChunkStagedWindowsV70 * window_rows) : from;
}

/// (Lapilli, V100) The prompt grid of a session with other slots (kGridRows on upstream's cards, one chunk of theirs). A piece of a read is how
/// long the slots that write wait, since none reads beside their windows: where the card reads in chunks, one of kBetweenRowsV70 rows, or of
/// `widest` while no slot writes (`alone`); else kGridWindowsV70 windows of `window_rows` rows, where kGridRows would be 1,024 of them.
constexpr int kGridWindowsV70 = 32, kBetweenRowsV70 = 2048;
inline int grid_rows_v70(bool chunks, int widest, int window_rows, bool alone) {
    if (!chunks) return kGridWindowsV70 * window_rows;
    return alone ? widest : std::min(widest, kBetweenRowsV70);
}

/// (Lapilli, V100) The rows of the next chunk of at most `chunk` rows, `rows` still to read. A rest of `windows` rows or fewer would be read in
/// windows, which round differently in the last places: the chunk leaves it enough of its rows to be a chunk too (while it stays one itself). With
/// such a least chunk on the grid as well (Session::prefill_window_min_rows), every row of a read of more than `windows` rows is read in chunks,
/// wherever it is cut.
inline int chunk_take_v70(int rows, int chunk, int windows) {
    const int n = std::min(rows, chunk), rest = rows - n;
    return rest > 0 && rest <= windows && n > 2 * (int64_t) windows ? rows - windows - 1 : n;
}

}  // namespace basalt::models::mistral5
