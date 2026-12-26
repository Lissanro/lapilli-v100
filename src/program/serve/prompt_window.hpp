// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// A prompt may release control without consuming the serving loop's other commands.
inline bool prompt_yield_queue(std::deque<std::string>& lines, int slot) {
    for (auto it = lines.begin(); it != lines.end();) {
        if (it->rfind("BYIELD ", 0) != 0) { ++it; continue; }
        const int b = std::atoi(it->c_str() + 7);
        it = lines.erase(it);
        if (b == slot) return true;
    }
    return false;
}

/// Admission can defer a short prompt's tail. Newly admitted slots get a bounded turn before a parked read resumes.
template <class Slots, class Halted, class Ready, class Next>
bool prompt_first_windows(Slots& slots, Halted halted, Ready ready, Next next) {
    std::vector<bool> newly_admitted;
    for (const auto& s : slots) newly_admitted.push_back(s.active && s.produced <= 1);
    for (int round = 0; round < 64 && !halted(); ++round) {
        bool first = false;
        for (size_t b = 0; b < slots.size(); ++b) {
            const auto& s = slots[b];
            first = first || (newly_admitted[b] && s.active && s.produced < std::min<int64_t>(s.max_new, 16));
        }
        if (!first || !ready()) return true;
        if (!next()) return false;
    }
    return true;
}

/// True when a fresh between-chunks admission read should let newly admitted slots take a bounded first turn before chunk 1.
inline bool prompt_first_windows_before_read(bool batch_running, int64_t remaining, int window_rows,
                                             int64_t between_min_rows, int beside_rows) {
    if (!batch_running || window_rows <= 0 || beside_rows <= window_rows) return false;
    const int64_t floor = between_min_rows > 0 ? between_min_rows : (int64_t) window_rows;
    return remaining >= floor;
}

/// Hand the leading BSTOP lines to `stop`. Lines that change nothing a window runs are passed over and stay in the queue
/// for dispatch: "TRACE" (its trace_reply is a no-op once a window's gaps_flush answered it) and a held prompt's PFREE,
/// which the server sends as a request ends: holding the windows behind it left the running slots without one for the
/// rest of a long read. Any other command keeps its place before the next window.
/// (Lapilli) Whether a slot takes a window now: running, and not swapped out unless its request is stopped (a round then
/// ends it). Our slots name no stop flag: their request's stop is asked through `stopped` (Runtime::stopped); a slot type
/// with a flag says it itself.
template <class Slot, class Stopped>
bool slot_takes_window(const Slot& s, int b, Stopped stopped) {
    if (!s.active) return false;
    if constexpr (requires { s.swapped; }) {
        if (!s.swapped) return true;
        if constexpr (requires { s.stop; }) {
            if (s.stop) return true;
        }
        return stopped(b);
    } else {
        return true;
    }
}

/// (Lapilli) `stopped` for a caller that has no stopped request to tell
inline bool no_request_stopped(int) { return false; }

template <class Slot, class Stop, class Stopped = bool (*)(int)>
bool prompt_window_queue(std::deque<std::string>& lines, const std::vector<Slot>& slots, Stop stop,
                         Stopped stopped = no_request_stopped) {
    for (size_t i = 0; i < lines.size();) {
        const std::string& cmd = lines[i];
        if (cmd == "TRACE" || cmd.rfind("PFREE ", 0) == 0) { ++i; continue; }   // passed over, not popped
        if (cmd.rfind("BSTOP ", 0) != 0) return false;
        stop(cmd);
        lines.erase(lines.begin() + (long) i);
    }
    // A swapped-out slot cannot decode until KV room returns; only a pending BSTOP still needs a round to cancel it.
    for (size_t b = 0; b < slots.size(); ++b)
        if (slot_takes_window(slots[b], (int) b, stopped)) return true;
    return false;
}

/// The windows during a prompt read, beside a chunk or between two, go on whatever waits behind the read: the next
/// request's command is taken once the read is done either way, so holding the windows for it stalls the running slots
/// for the rest of the read. The leading stops apply first; true while a slot runs.
template <class Slot, class Stop, class Stopped = bool (*)(int)>
bool prompt_read_queue(std::deque<std::string>& lines, const std::vector<Slot>& slots, Stop stop,
                       Stopped stopped = no_request_stopped) {
    (void) prompt_window_queue(lines, slots, stop, stopped);
    for (size_t b = 0; b < slots.size(); ++b)
        if (slot_takes_window(slots[b], (int) b, stopped)) return true;
    return false;
}

/// The sampler counter of a window whose first `forced` rows are prompt rows: the sampler adds the row, so row `forced`
/// draws index `drawn`.
inline uint64_t window_counter(uint64_t drawn, int forced) { return drawn - (uint64_t) forced; }

/// A prompt's tail past its turn checkpoint, `at` == `turn_at`, read whole by the first decode window: it ends the
/// prompt (`to` == `n` - 1, past `at`) and fits in `rows`.
inline bool tail_in_first_window(int64_t at, int64_t turn_at, int64_t to, int64_t n, int64_t rows) {
    return turn_at > 0 && at == turn_at && to == n - 1 && to > at && n - at <= rows;
}

/// Between two prompt chunks, run at least one ready window. Start another while less than half the chunk time has elapsed.
template <class Clock, class Ready, class Next>
bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next) {
    const auto start = Clock::now();
    const auto budget = (start - chunk_start) / 2;
    do {
        if (!ready()) break;
        if (!next()) return false;
    } while (Clock::now() - start < budget);
    return true;
}

/// Chunk grid boundary and optional next-chunk lookahead span for a gridded text read in [at, text_end).
struct PromptGridSlice {
    int grid = 0;
    int64_t end = 0;
    bool beside = false;
    bool between = false;
    int next_n = 0;
};

inline bool admission_gridded(bool batch_on, int admit_slot, size_t n_slots, bool slot_idle, int prompt_cache) {
    return (batch_on || (admit_slot >= 0 && n_slots > 1 && prompt_cache > 0)) && slot_idle;
}

inline bool admission_can_yield(int admit_slot, size_t n_slots, bool has_ppl, int prompt_cache) {
    return admit_slot >= 0 && n_slots > 1 && (size_t) admit_slot < n_slots && !has_ppl && prompt_cache > 0;
}

/// `one_part`: a read beside running slots shorter than the model's prefill_between_min_rows, read whole.
/// `alone_min_rows`: the fewest rows a chunk holds with no slot running (prefill_alone_min_rows); (Lapilli) `window_min_rows`: beside
/// running slots (prefill_window_min_rows).
inline PromptGridSlice plan_prompt_grid(int64_t at, int64_t text_end, bool gridded, bool batch_running,
                                        int window_rows, int alone_rows, int beside_rows, bool one_part = false,
                                        int alone_min_rows = 0, int window_min_rows = 0) {
    PromptGridSlice s;
    s.grid = gridded ? (batch_running ? (one_part ? 0 : window_rows) : alone_rows) : 0;
    s.end = s.grid > 0 ? std::min(text_end, (at / s.grid + 1) * s.grid) : text_end;
    if (s.grid > 0) {
        const int least = batch_running ? window_min_rows : alone_min_rows;
        if (s.end - at < least) s.end = std::min(text_end, s.end + s.grid);
        if (text_end - s.end < least) s.end = text_end;
    }
    s.beside = s.grid > 0 && batch_running && s.end - at >= beside_rows;
    s.between = s.grid > 0 && batch_running && !s.beside;
    if (s.grid > 0 && s.end < text_end && !s.between && !s.beside) {
        const int64_t next_end = std::min(text_end, (s.end / s.grid + 1) * s.grid);
        s.next_n = (int) (next_end - s.end);
    }
    return s;
}

}  // namespace basalt::program::serve
