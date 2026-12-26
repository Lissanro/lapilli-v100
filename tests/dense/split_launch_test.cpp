// tests/dense/split_launch_test.cpp - the order a layer split's cards are launched in when one of them has no memory for its graph
// (src/dense/split_launch.hpp): on two and three pretend cards, whichever have their graph, every window ends, no kernel is launched
// for the first time behind a wait nothing on its way will end, and a window that fails leaves no card waiting (CPU only).
#include "dense/split_launch.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int fails = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("split_launch_test: FAIL %s\n", what.c_str());
    ++fails;
}

// The cards' streams: each runs what was launched into it, in order, a wait until its flag is up.
struct Op {
    enum Kind { Work, Wait, Raise } kind;
    int flag = 0;
};
struct Cards {
    explicit Cards(int cards) : n(cards), queue((size_t) cards), done((size_t) cards), up((size_t) cards * 2) {}
    int n;
    std::vector<std::vector<Op>> queue;   // [card]
    std::vector<size_t> done;             // [card] the operations of it that have run
    std::vector<bool> up;                 // [2c]: card c's rows are in; [2c + 1]: its rows are back
    bool stuck = false, released = false;

    void run() {
        for (bool moved = true; moved;) {
            moved = false;
            for (size_t c = 0; c < (size_t) n; ++c)
                while (done[c] < queue[c].size()) {
                    const Op& op = queue[c][done[c]];
                    if (op.kind == Op::Wait && !released && !up[(size_t) op.flag]) break;
                    if (op.kind == Op::Raise) up[(size_t) op.flag] = true;
                    ++done[c];
                    moved = true;
                }
        }
    }
    bool idle(int c) {
        run();
        return done[(size_t) c] == queue[(size_t) c].size();
    }
    bool all_idle() {
        bool all = true;
        for (int c = 0; c < n; ++c) all = idle(c) && all;
        return all;
    }
    // card c's window, each operation given to `launch`; `handed` between its hand-off and its wait for the rows that come back
    template <class Launch, class Handed>
    void window(int c, Launch launch, Handed handed) {
        if (c > 0) launch(Op{Op::Wait, 2 * c});
        launch(Op{Op::Work});
        if (c + 1 < n) {
            launch(Op{Op::Raise, 2 * (c + 1)});
            handed();
            launch(Op{Op::Wait, 2 * (c + 1) + 1});
            launch(Op{Op::Work});
        }
        if (c > 0) launch(Op{Op::Raise, 2 * c + 1});
    }
    void graph(int c) {
        window(c, [&](Op op) { queue[(size_t) c].push_back(op); }, [] {});
    }
    // as launched: each kernel's first launch waits for the card to idle
    template <class Handed>
    void kernels(int c, Handed handed) {
        window(c, [&](Op op) {
            if (!idle(c)) stuck = true;
            queue[(size_t) c].push_back(op);
        }, handed);
    }
};

void orders(int n) {
    for (unsigned bits = 0; bits < 1u << n; ++bits) {
        bool graphs[4];
        std::string name = std::to_string(n) + " cards, graphs";
        for (int c = 0; c < n; ++c) name += (graphs[c] = (bits >> c & 1) != 0) ? " yes" : " no";
        for (int bad = -1; bad < n; ++bad) {   // the card whose launch fails (-1: none)
            Cards w(n);
            std::vector<int> launched((size_t) n, 0);
            const auto went = [&](int c) { return ++launched[(size_t) c], c != bad; };
            const bool ok = basalt::dense::launch_split(n, graphs, [&](int c) {
                if (c != bad) w.graph(c);
                return went(c);
            }, [&](int c, const std::function<void()>& next) {
                if (c == bad) return went(c);
                w.kernels(c, next);
                return went(c);
            }, [&] { w.released = true; });
            const std::string at = name + (bad < 0 ? "" : ", card " + std::to_string(bad) + " fails");
            check(ok == (bad < 0), at + ": the result");
            check(!w.stuck, at + ": a kernel launched behind a wait that nothing on its way ends");
            check(w.all_idle(), at + ": a card left waiting");
            for (int c = 0; c < n && bad < 0; ++c) check(launched[(size_t) c] == 1, at + ": each card launched once");
            check(bad >= 0 || !w.released, at + ": nothing to release");
        }
    }
}

// The test sees the order that hangs: the later card's kernels first, one by one, as its graph goes.
void later_first() {
    Cards w(2);
    w.kernels(1, [] {});
    check(w.stuck, "the later card first, one kernel at a time, is a wait for ever");
}

}  // namespace

int main() {
    later_first();
    orders(2);
    orders(3);
    if (fails == 0) std::printf("split_launch_test: ok\n");
    return fails == 0 ? 0 : 1;
}
