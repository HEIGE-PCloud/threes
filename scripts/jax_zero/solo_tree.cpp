// One V9 decision. Public-state stochastic PUCT on the host. Only distinct
// unevaluated leaves cross to the network, in batches from this SAME tree.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory_resource>
#include <random>
#include <vector>

namespace {
using Board = std::array<int, 16>;

struct State {
    Board board;
    int hint, counts[3], moves, slots;
};

State unpack(const int* x) {
    State s{};
    std::copy_n(x, 16, s.board.begin());
    s.hint = x[16];
    std::copy_n(x + 17, 3, s.counts);
    s.moves = x[20];
    s.slots = x[21];
    return s;
}

int cell(int a, int line, int pos) {
    if (a & 1) pos = 3 - pos;
    return a < 2 ? 4 * pos + line : 4 * line + pos;
}

struct Swipe {
    Board board;
    int lines[4]{}, count = 0;
};

Swipe swipe(const Board& board, int a) {
    Swipe out;
    out.board = board;
    for (int l = 0; l < 4; ++l) {
        bool changed = false;
        for (int k = 1; k < 4; ++k) {
            int& dest = out.board[cell(a, l, k - 1)];
            int& src = out.board[cell(a, l, k)];
            if (src && (!dest || dest + src == 3 || (src >= 3 && dest == src && src < 15))) {
                dest = dest ? std::max(3, src + 1) : src;
                src = 0;
                changed = true;
            }
        }
        if (changed) out.lines[out.count++] = l;
    }
    return out;
}

int largest(const Board& b) { return *std::max_element(b.begin(), b.end()); }
int width(int hint) { return std::clamp(hint - 3, 1, 3); }

// Same conditional probabilities as game.transition. The real game never
// calls this function. Its draws always use the original JAX stream.
State transition(const State& s, const Swipe& after, int a, const float* u, int& outcome) {
    State t = s;
    int line = after.lines[std::min(int(u[0] * after.count), after.count - 1)];
    int off = std::min(int(u[1] * width(s.hint)), width(s.hint) - 1);
    t.board = after.board;
    t.board[cell(a, line, 3)] = s.hint - off;
    ++t.moves;
    int rank = largest(t.board);
    bool eligible = t.moves >= 22 && rank >= 7 && s.slots > 0;
    if (eligible && u[2] * s.slots < 1) {
        t.slots = 0;
        t.hint = rank - 3 - int(u[3] * std::max(1, rank - 8));
    } else {
        int n = s.counts[0] + s.counts[1] + s.counts[2];
        float ticket = u[4] * n;
        int i = (ticket >= s.counts[0]) + (ticket >= s.counts[0] + s.counts[1]);
        t.hint = 1 + i;
        if (n == 1) std::fill_n(t.counts, 3, 4);
        else --t.counts[i];
        t.slots -= eligible;
    }
    if (t.moves >= 22 && (t.moves - 21) % 21 == 0) t.slots = 21;
    outcome = (line * 3 + off) * 12 + t.hint - 1;
    return t;
}

struct Edge {
    Swipe after;
    int visits = 0, pending = 0, child = -1;
    float prior = 0;
    double sum = 0;
};

struct Node {
    State state;
    Edge edges[4];
    int parent, action, outcome, sibling;
    int points, legal = 0, win = -1;
    float gamma, value = 0;
    bool ready = false;

    Node(const State& state, int parent, int action, int outcome, int sibling,
         const int* scores, const float* discounts)
        : state(state), parent(parent), action(action), outcome(outcome), sibling(sibling) {
        auto score = [&](const Board& b) {
            int result = 0;
            for (int v : b) result += scores[v];
            return result;
        };
        points = score(state.board);
        gamma = discounts[largest(state.board)];
        for (int a = 0; a < 4; ++a) {
            Swipe& after = edges[a].after;
            after = swipe(state.board, a);
            if (!after.count) continue;
            ++legal;
            if (win < 0 && largest(after.board) == 15) {
                win = a;
                int total = 0;
                for (int i = 0; i < width(state.hint); ++i) total += scores[state.hint - i];
                value = score(after.board) - points + float(total) / width(state.hint);
            }
        }
        // Known exact outcomes do not require a neural evaluation.
        ready = !legal || win >= 0;
    }

    void observation(float* dst) const {
        std::copy_n(state.board.begin(), 16, dst);
        dst[16] = state.hint - 1;
        for (int i = 0; i < 3; ++i) dst[17+i] = state.counts[i] / 4.f;
        dst[20] = (std::max(0, state.moves - 21) % 21) / 21.f;
        dst[21] = state.slots / 21.f;
        for (int i = 0; i < 4; ++i) dst[22+i] = edges[i].after.count ? 0 : -1000;
    }

    bool evaluate(const float* pred) {
        float sum = 0;
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(pred[i]) || pred[i] < 0) return false;
            if (edges[i].after.count) sum += (edges[i].prior = std::max(1e-6f, pred[i]));
        }
        if (!std::isfinite(pred[4]) || pred[4] < 0 || !(sum > 0)) return false;
        for (auto& e : edges) e.prior /= sum;
        value = pred[4];
        ready = true;
        return true;
    }

    int select(float exploration) const {
        int uncovered = -1, count = 0;
        for (int a = 0; a < 4; ++a) {
            auto& e = edges[a];
            count += e.visits + e.pending;
            if (parent < 0 && !e.visits && !e.pending && e.prior > 0 &&
                (uncovered < 0 || e.prior >= edges[uncovered].prior)) uncovered = a;
        }
        if (uncovered >= 0) return uncovered;
        float u = exploration * std::sqrt(float(count + 1));
        float scale = 128.f + points / 12.f;
        if (parent < 0) scale = std::max(scale, value);
        int choice = -1;
        float best = -1;
        for (int a = 0; a < 4; ++a) {
            auto& e = edges[a];
            if (e.prior == 0) continue;
            // Virtual mean. Reserve visits for exploration without treating
            // in-flight work as a loss, or changing any accumulated rewards.
            float q = e.visits ? float(e.sum / e.visits) : value;
            float score = q / (q + scale) + u * e.prior / (1 + e.visits + e.pending);
            if (score >= best) { choice = a; best = score; }
        }
        return choice;
    }
};

struct Tree {
    // Keep parent references valid across insertions. Allocate in blocks
    // and release all the tree storage together at the end of a decision.
    std::pmr::monotonic_buffer_resource arena;
    std::pmr::deque<Node> nodes{&arena};
    std::mt19937_64 rng;
    const int* scores;
    const float* discounts;
    float exploration;
    std::vector<int> pending, evaluate;
    int visits = 0, collisions = 0, exact = 0, depth = 0;

    Tree(const int* state, uint64_t key, const int* points, const float* gamma, float c)
        : rng(key), scores(points), discounts(gamma), exploration(c) {
        nodes.emplace_back(unpack(state), -1, -1, -1, -1, scores, discounts);
    }

    void backup(int child) {
        double v = nodes[child].value;
        while (child != 0) {
            auto& n = nodes[child];
            auto& parent = nodes[n.parent];
            auto& e = parent.edges[n.action];
            v = n.points - parent.points + parent.gamma * v;
            e.sum += v;
            ++e.visits;
            --e.pending;
            child = n.parent;
        }
        ++visits;
    }

    void descend() {
        int idx = 0;
        for (int d = 1;; ++d) {
            auto& node = nodes[idx];
            int a = node.select(exploration);
            auto& edge = node.edges[a];
            ++edge.pending;
            float u[5];
            for (float& v : u) v = (rng() >> 41) * 0x1p-23f;
            int outcome;
            State s = transition(node.state, edge.after, a, u, outcome);
            // Siblings are the (usually very few) outcomes of one swipe.
            int child = edge.child;
            while (child >= 0 && nodes[child].outcome != outcome) child = nodes[child].sibling;
            if (child < 0) {
                child = int(nodes.size());
                nodes.emplace_back(s, idx, a, outcome, edge.child, scores, discounts);
                edge.child = child;
                if (!nodes[child].ready) evaluate.push_back(child);
            } else if (!nodes[child].ready) {
                ++collisions;
            } else if (nodes[child].legal && nodes[child].win < 0) {
                idx = child;
                continue;
            }
            depth = std::max(depth, d);
            if (nodes[child].ready) {
                ++exact;
                backup(child);
            } else {
                pending.push_back(child);
            }
            return;
        }
    }
};
}  // namespace

// All buffers owned by the Python solver remain live for the call.
// A negative status signals an invalid board, value, or incomplete backup.
extern "C" {
Tree* solo_new(const int* state, uint64_t key, const int* points, const float* gamma, float c) {
    return new Tree(state, key, points, gamma, c);
}
void solo_delete(Tree* tree) { delete tree; }

int solo_request(Tree* tree, int limit, float* obs) {
    auto& root = tree->nodes.front();
    if (!root.legal || !tree->evaluate.empty()) return -1;
    if (root.win >= 0 || root.legal == 1) return 0;
    if (!root.ready) {
        tree->evaluate.push_back(0);
    } else {
        // Ramp up as the tree fills so the first batch doesn't simply
        // resample the few distinct outcomes of the opening swipe.
        limit = std::min(limit, std::max(4, tree->visits / 4));
        for (int i = 0; i < limit; ++i) tree->descend();
    }
    int n = 0;
    for (int idx : tree->evaluate) tree->nodes[idx].observation(obs + 26 * n++);
    return n;
}
int solo_resolve(Tree* tree, const float* pred) {
    int n = 0;
    for (int idx : tree->evaluate) {
        if (!tree->nodes[idx].evaluate(pred + 5 * n++)) return -1;
    }
    for (int idx : tree->pending) tree->backup(idx);
    tree->pending.clear();
    tree->evaluate.clear();
    return tree->visits;
}
int solo_result(Tree* tree, int* stats, float* values) {
    if (!tree->pending.empty() || !tree->evaluate.empty()) return -1;
    auto& root = tree->nodes.front();
    int choice = -1;
    for (int a = 0; a < 4; ++a) {
        auto& e = root.edges[a];
        if (e.pending) return -1;
        stats[a] = e.visits;
        values[a] = e.visits ? float(e.sum / e.visits) : 0;
        if (e.after.count && (choice < 0 || e.visits > stats[choice] ||
            (e.visits == stats[choice] && e.prior >= root.edges[choice].prior))) choice = a;
    }
    stats[4] = tree->collisions;
    stats[5] = tree->exact;
    stats[6] = tree->depth;
    return root.win >= 0 ? root.win : choice;
}

// Rule parity test using identical random variates on the host and in JAX.
int solo_probe(const int* state, int a, const float* draws, int* dst, float* obs) {
    State s = unpack(state);
    int points[16]{};
    float gamma[16]{};
    Node n(s, -1, -1, -1, -1, points, gamma);
    n.observation(obs);
    if (a < 0 || a >= 4 || !n.edges[a].after.count) return -1;
    int outcome;
    auto t = transition(s, n.edges[a].after, a, draws, outcome);
    std::copy_n(t.board.begin(), 16, dst);
    dst[16] = t.hint;
    std::copy_n(t.counts, 3, dst + 17);
    dst[20] = t.moves;
    dst[21] = t.slots;
    return outcome;
}
}
