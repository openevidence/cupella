#pragma once
// Additive evidence. Every column says by itself how much likelier its value is for a right match than for a chance one: a table
// of log ratios over steps of the column. A logistic regression then weighs the tables, which corrects for what columns share.
//
// Steps are fine wherever either kind of row is dense, and neighbouring steps share their evidence only as far as their counts
// are few: the log ratio is taken for a random walk over the steps, whose roughness is learned from the column. The strength of
// the penalty on the weights is learned as well, by the evidence procedure.
#include "dia_core.hpp"
#include "hgb_core.hpp"
#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cupella {

struct Evidence {
    static constexpr int kSteps = 64, kMissing = kSteps;
    std::vector<int32_t> column;        // of the two matrices side by side
    std::vector<float> edge;            // kSteps for every column: the largest value of each step but the last, then infinity
    std::vector<double> value;          // kSteps + 1 for every column: what a step adds to the log odds, the last for a missing value
    std::vector<double> weight;         // of every standardized table
    std::vector<double> fitted;         // log odds of the training rows
    std::vector<uint32_t> lot;          // a number for every training row, drawn by what it shows and not by where it stands
    double start = 0.0, penalty = 0.0;
};

namespace evidence_detail {

struct Rows {                           // rows `index` of two matrices side by side
    const float *base, *more;
    int64_t n_base, n_more;
    const int32_t* index;
    inline float at(int64_t k, int32_t column) const noexcept {
        const int64_t r = index[k];
        return column < n_base ? base[r * n_base + column] : more[r * n_more + (column - n_base)];
    }
};

// Step of every value of a row: the number of edges below it.
CUPELLA_IRLS_CLONES inline void steps_of(const float* __restrict x, const float* __restrict edge, size_t columns, int32_t* __restrict step) noexcept {
    for (size_t c = 0; c < columns; ++c) {
        const float v = x[c];
        const float* const e = edge + c * Evidence::kSteps;
        int32_t below = 0;
        for (int j = 0; j < Evidence::kSteps; ++j) below += v > e[j] ? 1 : 0;
        step[c] = std::isfinite(v) ? below : Evidence::kMissing;
    }
}

// Edges between steps of equal weight, where right and chance rows weigh one half each.
inline void place_edges(std::vector<float>& right, std::vector<float>& chance, float* edge) {
    hgb_detail::sort_floats(right);
    hgb_detail::sort_floats(chance);
    std::fill(edge, edge + Evidence::kSteps, std::numeric_limits<float>::infinity());
    const double wr = 0.5 / static_cast<double>(std::max<size_t>(1, right.size())), wc = 0.5 / static_cast<double>(std::max<size_t>(1, chance.size()));
    size_t a = 0, b = 0;
    int made = 0;
    double full = 0.0;                  // weight of the steps that are closed
    while (made < Evidence::kSteps - 1) {
        const float v = std::min(a < right.size() ? right[a] : std::numeric_limits<float>::infinity(), b < chance.size() ? chance[b] : std::numeric_limits<float>::infinity());
        while (a < right.size() && right[a] == v) ++a;
        while (b < chance.size() && chance[b] == v) ++b;
        if (a == right.size() && b == chance.size()) break;
        const double below = static_cast<double>(a) * wr + static_cast<double>(b) * wc;
        if (below - full >= 1.0 / Evidence::kSteps) { edge[made++] = v; full = below; }
    }
}

// Evidence of the steps of a column: a row of step k is right with log odds start + r[k], and r is a random walk over the steps.
// Finds the likeliest walk for the counts of right rows and of all rows. The variance by which the walk moves is learned from the
// column (expectation maximization, with a normal law around the likeliest walk).
struct Walk {
    std::vector<double> r;
    void fit(const std::vector<double>& right, const std::vector<double>& all, double start) {
        const size_t n = all.size();
        r.assign(n, 0.0);
        std::vector<double> diagonal(n), move(n), below(n), spread(n);
        double rough = 1.0;
        for (int turn = 0; turn < 100; ++turn) {
            for (int newton = 0; newton < 50; ++newton) {
                // The curvature is tridiagonal: eliminate downwards, solve upwards.
                for (size_t k = 0; k < n; ++k) {
                    const double chance = 1.0 / (1.0 + std::exp(-(start + r[k])));
                    diagonal[k] = all[k] * chance * (1.0 - chance) + (static_cast<double>(k > 0) + static_cast<double>(k + 1 < n)) / rough + 1e-9;
                    move[k] = right[k] - all[k] * chance - (k > 0 ? r[k] - r[k - 1] : 0.0) / rough + (k + 1 < n ? r[k + 1] - r[k] : 0.0) / rough;
                    below[k] = 0.0;
                    if (k > 0) {
                        below[k] = 1.0 / (rough * diagonal[k - 1]);
                        diagonal[k] -= below[k] / rough;
                        move[k] += below[k] * move[k - 1];
                    }
                }
                double largest = 0.0;
                for (size_t k = n; k-- > 0;) {
                    move[k] = move[k] / diagonal[k] + (k + 1 < n ? below[k + 1] * move[k + 1] : 0.0);
                    largest = std::max(largest, std::abs(move[k]));
                }
                const double share = 2.0 / std::max(largest, 2.0);
                for (size_t k = 0; k < n; ++k) r[k] += share * move[k];
                if (largest < 1e-6) break;
            }
            // Variances of the walk and of its moves, from the same elimination.
            spread[n - 1] = 1.0 / diagonal[n - 1];
            double moved = 0.0;
            for (size_t k = n - 1; k-- > 0;) {
                const double b = below[k + 1];
                spread[k] = 1.0 / diagonal[k] + b * b * spread[k + 1];
                const double step = r[k + 1] - r[k];
                moved += step * step + spread[k] + spread[k + 1] - 2.0 * b * spread[k + 1];
            }
            if (n < 2) break;
            const double better = std::clamp(moved / static_cast<double>(n - 1), 1e-9, 100.0), change = std::abs(std::log(better / rough));
            rough = better;
            if (change < 1e-3) break;
        }
    }
};

constexpr size_t kTile = 32;            // rows whose tables are looked up together

// Scores of up to kTile rows.
CUPELLA_IRLS_CLONES inline void tile_scores(const float* __restrict z, size_t rows, size_t columns, const float* __restrict weight, float* __restrict out) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        const float* const a = z + r * columns;
        std::array<float, 16> lane{};
        size_t c = 0;
        for (; c + 16 <= columns; c += 16) for (size_t q = 0; q < 16; ++q) lane[q] += a[c + q] * weight[c + q];
        for (size_t q = 0; c < columns; ++c, ++q) lane[q] += a[c] * weight[c];
        float s = 0.0f;
        for (float v : lane) s += v;
        out[r] = s;
    }
}
CUPELLA_IRLS_CLONES inline void tile_gradient(const float* __restrict z, size_t rows, size_t columns, const double* __restrict error, double* __restrict g) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        const float* const a = z + r * columns;
        const double e = error[r];
        for (size_t c = 0; c < columns; ++c) g[c] += e * static_cast<double>(a[c]);
        g[columns] += e;
    }
}
// Upper triangle of H += sum of w z z', where z ends with a one for the intercept.
CUPELLA_IRLS_CLONES inline void tile_curvature(const float* __restrict z, size_t rows, size_t columns, const float* __restrict w, float* __restrict H) noexcept {
    const size_t P = columns + 1;
    for (size_t i = 0; i < columns; ++i) {
        float* __restrict h = H + i * P;
        size_t r = 0;
        for (; r + 4 <= rows; r += 4) {
            const float *a = z + r * columns, *b = a + columns, *c = b + columns, *d = c + columns;
            const float wa = w[r] * a[i], wb = w[r + 1] * b[i], wc = w[r + 2] * c[i], wd = w[r + 3] * d[i];
            for (size_t j = i; j < columns; ++j) h[j] = h[j] + (wa * a[j] + wb * b[j]) + (wc * c[j] + wd * d[j]);
            h[columns] += (wa + wb) + (wc + wd);
        }
        for (; r < rows; ++r) {
            const float* a = z + r * columns;
            const float wa = w[r] * a[i];
            for (size_t j = i; j < columns; ++j) h[j] += wa * a[j];
            h[columns] += wa;
        }
    }
    for (size_t r = 0; r < rows; ++r) H[columns * P + columns] += w[r];
}

// Labels, and the steps of every row, for the regression on the tables.
struct Labelled {
    const uint8_t* step;                // n x stride
    size_t stride;
    const float* right;
    int64_t n;
    const size_t* active;               // columns with a table that varies
    size_t columns;
    const float* table;                 // kSteps + 1 for every active column
};

// Log loss of the labels at `weight` (the last entry is the intercept), its gradient, and the curvature if H is given. The sums
// run over fixed blocks, so they do not depend on the number of threads.
inline double log_loss(const Labelled& x, const std::vector<double>& weight, std::vector<double>& g, std::vector<double>* H, [[maybe_unused]] int n_threads) {
    constexpr int kBlocks = 64;
    const size_t A = x.columns, P = A + 1, W = static_cast<size_t>(Evidence::kSteps) + 1;
    std::vector<float> w(A);
    for (size_t a = 0; a < A; ++a) w[a] = static_cast<float>(weight[a]);
    std::vector<double> part(static_cast<size_t>(kBlocks) * (P + 1), 0.0);
    std::vector<float> curved(H != nullptr ? static_cast<size_t>(kBlocks) * P * P : 0, 0.0f);
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        std::vector<float> z(kTile * A), lit(kTile * A);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int b = 0; b < kBlocks; ++b) {
            double* const mine = part.data() + static_cast<size_t>(b) * (P + 1);
            const int64_t last = x.n * (b + 1) / kBlocks;
            for (int64_t first = x.n * b / kBlocks; first < last; first += static_cast<int64_t>(kTile)) {
                const size_t rows = std::min(kTile, static_cast<size_t>(last - first));
                for (size_t r = 0; r < rows; ++r) {
                    const uint8_t* const at = x.step + (static_cast<size_t>(first) + r) * x.stride;
                    float* const out = z.data() + r * A;
                    for (size_t a = 0; a < A; ++a) out[a] = x.table[a * W + at[x.active[a]]];
                }
                std::array<float, kTile> score{}, heavy{};
                std::array<double, kTile> error{};
                tile_scores(z.data(), rows, A, w.data(), score.data());
                size_t n_heavy = 0;
                for (size_t r = 0; r < rows; ++r) {
                    const double s = static_cast<double>(score[r]) + weight[A], y = x.right[static_cast<size_t>(first) + r] > 0.5f ? 1.0 : 0.0;
                    const double e = std::exp(-std::abs(s)), p = s >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e), c = e / ((1.0 + e) * (1.0 + e));
                    mine[P] += std::log1p(e) + std::max(s, 0.0) - y * s;
                    error[r] = p - y;
                    if (H != nullptr && c > 1e-5) {
                        heavy[n_heavy] = static_cast<float>(c);
                        std::copy_n(z.data() + r * A, A, lit.data() + n_heavy++ * A);
                    }
                }
                tile_gradient(z.data(), rows, A, error.data(), mine);
                if (n_heavy > 0) tile_curvature(lit.data(), n_heavy, A, heavy.data(), curved.data() + static_cast<size_t>(b) * P * P);
            }
        }
    }
    g.assign(P, 0.0);
    double loss = 0.0;
    for (int b = 0; b < kBlocks; ++b) {
        const double* const mine = part.data() + static_cast<size_t>(b) * (P + 1);
        for (size_t i = 0; i < P; ++i) g[i] += mine[i];
        loss += mine[P];
    }
    if (H != nullptr) {
        H->assign(P * P, 0.0);
        for (int b = 0; b < kBlocks; ++b) for (size_t q = 0; q < P * P; ++q) (*H)[q] += static_cast<double>(curved[static_cast<size_t>(b) * P * P + q]);
    }
    return loss;
}

// Lower Cholesky factor of a symmetric matrix given by its upper triangle, with `ridge` added to all but the last entry.
inline std::vector<double> factor(const std::vector<double>& H, size_t P, double ridge) {
    std::vector<double> L(P * P, 0.0);
    for (size_t i = 0; i < P; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double v = H[j * P + i] + (i == j ? (i + 1 < P ? ridge : 1e-9) : 0.0);
            for (size_t q = 0; q < j; ++q) v -= L[i * P + q] * L[j * P + q];
            L[i * P + j] = i == j ? std::sqrt(std::max(v, 1e-12)) : v / L[j * P + j];
        }
    return L;
}

// Weights that make the labels likeliest under a normal law of the weights around zero, whose precision (the penalty) is learned:
// the number of weights that the rows determine, over the sum of their squares. Newton steps; the curvature is computed anew only
// when it has become a bad guide.
inline void weigh_tables(const Labelled& x, std::vector<double>& weight, double& penalty, int n_threads) {
    const size_t A = x.columns, P = A + 1;
    std::vector<double> g, H, L, next, g_next, step(P);
    double loss = 0.0, before = std::numeric_limits<double>::infinity();
    bool fresh = false;
    const auto squares = [&](const std::vector<double>& v) { double s = 0.0; for (size_t a = 0; a < A; ++a) s += v[a] * v[a]; return s; };
    for (int round = 0; round < 200; ++round) {
        if (L.empty()) {
            loss = log_loss(x, weight, g, &H, n_threads);
            L = factor(H, P, penalty);
            const double size = squares(weight);
            for (int k = 0; size > 0.0 && k < 50; ++k) {
                double trace = 0.0;                          // of the inverse: squares of the inverse factor
                std::vector<double> col(P);
                for (size_t j = 0; j < A; ++j)
                    for (size_t i = j; i < P; ++i) {
                        double v = i == j ? 1.0 : 0.0;
                        for (size_t q = j; q < i; ++q) v -= L[i * P + q] * col[q];
                        col[i] = v / L[i * P + i];
                        trace += col[i] * col[i];
                    }
                const double better = std::clamp(std::max(1e-3, static_cast<double>(A) - penalty * trace) / size, 1e-6, 1e8), moved = std::abs(std::log(better / penalty));
                penalty = better;
                L = factor(H, P, penalty);
                if (moved < 1e-3) break;
            }
            fresh = true;
        }
        // Newton step and what it promises.
        double promise = 0.0;
        for (size_t i = 0; i < P; ++i) {
            double v = -(g[i] + (i < A ? penalty * weight[i] : 0.0));
            for (size_t q = 0; q < i; ++q) v -= L[i * P + q] * step[q];
            step[i] = v / L[i * P + i];
            promise += step[i] * step[i];
        }
        for (size_t i = P; i-- > 0;) {
            double v = step[i];
            for (size_t q = i + 1; q < P; ++q) v -= L[q * P + i] * step[q];
            step[i] = v / L[i * P + i];
        }
        if (promise < 1e-4) {                               // less than a hundredth of a nat is left to gain
            if (fresh) break;
            L.clear();                                      // once more with the penalty that belongs to these weights
            continue;
        }
        if (!fresh && promise > 0.25 * before) { L.clear(); before = std::numeric_limits<double>::infinity(); continue; }
        const double here = loss + 0.5 * penalty * squares(weight);
        bool moved = false;
        for (double share = 1.0; share > 1e-3; share *= 0.5) {
            next = weight;
            for (size_t i = 0; i < P; ++i) next[i] += share * step[i];
            const double there = log_loss(x, next, g_next, nullptr, n_threads);
            if (there + 0.5 * penalty * squares(next) > here - 1e-4 * share * promise) continue;
            loss = there; weight.swap(next); g.swap(g_next);
            moved = true;
            break;
        }
        if (!moved) { if (fresh) break; L.clear(); before = std::numeric_limits<double>::infinity(); continue; }
        before = promise;
        fresh = false;
    }
}

} // namespace evidence_detail

// `right`: 1 for rows taken for right matches, 0 for chance ones. `like`: a model of nearly the same rows, to start from.
inline Evidence fit_evidence(const float* base, int64_t n_base, const float* more, int64_t n_more, const int32_t* index, const float* right, int64_t n, const int32_t* column, int32_t n_columns, const Evidence* like, int n_threads) {
    using namespace evidence_detail;
    const Rows x{base, more, n_base, n_more, index};
    constexpr size_t S = Evidence::kSteps, W = S + 1;
    Evidence e;
    std::vector<int64_t> good, bad;
    for (int64_t k = 0; k < n; ++k) (right[k] > 0.5f ? good : bad).push_back(k);
    const double n1 = static_cast<double>(good.size()), n0 = static_cast<double>(bad.size());
    if (good.empty() || bad.empty()) throw std::invalid_argument("fit_evidence: rows of both kinds are needed");
    e.start = std::log(n1 / n0);
    [[maybe_unused]] const int nt = std::max(1, n_threads);
    const size_t C = static_cast<size_t>(n_columns);
    std::vector<float> edge(C * S);
    const std::unique_ptr<uint8_t[]> step(new uint8_t[static_cast<size_t>(n) * C]);        // written by the threads, not zeroed by one
    constexpr int32_t kTogether = 16;           // columns that are collected together: neighbours share a cache line
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
    for (int32_t first = 0; first < n_columns; first += kTogether) {
        const int32_t last = std::min(n_columns, first + kTogether);
        std::array<std::vector<float>, kTogether> a, b;
        const auto collect = [&](const std::vector<int64_t>& rows, std::array<std::vector<float>, kTogether>& to) {
            for (size_t k = 0; k < rows.size(); ++k)
                for (int32_t c = first; c < last; ++c) { const float v = x.at(rows[k], column[c]); if (std::isfinite(v)) to[static_cast<size_t>(c - first)].push_back(v); }
        };
        collect(good, a);
        collect(bad, b);
        for (int32_t c = first; c < last; ++c) place_edges(a[static_cast<size_t>(c - first)], b[static_cast<size_t>(c - first)], edge.data() + static_cast<size_t>(c) * S);
    }
    // Steps of all rows, and how many right and chance rows fall into each.
    std::vector<int64_t> count(C * W * 2, 0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<int64_t> mine(C * W * 2, 0);
        std::vector<float> values(C);
        std::vector<int32_t> at(C);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t k = 0; k < n; ++k) {
            const size_t kind = right[k] > 0.5f ? 1 : 0;
            for (size_t c = 0; c < C; ++c) values[c] = x.at(k, column[c]);
            steps_of(values.data(), edge.data(), C, at.data());
            uint8_t* const row = step.get() + static_cast<size_t>(k) * C;
            for (size_t c = 0; c < C; ++c) {
                row[c] = static_cast<uint8_t>(at[c]);
                ++mine[(c * W + static_cast<size_t>(at[c])) * 2 + kind];
            }
        }
#ifdef _OPENMP
        #pragma omp critical
#endif
        for (size_t q = 0; q < count.size(); ++q) count[q] += mine[q];
    }
    // What every step adds, standardized over the rows.
    const double p1 = n1 / (n1 + n0), p0 = n0 / (n1 + n0);
    std::vector<double> table(C * W, 0.0);
    std::vector<size_t> active;
    Walk walk;
    for (size_t c = 0; c < C; ++c) {
        const auto rows = [&](size_t s, size_t kind) { return static_cast<double>(count[(c * W + s) * 2 + kind]); };
        std::vector<double> ones, all;
        std::vector<size_t> at;
        for (size_t s = 0; s < S; ++s) if (rows(s, 0) + rows(s, 1) > 0.0) { ones.push_back(rows(s, 1)); all.push_back(ones.back() + rows(s, 0)); at.push_back(s); }
        double* const t = table.data() + c * W;
        if (!at.empty()) {
            walk.fit(ones, all, e.start);
            for (size_t s = 0, k = 0; s < S; ++s) {         // a step without rows takes the value of the one below it, or of the first
                while (k + 1 < at.size() && at[k + 1] <= s) ++k;
                t[s] = walk.r[k];
            }
        }
        t[S] = std::log((rows(S, 1) + p1) / (rows(S, 0) + p0)) - e.start;      // missing values, with one more row of unknown kind
        double mean = 0.0;
        for (size_t s = 0; s < W; ++s) mean += (rows(s, 0) + rows(s, 1)) * t[s];
        mean /= n1 + n0;
        double var = 0.0;
        for (size_t s = 0; s < W; ++s) { const double d = t[s] - mean; var += (rows(s, 0) + rows(s, 1)) * d * d; }
        const double sd = std::sqrt(std::max(0.0, var / (n1 + n0)));
        if (!(sd > 1e-6)) continue;
        for (size_t s = 0; s < W; ++s) t[s] = (t[s] - mean) / sd;
        active.push_back(c);
    }
    const size_t A = active.size();
    e.column.resize(A); e.edge.resize(A * S); e.value.resize(A * W); e.weight.assign(A, 0.0);
    e.fitted.assign(static_cast<size_t>(n), e.start);
    e.lot.assign(static_cast<size_t>(n), 0);
    if (A == 0) return e;
    std::vector<float> values(A * W);
    for (size_t a = 0; a < A; ++a) for (size_t s = 0; s < W; ++s) values[a * W + s] = static_cast<float>(table[active[a] * W + s]);
    std::vector<double> weight(A + 1, 0.0);
    weight[A] = e.start;
    e.penalty = static_cast<double>(A);
    if (like != nullptr && !like->column.empty()) {
        for (size_t a = 0, b = 0; a < A; ++a) {
            while (b < like->column.size() && like->column[b] < column[active[a]]) ++b;
            if (b < like->column.size() && like->column[b] == column[active[a]]) weight[a] = like->weight[b];
        }
        weight[A] = like->start;
        e.penalty = std::min(like->penalty, static_cast<double>(A));
    }
    weigh_tables({step.get(), C, right, n, active.data(), A, values.data()}, weight, e.penalty, nt);
    e.start = weight[A];
    for (size_t a = 0; a < A; ++a) {
        e.column[a] = column[active[a]];
        e.weight[a] = weight[a];
        std::copy_n(edge.data() + active[a] * S, S, e.edge.data() + a * S);
        for (size_t s = 0; s < W; ++s) e.value[a * W + s] = weight[a] * table[active[a] * W + s];
    }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t k = 0; k < n; ++k) {
        double z = e.start;
        uint64_t mixed = 0x9E3779B97F4A7C15ULL;
        for (size_t a = 0; a < A; ++a) {
            const uint8_t s = step[static_cast<size_t>(k) * C + active[a]];
            z += e.value[a * W + s];
            const float fv = x.at(k, e.column[a]);
            const uint32_t bits = (fv == 0.0f) ? 0u : (std::isnan(fv) ? 0x7FC00000u : std::bit_cast<uint32_t>(fv));
            mixed = (mixed ^ static_cast<uint64_t>(bits) ^ (static_cast<uint64_t>(s) << 32)) * 0x9E3779B97F4A7C15ULL;
        }
        mixed ^= mixed >> 30;
        mixed *= 0xBF58476D1CE4E5B9ULL;
        mixed ^= mixed >> 27;
        mixed *= 0x94D049BB133111EBULL;
        mixed ^= mixed >> 31;
        e.fitted[static_cast<size_t>(k)] = z;
        e.lot[static_cast<size_t>(k)] = static_cast<uint32_t>(mixed >> 32);
    }
    return e;
}

inline std::vector<double> score_evidence(const Evidence& e, const float* base, int64_t n_base, const float* more, int64_t n_more, const int32_t* index, int64_t n, [[maybe_unused]] int n_threads) {
    const evidence_detail::Rows x{base, more, n_base, n_more, index};
    constexpr size_t W = static_cast<size_t>(Evidence::kSteps) + 1;
    const size_t A = e.column.size();
    std::vector<double> out(static_cast<size_t>(n));
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        std::vector<float> values(A);
        std::vector<int32_t> at(A);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t k = 0; k < n; ++k) {
            for (size_t a = 0; a < A; ++a) values[a] = x.at(k, e.column[a]);
            evidence_detail::steps_of(values.data(), e.edge.data(), A, at.data());
            double z = e.start;
            for (size_t a = 0; a < A; ++a) z += e.value[a * W + static_cast<size_t>(at[a])];
            out[static_cast<size_t>(k)] = z;
        }
    }
    return out;
}

// The evidence of some of the columns of `e`, without the log odds to start from.
inline Evidence part_of(const Evidence& e, const int32_t* column, int64_t n) {
    constexpr size_t S = Evidence::kSteps, W = S + 1;
    Evidence p;
    for (size_t a = 0; a < e.column.size(); ++a) {
        if (std::find(column, column + n, e.column[a]) == column + n) continue;
        p.column.push_back(e.column[a]);
        p.weight.push_back(e.weight[a]);
        p.edge.insert(p.edge.end(), e.edge.begin() + static_cast<std::ptrdiff_t>(a * S), e.edge.begin() + static_cast<std::ptrdiff_t>((a + 1) * S));
        p.value.insert(p.value.end(), e.value.begin() + static_cast<std::ptrdiff_t>(a * W), e.value.begin() + static_cast<std::ptrdiff_t>((a + 1) * W));
    }
    return p;
}

// Which candidates of a run are worth keeping: evidence taught on a part of the peptide families, and the least that is promising
// after every look at a candidate. Every library entry is judged by the evidence that never saw its family.
struct Promise {
    static constexpr size_t kLooks = 3;
    struct Judge {
        std::array<Evidence, kLooks> look;      // what every look adds
        double start = 0.0;                     // the log likelihood ratio before the first
        std::array<double, kLooks> least{};     // to go on after it
    };
    std::vector<Judge> judge;
    std::vector<uint8_t> judge_of;              // for every library entry
};

struct PromiseGate final : CandidateGate {
    const Promise& p;
    double per_ms2_tolerance, per_ms1_scatter;
    PromiseGate(const Promise& promise, double ms2_tol_ppm, double ms1_sig_ppm)
        : p(promise), per_ms2_tolerance(1.0 / std::max(1.0, ms2_tol_ppm)), per_ms1_scatter(1.0 / std::max(1.0, ms1_sig_ppm)) {}
    bool promising(const DiaPeakHit& h, int look, double& z) const noexcept override {
        constexpr size_t W = static_cast<size_t>(Evidence::kSteps) + 1, C = static_cast<size_t>(kDiaPackedNFeatCore);
        std::array<float, C> all, values;
        std::array<int32_t, C> at;
        candidate_columns(h, per_ms2_tolerance, per_ms1_scatter, all.data());
        const Promise::Judge& j = p.judge[p.judge_of[static_cast<size_t>(h.prec_idx)]];
        const Evidence& e = j.look[static_cast<size_t>(look)];
        const size_t A = e.column.size();
        for (size_t a = 0; a < A; ++a) values[a] = all[static_cast<size_t>(e.column[a])];
        evidence_detail::steps_of(values.data(), e.edge.data(), A, at.data());
        if (look == 0) z = j.start;
        for (size_t a = 0; a < A; ++a) z += e.value[a * W + static_cast<size_t>(at[a])];
        return z >= j.least[static_cast<size_t>(look)];
    }
};

} // namespace cupella
