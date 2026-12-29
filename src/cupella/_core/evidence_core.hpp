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
#include <mutex>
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

// Exact 0.0-ULP 7-comparison branchless binary search on sorted 64-edge table (`e[0] <= ... <= e[63]`).
static inline int32_t step_of_one(float v, const float* __restrict e) noexcept {
    if (!std::isfinite(v)) return Evidence::kMissing;
    int32_t b = 0;
    b += (v > e[b + 32]) ? 32 : 0;
    b += (v > e[b + 16]) ? 16 : 0;
    b += (v > e[b + 8])  ? 8  : 0;
    b += (v > e[b + 4])  ? 4  : 0;
    b += (v > e[b + 2])  ? 2  : 0;
    b += (v > e[b + 1])  ? 1  : 0;
    b += (v > e[b])      ? 1  : 0;
    return b;
}

// Step of every value of a row: the number of edges below it.
inline void steps_of(const float* __restrict x, const float* __restrict edge, size_t columns, int32_t* __restrict step) noexcept {
    for (size_t c = 0; c < columns; ++c) {
        step[c] = step_of_one(x[c], edge + c * Evidence::kSteps);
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

// Labels, and the pre-looked-up active table values of every row (`n x columns`), for the regression on the tables.
struct Labelled {
    const float* z_all;                 // n x columns contiguous float32
    const float* right;
    int64_t n;
    size_t columns;
};

// Log loss of the labels at `weight` (the last entry is the intercept), its gradient, and the curvature if H is given. The sums
// run over fixed blocks, so they do not depend on the number of threads.
inline double log_loss(const Labelled& x, const std::vector<double>& weight, std::vector<double>& g, std::vector<double>* H,
                       std::vector<double>& part, std::vector<float>& curved, [[maybe_unused]] int n_threads) {
    constexpr int kBlocks = 64;
    const size_t A = x.columns, P = A + 1;
    std::vector<float> w(A);
    for (size_t a = 0; a < A; ++a) w[a] = static_cast<float>(weight[a]);
    part.resize(static_cast<size_t>(kBlocks) * (P + 1));
    if (H != nullptr && curved.size() < static_cast<size_t>(kBlocks) * P * P) {
        curved.resize(static_cast<size_t>(kBlocks) * P * P);
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        std::vector<float> lit(H != nullptr ? kTile * A : 0);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int b = 0; b < kBlocks; ++b) {
            double* const mine = part.data() + static_cast<size_t>(b) * (P + 1);
            std::fill_n(mine, P + 1, 0.0);
            if (H != nullptr) std::fill_n(curved.data() + static_cast<size_t>(b) * P * P, P * P, 0.0f);
            const int64_t last = x.n * (b + 1) / kBlocks;
            for (int64_t first = x.n * b / kBlocks; first < last; first += static_cast<int64_t>(kTile)) {
                const size_t rows = std::min(kTile, static_cast<size_t>(last - first));
                const float* const z_ptr = x.z_all + static_cast<size_t>(first) * A;
                std::array<float, kTile> score{}, heavy{};
                std::array<double, kTile> error{};
                tile_scores(z_ptr, rows, A, w.data(), score.data());
                size_t n_heavy = 0;
                for (size_t r = 0; r < rows; ++r) {
                    const double s = static_cast<double>(score[r]) + weight[A], y = x.right[static_cast<size_t>(first) + r] > 0.5f ? 1.0 : 0.0;
                    const double e = std::exp(-std::abs(s)), p = s >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e), c = e / ((1.0 + e) * (1.0 + e));
                    mine[P] += std::log1p(e) + std::max(s, 0.0) - y * s;
                    error[r] = p - y;
                    if (H != nullptr && c > 1e-5) {
                        heavy[n_heavy] = static_cast<float>(c);
                        std::copy_n(z_ptr + r * A, A, lit.data() + n_heavy++ * A);
                    }
                }
                tile_gradient(z_ptr, rows, A, error.data(), mine);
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
    std::vector<double> g, H, L, next, g_next, step(P), part_buf;
    std::vector<float> curved_buf;
    double loss = 0.0, before = std::numeric_limits<double>::infinity();
    bool fresh = false;
    const auto squares = [&](const std::vector<double>& v) { double s = 0.0; for (size_t a = 0; a < A; ++a) s += v[a] * v[a]; return s; };
    for (int round = 0; round < 200; ++round) {
        if (L.empty()) {
            loss = log_loss(x, weight, g, &H, part_buf, curved_buf, n_threads);
            L = factor(H, P, penalty);
            const double size = squares(weight);
            for (int k = 0; size > 0.0 && k < 50; ++k) {
                double trace = 0.0;
                std::vector<double> col(P);
                for (size_t j = 0; j < A; ++j)
                    for (size_t i = j; i < P; ++i) {
                        double v = (i == j) ? 1.0 : 0.0;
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
            const double there = log_loss(x, next, g_next, nullptr, part_buf, curved_buf, n_threads);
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
    const size_t C = static_cast<size_t>(n_columns), un = static_cast<size_t>(n);
    std::vector<float> edge(C * S);
    std::vector<float> col_vec(C * un);
    std::vector<uint8_t> step_vec(C * un);
    float* const col_data = col_vec.data();
    uint8_t* const step_col = step_vec.data();
    constexpr int64_t kTileT = 64;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t k0 = 0; k0 < n; k0 += kTileT) {
        const int64_t k1 = std::min<int64_t>(n, k0 + kTileT);
        for (int64_t k = k0; k < k1; ++k) {
            const int64_t r = x.index[k];
            const float* __restrict xb = (x.n_base > 0) ? (x.base + r * x.n_base) : nullptr;
            const float* __restrict xm = (x.n_more > 0) ? (x.more + r * x.n_more) : nullptr;
            for (size_t c = 0; c < C; ++c) {
                const int32_t rc = column[c];
                col_data[c * un + static_cast<size_t>(k)] = (rc < x.n_base) ? xb[rc] : xm[rc - x.n_base];
            }
        }
    }
    std::vector<int64_t> count(C * W * 2, 0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<float> a_v, b_v;
        a_v.reserve(good.size());
        b_v.reserve(bad.size());
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int32_t ci = 0; ci < n_columns; ++ci) {
            const size_t c = static_cast<size_t>(ci);
            const float* __restrict src = col_data + c * un;
            a_v.clear();
            b_v.clear();
            for (int64_t k = 0; k < n; ++k) {
                const float v = src[static_cast<size_t>(k)];
                if (std::isfinite(v)) (right[k] > 0.5f ? a_v : b_v).push_back(v);
            }
            float* const ec = edge.data() + c * S;
            place_edges(a_v, b_v, ec);
            uint8_t* __restrict dst = step_col + c * un;
            int64_t* __restrict cnt_c = count.data() + c * W * 2;
            for (int64_t k = 0; k < n; ++k) {
                const int32_t st = step_of_one(src[static_cast<size_t>(k)], ec);
                dst[static_cast<size_t>(k)] = static_cast<uint8_t>(st);
                ++cnt_c[static_cast<size_t>(st) * 2 + (right[k] > 0.5f ? 1U : 0U)];
            }
        }
    }
    // What every step adds, standardized over the rows (each column's random-walk EM is independent -> parallel over C; 1t == Nt 0.0-ULP).
    const double p1 = n1 / (n1 + n0), p0 = n0 / (n1 + n0);
    std::vector<double> table(C * W, 0.0);
    std::vector<uint8_t> col_active(C, 0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        Walk walk;
        std::vector<double> ones, all;
        std::vector<size_t> at;
        ones.reserve(S); all.reserve(S); at.reserve(S);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int32_t ci = 0; ci < n_columns; ++ci) {
            const size_t c = static_cast<size_t>(ci);
            const auto rows = [&](size_t s, size_t kind) { return static_cast<double>(count[(c * W + s) * 2 + kind]); };
            ones.clear(); all.clear(); at.clear();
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
            col_active[c] = 1;
        }
    }
    std::vector<size_t> active;
    active.reserve(C);
    for (size_t c = 0; c < C; ++c) if (col_active[c]) active.push_back(c);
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
    // Compute `e.lot[k]` from `(col_data, step_col)` BEFORE freeing the 57 MB `col_vec` buffer (`0.000000`-ULP exact!):
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t k = 0; k < n; ++k) {
        uint64_t mixed = 0x9E3779B97F4A7C15ULL;
        for (size_t a = 0; a < A; ++a) {
            const size_t ac = active[a];
            const uint8_t s = step_col[ac * un + static_cast<size_t>(k)];
            const float fv = col_data[ac * un + static_cast<size_t>(k)];
            const uint32_t bits = (fv == 0.0f) ? 0u : (std::isnan(fv) ? 0x7FC00000u : std::bit_cast<uint32_t>(fv));
            mixed = (mixed ^ static_cast<uint64_t>(bits) ^ (static_cast<uint64_t>(s) << 32)) * 0x9E3779B97F4A7C15ULL;
        }
        mixed ^= mixed >> 30;
        mixed *= 0xBF58476D1CE4E5B9ULL;
        mixed ^= mixed >> 27;
        mixed *= 0x94D049BB133111EBULL;
        mixed ^= mixed >> 31;
        e.lot[static_cast<size_t>(k)] = static_cast<uint32_t>(mixed >> 32);
    }
    std::vector<float>().swap(col_vec);
    std::vector<float> z_vec(un * A);
    float* const z_all = z_vec.data();
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t k0 = 0; k0 < n; k0 += kTileT) {
        const int64_t k1 = std::min<int64_t>(n, k0 + kTileT);
        for (size_t a = 0; a < A; ++a) {
            const uint8_t* __restrict sc = step_col + active[a] * un;
            const float* __restrict va = values.data() + a * W;
            for (int64_t k = k0; k < k1; ++k) {
                z_all[static_cast<size_t>(k) * A + a] = va[sc[static_cast<size_t>(k)]];
            }
        }
    }
    weigh_tables({z_all, right, n, A}, weight, e.penalty, nt);
    std::vector<float>().swap(z_vec);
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
        for (size_t a = 0; a < A; ++a) {
            const size_t ac = active[a];
            const uint8_t s = step_col[ac * un + static_cast<size_t>(k)];
            z += e.value[a * W + s];
        }
        e.fitted[static_cast<size_t>(k)] = z;
    }
    return e;
}

namespace evidence_detail {
constexpr int kScoreTile = 64;

inline void score_evidence_tile(
    const float* __restrict ftile, const float* __restrict edge, const double* __restrict val,
    size_t A, int m, double start, double* __restrict out
) noexcept {
    constexpr size_t S = Evidence::kSteps, W = S + 1;
    double acc[kScoreTile];
    for (int i = 0; i < m; ++i) acc[i] = start;
    for (size_t a = 0; a < A; ++a) {
        const float* __restrict fv = ftile + a * static_cast<size_t>(kScoreTile);
        const float* __restrict ea = edge + a * S;
        const double* __restrict va = val + a * W;
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            const float v0 = fv[i], v1 = fv[i + 1], v2 = fv[i + 2], v3 = fv[i + 3];
            int32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            b0 += (v0 > ea[b0 + 32]) ? 32 : 0; b1 += (v1 > ea[b1 + 32]) ? 32 : 0; b2 += (v2 > ea[b2 + 32]) ? 32 : 0; b3 += (v3 > ea[b3 + 32]) ? 32 : 0;
            b0 += (v0 > ea[b0 + 16]) ? 16 : 0; b1 += (v1 > ea[b1 + 16]) ? 16 : 0; b2 += (v2 > ea[b2 + 16]) ? 16 : 0; b3 += (v3 > ea[b3 + 16]) ? 16 : 0;
            b0 += (v0 > ea[b0 +  8]) ?  8 : 0; b1 += (v1 > ea[b1 +  8]) ?  8 : 0; b2 += (v2 > ea[b2 +  8]) ?  8 : 0; b3 += (v3 > ea[b3 +  8]) ?  8 : 0;
            b0 += (v0 > ea[b0 +  4]) ?  4 : 0; b1 += (v1 > ea[b1 +  4]) ?  4 : 0; b2 += (v2 > ea[b2 +  4]) ?  4 : 0; b3 += (v3 > ea[b3 +  4]) ?  4 : 0;
            b0 += (v0 > ea[b0 +  2]) ?  2 : 0; b1 += (v1 > ea[b1 +  2]) ?  2 : 0; b2 += (v2 > ea[b2 +  2]) ?  2 : 0; b3 += (v3 > ea[b3 +  2]) ?  2 : 0;
            b0 += (v0 > ea[b0 +  1]) ?  1 : 0; b1 += (v1 > ea[b1 +  1]) ?  1 : 0; b2 += (v2 > ea[b2 +  1]) ?  1 : 0; b3 += (v3 > ea[b3 +  1]) ?  1 : 0;
            b0 = std::isfinite(v0) ? (b0 + ((v0 > ea[b0]) ? 1 : 0)) : Evidence::kMissing;
            b1 = std::isfinite(v1) ? (b1 + ((v1 > ea[b1]) ? 1 : 0)) : Evidence::kMissing;
            b2 = std::isfinite(v2) ? (b2 + ((v2 > ea[b2]) ? 1 : 0)) : Evidence::kMissing;
            b3 = std::isfinite(v3) ? (b3 + ((v3 > ea[b3]) ? 1 : 0)) : Evidence::kMissing;
            acc[i]     += va[static_cast<size_t>(b0)];
            acc[i + 1] += va[static_cast<size_t>(b1)];
            acc[i + 2] += va[static_cast<size_t>(b2)];
            acc[i + 3] += va[static_cast<size_t>(b3)];
        }
        for (; i < m; ++i) {
            const int32_t b = step_of_one(fv[i], ea);
            acc[i] += va[static_cast<size_t>(b)];
        }
    }
    for (int i = 0; i < m; ++i) out[i] = acc[i];
}
} // namespace evidence_detail

inline std::vector<double> score_evidence(const Evidence& e, const float* base, int64_t n_base, const float* more, int64_t n_more, const int32_t* index, int64_t n, [[maybe_unused]] int n_threads) {
    const size_t A = e.column.size();
    std::vector<double> out(static_cast<size_t>(std::max<int64_t>(0, n)), e.start);
    if (n <= 0 || A == 0) return out;
    constexpr int kT = evidence_detail::kScoreTile;
    const int64_t n_tiles = (n + kT - 1) / kT;
    const int32_t* __restrict cols = e.column.data();
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads)) if(n_threads > 1 && n >= 256)
#endif
    {
        std::vector<float> ftile(A * static_cast<size_t>(kT));
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t ti = 0; ti < n_tiles; ++ti) {
            const int64_t a0 = ti * kT;
            const int m = static_cast<int>(std::min<int64_t>(kT, n - a0));
            for (int i = 0; i < m; ++i) {
                const int64_t r = index[a0 + i];
                const float* __restrict xb = (n_base > 0) ? (base + r * n_base) : nullptr;
                const float* __restrict xm = (n_more > 0) ? (more + r * n_more) : nullptr;
                for (size_t a = 0; a < A; ++a) {
                    const int32_t c = cols[a];
                    ftile[a * static_cast<size_t>(kT) + static_cast<size_t>(i)] = (c < n_base) ? xb[c] : xm[c - n_base];
                }
            }
            evidence_detail::score_evidence_tile(ftile.data(), e.edge.data(), e.value.data(), A, m, e.start, out.data() + a0);
        }
    }
    return out;
}

namespace judge_simd_detail {

// Exact IEEE-754 float32 threshold equivalence: for any float32 `v` and double `td`,
// `(double(v) > td)` iff:
//   - `td < -FLT_MAX`: always true (for finite `v`), represented by `mode = 1`
//   - `td >= FLT_MAX`: always false (for finite `v`), skipped
//   - otherwise: `v > tf_floor`, where `tf_floor = max { f in float32 : double(f) <= td }`.
struct ColThreshF32 {
    uint8_t base_rank = 0;              // count of thresholds with td < -FLT_MAX
    std::vector<float> tf;              // thresholds in [-FLT_MAX, FLT_MAX)
};

inline ColThreshF32 pack_thresholds_f32(const std::vector<double>& tv) {
    ColThreshF32 out;
    constexpr double kFMax = static_cast<double>(std::numeric_limits<float>::max());
    out.tf.reserve(tv.size());
    for (double td : tv) {
        if (td < -kFMax) {
            ++out.base_rank;
        } else if (td >= kFMax) {
            continue;
        } else {
            float tf = static_cast<float>(td);
            if (static_cast<double>(tf) > td) {
                tf = std::nextafter(tf, -std::numeric_limits<float>::infinity());
            }
            out.tf.push_back(tf);
        }
    }
    return out;
}

CUPELLA_HGB_CLONES inline void rank_tree_cols_simd64(
    const float* __restrict utile, const int32_t* __restrict tr_u,
    const float* __restrict tf_flat, const int32_t* __restrict tf_off, const uint8_t* __restrict base_rk,
    int n_used, int m, uint8_t* __restrict rank
) noexcept {
    constexpr int kT = 64;
    constexpr uint8_t kMiss = 255;
    for (int u = 0; u < n_used; ++u) {
        const float* __restrict fv = utile + static_cast<size_t>(tr_u[u]) * kT;
        uint8_t* __restrict rk = rank + static_cast<size_t>(u) * kT;
        const uint8_t br = base_rk[u];
        for (int i = 0; i < kT; ++i) rk[i] = br;
        const int32_t k0 = tf_off[u], k1 = tf_off[u + 1];
        for (int32_t k = k0; k < k1; ++k) {
            const float tk = tf_flat[k];
            for (int i = 0; i < kT; ++i) rk[i] = static_cast<uint8_t>(rk[i] + ((fv[i] > tk) ? 1 : 0));
        }
        for (int i = 0; i < m; ++i) if (!std::isfinite(fv[i])) rk[i] = kMiss;
    }
}

CUPELLA_HGB_CLONES inline void score_ev_cols_simd64(
    const float* __restrict utile, const int32_t* __restrict ev_u,
    const float* __restrict edge, const int32_t* __restrict n_edge, const double* __restrict val,
    size_t A, int m, double start, double* __restrict out
) noexcept {
    constexpr int kT = 64;
    constexpr size_t S = Evidence::kSteps, W = S + 1;
    for (int i = 0; i < kT; ++i) out[i] = start;
    alignas(64) uint8_t st[kT];
    for (size_t a = 0; a < A; ++a) {
        const float* __restrict fv = utile + static_cast<size_t>(ev_u[a]) * kT;
        const float* __restrict ea = edge + a * S;
        const double* __restrict va = val + a * W;
        const int ne = n_edge[a];
        std::memset(st, 0, kT);
        for (int s = 0; s < ne; ++s) {
            const float es = ea[s];
            for (int i = 0; i < kT; ++i) st[i] = static_cast<uint8_t>(st[i] + ((fv[i] > es) ? 1 : 0));
        }
        for (int i = 0; i < m; ++i) {
            const uint8_t b = std::isfinite(fv[i]) ? st[i] : static_cast<uint8_t>(Evidence::kMissing);
            out[i] += va[b];
        }
    }
}

} // namespace judge_simd_detail

// Fused single-DRAM-pass evaluator for `Judge`: scores both additive `Evidence` and `HgbModel` trees in one L1-tiled
// row-sequential pass over `(X_base, X_dyn)` and returns `(ev + trees) - odds` (`0.000000`-ULP identical to separate calls).
inline std::vector<double> score_judge_indexed(
    const Evidence& e,
    const float* X_base, int64_t d_b,
    const float* X_dyn, int64_t d_d,
    const int32_t* idx, int64_t n_eval,
    const int32_t* tree_off, int64_t n_trees,
    const int32_t* feat_idx, const double* thresh, const double* value,
    const int32_t* left, const int32_t* right,
    const uint8_t* is_leaf, const uint8_t* miss_left,
    double baseline, double odds, [[maybe_unused]] int n_threads
) {
    const size_t A = e.column.size();
    const int64_t d_tot = d_b + d_d;
    if (n_eval <= 0) return {};
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    if (nt <= 0) nt = 1;
#endif
    // Check if trees qualify for the fast `HeapTree5` rank-and-heap path (`max_depth <= 5`, `<= 254` thresholds/col):
    constexpr uint8_t kMissH = 255;
    bool can_fused = (A > 0 && n_trees > 0 && d_tot > 0 && d_tot <= 32767 && n_eval >= 64);
    std::vector<std::vector<double>> thresholds;
    if (can_fused) {
        thresholds.assign(static_cast<size_t>(d_tot), {});
        for (int64_t t = 0; t < n_trees && can_fused; ++t) {
            const int32_t base = tree_off[t], end = tree_off[t + 1], tlen = end - base;
            int leaves = 0;
            if (tlen <= 0) { can_fused = false; break; }
            std::vector<uint8_t> reach(static_cast<size_t>(tlen), 0);
            reach[0] = 1;
            for (int32_t u = 0; u < tlen; ++u) {
                if (!reach[static_cast<size_t>(u)]) { can_fused = false; break; }
                const int32_t gi = base + u;
                if (is_leaf[gi] != 0) {
                    if (++leaves > 256) { can_fused = false; break; }
                } else {
                    if (left[gi] <= u || right[gi] <= u || left[gi] >= tlen || right[gi] >= tlen || left[gi] == right[gi]
                        || reach[static_cast<size_t>(left[gi])] || reach[static_cast<size_t>(right[gi])] || !std::isfinite(thresh[gi])) {
                        can_fused = false; break;
                    }
                    reach[static_cast<size_t>(left[gi])] = 1;
                    reach[static_cast<size_t>(right[gi])] = 1;
                    const int32_t f = feat_idx[gi];
                    if (f < 0 || static_cast<int64_t>(f) >= d_tot) { can_fused = false; break; }
                    thresholds[static_cast<size_t>(f)].push_back(thresh[gi]);
                }
            }
        }
        if (can_fused) {
            for (auto& tv : thresholds) {
                std::sort(tv.begin(), tv.end());
                tv.erase(std::unique(tv.begin(), tv.end()), tv.end());
                if (tv.size() > static_cast<size_t>(kMissH - 1)) { can_fused = false; break; }
            }
        }
    }
    std::vector<int32_t> used_cols;
    std::vector<int16_t> col_to_u;
    std::vector<HeapTree4> htrees4;
    std::vector<HeapTree5> htrees5;
    bool use_heap4 = false;
    if (can_fused) {
        col_to_u.assign(static_cast<size_t>(d_tot), -1);
        for (int64_t c = 0; c < d_tot; ++c) {
            if (!thresholds[static_cast<size_t>(c)].empty()) {
                col_to_u[static_cast<size_t>(c)] = static_cast<int16_t>(used_cols.size());
                used_cols.push_back(static_cast<int32_t>(c));
            }
        }
        const int n_used = static_cast<int>(used_cols.size());
        if (n_used <= 0 || n_used > 255) {
            can_fused = false;
        } else {
            htrees4.resize(static_cast<size_t>(n_trees));
            auto fill4 = [&](auto&& self, int32_t base, int32_t u, int hp_idx, int dp, HeapTree4& ht) -> bool {
                const int32_t gi = base + u;
                if (is_leaf[gi] != 0) {
                    const double lv = value[gi];
                    int lo = hp_idx, hi_i = hp_idx;
                    for (int d_i = dp; d_i < 4; ++d_i) {
                        for (int q = lo; q <= hi_i; ++q) { ht.col[q] = 0; ht.cut[q] = 255; ht.hi[q] = 0; }
                        lo = 2 * lo + 1; hi_i = 2 * hi_i + 2;
                    }
                    for (int q = lo; q <= hi_i; ++q) ht.leaf[q - 15] = lv;
                    return true;
                }
                if (dp >= 4) return false;
                const int32_t f = feat_idx[gi];
                const auto& tv = thresholds[static_cast<size_t>(f)];
                ht.col[hp_idx] = static_cast<uint8_t>(col_to_u[static_cast<size_t>(f)]);
                ht.cut[hp_idx] = static_cast<uint8_t>(std::lower_bound(tv.begin(), tv.end(), thresh[gi]) - tv.begin());
                ht.hi[hp_idx] = (miss_left[gi] != 0) ? static_cast<uint8_t>(kMissH - 1) : kMissH;
                return self(self, base, left[gi], 2 * hp_idx + 1, dp + 1, ht)
                    && self(self, base, right[gi], 2 * hp_idx + 2, dp + 1, ht);
            };
            use_heap4 = true;
            for (int64_t t = 0; t < n_trees; ++t) {
                if (!fill4(fill4, tree_off[t], 0, 0, 0, htrees4[static_cast<size_t>(t)])) { use_heap4 = false; break; }
            }
            if (!use_heap4) {
                htrees4.clear();
                htrees5.resize(static_cast<size_t>(n_trees));
                auto fill5 = [&](auto&& self, int32_t base, int32_t u, int hp_idx, int dp, HeapTree5& ht) -> bool {
                    const int32_t gi = base + u;
                    if (is_leaf[gi] != 0) {
                        const double lv = value[gi];
                        int lo = hp_idx, hi_i = hp_idx;
                        for (int d_i = dp; d_i < 5; ++d_i) {
                            for (int q = lo; q <= hi_i; ++q) { ht.col[q] = 0; ht.cut[q] = 255; ht.hi[q] = 0; }
                            lo = 2 * lo + 1; hi_i = 2 * hi_i + 2;
                        }
                        for (int q = lo; q <= hi_i; ++q) ht.leaf[q - 31] = lv;
                        return true;
                    }
                    if (dp >= 5) return false;
                    const int32_t f = feat_idx[gi];
                    const auto& tv = thresholds[static_cast<size_t>(f)];
                    ht.col[hp_idx] = static_cast<uint8_t>(col_to_u[static_cast<size_t>(f)]);
                    ht.cut[hp_idx] = static_cast<uint8_t>(std::lower_bound(tv.begin(), tv.end(), thresh[gi]) - tv.begin());
                    ht.hi[hp_idx] = (miss_left[gi] != 0) ? static_cast<uint8_t>(kMissH - 1) : kMissH;
                    return self(self, base, left[gi], 2 * hp_idx + 1, dp + 1, ht)
                        && self(self, base, right[gi], 2 * hp_idx + 2, dp + 1, ht);
                };
                for (int64_t t = 0; t < n_trees; ++t) {
                    if (!fill5(fill5, tree_off[t], 0, 0, 0, htrees5[static_cast<size_t>(t)])) { can_fused = false; break; }
                }
            }
        }
    }
    if (!can_fused) {
        std::vector<double> ev = score_evidence(e, X_base, d_b, X_dyn, d_d, idx, n_eval, nt);
        std::vector<double> tr = score_hgb_trees_indexed(
            X_base, d_b, X_dyn, d_d, idx, n_eval, tree_off, n_trees,
            feat_idx, thresh, value, left, right, is_leaf, miss_left, baseline, nt
        );
        for (int64_t i = 0; i < n_eval; ++i) ev[static_cast<size_t>(i)] = (ev[static_cast<size_t>(i)] + tr[static_cast<size_t>(i)]) - odds;
        return ev;
    }

    const int n_used = static_cast<int>(used_cols.size());
    // Map union of columns needed by Evidence (`e.column`) and Trees (`used_cols`) so each row is read ONCE from DRAM!
    std::vector<int32_t> union_cols;
    std::vector<int32_t> col_to_union(static_cast<size_t>(d_tot), -1);
    for (size_t a = 0; a < A; ++a) {
        const int32_t c = e.column[a];
        if (col_to_union[static_cast<size_t>(c)] < 0) {
            col_to_union[static_cast<size_t>(c)] = static_cast<int32_t>(union_cols.size());
            union_cols.push_back(c);
        }
    }
    for (int u = 0; u < n_used; ++u) {
        const int32_t c = used_cols[static_cast<size_t>(u)];
        if (col_to_union[static_cast<size_t>(c)] < 0) {
            col_to_union[static_cast<size_t>(c)] = static_cast<int32_t>(union_cols.size());
            union_cols.push_back(c);
        }
    }
    const size_t U = union_cols.size();
    std::vector<int32_t> ev_u(A), tr_u(static_cast<size_t>(n_used));
    for (size_t a = 0; a < A; ++a) ev_u[a] = col_to_union[static_cast<size_t>(e.column[a])];
    for (int u = 0; u < n_used; ++u) tr_u[static_cast<size_t>(u)] = col_to_union[static_cast<size_t>(used_cols[static_cast<size_t>(u)])];

    std::vector<float> tf_flat;
    std::vector<int32_t> tf_off(static_cast<size_t>(n_used) + 1, 0);
    std::vector<uint8_t> base_rk(static_cast<size_t>(n_used), 0);
    for (int u = 0; u < n_used; ++u) {
        auto pk = judge_simd_detail::pack_thresholds_f32(thresholds[static_cast<size_t>(used_cols[static_cast<size_t>(u)])]);
        base_rk[static_cast<size_t>(u)] = pk.base_rank;
        tf_flat.insert(tf_flat.end(), pk.tf.begin(), pk.tf.end());
        tf_off[static_cast<size_t>(u) + 1] = static_cast<int32_t>(tf_flat.size());
    }
    std::vector<int32_t> ev_n_edge(A, 0);
    for (size_t a = 0; a < A; ++a) {
        const float* ea = e.edge.data() + a * Evidence::kSteps;
        int ne = Evidence::kSteps;
        while (ne > 0 && std::isinf(ea[ne - 1]) && ea[ne - 1] > 0.0f) --ne;
        ev_n_edge[a] = ne;
    }


    std::vector<double> out(static_cast<size_t>(n_eval));
    constexpr int kT = kHeapRows; // 64 == kScoreTile!
    static_assert(kHeapRows == evidence_detail::kScoreTile);
    const int64_t n_tiles = (n_eval + kT - 1) / kT;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1 && n_eval >= 4096)
#endif
    {
        std::vector<float> utile(U * static_cast<size_t>(kT));
        std::vector<uint8_t> rank(static_cast<size_t>(n_used) * static_cast<size_t>(kT));
        std::array<double, kT> ev_sum, tr_sum;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t ti = 0; ti < n_tiles; ++ti) {
            const int64_t a0 = ti * kT;
            const int m = static_cast<int>(std::min<int64_t>(kT, n_eval - a0));
            // 8-row micro-tiled gather from X_base/X_dyn into utile (eliminates 64-stride L1 store-buffer stalls & zero memcpy!)
            int i0 = 0;
            for (; i0 + 8 <= m; i0 += 8) {
                if (a0 + i0 + 16 < n_eval && d_b > 0) {
                    for (int pf = 0; pf < 8; ++pf) __builtin_prefetch(X_base + static_cast<int64_t>(idx[a0 + i0 + 8 + pf]) * d_b, 0, 1);
                }
                const float* xb_p[8];
                const float* xd_p[8];
                for (int rj = 0; rj < 8; ++rj) {
                    const int64_t r = idx[a0 + i0 + rj];
                    xb_p[rj] = (d_b > 0) ? (X_base + r * d_b) : nullptr;
                    xd_p[rj] = (d_d > 0) ? (X_dyn + r * d_d) : nullptr;
                }
                for (size_t u = 0; u < U; ++u) {
                    const int32_t c = union_cols[u];
                    float* __restrict dst = utile.data() + u * static_cast<size_t>(kT) + static_cast<size_t>(i0);
                    if (c < d_b) {
                        for (int rj = 0; rj < 8; ++rj) dst[rj] = xb_p[rj][c];
                    } else {
                        const int64_t cd = c - d_b;
                        for (int rj = 0; rj < 8; ++rj) dst[rj] = xd_p[rj][cd];
                    }
                }
            }
            for (; i0 < m; ++i0) {
                const int64_t r = idx[a0 + i0];
                const float* __restrict xb = (d_b > 0) ? (X_base + r * d_b) : nullptr;
                const float* __restrict xd = (d_d > 0) ? (X_dyn + r * d_d) : nullptr;
                for (size_t u = 0; u < U; ++u) {
                    const int32_t c = union_cols[u];
                    utile[u * static_cast<size_t>(kT) + static_cast<size_t>(i0)] = (c < d_b) ? xb[c] : xd[c - d_b];
                }
            }
            if (m < kT) {
                for (size_t u = 0; u < U; ++u) {
                    float* __restrict dst = utile.data() + u * static_cast<size_t>(kT);
                    for (int i = m; i < kT; ++i) dst[i] = 0.0f;
                }
            }
            judge_simd_detail::score_ev_cols_simd64(
                utile.data(), ev_u.data(), e.edge.data(), ev_n_edge.data(), e.value.data(), A, m, e.start, ev_sum.data()
            );
            judge_simd_detail::rank_tree_cols_simd64(
                utile.data(), tr_u.data(), tf_flat.data(), tf_off.data(), base_rk.data(), n_used, m, rank.data()
            );
            tr_sum.fill(baseline);
            if (use_heap4) add_heap_trees4(htrees4.data(), n_trees, rank.data(), tr_sum.data());
            else add_heap_trees(htrees5.data(), n_trees, rank.data(), tr_sum.data());
            for (int i = 0; i < m; ++i) {
                out[static_cast<size_t>(a0 + i)] = (ev_sum[static_cast<size_t>(i)] + tr_sum[static_cast<size_t>(i)]) - odds;
            }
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
        std::array<float, C> all;
        candidate_columns(h, per_ms2_tolerance, per_ms1_scatter, all.data());
        const Promise::Judge& j = p.judge[p.judge_of[static_cast<size_t>(h.prec_idx)]];
        const Evidence& e = j.look[static_cast<size_t>(look)];
        const size_t A = e.column.size();
        if (look == 0) z = j.start;
        for (size_t a = 0; a < A; ++a) {
            const int32_t st = evidence_detail::step_of_one(all[static_cast<size_t>(e.column[a])], e.edge.data() + a * Evidence::kSteps);
            z += e.value[a * W + static_cast<size_t>(st)];
        }
        return z >= j.least[static_cast<size_t>(look)];
    }
};

} // namespace cupella
