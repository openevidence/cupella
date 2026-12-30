#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

namespace qdetail {

inline double log2sumexp_vec(const std::vector<double>& vals) noexcept {
    if (vals.empty()) return std::numeric_limits<double>::quiet_NaN();
    double m = vals[0];
    for (size_t i = 1; i < vals.size(); ++i) {
        if (vals[i] > m) m = vals[i];
    }
    double s = 0.0;
    for (double v : vals) {
        const double d = v - m;
        if (d > -1022.0) s += std::exp2(d);
    }
    return m + std::log2(std::max(s, 1e-300));
}

inline double median_inplace(std::vector<double>& v) noexcept {
    const size_t n = v.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double hi = v[mid];
    if (n % 2 == 1) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

inline double weighted_median_pairs(std::vector<std::pair<double, double>>& vw) noexcept {
    const size_t n = vw.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    if (n == 1) return vw[0].first;
    std::stable_sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    double tot = 0.0;
    for (const auto& p : vw) tot += p.second;
    if (!std::isfinite(tot) || tot <= 0.0) {
        const size_t mid = n / 2;
        return (n % 2 == 1) ? vw[mid].first : 0.5 * (vw[mid - 1].first + vw[mid].first);
    }
    const double half = 0.5 * tot;
    double c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        c += vw[i].second;
        if (c >= half) return vw[i].first;
    }
    return vw.back().first;
}

// Exact Rousseeuw-Leroy 50%-breakdown shortest-half mode (matches quant.py:_shortest_interval_mode_stats_1d)
inline double shortest_interval_mode_sorted(const double* xs, size_t n) {
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    const double span = xs[n - 1] - xs[0];
    if (!std::isfinite(span)) return std::numeric_limits<double>::quiet_NaN();
    const size_t k = std::min<size_t>(n, std::max<size_t>(3, (n / 2) + 1));
    if (k == n) {
        return 0.5 * (xs[(n - 1) / 2] + xs[n / 2]);
    }
    const size_t n_win = n - k + 1;
    double min_w = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n_win; ++i) {
        const double w = xs[i + k - 1] - xs[i];
        if (w < min_w) min_w = w;
    }
    const double tol = min_w + 1e-12 * span;
    std::vector<size_t> ties;
    for (size_t i = 0; i < n_win; ++i) {
        const double w = xs[i + k - 1] - xs[i];
        if (w <= tol) ties.push_back(i);
    }
    if (ties.empty()) {
        return 0.5 * (xs[(n - 1) / 2] + xs[n / 2]);
    }
    auto med_at = [&](size_t idx) -> double {
        return 0.5 * (xs[idx + (k - 1) / 2] + xs[idx + k / 2]);
    };
    const size_t m = ties.size();
    const size_t j_lo = ties[(m - 1) / 2];
    const size_t j_hi = ties[m / 2];
    return 0.5 * (med_at(j_lo) + med_at(j_hi));
}

// Solve symmetric positive-definite pinned Laplacian (L + (1/k) 11^T) x = rhs via Cholesky / Gaussian elim
inline std::vector<double> solve_pinned_spd(std::vector<double>& A, const std::vector<double>& b, int k) {
    std::vector<double> x(static_cast<size_t>(k), 0.0);
    if (k <= 1) return x;
    const double pin = 1.0 / static_cast<double>(k);
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            A[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(j)] += pin;
        }
    }
    // Partial-pivoting Gaussian elimination (stable even for nearly disconnected small graphs)
    std::vector<double> rhs = b;
    for (int col = 0; col < k; ++col) {
        int piv = col;
        double best = std::abs(A[static_cast<size_t>(col) * static_cast<size_t>(k) + static_cast<size_t>(col)]);
        for (int r = col + 1; r < k; ++r) {
            double v = std::abs(A[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(col)]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-15) continue;
        if (piv != col) {
            for (int j = col; j < k; ++j) {
                std::swap(A[static_cast<size_t>(col) * static_cast<size_t>(k) + static_cast<size_t>(j)],
                          A[static_cast<size_t>(piv) * static_cast<size_t>(k) + static_cast<size_t>(j)]);
            }
            std::swap(rhs[static_cast<size_t>(col)], rhs[static_cast<size_t>(piv)]);
        }
        const double diag = A[static_cast<size_t>(col) * static_cast<size_t>(k) + static_cast<size_t>(col)];
        for (int r = col + 1; r < k; ++r) {
            const double f = A[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(col)] / diag;
            if (f == 0.0) continue;
            for (int j = col + 1; j < k; ++j) {
                A[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(j)] -=
                    f * A[static_cast<size_t>(col) * static_cast<size_t>(k) + static_cast<size_t>(j)];
            }
            rhs[static_cast<size_t>(r)] -= f * rhs[static_cast<size_t>(col)];
        }
    }
    for (int r = k - 1; r >= 0; --r) {
        double s = rhs[static_cast<size_t>(r)];
        for (int j = r + 1; j < k; ++j) {
            s -= A[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(j)] * x[static_cast<size_t>(j)];
        }
        const double diag = A[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(r)];
        x[static_cast<size_t>(r)] = (std::abs(diag) > 1e-15) ? (s / diag) : 0.0;
    }
    double mean_x = 0.0;
    for (double v : x) mean_x += v;
    mean_x /= static_cast<double>(k);
    for (double& v : x) v -= mean_x;
    return x;
}

// Single-protein MaxLFQ rollup: exact pairwise Laplacian for n_runs <= 64,
// O(n_feat * n_runs) monotone L1 median-polish for large cohorts (n_runs > 64).
inline void maxlfq_one_protein(
    const double* M,
    int64_t n_feat,
    int64_t n_runs,
    double* out_prof
) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    for (int64_t j = 0; j < n_runs; ++j) out_prof[j] = nan_v;
    if (n_feat <= 0 || n_runs <= 0) return;

    std::vector<uint8_t> has_any(static_cast<size_t>(n_runs), 0);
    int64_t n_active_runs = 0;
    for (int64_t f = 0; f < n_feat; ++f) {
        const double* row = M + f * n_runs;
        for (int64_t j = 0; j < n_runs; ++j) {
            if (std::isfinite(row[j]) && !has_any[static_cast<size_t>(j)]) {
                has_any[static_cast<size_t>(j)] = 1;
                ++n_active_runs;
            }
        }
    }
    if (n_active_runs == 0) return;

    if (n_runs <= 64) {
        struct Edge { int v; double r; double w; };
        std::vector<std::vector<Edge>> adj(static_cast<size_t>(n_runs));
        std::vector<double> diffs;
        diffs.reserve(static_cast<size_t>(n_feat));
        for (int i = 0; i < static_cast<int>(n_runs); ++i) {
            if (!has_any[static_cast<size_t>(i)]) continue;
            for (int j = i + 1; j < static_cast<int>(n_runs); ++j) {
                if (!has_any[static_cast<size_t>(j)]) continue;
                diffs.clear();
                for (int64_t f = 0; f < n_feat; ++f) {
                    const double a = M[f * n_runs + i];
                    const double b = M[f * n_runs + j];
                    if (std::isfinite(a) && std::isfinite(b)) { const double d = a - b; if (std::isfinite(d)) diffs.push_back(d); }
                }
                if (diffs.empty()) continue;
                const double r_ij = median_inplace(diffs);
                const double w_ij = std::sqrt(static_cast<double>(diffs.size()));
                adj[static_cast<size_t>(i)].push_back({j, r_ij, w_ij});
                adj[static_cast<size_t>(j)].push_back({i, -r_ij, w_ij});
            }
        }
        std::vector<uint8_t> vis(static_cast<size_t>(n_runs), 0);
        std::vector<int> pos(static_cast<size_t>(n_runs), -1);
        std::vector<double> comp_vals;
        for (int start = 0; start < static_cast<int>(n_runs); ++start) {
            if (vis[static_cast<size_t>(start)] || !has_any[static_cast<size_t>(start)]) continue;
            std::vector<int> comp;
            std::queue<int> q;
            q.push(start);
            vis[static_cast<size_t>(start)] = 1;
            while (!q.empty()) {
                int u = q.front();
                q.pop();
                comp.push_back(u);
                for (const auto& e : adj[static_cast<size_t>(u)]) {
                    if (!vis[static_cast<size_t>(e.v)]) {
                        vis[static_cast<size_t>(e.v)] = 1;
                        q.push(e.v);
                    }
                }
            }
            std::sort(comp.begin(), comp.end());
            const int k = static_cast<int>(comp.size());
            if (k == 1) {
                const int u = comp[0];
                comp_vals.clear();
                for (int64_t f = 0; f < n_feat; ++f) {
                    const double v = M[f * n_runs + u];
                    if (std::isfinite(v)) comp_vals.push_back(v);
                }
                out_prof[u] = log2sumexp_vec(comp_vals);
                continue;
            }
            for (int idx = 0; idx < k; ++idx) pos[static_cast<size_t>(comp[static_cast<size_t>(idx)])] = idx;
            std::vector<double> L(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
            std::vector<double> rhs(static_cast<size_t>(k), 0.0);
            for (int u : comp) {
                const int iu = pos[static_cast<size_t>(u)];
                for (const auto& e : adj[static_cast<size_t>(u)]) {
                    if (e.v <= u) continue;
                    const int iv = pos[static_cast<size_t>(e.v)];
                    L[static_cast<size_t>(iu) * static_cast<size_t>(k) + static_cast<size_t>(iu)] += e.w;
                    L[static_cast<size_t>(iv) * static_cast<size_t>(k) + static_cast<size_t>(iv)] += e.w;
                    L[static_cast<size_t>(iu) * static_cast<size_t>(k) + static_cast<size_t>(iv)] -= e.w;
                    L[static_cast<size_t>(iv) * static_cast<size_t>(k) + static_cast<size_t>(iu)] -= e.w;
                    rhs[static_cast<size_t>(iu)] += e.w * e.r;
                    rhs[static_cast<size_t>(iv)] -= e.w * e.r;
                }
            }
            std::vector<double> x = solve_pinned_spd(L, rhs, k);
            comp_vals.clear();
            for (int u : comp) {
                for (int64_t f = 0; f < n_feat; ++f) {
                    const double v = M[f * n_runs + u];
                    if (std::isfinite(v)) comp_vals.push_back(v);
                }
            }
            const double shift = log2sumexp_vec(comp_vals) - log2sumexp_vec(x);
            for (int idx = 0; idx < k; ++idx) {
                out_prof[comp[static_cast<size_t>(idx)]] = x[static_cast<size_t>(idx)] + shift;
            }
        }
        return;
    }

    // Large-N (n_runs > 64) O(n_feat * n_runs) bipartite connected-component L1 median-polish
    // Step 1: Union-find over runs via shared features (O(n_feat * n_runs), zero O(n_runs^2) graph!)
    std::vector<int> parent(static_cast<size_t>(n_runs));
    std::iota(parent.begin(), parent.end(), 0);
    auto find_p = [&](int x) {
        while (parent[static_cast<size_t>(x)] != x) {
            parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
            x = parent[static_cast<size_t>(x)];
        }
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find_p(a); b = find_p(b);
        if (a != b) parent[static_cast<size_t>(std::max(a, b))] = std::min(a, b);
    };
    for (int64_t f = 0; f < n_feat; ++f) {
        const double* row = M + f * n_runs;
        int first = -1;
        for (int64_t j = 0; j < n_runs; ++j) {
            if (std::isfinite(row[j])) {
                if (first < 0) first = static_cast<int>(j);
                else unite(first, static_cast<int>(j));
            }
        }
    }
    std::vector<std::vector<int>> comps(static_cast<size_t>(n_runs));
    for (int j = 0; j < static_cast<int>(n_runs); ++j) {
        if (has_any[static_cast<size_t>(j)]) comps[static_cast<size_t>(find_p(j))].push_back(j);
    }

    std::vector<double> buf;
    std::vector<double> comp_vals;
    for (int root = 0; root < static_cast<int>(n_runs); ++root) {
        const auto& comp = comps[static_cast<size_t>(root)];
        if (comp.empty()) continue;
        const size_t k = comp.size();
        if (k == 1) {
            const int u = comp[0];
            comp_vals.clear();
            for (int64_t f = 0; f < n_feat; ++f) {
                const double v = M[f * n_runs + u];
                if (std::isfinite(v)) comp_vals.push_back(v);
            }
            out_prof[u] = log2sumexp_vec(comp_vals);
            continue;
        }
        // Collect features present in this component
        std::vector<int64_t> active_f;
        active_f.reserve(static_cast<size_t>(n_feat));
        for (int64_t f = 0; f < n_feat; ++f) {
            const double* row = M + f * n_runs;
            bool ok = false;
            for (int u : comp) { if (std::isfinite(row[u])) { ok = true; break; } }
            if (ok) active_f.push_back(f);
        }
        const size_t nf = active_f.size();
        std::vector<double> col_x(k, 0.0);
        std::vector<double> row_a(nf, 0.0);
        for (int it = 0; it < 60; ++it) {
            for (size_t fi = 0; fi < nf; ++fi) {
                const double* row = M + active_f[fi] * n_runs;
                buf.clear();
                for (size_t ci = 0; ci < k; ++ci) {
                    const double v = row[comp[ci]];
                    if (std::isfinite(v)) {
                        const double d = v - col_x[ci];
                        if (std::isfinite(d)) buf.push_back(d);
                    }
                }
                row_a[fi] = buf.empty() ? 0.0 : median_inplace(buf);
            }
            double max_d = 0.0;
            double sum_c = 0.0;
            std::vector<double> new_x(k, 0.0);
            for (size_t ci = 0; ci < k; ++ci) {
                const int u = comp[ci];
                buf.clear();
                for (size_t fi = 0; fi < nf; ++fi) {
                    const double v = M[active_f[fi] * n_runs + u];
                    if (std::isfinite(v)) {
                        const double d = v - row_a[fi];
                        if (std::isfinite(d)) buf.push_back(d);
                    }
                }
                new_x[ci] = buf.empty() ? 0.0 : median_inplace(buf);
                sum_c += new_x[ci];
            }
            const double mean_c = sum_c / static_cast<double>(k);
            for (size_t ci = 0; ci < k; ++ci) {
                new_x[ci] -= mean_c;
                max_d = std::max(max_d, std::abs(new_x[ci] - col_x[ci]));
            }
            col_x.swap(new_x);
            if (max_d <= 1e-6) break;
        }
        comp_vals.clear();
        for (size_t ci = 0; ci < k; ++ci) {
            const int u = comp[ci];
            for (size_t fi = 0; fi < nf; ++fi) {
                const double v = M[active_f[fi] * n_runs + u];
                if (std::isfinite(v)) comp_vals.push_back(v);
            }
        }
        const double shift = log2sumexp_vec(comp_vals) - log2sumexp_vec(col_x);
        for (size_t ci = 0; ci < k; ++ci) {
            out_prof[comp[ci]] = col_x[ci] + shift;
        }
    }
}

} // namespace qdetail

// Batch OpenMP-parallel MaxLFQ protein rollup over contiguous (n_total_feat, n_runs) matrix
// sliced by group_offsets (length n_groups + 1). Exact 1t == Nt determinism.
inline std::vector<double> maxlfq_rollup_batch_cpp(
    const double* M,
    int64_t n_total_feat,
    int64_t n_runs,
    const int64_t* group_offsets,
    int64_t n_groups,
    int n_threads = 0
) {
    if (n_groups < 0 || n_runs < 0 || n_total_feat < 0) {
        throw std::invalid_argument("maxlfq_rollup_batch_cpp: negative dimensions");
    }
    std::vector<double> out(static_cast<size_t>(n_groups) * static_cast<size_t>(n_runs),
                            std::numeric_limits<double>::quiet_NaN());
    if (n_groups == 0 || n_runs == 0) return out;
#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 16) if(nt > 1 && n_groups > 1)
#else
    (void)n_threads;
#endif
    for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t lo = group_offsets[g];
        const int64_t hi = group_offsets[g + 1];
        if (lo < 0 || hi < lo || hi > n_total_feat) continue;
        qdetail::maxlfq_one_protein(
            M + lo * n_runs, hi - lo, n_runs,
            out.data() + static_cast<size_t>(g) * static_cast<size_t>(n_runs)
        );
    }
    return out;
}

// OpenMP-parallel monotone L1 median-polish + final Rousseeuw-Leroy shortest-half mode pass
// for large cohorts (n_runs > 64). Matches quant.py:_delayed_normalize_large_n to <= 1e-12 with 1t == Nt.
inline std::vector<double> delayed_normalize_large_n_cpp(
    const double* M,
    int64_t n_prot,
    int64_t n_runs,
    int n_threads = 0
) {
    std::vector<double> shifts(static_cast<size_t>(std::max<int64_t>(0, n_runs)), 0.0);
    if (n_prot <= 0 || n_runs <= 1) return shifts;
#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
#else
    (void)n_threads;
#endif
    // Identify shared proteins observed in >= 2 runs
    std::vector<int64_t> shared_rows;
    shared_rows.reserve(static_cast<size_t>(n_prot));
    for (int64_t p = 0; p < n_prot; ++p) {
        const double* row = M + p * n_runs;
        int cnt = 0;
        for (int64_t j = 0; j < n_runs; ++j) {
            if (std::isfinite(row[j])) {
                if (++cnt >= 2) { shared_rows.push_back(p); break; }
            }
        }
    }
    const int64_t ns = static_cast<int64_t>(shared_rows.size());
    if (ns == 0) return shifts;

    // Pack shared rows in both row-major (ns x n_runs) and col-major (n_runs x ns) for cache-friendly O(N*P) medians
    std::vector<double> M_row(static_cast<size_t>(ns) * static_cast<size_t>(n_runs));
    std::vector<double> M_col(static_cast<size_t>(n_runs) * static_cast<size_t>(ns));
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && ns >= 64)
#endif
    for (int64_t si = 0; si < ns; ++si) {
        const double* src = M + shared_rows[static_cast<size_t>(si)] * n_runs;
        double* dst_r = M_row.data() + static_cast<size_t>(si) * static_cast<size_t>(n_runs);
        for (int64_t j = 0; j < n_runs; ++j) {
            dst_r[j] = src[j];
            M_col[static_cast<size_t>(j) * static_cast<size_t>(ns) + static_cast<size_t>(si)] = src[j];
        }
    }

    std::vector<double> ref(static_cast<size_t>(ns), 0.0);
    std::vector<double> new_shifts(static_cast<size_t>(n_runs), 0.0);

    for (int iter = 0; iter < 200; ++iter) {
        // Row medians
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt) if(nt > 1 && ns >= 64)
#endif
        {
            std::vector<double> buf;
            buf.reserve(static_cast<size_t>(n_runs));
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t si = 0; si < ns; ++si) {
                const double* row = M_row.data() + static_cast<size_t>(si) * static_cast<size_t>(n_runs);
                buf.clear();
                for (int64_t j = 0; j < n_runs; ++j) {
                    if (std::isfinite(row[j])) {
                        const double d = row[j] - shifts[static_cast<size_t>(j)];
                        if (std::isfinite(d)) buf.push_back(d);
                    }
                }
                ref[static_cast<size_t>(si)] = qdetail::median_inplace(buf);
            }
        }
        // Column medians
#ifdef _OPENMP
        #pragma omp parallel num_threads(nt) if(nt > 1 && n_runs >= 16)
#endif
        {
            std::vector<double> buf;
            buf.reserve(static_cast<size_t>(ns));
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t j = 0; j < n_runs; ++j) {
                const double* col = M_col.data() + static_cast<size_t>(j) * static_cast<size_t>(ns);
                buf.clear();
                for (int64_t si = 0; si < ns; ++si) {
                    const double v = col[si];
                    const double r = ref[static_cast<size_t>(si)];
                    if (std::isfinite(v) && std::isfinite(r)) {
                        const double d = v - r;
                        if (std::isfinite(d)) buf.push_back(d);
                    }
                }
                const double cm = qdetail::median_inplace(buf);
                new_shifts[static_cast<size_t>(j)] = std::isfinite(cm) ? cm : 0.0;
            }
        }
        std::vector<double> xs = new_shifts;
        const double med_s = qdetail::median_inplace(xs);
        double max_delta = 0.0;
        for (int64_t j = 0; j < n_runs; ++j) {
            new_shifts[static_cast<size_t>(j)] -= med_s;
            max_delta = std::max(max_delta, std::abs(new_shifts[static_cast<size_t>(j)] - shifts[static_cast<size_t>(j)]));
        }
        shifts.swap(new_shifts);
        if (max_delta <= 1e-6) break;
    }

    // Recompute converged row reference & apply single final Rousseeuw-Leroy shortest-half pass per column
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1 && ns >= 64)
#endif
    {
        std::vector<double> buf;
        buf.reserve(static_cast<size_t>(n_runs));
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t si = 0; si < ns; ++si) {
            const double* row = M_row.data() + static_cast<size_t>(si) * static_cast<size_t>(n_runs);
            buf.clear();
            for (int64_t j = 0; j < n_runs; ++j) {
                if (std::isfinite(row[j])) {
                    const double d = row[j] - shifts[static_cast<size_t>(j)];
                    if (std::isfinite(d)) buf.push_back(d);
                }
            }
            ref[static_cast<size_t>(si)] = qdetail::median_inplace(buf);
        }
    }
    std::vector<double> final_shifts(static_cast<size_t>(n_runs), 0.0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1 && n_runs >= 16)
#endif
    {
        std::vector<double> buf;
        buf.reserve(static_cast<size_t>(ns));
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t j = 0; j < n_runs; ++j) {
            const double* col = M_col.data() + static_cast<size_t>(j) * static_cast<size_t>(ns);
            buf.clear();
            for (int64_t si = 0; si < ns; ++si) {
                const double v = col[si];
                const double r = ref[static_cast<size_t>(si)];
                if (std::isfinite(v) && std::isfinite(r)) {
                    const double d = v - r;
                    if (std::isfinite(d)) buf.push_back(d);
                }
            }
            if (!buf.empty()) {
                std::sort(buf.begin(), buf.end());
                const double mj = qdetail::shortest_interval_mode_sorted(buf.data(), buf.size());
                if (std::isfinite(mj)) final_shifts[static_cast<size_t>(j)] = mj;
            }
        }
    }
    std::vector<double> xs = final_shifts;
    const double med_f = qdetail::median_inplace(xs);
    for (double& s : final_shifts) s -= med_f;
    return final_shifts;
}

// Large-N (n_runs > 64) O(n_runs * n_frags) interference-weighted precursor quantification
// parallelized across precursors via OpenMP. Exact 0.0-ULP 1t == Nt determinism.
inline void interference_weighted_precursor_quant_large_n_one(
    const double* F,
    int64_t n_runs,
    int64_t n_frags,
    double* out_int
) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    for (int64_t r = 0; r < n_runs; ++r) out_int[r] = nan_v;
    if (n_runs <= 0 || n_frags <= 0) return;

    std::vector<double> row_sum(static_cast<size_t>(n_runs), 0.0);
    std::vector<double> row_med(static_cast<size_t>(n_runs), 0.0);
    std::vector<int> row_cnt(static_cast<size_t>(n_runs), 0);
    std::vector<double> w_snr(static_cast<size_t>(n_runs) * static_cast<size_t>(n_frags), 0.0);
    std::vector<double> L(static_cast<size_t>(n_runs) * static_cast<size_t>(n_frags), nan_v);
    std::vector<double> tmp;
    tmp.reserve(static_cast<size_t>(n_frags));
    int64_t n_act_runs = 0;
    for (int64_t r = 0; r < n_runs; ++r) {
        tmp.clear();
        double s = 0.0;
        for (int64_t f = 0; f < n_frags; ++f) {
            const double v = F[r * n_frags + f];
            if (std::isfinite(v) && v > 0.0) {
                tmp.push_back(v);
                s += v;
                L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)] = std::log2(v);
            }
        }
        row_cnt[static_cast<size_t>(r)] = static_cast<int>(tmp.size());
        row_sum[static_cast<size_t>(r)] = s;
        if (!tmp.empty()) {
            ++n_act_runs;
            const double rm = qdetail::median_inplace(tmp);
            row_med[static_cast<size_t>(r)] = rm;
            for (int64_t f = 0; f < n_frags; ++f) {
                const double v = F[r * n_frags + f];
                if (std::isfinite(v) && v > 0.0) {
                    const double u = v / rm;
                    w_snr[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)] = u / (u + 0.1);
                }
            }
        }
    }
    if (n_act_runs == 0) return;
    if (n_act_runs == 1) {
        for (int64_t r = 0; r < n_runs; ++r) if (row_cnt[static_cast<size_t>(r)] > 0) out_int[r] = row_sum[static_cast<size_t>(r)];
        return;
    }

    // Active fragments observed in >= 2 runs
    std::vector<int64_t> act_f;
    for (int64_t f = 0; f < n_frags; ++f) {
        int c = 0;
        for (int64_t r = 0; r < n_runs; ++r) {
            if (std::isfinite(L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)])) {
                if (++c >= 2) { act_f.push_back(f); break; }
            }
        }
    }
    if (act_f.empty()) {
        for (int64_t r = 0; r < n_runs; ++r) if (row_cnt[static_cast<size_t>(r)] > 0) out_int[r] = row_sum[static_cast<size_t>(r)];
        return;
    }

    // Stage 1: Alternating SNR-weighted median factor model L[r, f] ~= beta[r] + alpha[f] (O(n_runs * n_frags))
    std::vector<double> beta(static_cast<size_t>(n_runs), 0.0);
    std::vector<double> alpha(act_f.size(), 0.0);
    std::vector<std::pair<double, double>> vw;
    vw.reserve(static_cast<size_t>(std::max(n_runs, n_frags)));
    for (int64_t r = 0; r < n_runs; ++r) {
        if (row_cnt[static_cast<size_t>(r)] > 0) beta[static_cast<size_t>(r)] = std::log2(row_sum[static_cast<size_t>(r)]);
    }
    for (int it = 0; it < 20; ++it) {
        for (size_t fi = 0; fi < act_f.size(); ++fi) {
            const int64_t f = act_f[fi];
            vw.clear();
            for (int64_t r = 0; r < n_runs; ++r) {
                const double lv = L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)];
                if (std::isfinite(lv)) {
                    vw.emplace_back(lv - beta[static_cast<size_t>(r)],
                                    w_snr[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)]);
                }
            }
            if (!vw.empty()) alpha[fi] = qdetail::weighted_median_pairs(vw);
        }
        double max_d = 0.0;
        for (int64_t r = 0; r < n_runs; ++r) {
            if (row_cnt[static_cast<size_t>(r)] == 0) continue;
            vw.clear();
            for (size_t fi = 0; fi < act_f.size(); ++fi) {
                const int64_t f = act_f[fi];
                const double lv = L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)];
                if (std::isfinite(lv)) {
                    vw.emplace_back(lv - alpha[fi],
                                    w_snr[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)]);
                }
            }
            if (!vw.empty()) {
                const double nb = qdetail::weighted_median_pairs(vw);
                max_d = std::max(max_d, std::abs(nb - beta[static_cast<size_t>(r)]));
                beta[static_cast<size_t>(r)] = nb;
            }
        }
        if (max_d <= 1e-6) break;
    }

    // Residual scale over entries with >= 2 active fragments
    std::vector<double> res_dof;
    for (int64_t r = 0; r < n_runs; ++r) {
        int dr = 0;
        for (size_t fi = 0; fi < act_f.size(); ++fi) {
            if (std::isfinite(L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(act_f[fi])])) ++dr;
        }
        if (dr < 2) continue;
        for (size_t fi = 0; fi < act_f.size(); ++fi) {
            const double lv = L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(act_f[fi])];
            if (std::isfinite(lv)) res_dof.push_back(std::abs(lv - beta[static_cast<size_t>(r)] - alpha[fi]));
        }
    }
    double scale = 0.5;
    if (!res_dof.empty()) {
        const double mad = qdetail::median_inplace(res_dof);
        if (std::isfinite(mad)) scale = std::max(0.25, 1.4826 * mad);
    }

    // Stage 2: Asymmetric Cauchy IRLS refinement (c_neg = 0.25 suppresses positive co-eluting interference)
    constexpr double c_neg = 0.25;
    for (int it = 0; it < 6; ++it) {
        for (int64_t r = 0; r < n_runs; ++r) {
            if (row_cnt[static_cast<size_t>(r)] == 0) continue;
            double num = 0.0, den = 0.0;
            for (size_t fi = 0; fi < act_f.size(); ++fi) {
                const int64_t f = act_f[fi];
                const double lv = L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)];
                if (!std::isfinite(lv)) continue;
                const double z = (lv - beta[static_cast<size_t>(r)] - alpha[fi]) / scale;
                const double w = ((z > 0.0) ? (1.0 / (1.0 + z * z)) : (1.0 / (1.0 + c_neg * z * z)))
                                 * w_snr[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)];
                num += w * (lv - alpha[fi]);
                den += w;
            }
            if (den > 0.0) beta[static_cast<size_t>(r)] = num / den;
        }
        for (size_t fi = 0; fi < act_f.size(); ++fi) {
            const int64_t f = act_f[fi];
            double num = 0.0, den = 0.0;
            for (int64_t r = 0; r < n_runs; ++r) {
                const double lv = L[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)];
                if (!std::isfinite(lv)) continue;
                const double z = (lv - beta[static_cast<size_t>(r)] - alpha[fi]) / scale;
                const double w = ((z > 0.0) ? (1.0 / (1.0 + z * z)) : (1.0 / (1.0 + c_neg * z * z)))
                                 * w_snr[static_cast<size_t>(r) * static_cast<size_t>(n_frags) + static_cast<size_t>(f)];
                num += w * (lv - beta[static_cast<size_t>(r)]);
                den += w;
            }
            if (den > 0.0) alpha[fi] = num / den;
        }
    }

    // Preserve linear intensity scale via median ratio to clean run sums
    std::vector<double> ratios;
    ratios.reserve(static_cast<size_t>(n_act_runs));
    for (int64_t r = 0; r < n_runs; ++r) {
        if (row_cnt[static_cast<size_t>(r)] > 0 && std::isfinite(beta[static_cast<size_t>(r)])) {
            ratios.push_back(std::log2(row_sum[static_cast<size_t>(r)]) - beta[static_cast<size_t>(r)]);
        }
    }
    const double shift = ratios.empty() ? 0.0 : qdetail::median_inplace(ratios);
    for (int64_t r = 0; r < n_runs; ++r) {
        if (row_cnt[static_cast<size_t>(r)] > 0 && std::isfinite(beta[static_cast<size_t>(r)])) {
            const double val = beta[static_cast<size_t>(r)] + shift;
            out_int[r] = (val > 1000.0) ? row_sum[static_cast<size_t>(r)] : std::exp2(val);
        }
    }
}

inline std::vector<double> interference_weighted_precursor_quant_large_n_batch_cpp(
    const double* F_batch,
    int64_t n_prec,
    int64_t n_runs,
    int64_t n_frags,
    int n_threads = 0
) {
    std::vector<double> out(static_cast<size_t>(std::max<int64_t>(0, n_prec)) *
                            static_cast<size_t>(std::max<int64_t>(0, n_runs)),
                            std::numeric_limits<double>::quiet_NaN());
    if (n_prec <= 0 || n_runs <= 0 || n_frags <= 0) return out;
#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 64) if(nt > 1 && n_prec > 1)
#else
    (void)n_threads;
#endif
    for (int64_t p = 0; p < n_prec; ++p) {
        interference_weighted_precursor_quant_large_n_one(
            F_batch + p * n_runs * n_frags, n_runs, n_frags,
            out.data() + static_cast<size_t>(p) * static_cast<size_t>(n_runs)
        );
    }
    return out;
}

} // namespace cupella
