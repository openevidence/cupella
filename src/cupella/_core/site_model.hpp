#pragma once
// Which residues carry the phosphates of a peptide.
//
// Every way to place the k phosphates of a match on its residues predicts a spectrum: the model that the run trained on
// its other peptides says how strong each b and y ion, and each of them after loss of phosphoric acid, is relative to
// the rest. Two curves turn this into what a spectrum shows. With u the log of the expected height of a fragment over
// the typical peak of the spectrum,
//
//     P(seen) = 1 / (1 + exp(-(a0 + a1 u))),    log height ~ N(c0 + c1 u, s),    mass error ~ N(0, t tolerances),
//
// whereas a chance peak comes with the density of the peaks around it, the height of any peak and any mass error.
// The curves are fitted on fragments that are the same wherever the phosphates sit. The log odds of the fragments of a
// placement are summed in four kinds: intact or less phosphoric acid, seen or missing.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "spectrum_model.hpp"

namespace cupella {
namespace site_model {

constexpr int kEvidence = 4;
constexpr double kHalfWindow = 50.0;        // m/z on each side of a fragment over which the density of peaks is counted
constexpr double kHalfLog2Pi = 0.9189385332046727;

struct Curves {
    double a0 = 0.0, a1 = 0.0, c0 = 0.0, c1 = 0.0, s = 1.0, t = 0.25;
};

// Who may carry a phosphate: S, T and Y; alanine besides, as a decoy; or every residue, those that cannot carry one
// once in the manner of serine (it leaves as phosphoric acid) and once in that of tyrosine (it stays).
enum class Carriers { possible, alanine, every };

struct Placements {
    int k = 0;
    std::vector<int16_t> at;                // k residues of every placement, ascending
    std::vector<uint8_t> stays;             // whether the phosphate there stays on the fragment
    std::vector<uint8_t> possible;          // whether all of them are S, T or Y
    inline size_t size() const noexcept { return possible.size(); }
};

inline double count_placements(const char* seq, int length, int k, const std::vector<uint8_t>& taken, Carriers who) {
    if (k < 1 || length < 1) return 0.0;
    std::vector<double> ways(static_cast<size_t>(k) + 1, 0.0);
    ways[0] = 1.0;
    for (int i = 0; i < length; ++i) {
        const char c = seq[i];
        int n_opt = 0;
        if (c == 'S' || c == 'T' || c == 'Y') n_opt = 1;
        else if (who == Carriers::alanine && c == 'A') n_opt = 1;
        else if (who == Carriers::every && taken[static_cast<size_t>(i)] == 0) n_opt = 2;
        if (n_opt == 0) continue;
        for (size_t j = static_cast<size_t>(k); j > 0; --j) ways[j] += ways[j - 1] * static_cast<double>(n_opt);
    }
    return ways.back();
}

inline Placements placements(const char* seq, int length, int k, const std::vector<uint8_t>& taken, Carriers who, size_t limit,
                             const std::vector<double>* site_rank = nullptr) {
    struct Option { int at; bool stays, possible; };
    std::vector<Option> options;
    for (int i = 0; i < length; ++i) {
        const char c = seq[i];
        if (c == 'S' || c == 'T' || c == 'Y') options.push_back({i, c == 'Y', true});
        else if (who == Carriers::alanine && c == 'A') options.push_back({i, false, false});
        else if (who == Carriers::every && taken[static_cast<size_t>(i)] == 0) { options.push_back({i, false, false}); options.push_back({i, true, false}); }
    }
    Placements p;
    p.k = k;
    if (k < 1) return p;
    if (count_placements(seq, length, k, taken, who) > static_cast<double>(limit)) {
        if (site_rank == nullptr || site_rank->size() < static_cast<size_t>(length)) return p;
        // Strictly target/decoy-symmetric ranking by DP marginal score alone (zero possible-first bias!).
        // Group options by residue position so Carriers::every retains BOTH stays=false and stays=true (pY-like) states!
        struct PosGroup { int at; size_t beg, end; };
        std::vector<PosGroup> pgroups;
        pgroups.reserve(options.size());
        for (size_t o = 0; o < options.size();) {
            size_t e = o + 1;
            while (e < options.size() && options[e].at == options[o].at) ++e;
            pgroups.push_back({options[o].at, o, e});
            o = e;
        }
        std::stable_sort(pgroups.begin(), pgroups.end(), [&](const PosGroup& a, const PosGroup& b) {
            const double sa = (*site_rank)[static_cast<size_t>(a.at)];
            const double sb = (*site_rank)[static_cast<size_t>(b.at)];
            return sa != sb ? sa > sb : a.at < b.at;
        });
        // Count exact placement multiplicity using DP over kept position groups (mult=1 for STY/Ala, mult=2 for Carriers::every non-STY).
        auto count_kept = [&](size_t ng) -> double {
            std::vector<double> dp(static_cast<size_t>(k + 1), 0.0);
            dp[0] = 1.0;
            for (size_t gi = 0; gi < ng; ++gi) {
                const double mult = static_cast<double>(pgroups[gi].end - pgroups[gi].beg);
                for (int j = k; j >= 1; --j) dp[static_cast<size_t>(j)] += dp[static_cast<size_t>(j - 1)] * mult;
            }
            return dp[static_cast<size_t>(k)];
        };
        size_t keep_n = std::min(pgroups.size(), static_cast<size_t>(k));
        // Guarantee count_kept(keep_n) <= limit even when 2^k > limit under Carriers::every!
        for (size_t gi = keep_n; gi > 0 && count_kept(keep_n) > static_cast<double>(limit); --gi) {
            if (pgroups[gi - 1].end - pgroups[gi - 1].beg > 1) pgroups[gi - 1].end = pgroups[gi - 1].beg + 1;
        }
        if (count_kept(keep_n) > static_cast<double>(limit)) return p;
        while (keep_n < pgroups.size() && count_kept(keep_n + 1) <= static_cast<double>(limit)) ++keep_n;
        pgroups.resize(keep_n);
        std::sort(pgroups.begin(), pgroups.end(), [](const PosGroup& a, const PosGroup& b) { return a.at < b.at; });
        std::vector<Option> kept_opts;
        kept_opts.reserve(options.size());
        for (const PosGroup& pg : pgroups) {
            for (size_t o = pg.beg; o < pg.end; ++o) kept_opts.push_back(options[o]);
        }
        options = std::move(kept_opts);
    }
    std::vector<const Option*> chosen;
    const auto choose = [&](auto&& self, size_t from) -> void {
        if (chosen.size() == static_cast<size_t>(k)) {
            bool possible = true;
            for (const Option* o : chosen) {
                p.at.push_back(static_cast<int16_t>(o->at));
                p.stays.push_back(o->stays ? 1 : 0);
                possible = possible && o->possible;
            }
            p.possible.push_back(possible ? 1 : 0);
            return;
        }
        for (size_t o = from; o < options.size(); ++o) {
            if (!chosen.empty() && chosen.back()->at == options[o].at) continue;
            chosen.push_back(&options[o]);
            self(self, o + 1);
            chosen.pop_back();
        }
    };
    choose(choose, 0);
    return p;
}

struct Fragment {
    double expected = 0.0;      // log of its share of all fragments; plus Match::level: over the typical peak
    double height = 0.0;        // log of the observed peak over the typical peak
    double error = 0.0;         // of its mass, in tolerances
    double chance = 0.0;        // log density of a chance peak of this height
    bool seen = false, lost = false;
    bool shared = false;        // every possible placement has it
};

// All placements of one match with their fragments.
struct Match {
    Placements where;
    std::vector<size_t> first;          // fragments of placement h: first[h] to first[h + 1]
    std::vector<Fragment> fragment;
    double level = 0.0;                 // log of the total intensity of the fragments over the typical peak
    size_t best = 0;                    // possible placement whose spectrum agrees best

    void load(const SpectraRun& run, const MatchBatch& b, int64_t i, int k, Carriers who, size_t limit, const uint8_t* claimed, const std::vector<spectrum_model::Model>& models,
              int32_t fold, const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi) {
        first.assign(1, 0);
        fragment.clear();
        level = 0.0;
        best = 0;
        const char* seq = b.residues + b.offset[i];
        const int length = static_cast<int>(b.offset[i + 1] - b.offset[i]);
        std::vector<uint8_t> taken(static_cast<size_t>(std::max(0, length)), 0);
        std::vector<double> fixed_dm(static_cast<size_t>(std::max(0, length)), 0.0);
        for (int m = 0; m < b.n_mod; ++m) {
            const int at = b.mod_pos[i * b.n_mod + m];
            if (at >= 0 && at < length) {
                taken[static_cast<size_t>(at)] = 1;
                fixed_dm[static_cast<size_t>(at)] += b.mod_mass[i * b.n_mod + m];
            }
        }
        if (count_placements(seq, length, k, taken, who) <= static_cast<double>(limit)) {
            where = placements(seq, length, k, taken, who, limit);
        } else {
            load_peaks(run, b.spec[i], claimed);
            std::vector<double> site_rank(static_cast<size_t>(std::max(0, length)), 0.0);
            if (length > 1 && k >= 1 && peaks_.n > 0) {
                std::vector<uint8_t> elig(static_cast<size_t>(length), 0);
                for (int r = 0; r < length; ++r) {
                    const char c = seq[r];
                    if (c == 'S' || c == 'T' || c == 'Y' || (who == Carriers::alanine && c == 'A')
                        || (who == Carriers::every && taken[static_cast<size_t>(r)] == 0))
                        elig[static_cast<size_t>(r)] = 1;
                }
                std::vector<double> pref(static_cast<size_t>(length + 1), masses.nterm);
                for (int r = 0; r < length; ++r) {
                    const unsigned char c = static_cast<unsigned char>(seq[r]);
                    pref[static_cast<size_t>(r + 1)] = pref[static_cast<size_t>(r)] + (c < 128 ? masses.aa[c] : 0.0) + fixed_dm[static_cast<size_t>(r)];
                }
                const double total_base = pref[static_cast<size_t>(length)] + masses.cterm;
                const int max_fz = std::max(1, std::min(b.charge[i] - 1, 4));
                const double* p_end = peaks_.mz + peaks_.n;
                auto probe = [&](double tmz) noexcept -> double {
                    if (tmz < lo || tmz > hi) return 0.0;
                    const double at_m = tol.centre(tmz), hw = tol.half_width(at_m);
                    float best_i = 0.0f;
                    for (int64_t q = std::lower_bound(peaks_.mz, p_end, at_m - hw) - peaks_.mz; q < peaks_.n && peaks_.mz[q] <= at_m + hw; ++q)
                        if (peaks_.intensity[q] > best_i) best_i = peaks_.intensity[q];
                    return best_i > 0.0f ? std::log1p(static_cast<double>(best_i)) : 0.0;
                };
                const int kp1 = k + 1;
                std::vector<double> bscore(static_cast<size_t>(length * kp1), 0.0);
                for (int bond = 1; bond < length; ++bond) {
                    for (int m = 0; m <= k; ++m) {
                        const double bm = pref[static_cast<size_t>(bond)] + static_cast<double>(m) * MASS_PHOSPHO;
                        const double ym = (total_base - pref[static_cast<size_t>(bond)]) + MASS_H2O + static_cast<double>(k - m) * MASS_PHOSPHO;
                        double s_bm = 0.0;
                        for (int fz = 1; fz <= max_fz; ++fz) {
                            const double zf = static_cast<double>(fz);
                            s_bm += probe((bm + zf * MASS_PROTON) / zf) + probe((ym + zf * MASS_PROTON) / zf);
                            if (m > 0) s_bm += 0.5 * probe((bm - MASS_H3PO4 + zf * MASS_PROTON) / zf);
                            if (k - m > 0) s_bm += 0.5 * probe((ym - MASS_H3PO4 + zf * MASS_PROTON) / zf);
                        }
                        bscore[static_cast<size_t>(bond * kp1 + m)] = s_bm;
                    }
                }
                const double neg_inf = -1e18;
                auto lse = [](double a, double b_v) noexcept {
                    if (a < -1e17) return b_v;
                    if (b_v < -1e17) return a;
                    const double mx = std::max(a, b_v);
                    return mx + std::log1p(std::exp(-std::abs(a - b_v)));
                };
                std::vector<double> fwd(static_cast<size_t>((length + 1) * kp1), neg_inf);
                std::vector<double> bwd(static_cast<size_t>((length + 1) * kp1), neg_inf);
                fwd[0] = 0.0;
                for (int r = 0; r < length; ++r) {
                    for (int m = 0; m <= k; ++m) {
                        const double v = fwd[static_cast<size_t>(r * kp1 + m)];
                        if (v < -1e17) continue;
                        const double e0 = (r + 1 < length) ? bscore[static_cast<size_t>((r + 1) * kp1 + m)] : 0.0;
                        fwd[static_cast<size_t>((r + 1) * kp1 + m)] = lse(fwd[static_cast<size_t>((r + 1) * kp1 + m)], v + e0);
                        if (elig[static_cast<size_t>(r)] && m < k) {
                            const double e1 = (r + 1 < length) ? bscore[static_cast<size_t>((r + 1) * kp1 + m + 1)] : 0.0;
                            fwd[static_cast<size_t>((r + 1) * kp1 + m + 1)] = lse(fwd[static_cast<size_t>((r + 1) * kp1 + m + 1)], v + e1);
                        }
                    }
                }
                bwd[static_cast<size_t>(length * kp1 + k)] = 0.0;
                for (int r = length - 1; r >= 0; --r) {
                    for (int m = 0; m <= k; ++m) {
                        const double e0 = (r + 1 < length) ? bscore[static_cast<size_t>((r + 1) * kp1 + m)] : 0.0;
                        double acc = bwd[static_cast<size_t>((r + 1) * kp1 + m)] + e0;
                        if (elig[static_cast<size_t>(r)] && m < k) {
                            const double e1 = (r + 1 < length) ? bscore[static_cast<size_t>((r + 1) * kp1 + m + 1)] : 0.0;
                            acc = lse(acc, bwd[static_cast<size_t>((r + 1) * kp1 + m + 1)] + e1);
                        }
                        bwd[static_cast<size_t>(r * kp1 + m)] = acc;
                    }
                }
                for (int r = 0; r < length; ++r) {
                    if (!elig[static_cast<size_t>(r)]) { site_rank[static_cast<size_t>(r)] = neg_inf; continue; }
                    double marg = neg_inf;
                    for (int m = 0; m < k; ++m) {
                        const double e1 = (r + 1 < length) ? bscore[static_cast<size_t>((r + 1) * kp1 + m + 1)] : 0.0;
                        marg = lse(marg, fwd[static_cast<size_t>(r * kp1 + m)] + e1 + bwd[static_cast<size_t>((r + 1) * kp1 + m + 1)]);
                    }
                    site_rank[static_cast<size_t>(r)] = marg;
                }
            }
            where = placements(seq, length, k, taken, who, limit, &site_rank);
        }
        const size_t n = where.size();
        if (n == 0) return;
        load_peaks(run, b.spec[i], claimed);
        const bool any_possible = std::find(where.possible.begin(), where.possible.end(), 1) != where.possible.end();
        const auto counts = [&](size_t h) { return !any_possible || where.possible[h] != 0; };
        shared_bonds(length, n, counts);
        double most = 0.0, best_cosine = -1.0;
        std::vector<uint64_t> frag_keys;
        std::vector<uint8_t> frag_counts_h;
        for (size_t from = 0; from < n; from += static_cast<size_t>(spectrum_model::IonBatch::kTogether)) {
            const size_t to = std::min(n, from + static_cast<size_t>(spectrum_model::IonBatch::kTogether));
            batch(b, i, seq, length, from, to);
            const std::vector<int32_t> folds(to - from, fold);
            ions_.predict(together_, 0, static_cast<int64_t>(to - from), models, folds.data(), masses, lo, hi);
            const spectrum_model::IonBatch::Ions& e = ions_.of_model[static_cast<size_t>(fold)];
            for (size_t h = from; h < to; ++h) {
                const spectrum_model::IonBatch::Range& r = ions_.range[h - from];
                double top = -std::numeric_limits<double>::infinity(), sum = 0.0, total = 0.0, dot = 0.0;
                for (int q = 0; q < r.n; ++q) top = std::max(top, e.f[r.first + static_cast<size_t>(q)]);
                for (int q = 0; q < r.n; ++q) sum += std::exp(e.f[r.first + static_cast<size_t>(q)] - top);
                const uint8_t ch_ok = counts(h) ? 1 : 0;
                const int16_t* ph_at = where.at.data() + h * static_cast<size_t>(where.k);
                const double log_denom = (std::isfinite(top) && sum > 0.0) ? (top + std::log(sum)) : std::numeric_limits<double>::infinity();
                for (int q = 0; q < r.n; ++q) {
                    const spectrum_model::Ion& ion = e.ion[r.first + static_cast<size_t>(q)];
                    if (peaks_.n == 0 || !std::isfinite(ion.mz) || ion.mz < peaks_.mz[0] - 0.5 || ion.mz > peaks_.mz[peaks_.n - 1] + 0.5) continue;
                    Fragment f;
                    const double raw_f = e.f[r.first + static_cast<size_t>(q)];
                    f.expected = (std::isfinite(raw_f) && std::isfinite(log_denom)) ? (raw_f - log_denom) : -std::numeric_limits<double>::infinity();
                    f.lost = ion.loss != 0;
                    const size_t at = static_cast<size_t>(ion.type * length + ion.bond);
                    f.shared = same_count_[at] != 0 && (!f.lost || always_labile_[at] != 0);
                    const double y = look(ion.mz, tol, f);
                    total += y;
                    dot += std::sqrt(std::exp(f.expected) * y);
                    fragment.push_back(f);
                    int left_phos = 0;
                    for (int j = 0; j < where.k; ++j) left_phos += ph_at[j] < ion.bond ? 1 : 0;
                    const uint64_t phos_on_frag = static_cast<uint64_t>((ion.type == 0) ? left_phos : (where.k - left_phos));
                    const uint64_t slot_id = static_cast<uint64_t>(((ion.type * 5 + ion.charge) * 2 + ion.loss) * (length + 1) + ion.bond);
                    frag_keys.push_back((slot_id << 16) | (phos_on_frag & 0xFFFFULL));
                    frag_counts_h.push_back(ch_ok);
                }
                first.push_back(fragment.size());
                if (!ch_ok) continue;
                most = std::max(most, total);
                const double cosine = total > 0.0 ? dot / std::sqrt(total) : 0.0;
                if (cosine > best_cosine) { best_cosine = cosine; best = h; }
            }
        }
        // Physical gauge invariance: identical chemical fragment ions (same bond, series, charge, loss, and m/z)
        // receive identical expected log-share across all placements producing that exact ion.
        if (!fragment.empty()) {
            std::vector<size_t> ord(fragment.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b_i) { return frag_keys[a] < frag_keys[b_i]; });
            for (size_t a = 0; a < ord.size();) {
                size_t b_i = a + 1;
                while (b_i < ord.size() && frag_keys[ord[b_i]] == frag_keys[ord[a]]) ++b_i;
                if (b_i - a > 1) {
                    bool any_c = false;
                    for (size_t u = a; u < b_i; ++u) if (frag_counts_h[ord[u]]) any_c = true;
                    double mx = -std::numeric_limits<double>::infinity();
                    for (size_t u = a; u < b_i; ++u)
                        if (!any_c || frag_counts_h[ord[u]]) mx = std::max(mx, fragment[ord[u]].expected);
                    double avg_exp = mx;
                    if (std::isfinite(mx)) {
                        double acc = 0.0;
                        int cnt = 0;
                        for (size_t u = a; u < b_i; ++u) {
                            if (!any_c || frag_counts_h[ord[u]]) {
                                acc += std::exp(fragment[ord[u]].expected - mx);
                                ++cnt;
                            }
                        }
                        if (cnt > 0 && acc > 0.0) avg_exp = mx + std::log(acc / static_cast<double>(cnt));
                    }
                    const Fragment& ref = fragment[ord[a]];
                    for (size_t u = a; u < b_i; ++u) {
                        Fragment& fu = fragment[ord[u]];
                        fu.expected = avg_exp;
                        fu.seen = ref.seen;
                        fu.height = ref.height;
                        fu.error = ref.error;
                        fu.chance = ref.chance;
                    }
                }
                a = b_i;
            }
        }
        level = most > 0.0 ? std::log(most) - typical_ : 0.0;
        if (!(most > 0.0)) for (Fragment& f : fragment) f.expected = -std::numeric_limits<double>::infinity();
    }

private:
    spectrum_model::Peaks peaks_;
    double typical_ = 0.0, spread_ = 1.0;       // of the log heights of the peaks
    std::vector<uint8_t> same_count_, always_labile_;
    spectrum_model::IonBatch ions_;
    MatchBatch together_;
    std::string residues_;
    std::vector<int32_t> spec_, charge_;
    std::vector<int64_t> offset_;
    std::vector<int16_t> pos_;
    std::vector<double> mass_;
    std::vector<uint8_t> stays_;

    void load_peaks(const SpectraRun& run, int32_t spec, const uint8_t* claimed) {
        peaks_.load(run, spec, claimed);
        double n = 0.0, sum = 0.0, square = 0.0;
        for (int64_t p = 0; p < peaks_.n; ++p) if (peaks_.intensity[p] > 0.0f) { n += 1.0; sum += std::log(static_cast<double>(peaks_.intensity[p])); }
        typical_ = n > 0.0 ? sum / n : 0.0;
        for (int64_t p = 0; p < peaks_.n; ++p) {
            if (!(peaks_.intensity[p] > 0.0f)) continue;
            const double d = std::log(static_cast<double>(peaks_.intensity[p])) - typical_;
            square += d * d;
        }
        spread_ = std::sqrt((square + 5.0) / (n + 5.0));        // as if five more peaks lay a factor e from the typical one
    }

    // For b and y fragments of every bond: does the number of phosphates depend on the placement; is one always there that can leave?
    template <class Counts>
    void shared_bonds(int length, size_t n, const Counts& counts) {
        const size_t size = 2 * static_cast<size_t>(length) + 1;
        same_count_.assign(size, 1);
        always_labile_.assign(size, 1);
        std::vector<int> count(size, -1);
        for (size_t h = 0; h < n; ++h) {
            if (!counts(h)) continue;
            const int16_t* at = where.at.data() + h * static_cast<size_t>(where.k);
            const uint8_t* stays = where.stays.data() + h * static_cast<size_t>(where.k);
            for (int bond = 1; bond < length; ++bond) {
                int left = 0, labile_left = 0, labile = 0;
                for (int j = 0; j < where.k; ++j) {
                    left += at[j] < bond ? 1 : 0;
                    labile += stays[j] == 0 ? 1 : 0;
                    labile_left += (at[j] < bond && stays[j] == 0) ? 1 : 0;
                }
                const int own[2] = {left, where.k - left}, can_leave[2] = {labile_left, labile - labile_left};
                for (int type = 0; type < 2; ++type) {
                    const size_t q = static_cast<size_t>(type * length + bond);
                    if (count[q] < 0) count[q] = own[type];
                    if (count[q] != own[type]) same_count_[q] = 0;
                    if (can_leave[type] == 0) always_labile_[q] = 0;
                }
            }
        }
    }

    void batch(const MatchBatch& b, int64_t i, const char* seq, int length, size_t from, size_t to) {
        const size_t rows = to - from, k = static_cast<size_t>(where.k), fixed = static_cast<size_t>(b.n_mod), width = fixed + k;
        residues_.clear();
        offset_.assign(1, 0);
        spec_.assign(rows, 0);
        charge_.assign(rows, b.charge[i]);
        pos_.assign(rows * width, -1);
        mass_.assign(rows * width, 0.0);
        stays_.assign(rows * width, 0);
        for (size_t r = 0; r < rows; ++r) {
            residues_.append(seq, static_cast<size_t>(length));
            offset_.push_back(static_cast<int64_t>(residues_.size()));
            for (size_t m = 0; m < fixed; ++m) { pos_[r * width + m] = b.mod_pos[static_cast<size_t>(i) * fixed + m]; mass_[r * width + m] = b.mod_mass[static_cast<size_t>(i) * fixed + m]; }
            for (size_t j = 0; j < k; ++j) {
                const size_t to_at = r * width + fixed + j, from_at = (from + r) * k + j;
                pos_[to_at] = where.at[from_at];
                mass_[to_at] = MASS_PHOSPHO;
                stays_[to_at] = where.stays[from_at];
            }
        }
        together_ = MatchBatch{};
        together_.n = static_cast<int64_t>(rows);
        together_.spec = spec_.data();
        together_.residues = residues_.data();
        together_.offset = offset_.data();
        together_.charge = charge_.data();
        together_.mod_pos = pos_.data();
        together_.mod_mass = mass_.data();
        together_.n_mod = static_cast<int>(width);
        together_.stays = stays_.data();
    }

    // Looks for a fragment in the spectrum: the strongest peak within the tolerance. Returns its intensity.
    double look(double theoretical_mz, const FragmentTolerance& tol, Fragment& f) const {
        const double at = tol.centre(theoretical_mz), w = tol.half_width(at);
        const double* const end = peaks_.mz + peaks_.n;
        int64_t found = -1;
        for (int64_t p = std::lower_bound(peaks_.mz, end, at - w) - peaks_.mz; p < peaks_.n && peaks_.mz[p] <= at + w; ++p)
            if (peaks_.intensity[p] > 0.0f && (found < 0 || peaks_.intensity[p] > peaks_.intensity[found])) found = p;
        if (found < 0) return 0.0;
        const double near = static_cast<double>(std::upper_bound(peaks_.mz, end, at + kHalfWindow) - std::lower_bound(peaks_.mz, end, at - kHalfWindow));
        const double by_chance = std::clamp(-std::expm1(-2.0 * w * (near + 0.5) / (2.0 * kHalfWindow)), 1e-9, 0.99);
        const double y = static_cast<double>(peaks_.intensity[found]);
        f.seen = true;
        f.height = std::log(y) - typical_;
        f.error = (peaks_.mz[found] - at) / w;
        const double z = f.height / spread_;
        f.chance = std::log(by_chance) - 0.5 * z * z - std::log(spread_) - kHalfLog2Pi;
        return y;
    }
};

// Log odds of what a fragment shows, against no fragment at all.
inline double log_odds(const Fragment& f, double level, const Curves& c) noexcept {
    const double u = std::max(-700.0, f.expected + level), eta = std::clamp(c.a0 + c.a1 * u, -35.0, 35.0);
    const double log_missing = -std::log1p(std::exp(eta));
    if (!f.seen) return log_missing;
    const double z = (f.height - c.c0 - c.c1 * u) / c.s, d = f.error / c.t;
    const double fits = eta + log_missing - 0.5 * z * z - std::log(c.s) - 0.5 * d * d - std::log(c.t) + 0.6931471805599453 - 2.0 * kHalfLog2Pi - f.chance;
    const double top = std::max(fits, log_missing);
    return top + std::log1p(std::exp(std::min(fits, log_missing) - top));
}

// Calls use(i, match) for every match with at least one placement, on all threads.
template <class Use>
inline void for_each_match(const SpectraRun& run, const MatchBatch& b, const int32_t* k, Carriers who, size_t limit, const uint8_t* claimed, const std::vector<spectrum_model::Model>& models,
                           const int32_t* fold, const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi, [[maybe_unused]] int n_threads, Use&& use) {
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        Match match;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t i = 0; i < b.n; ++i) {
            match.load(run, b, i, k[i], who, limit, claimed, models, fold[i], masses, tol, lo, hi);
            if (match.where.size() > 0) use(i, match);
        }
    }
}

// The fragments that every possible placement of a match has, as its best placement predicts them.
struct SharedFragments {
    std::vector<double> expected, height, error, chance;
    std::vector<uint8_t> seen;
};

inline SharedFragments shared_fragments(const SpectraRun& run, const MatchBatch& b, const int32_t* k, size_t limit, const uint8_t* claimed, const std::vector<spectrum_model::Model>& models,
                                        const int32_t* fold, const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi, int n_threads) {
    std::vector<std::vector<Fragment>> of(static_cast<size_t>(b.n));
    for_each_match(run, b, k, Carriers::possible, limit, claimed, models, fold, masses, tol, lo, hi, n_threads, [&](int64_t i, const Match& m) {
        for (size_t q = m.first[m.best]; q < m.first[m.best + 1]; ++q) {
            Fragment f = m.fragment[q];
            f.expected += m.level;
            if (f.shared && std::isfinite(f.expected)) of[static_cast<size_t>(i)].push_back(f);
        }
    });
    SharedFragments out;
    for (const auto& fragments : of) {
        for (const Fragment& f : fragments) {
            out.expected.push_back(f.expected);
            out.height.push_back(f.height);
            out.error.push_back(f.error);
            out.chance.push_back(f.chance);
            out.seen.push_back(f.seen ? 1 : 0);
        }
    }
    return out;
}

// All placements of all matches with their evidence, match by match.
struct Evidence {
    int k = 0;                              // residues per row of `at`; -1 fills
    std::vector<int64_t> first{0};          // placements of match i: first[i] to first[i + 1]
    std::vector<int16_t> at;
    std::vector<uint8_t> staying;           // phosphates that stay on their fragments
    std::vector<uint8_t> possible;
    std::vector<double> sum;                // kEvidence log odds per placement
    std::vector<int32_t> own_seen, own;     // fragments that not every placement has: seen, and all
};

inline Evidence evidence(const SpectraRun& run, const MatchBatch& b, const int32_t* k, const Curves& curves, Carriers who, size_t limit, const uint8_t* claimed,
                         const std::vector<spectrum_model::Model>& models, const int32_t* fold, const ResidueMasses& masses, const FragmentTolerance& tol, double lo, double hi, int n_threads) {
    std::vector<Evidence> of(static_cast<size_t>(b.n));
    for_each_match(run, b, k, who, limit, claimed, models, fold, masses, tol, lo, hi, n_threads, [&](int64_t i, const Match& m) {
        Evidence& e = of[static_cast<size_t>(i)];
        const size_t n = m.where.size();
        e.at = m.where.at;
        e.possible = m.where.possible;
        e.staying.assign(n, 0);
        e.sum.assign(n * kEvidence, 0.0);
        e.own_seen.assign(n, 0);
        e.own.assign(n, 0);
        for (size_t h = 0; h < n; ++h) {
            for (size_t j = h * static_cast<size_t>(m.where.k); j < (h + 1) * static_cast<size_t>(m.where.k); ++j) e.staying[h] = static_cast<uint8_t>(e.staying[h] + m.where.stays[j]);
            for (size_t q = m.first[h]; q < m.first[h + 1]; ++q) {
                const Fragment& f = m.fragment[q];
                e.sum[h * kEvidence + (f.lost ? 2U : 0U) + (f.seen ? 0U : 1U)] += log_odds(f, m.level, curves);
                if (!f.shared) { ++e.own[h]; if (f.seen) ++e.own_seen[h]; }
            }
        }
    });
    Evidence out;
    for (int64_t i = 0; i < b.n; ++i) out.k = std::max(out.k, k[i]);
    for (int64_t i = 0; i < b.n; ++i) {
        const Evidence& e = of[static_cast<size_t>(i)];
        const size_t n = e.possible.size(), own_k = static_cast<size_t>(std::max(0, k[i]));
        for (size_t h = 0; h < n; ++h) {
            for (size_t j = 0; j < static_cast<size_t>(out.k); ++j) out.at.push_back(j < own_k ? e.at[h * own_k + j] : static_cast<int16_t>(-1));
        }
        out.staying.insert(out.staying.end(), e.staying.begin(), e.staying.end());
        out.possible.insert(out.possible.end(), e.possible.begin(), e.possible.end());
        out.sum.insert(out.sum.end(), e.sum.begin(), e.sum.end());
        out.own_seen.insert(out.own_seen.end(), e.own_seen.begin(), e.own_seen.end());
        out.own.insert(out.own.end(), e.own.begin(), e.own.end());
        out.first.push_back(static_cast<int64_t>(out.possible.size()));
    }
    return out;
}

} // namespace site_model
} // namespace cupella
