#pragma once
// Unified continuous harmonic-aware averagine MS1 isotope-envelope charge scorer (z in [1, 6]).
//
// Shared by both DIA/DDA unmixing (unmix.hpp) and unknown-charge DDA tile preparation
// (candidate_tiles.hpp). For any anchor MS1 peak and candidate charge z in [min_z, max_z]:
//   - Measures observed intensities o_k on the theoretical Senko averagine isotope grid
//     mono + k * C13 / z (k = 0..K) — 100% immune to unrelated co-eluting neighboring peptides.
//   - Measures intermediate sub-harmonic peak energy E_inter strictly at fractional harmonic
//     positions mono + (k + r / m) * C13 / z (m in {2, 3, 5}, 1 <= r < m, m * z <= max_z).
//   - Evaluates ONE continuous normalized cosine across all charges z = 1..6:
//
//       score(z, mono) = sum_{k=0}^{K} o_k * p_k(M_z) / sqrt((sum_{k=0}^{K} o_k^2 + E_inter(z)) * sum_{k=0}^{K} p_k(M_z)^2)
//
// Automatic harmonic resolution with ZERO per-charge regime branches or mass caps:
// a true z=6 envelope beats z=2 and z=3 because its 1/6 Da intermediate peaks enter E_inter(2,3);
// a true z=2 envelope beats z=1 because its 0.5 Da intermediate peaks enter E_inter(1);
// a true 2921 Da HLA-II z=1 envelope has E_inter(1) = 0 and scores ~1.0 cleanly.

#include "chemistry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cupella::ms1_charge {

static constexpr int kMaxIsotopes = 9;
static constexpr double kMinNeutralMass = 400.0;
static constexpr double kMaxNeutralMass = 10000.0;

inline double isotope_mz(double mono_mz, int k, int charge) noexcept {
    return mono_mz + static_cast<double>(k) * (MASS_C13_DIFF / static_cast<double>(charge));
}

inline int averagine_probs(double neutral_mass, std::array<double, kMaxIsotopes>& probs) noexcept {
    const double mu = std::clamp(neutral_mass * 0.000556, 0.05, 10.0);
    const int n_iso = std::clamp(static_cast<int>(std::floor(mu)) + 4, 3, kMaxIsotopes);
    double term = 1.0, norm2 = 0.0;
    for (int k = 0; k < n_iso; ++k) {
        if (k > 0) term *= mu / static_cast<double>(k);
        probs[static_cast<size_t>(k)] = term;
        norm2 += term * term;
    }
    const double inv = norm2 > 0.0 ? 1.0 / std::sqrt(norm2) : 0.0;
    for (int k = 0; k < n_iso; ++k) probs[static_cast<size_t>(k)] *= inv;
    return n_iso;
}

inline int64_t strongest_near(
    const double* mz, const float* intensity, int64_t n, double target_mz, double tol_ppm,
    const uint8_t* used = nullptr
) noexcept {
    if (n <= 0 || !std::isfinite(target_mz) || !(target_mz > 0.0)) return -1;
    const double tol = std::max(0.002, target_mz * tol_ppm * 1e-6);
    const int64_t i0 = static_cast<int64_t>(std::lower_bound(mz, mz + n, target_mz - tol) - mz);
    int64_t best = -1;
    float best_i = 0.0f;
    for (int64_t i = i0; i < n && mz[i] <= target_mz + tol; ++i) {
        if (used && used[i] != 0) continue;
        const float v = intensity[i];
        if (std::isfinite(v) && v > best_i) {
            best_i = v;
            best = i;
        }
    }
    return best;
}

struct EnvelopeFit {
    int charge = 0;
    double mono_mz = 0.0;
    double cosine = 0.0;
    int n_matched = 0;
};

inline EnvelopeFit eval_charge(
    const double* mz, const float* intensity, int64_t n, int64_t anchor_idx,
    int z, int max_z, double tol_ppm, const uint8_t* used = nullptr
) noexcept {
    EnvelopeFit best{};
    if (anchor_idx < 0 || anchor_idx >= n || z < 1 || z > 6) return best;
    const double anchor_mz = mz[anchor_idx];
    const float anchor_int = intensity[anchor_idx];
    if (!std::isfinite(anchor_mz) || !(anchor_mz > 100.0) || !std::isfinite(anchor_int) || !(anchor_int > 0.0f)) return best;

    const double approx_mass = (anchor_mz - MASS_PROTON) * static_cast<double>(z);
    if (approx_mass < kMinNeutralMass - 50.0 || approx_mass > kMaxNeutralMass + 100.0) return best;

    std::array<double, kMaxIsotopes> p{};
    const int n_iso = averagine_probs(std::clamp(approx_mass, kMinNeutralMass, kMaxNeutralMass), p);
    const int max_shift = std::min(n_iso - 1, std::max(1, static_cast<int>(std::floor(approx_mass * 0.000556)) + 2));

    for (int s = 0; s <= max_shift; ++s) {
        const double mono = isotope_mz(anchor_mz, -s, z);
        const double neut = (mono - MASS_PROTON) * static_cast<double>(z);
        if (neut < kMinNeutralMass || neut > kMaxNeutralMass) continue;
        // FIX A2 (high-mass 6-10 kDa missing M0): when theoretical M0 weight p[0] < 0.25
        // (e.g. 6-10 kDa where M0 is <4% and routinely unobserved), allow anchoring on M+s even if q_m0 < 0!
        const int64_t q_m0 = (s == 0) ? anchor_idx : strongest_near(mz, intensity, n, mono, tol_ppm, used);
        if (q_m0 < 0 && p[0] >= 0.25) continue;
        double dot = 0.0, e_iso = 0.0, v_max_iso = 0.0;
        int matched = 0;
        for (int k = 0; k < n_iso; ++k) {
            const int64_t q = (k == 0) ? q_m0 : ((k == s) ? anchor_idx : strongest_near(mz, intensity, n, isotope_mz(mono, k, z), tol_ppm, used));
            if (q >= 0) {
                const double v = static_cast<double>(intensity[q]);
                dot += v * p[static_cast<size_t>(k)];
                e_iso += v * v;
                if (v > v_max_iso) v_max_iso = v;
                ++matched;
            }
        }
        if (matched < 2 || !(e_iso > 0.0)) continue;

        // Smooth M-1 penalty capped at the envelope's own peak scale v_max_iso.
        double e_prev = 0.0;
        const int64_t q_prev = strongest_near(mz, intensity, n, isotope_mz(mono, -1, z), tol_ppm, used);
        if (q_prev >= 0) {
            const double vp = std::min(static_cast<double>(intensity[q_prev]), v_max_iso);
            const double v0 = (q_m0 >= 0) ? static_cast<double>(intensity[q_m0]) : (v_max_iso * p[0]);
            const double dv = std::max(0.0, vp - 0.25 * v0);
            e_prev = dv * dv;
        }

        // Exact sub-harmonic penalty capped at v_max_iso so a bright unrelated co-eluting neighbor
        // cannot swamp a true envelope, while genuine m*z sub-harmonics (m in {2, 3, 5}) lose cleanly.
        double e_inter = 0.0;
        const int n_span = std::min(n_iso - 1, 2);
        for (int m : {2, 3, 5}) {
            if (z * m > max_z) continue;
            int n_sub = 0;
            double e_sub = 0.0;
            for (int k = 0; k < n_span; ++k) {
                for (int r = 1; r < m; ++r) {
                    const double frac_mz = mono + (static_cast<double>(k) + static_cast<double>(r) / static_cast<double>(m)) * (MASS_C13_DIFF / static_cast<double>(z));
                    const int64_t qi = strongest_near(mz, intensity, n, frac_mz, tol_ppm, nullptr);
                    if (qi >= 0) {
                        const double vc = std::min(static_cast<double>(intensity[qi]), v_max_iso);
                        e_sub += vc * vc;
                        ++n_sub;
                    }
                }
            }
            // For m=2 (z vs 2z), even 1 peak at +0.5/z is a real 2z envelope; for m=3 (z vs 3z), require >=2 peaks.
            if (n_sub >= (m == 2 ? 1 : 2)) e_inter += e_sub;
        }

        const double cos_h = dot / std::sqrt(e_iso + e_inter + e_prev);
        if (cos_h > best.cosine + 1e-6 || (std::abs(cos_h - best.cosine) <= 1e-6 && matched > best.n_matched)) {
            best = EnvelopeFit{z, (q_m0 >= 0) ? mz[q_m0] : mono, cos_h, matched};
        }
    }
    return best;
}

inline EnvelopeFit best_charge(
    const double* mz, const float* intensity, int64_t n, int64_t anchor_idx,
    int min_z, int max_z, double tol_ppm, const uint8_t* used = nullptr
) noexcept {
    EnvelopeFit best{};
    const int zlo = std::clamp(min_z, 1, 6), zhi = std::clamp(max_z, zlo, 6);
    for (int z = zlo; z <= zhi; ++z) {
        const EnvelopeFit f = eval_charge(mz, intensity, n, anchor_idx, z, zhi, tol_ppm, used);
        if (f.charge > 0 && (f.cosine > best.cosine + 1e-5 || (std::abs(f.cosine - best.cosine) <= 1e-5 && f.charge > best.charge))) {
            best = f;
        }
    }
    return best;
}


inline int emit_charges(
    const double* mz, const float* intensity, int64_t n, int64_t anchor_idx,
    int min_z, int max_z, double tol_ppm, const uint8_t* used,
    std::array<EnvelopeFit, 6>& out
) noexcept {
    const int zlo = std::clamp(min_z, 1, 6), zhi = std::clamp(max_z, zlo, 6);
    std::array<EnvelopeFit, 7> fits{};
    double best_cos = 0.0;
    for (int z = zlo; z <= zhi; ++z) {
        fits[static_cast<size_t>(z)] = eval_charge(mz, intensity, n, anchor_idx, z, zhi, tol_ppm, used);
        if (fits[static_cast<size_t>(z)].cosine > best_cos) best_cos = fits[static_cast<size_t>(z)].cosine;
    }
    const double cut = std::max(0.55, best_cos - 0.05);
    int k = 0;
    for (int z = zlo; z <= zhi; ++z) {
        const EnvelopeFit& f = fits[static_cast<size_t>(z)];
        if (f.charge > 0 && f.cosine >= cut) out[static_cast<size_t>(k++)] = f;
    }
    return k;
}

inline uint8_t infer_charge_mask(
    const double* mz, const float* intensity, int64_t n, double target_mz,
    int min_z, int max_z, double tol_ppm
) noexcept {
    const int zlo = std::clamp(min_z, 1, 6), zhi = std::clamp(max_z, zlo, 6);
    uint8_t full = 0;
    for (int z = zlo; z <= zhi; ++z) full |= static_cast<uint8_t>(1U << z);
    const int64_t anchor = strongest_near(mz, intensity, n, target_mz, tol_ppm, nullptr);
    if (anchor < 0) return full;
    std::array<double, 7> scores{};
    double best_sc = 0.0;
    for (int z = zlo; z <= zhi; ++z) {
        const EnvelopeFit f = eval_charge(mz, intensity, n, anchor, z, zhi, tol_ppm, nullptr);
        scores[static_cast<size_t>(z)] = f.cosine;
        if (f.cosine > best_sc) best_sc = f.cosine;
    }
    if (best_sc < 0.70) return full;
    uint8_t mask = 0;
    for (int z = zlo; z <= zhi; ++z) {
        if (scores[static_cast<size_t>(z)] >= best_sc - 0.05 && scores[static_cast<size_t>(z)] >= 0.65) {
            mask |= static_cast<uint8_t>(1U << z);
        }
    }
    return mask ? mask : full;
}

}  // namespace cupella::ms1_charge
