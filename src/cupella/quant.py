"""Interference-robust MaxLFQ protein quantification and AnnData export."""

from __future__ import annotations

from collections import deque
import math
import os
import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ._pbx import PbxReader, is_pbx_source


def _log2sumexp(vals: np.ndarray) -> float:
    """Overflow/underflow-safe log2(sum(2**vals)) for a non-empty finite 1D array."""
    m = float(np.max(vals))
    with np.errstate(under="ignore"):
        return m + float(np.log2(np.sum(np.power(2.0, vals - m))))


def _quant_threads(threads: int | None) -> int:
    if threads is not None and int(threads) > 0:
        return int(threads)
    env_t = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env_t.isdigit() and int(env_t) > 0:
        return int(env_t)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def maxlfq_rollup_matrix(
    log2_mat: np.ndarray,
    group_offsets: np.ndarray,
    *,
    threads: int | None = None,
) -> np.ndarray:
    """Batch OpenMP-parallel C++20 MaxLFQ rollup across proteins (exact 1t == Nt determinism).

    Parameters
    ----------
    log2_mat : (n_total_features, n_runs) float64 array
        Log2 precursor/peptide intensities grouped contiguously by protein.
    group_offsets : (n_proteins + 1,) int64 array
        Row offset boundaries for each protein group.
    threads : optional CPU thread count (defaults to OMP_NUM_THREADS or available cores).

    Returns
    -------
    prof : (n_proteins, n_runs) float64 array
    """
    from . import _cupella_ext as ext

    M = np.require(log2_mat, dtype=np.float64, requirements=("C", "A"))
    offs = np.require(group_offsets, dtype=np.int64, requirements=("C", "A"))
    if M.ndim != 2 or offs.ndim != 1 or offs.size < 1:
        raise ValueError("maxlfq_rollup_matrix expects 2D log2_mat and 1D group_offsets with len >= 1")
    return ext.maxlfq_rollup_batch(M, offs, _quant_threads(threads))


def maxlfq_rollup(log2_mat: np.ndarray, *, threads: int | None = None) -> np.ndarray:
    """Exact MaxLFQ pairwise median log2-ratio least squares (Cox et al. MCP 2014).

    Accelerated via C++20/OpenMP (``maxlfq_rollup_batch``): exact pairwise median Laplacian
    for ``n_runs <= 64`` and O(n_feat * n_runs) bipartite L1 median-polish for large cohorts.
    """
    M = np.asarray(log2_mat, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] == 0:
        return np.array([], dtype=np.float64)
    n_feat, n_runs = M.shape
    if n_feat == 0:
        return np.full(n_runs, np.nan, dtype=np.float64)
    from . import _cupella_ext as ext
    M_c = np.require(M, dtype=np.float64, requirements=("C", "A"))
    offs = np.array([0, n_feat], dtype=np.int64)
    return ext.maxlfq_rollup_batch(M_c, offs, _quant_threads(threads))[0]

def _weighted_median_1d(vals: np.ndarray, weights: np.ndarray) -> float:
    """Exact deterministic weighted median matching C++20 wmedian_buf."""
    n = vals.size
    if n == 0:
        return float("nan")
    if n == 1:
        return float(vals[0])
    ord_i = np.argsort(vals, kind="mergesort")
    v = vals[ord_i]
    w = weights[ord_i]
    tot = float(np.sum(w))
    if not np.isfinite(tot) or tot <= 0.0:
        return float(np.median(v))
    half = 0.5 * tot
    cum = 0.0
    for i in range(n):
        cum += float(w[i])
        if cum >= half - 1e-12 * tot:
            if abs(cum - half) <= 1e-12 * tot and i + 1 < n:
                return 0.5 * (float(v[i]) + float(v[i + 1]))
            return float(v[i])
    return float(v[n - 1])


def _solve_pinned_laplacian(lap: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve connected Laplacian L x = rhs with exact sum(x) = 0 via (L + (1/k) 1 1^T) x = rhs."""
    k = rhs.size
    if k <= 1:
        return np.zeros(k, dtype=np.float64)
    A = lap + (1.0 / float(k))
    x = np.linalg.solve(A, rhs)
    x = x - float(np.mean(x))
    return x


def interference_weighted_precursor_quant_batch(
    frag_areas_batch: np.ndarray,
    *,
    threads: int | None = None,
) -> np.ndarray:
    """OpenMP-parallel C++20 interference-weighted precursor quantification across a batch of precursors.

    Uses exact two-stage pairwise Laplacian for ``n_runs <= 64`` and O(n_runs * n_frags)
    two-stage weighted-median + asymmetric Cauchy IRLS for large cohorts (``n_runs > 64``),
    guaranteeing exact 1t == Nt thread determinism.
    """
    from . import _cupella_ext as ext

    F3 = np.require(frag_areas_batch, dtype=np.float64, requirements=("C", "A"))
    if F3.ndim != 3:
        raise ValueError(f"Expected 3D (n_precursors, n_runs, n_frags) array, got shape {F3.shape}")
    nt = _quant_threads(threads)
    if F3.shape[1] <= _LARGE_N_PAIRWISE_LIMIT:
        return ext.interference_weighted_precursor_quant_batch(F3, nt)
    return ext.interference_weighted_precursor_quant_large_n_batch(F3, nt)


def interference_weighted_precursor_quant(
    frag_areas: np.ndarray,
    *,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-run interference-robust precursor abundance from fragment-ion area matrix.

    Empirical-Bayes two-stage pairwise-ratio Laplacian estimator over connected run components:
    1. Median-normalized relative SNR weights w_snr = s^2 / (s^2 + delta^2) suppress trace noise slivers
       while staying invariant to global scaling and single-fragment interference spikes.
    2. Stage 1 fits pairwise weighted-median log2 ratios across shared fragments with a continuous
       missing-fragment Empirical-Bayes prior (precision gamma_miss * unshared_count) toward the
       hyperbolically saturated run intensity sum, preventing MNAR weak-bridge extrapolation explosions
       while keeping MAR dropout bias near zero.
    3. Stage 2 refines pairwise ratios with asymmetric Cauchy residual weights (1/(1+z^2) for z > 0,
       1/(1+0.5*z^2) for z <= 0) using a fixed residual-cleaned prior and degrees-of-freedom-weighted
       active-fragment scale pinning (zero singleton inflation, exact non-iterative solve).

    Parameters
    ----------
    frag_areas : (n_runs, n_frags) float64 array (0 = missing/absent)

    Returns
    -------
    prec_int : (n_runs,) float64 precursor intensity (NaN where absent)
    interf_score : (n_runs,) float64 median excess residual (0 = clean; zero-initialized on the large-N ``n_runs > 64`` fast path)
    """
    F = np.asarray(frag_areas, dtype=np.float64)
    n_runs, n_frags = F.shape
    prec_int = np.full(n_runs, np.nan, dtype=np.float64)
    interf = np.zeros(n_runs, dtype=np.float64)
    if n_runs == 0 or n_frags == 0:
        return prec_int, interf
    if n_runs > _LARGE_N_PAIRWISE_LIMIT:
        from . import _cupella_ext as ext
        F3 = np.require(F[None, :, :], dtype=np.float64, requirements=("C", "A"))
        p_out = ext.interference_weighted_precursor_quant_large_n_batch(F3, _quant_threads(threads))[0]
        return p_out, interf

    obs = np.isfinite(F) & (F > 0.0)
    if n_runs == 1:
        if obs[0].any():
            s = float(np.sum(F[0, obs[0]]))
            if s > 0.0:
                prec_int[0] = s
        return prec_int, interf

    delta = 0.01
    gamma_miss = 0.25
    c_neg = 0.50
    cap_mult = 4.0
    eta_clamp = 500.0
    u_sat_max = float(np.finfo(np.float64).max) / cap_mult

    # Preserve bit-exact parity with v0.3.0 on normal u and avoid cap_mult / u overflow on subnormals.
    def _sat_rel(u: float) -> float:
        return cap_mult if u > u_sat_max else (u * cap_mult) / (u + cap_mult)

    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(obs, np.log2(F), np.nan)

    row_sum = np.zeros(n_runs, dtype=np.float64)
    row_med = np.zeros(n_runs, dtype=np.float64)
    row_neff = np.zeros(n_runs, dtype=np.float64)
    w_snr = np.zeros((n_runs, n_frags), dtype=np.float64)

    for r in range(n_runs):
        m_r = obs[r]
        if not m_r.any():
            continue
        fv = F[r, m_r]
        row_sum[r] = float(np.sum(fv))
        rm = float(np.median(fv))
        row_med[r] = rm
        if rm > 0.0:
            with np.errstate(over="ignore"):
                s = fv / rm
            hi = s > delta
            w_r = np.empty_like(s)
            if hi.any():
                w_r[hi] = 1.0 / (1.0 + (delta / s[hi]) ** 2)
            lo = ~hi
            if lo.any():
                s_lo2 = s[lo] * s[lo]
                w_r[lo] = s_lo2 / (s_lo2 + delta * delta)
            w_snr[r, m_r] = w_r
            row_neff[r] = float(np.sum(w_r))

    # Connected components of runs sharing at least one observed fragment
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or row_sum[start] <= 0.0:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in range(n_runs):
                if visited[v] or row_sum[v] <= 0.0:
                    continue
                if bool((obs[u] & obs[v]).any()):
                    visited[v] = True
                    q.append(v)
        comp.sort()
        k = len(comp)
        if k == 1:
            r0 = comp[0]
            prec_int[r0] = row_sum[r0]
            continue

        obs_c = obs[comp]
        deg_f = obs_c.sum(axis=0)
        act_f = np.flatnonzero(deg_f >= 2)
        nf = int(act_f.size)
        if nf == 0:
            for r0 in comp:
                prec_int[r0] = row_sum[r0]
            continue
        f_to_act = np.full(n_frags, -1, dtype=np.int64)
        f_to_act[act_f] = np.arange(nf, dtype=np.int64)

        # Stage-1 overflow-safe saturated run log2 scale prior
        log_prior = np.zeros(k, dtype=np.float64)
        with np.errstate(over="ignore"):
            for i, ri in enumerate(comp):
                rm = row_med[ri]
                s_sat_rel = 0.0
                for f in range(n_frags):
                    if obs[ri, f]:
                        s_sat_rel += _sat_rel(F[ri, f] / rm)
                log_prior[i] = float(np.log2(rm) + np.log2(max(s_sat_rel, 1e-300)))

        # Stage 1: Pairwise SNR-weighted median Laplacian
        lap = np.zeros((k, k), dtype=np.float64)
        rhs = np.zeros(k, dtype=np.float64)
        for i in range(k):
            ri = comp[i]
            for j in range(i + 1, k):
                rj = comp[j]
                both = obs[ri, act_f] & obs[rj, act_f]
                if not both.any():
                    continue
                fs = act_f[both]
                dv = L[ri, fs] - L[rj, fs]
                dw = w_snr[ri, fs] * w_snr[rj, fs]
                ws_pair = float(np.sum(dw))
                rij_raw = _weighted_median_1d(dv, dw)
                denom = max(1.0, max(row_neff[ri], row_neff[rj]))
                le = gamma_miss * max(0.0, denom - ws_pair)
                r_pr = log_prior[i] - log_prior[j]
                rij = ((ws_pair * rij_raw + le * r_pr) / (ws_pair + le)) if le > 0.0 else rij_raw
                wij = float(np.sqrt(ws_pair + le))
                lap[i, i] += wij
                lap[j, j] += wij
                lap[i, j] -= wij
                lap[j, i] -= wij
                rhs[i] += wij * rij
                rhs[j] -= wij * rij

        beta = _solve_pinned_laplacian(lap, rhs)
        alpha = np.zeros(nf, dtype=np.float64)
        for fi, f in enumerate(act_f.tolist()):
            vals_f = []
            wts_f = []
            for i, ri in enumerate(comp):
                if obs[ri, f]:
                    vals_f.append(float(L[ri, f] - beta[i]))
                    wts_f.append(float(w_snr[ri, f]))
            alpha[fi] = _weighted_median_1d(np.asarray(vals_f, dtype=np.float64), np.asarray(wts_f, dtype=np.float64))

        # Residual scale over entries with genuine residual degrees of freedom (deg_r >= 2, deg_f >= 2)
        deg_r = obs_c[:, act_f].sum(axis=1)
        res_dof = []
        for i, ri in enumerate(comp):
            if deg_r[i] < 2:
                continue
            for fi, f in enumerate(act_f.tolist()):
                if obs[ri, f]:
                    res_dof.append(abs(float(L[ri, f] - beta[i] - alpha[fi])))
        if res_dof:
            mad = float(np.median(np.asarray(res_dof, dtype=np.float64)))
            scale = max(0.25, 1.4826 * mad) if np.isfinite(mad) else 0.5
        else:
            scale = 0.5

        # Fixed interference-cleaned log2 run scale prior computed once from Stage-1 fit
        with np.errstate(over="ignore"):
            for i, ri in enumerate(comp):
                rm = row_med[ri]
                log2_rm = float(np.log2(rm))
                s_cln_rel = 0.0
                needs_log = False
                for f in range(n_frags):
                    if not obs[ri, f]:
                        continue
                    u = F[ri, f] / rm
                    fi = int(f_to_act[f])
                    if fi >= 0:
                        eta = float(beta[i] + alpha[fi])
                        d_eta = eta - log2_rm
                        if abs(d_eta) > eta_clamp:
                            needs_log = True
                        z = (float(L[ri, f]) - eta) / scale
                        wr = (1.0 / (1.0 + z * z)) if z > 0.0 else 1.0
                        eta_rel = float(np.exp2(np.clip(d_eta, -eta_clamp, eta_clamp)))
                        s_cln_rel += wr * u + (1.0 - wr) * eta_rel
                    else:
                        s_cln_rel += _sat_rel(u)
                # Route overflow and |eta - log2_rm| > eta_clamp to unclamped log2sumexp; keep NaN propagating.
                if math.isinf(s_cln_rel) or (needs_log and not math.isnan(s_cln_rel)):
                    # Unclamped log2-space summation avoids overflow and magic clamps across the full double range.
                    log_terms: list[float] = []
                    for f in range(n_frags):
                        if not obs[ri, f]:
                            continue
                        fi = int(f_to_act[f])
                        if fi >= 0:
                            eta = float(beta[i] + alpha[fi])
                            z = (float(L[ri, f]) - eta) / scale
                            wr = (1.0 / (1.0 + z * z)) if z > 0.0 else 1.0
                            if wr > 0.0:
                                log_terms.append(math.log2(wr) + (float(L[ri, f]) - log2_rm))
                            omw = 1.0 - wr
                            if omw > 0.0:
                                log_terms.append(math.log2(omw) + (eta - log2_rm))
                        else:
                            sr = _sat_rel(F[ri, f] / rm)
                            if sr > 0.0:
                                log_terms.append(math.log2(sr))
                    log2_floor = math.log2(1e-300)
                    log2_s = max(_log2sumexp(np.asarray(log_terms, dtype=np.float64)), log2_floor) if log_terms else log2_floor
                    log_prior[i] = float(log2_rm + log2_s)
                else:
                    log_prior[i] = float(log2_rm + np.log2(max(s_cln_rel, 1e-300)))

        # Stage 2: Asymmetric Cauchy residual-weighted pairwise Laplacian refinement
        lap.fill(0.0)
        rhs.fill(0.0)
        for i in range(k):
            ri = comp[i]
            for j in range(i + 1, k):
                rj = comp[j]
                ws = 0.0
                num = 0.0
                has_shared = False
                for fi, f in enumerate(act_f.tolist()):
                    if not (obs[ri, f] and obs[rj, f]):
                        continue
                    has_shared = True
                    zi = (float(L[ri, f]) - beta[i] - alpha[fi]) / scale
                    zj = (float(L[rj, f]) - beta[j] - alpha[fi]) / scale
                    wi = (1.0 / (1.0 + zi * zi) if zi > 0.0 else 1.0 / (1.0 + c_neg * zi * zi)) * w_snr[ri, f]
                    wj = (1.0 / (1.0 + zj * zj) if zj > 0.0 else 1.0 / (1.0 + c_neg * zj * zj)) * w_snr[rj, f]
                    wp = wi * wj
                    ws += wp
                    num += wp * (float(L[ri, f]) - float(L[rj, f]))
                if not has_shared:
                    continue
                denom = max(1.0, max(row_neff[ri], row_neff[rj]))
                gap = denom - ws
                le = (gamma_miss * gap) if gap > 0.0 else (math.nan if math.isnan(gap) else 0.0)
                r_pr = log_prior[i] - log_prior[j]
                if ws > 0.0:
                    rij = ((num + le * r_pr) / (ws + le)) if le > 0.0 else (num / ws)
                elif ws == 0.0 and le > 0.0:
                    rij = r_pr
                else:
                    rij = math.nan
                wij = float(np.sqrt(ws + le))
                lap[i, i] += wij
                lap[j, j] += wij
                lap[i, j] -= wij
                lap[j, i] -= wij
                rhs[i] += wij * rij
                rhs[j] -= wij * rij

        beta = _solve_pinned_laplacian(lap, rhs)
        for fi, f in enumerate(act_f.tolist()):
            ws = 0.0
            num = 0.0
            for i, ri in enumerate(comp):
                if not obs[ri, f]:
                    continue
                zi = (float(L[ri, f]) - beta[i] - alpha[fi]) / scale
                wi = (1.0 / (1.0 + zi * zi) if zi > 0.0 else 1.0 / (1.0 + c_neg * zi * zi)) * w_snr[ri, f]
                ws += wi
                num += wi * (float(L[ri, f]) - beta[i])
            if ws > 0.0:
                alpha[fi] = num / ws

        # Singleton-safe degrees-of-freedom-weighted active-fragment scale pinning
        am = float(np.max(alpha))
        c_sum = 0.0
        for fi, f in enumerate(act_f.tolist()):
            df = float(deg_f[f])
            uf = ((df - 1.0) / df) * (float(k) / float(k - 1))
            c_sum += uf * float(np.exp2(alpha[fi] - am))
        log2_c = am + float(np.log2(max(c_sum, 1e-300)))
        for i, ri in enumerate(comp):
            prec_int[ri] = float(np.exp2(log2_c + beta[i]))
            rv = [max(0.0, float(L[ri, f]) - beta[i] - alpha[fi]) for fi, f in enumerate(act_f.tolist()) if obs[ri, f]]
            if rv:
                interf[ri] = float(np.median(np.asarray(rv, dtype=np.float64)))
    return prec_int, interf


def _shortest_interval_mode_stats_1d(vals: np.ndarray) -> tuple[float, int, int, float]:
    """Zero-constant Rousseeuw-Leroy shortest-half (`k = n // 2 + 1`, 50% breakdown point) mode and dispersion statistics.

    Strictly antisymmetric (`mode(-x) == -mode(x)` to 0.0 ULP, dispersion even), scale-equivariant, and immune to
    any <50% tight shifted spike-in or protein-complex subpopulation while rejecting asymmetric shifted tails.
    Returns `(mode_log2, n, k, raw_width)` where `raw_width` is the shortest k-point interval width
    (or IQR when `k == n`). Returns `(nan, 0, 0, nan)` if empty or `x[-1] - x[0]` overflows float64.
    """
    raw = np.asarray(vals, dtype=np.float64)
    x = np.sort(raw[np.isfinite(raw)])
    n = int(x.size)
    if n == 0:
        return float("nan"), 0, 0, float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        span = float(x[-1] - x[0])
    if not math.isfinite(span):
        return float("nan"), 0, 0, float("nan")
    k = min(n, max(3, (n // 2) + 1))
    if k == n:
        med = 0.5 * float(x[(n - 1) // 2] + x[n // 2])
        iqr = max(float(x[(3 * n) // 4] - x[n // 4]), 1e-2 * span)
        return med, n, k, iqr
    widths = x[k - 1 :] - x[: n - k + 1]
    min_w = float(np.min(widths))
    ties = np.flatnonzero(widths <= min_w + 1e-12 * span)

    def _med_at(idx: int) -> float:
        return 0.5 * float(x[idx + (k - 1) // 2] + x[idx + k // 2])

    j_lo = int(ties[(ties.size - 1) // 2])
    j_hi = int(ties[ties.size // 2])
    mode_val = 0.5 * (_med_at(j_lo) + _med_at(j_hi))
    raw_w = max(min_w, 1e-2 * span)
    return mode_val, n, k, raw_w


def _shortest_interval_mode_and_weight_1d(vals: np.ndarray) -> tuple[float, float]:
    """Zero-constant Rousseeuw-Leroy shortest-half (k = n // 2 + 1) mode & support-weighted Fisher precision.

    Strictly antisymmetric (`mode(-x) == -mode(x)` and `weight(-x) == weight(x)` to 0.0 ULP).
    """
    mode_val, n, _, raw_w = _shortest_interval_mode_stats_1d(vals)
    if n == 0 or not (math.isfinite(mode_val) and math.isfinite(raw_w)):
        return float("nan"), 0.0
    eff_w = max(1e-3, raw_w)
    return mode_val, float(n) / (eff_w * eff_w)


def _shortest_interval_mode_1d(vals: np.ndarray) -> float:
    """Zero-constant Rousseeuw-Leroy shortest-half (k = n // 2 + 1) mode estimator (`mode(-x) == -mode(x)`)."""
    return _shortest_interval_mode_stats_1d(vals)[0]


# Runtime/memory scaling limit for the exact O(N^2) pairwise dense-IRLS graph:
# above 64 columns (e.g. single-cell proteomics .pbx cohorts with 480..10,000+ cells),
# use the O(N) iterative reference-anchored shortest-half mode solver to avoid O(N^2) memory blowup.
_LARGE_N_PAIRWISE_LIMIT = 64


def _coerce_log2_dataframe(
    source: Any,
    *,
    require_proteomics: bool = True,
) -> tuple[pd.DataFrame, Any | None]:
    """Resolve a DataFrame, 2D ndarray, CupellaPbxData, PbxReader, or .pbx path/URL to log2 DataFrame."""
    from .pbx_io import CupellaPbxData, read_pbx

    if isinstance(source, CupellaPbxData) or is_pbx_source(source):
        pbx = read_pbx(source, log2=True, require_proteomics=require_proteomics)
        return pbx.protein_matrix, pbx
    if isinstance(source, pd.DataFrame):
        return source, None
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D protein-by-sample matrix, got shape {arr.shape}")
        df = pd.DataFrame(
            arr,
            index=pd.Index([f"protein_{i}" for i in range(arr.shape[0])], name="protein_group"),
            columns=pd.Index([f"sample_{j}" for j in range(arr.shape[1])], name="sample"),
        )
        return df, None
    raise TypeError(
        f"Expected a pandas DataFrame, 2D ndarray, CupellaPbxData, PbxReader, or .pbx path/URL; got {type(source).__name__}"
    )


def _delayed_normalize_large_n(
    prot_log2: pd.DataFrame,
    M: np.ndarray,
    *,
    threads: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """O(N * P) OpenMP-parallel C++20 monotone L1 median-polish + final shortest-half pass for large cohorts (> 64)."""
    from . import _cupella_ext as ext

    M_c = np.require(M, dtype=np.float64, requirements=("C", "A"))
    final_shifts = ext.delayed_normalize_large_n_cpp(M_c, _quant_threads(threads))
    out = pd.DataFrame(M_c - final_shifts[None, :], index=prot_log2.index, columns=prot_log2.columns)
    return out, {c: float(s) for c, s in zip(prot_log2.columns, final_shifts.tolist())}


def delayed_normalize_runs(
    prot_log2: pd.DataFrame | np.ndarray | str | os.PathLike[str] | PbxReader | Any,
    *,
    require_proteomics: bool = True,
    threads: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pairwise shortest-interval-mode cross-run normalization with empirical-Bayes Fisher weights & Huber IRLS.

    Accepts a log2 ``pd.DataFrame`` (proteins x samples, missing = ``NaN``), a 2D ``np.ndarray``,
    or directly a Panbiota ``.pbx`` file path, HTTP(S) Range URL, ``PbxReader``, or ``CupellaPbxData``.
    For ``n_runs <= 64``, solves the exact pairwise shortest-half mode + EB Fisher + Huber IRLS graph
    with 0.0-ULP column-permutation invariance; for larger cohorts (``n_runs > 64``), uses the O(N)
    iterative reference-anchored shortest-half mode scaling path.
    """
    prot_df, _ = _coerce_log2_dataframe(prot_log2, require_proteomics=require_proteomics)
    if prot_df.empty or prot_df.shape[1] <= 1:
        arr_s = prot_df.to_numpy(dtype=np.float64, copy=True)
        arr_s[~np.isfinite(arr_s)] = np.nan
        return pd.DataFrame(arr_s, index=prot_df.index, columns=prot_df.columns), {c: 0.0 for c in prot_df.columns}
    M = prot_df.to_numpy(dtype=np.float64, copy=True)
    M[~np.isfinite(M)] = np.nan
    if M.shape[1] > _LARGE_N_PAIRWISE_LIMIT:
        return _delayed_normalize_large_n(prot_df, M, threads=threads)
    prot_log2 = prot_df
    n_runs = M.shape[1]
    obs = np.isfinite(M)
    adj: list[list[tuple[int, float, int, int, float]]] = [[] for _ in range(n_runs)]
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            both = obs[:, i] & obs[:, j]
            if not both.any():
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                diff = M[both, i] - M[both, j]
            r_ij, cnt, k_eff, raw_w = _shortest_interval_mode_stats_1d(diff)
            if not (math.isfinite(r_ij) and cnt > 0 and math.isfinite(raw_w)):
                continue
            adj[i].append((j, r_ij, cnt, k_eff, raw_w))
            adj[j].append((i, -r_ij, cnt, k_eff, raw_w))
    col_keys = [np.where(np.isnan(M[:, r]), np.nan, M[:, r] + 0.0).tobytes() for r in range(n_runs)]
    shifts = np.zeros(n_runs, dtype=np.float64)
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or not adj[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort(key=lambda u: (col_keys[u], u))
        k_c = len(comp)
        pos = {u: idx for idx, u in enumerate(comp)}
        edges: list[tuple[int, int, float, int, int, float]] = []
        for u in comp:
            iu = pos[u]
            for v, r_uv, cnt, k_eff, raw_w in adj[u]:
                iv = pos[v]
                if iv > iu:
                    edges.append((iu, iv, r_uv, cnt, k_eff, raw_w))
        if not edges:
            continue
        edges.sort(key=lambda e: (e[0], e[1]))
        m_e = len(edges)
        sig_hats = [raw_w * (float(cnt) / float(k_eff)) for _, _, _, cnt, k_eff, raw_w in edges]
        dense_sigs = [s for s, e in zip(sig_hats, edges) if e[4] >= 3 and s > 0.0 and math.isfinite(s)]
        if dense_sigs:
            ds_arr = np.sort(np.asarray(dense_sigs, dtype=np.float64))
            sig_pool = 0.5 * float(ds_arr[(ds_arr.size - 1) // 2] + ds_arr[ds_arr.size // 2])
        else:
            pos_sigs = [s for s in sig_hats if s > 0.0 and math.isfinite(s)]
            if pos_sigs:
                ps_arr = np.sort(np.asarray(pos_sigs, dtype=np.float64))
                sig_pool = 0.5 * float(ps_arr[(ps_arr.size - 1) // 2] + ps_arr[ps_arr.size // 2])
            else:
                sig_pool = 1.0
        s2_pool = sig_pool * sig_pool
        nu0 = 2.0
        w_raw = np.empty(m_e, dtype=np.float64)
        for idx_e, ((_, _, _, cnt, k_eff, _), s_hat) in enumerate(zip(edges, sig_hats)):
            df = float(max(0, k_eff - 1))
            s2_eb = (nu0 * s2_pool + df * s_hat * s_hat) / (nu0 + df)
            w_eff2 = max(1e-30, s2_eb * (float(k_eff) / float(cnt)) ** 2)
            w_raw[idx_e] = float(cnt) / w_eff2
        w_base = w_raw / max(1e-30, float(np.max(w_raw)))
        w_cur = w_base.copy()
        x = np.zeros(k_c, dtype=np.float64)
        n_irls = 12 if m_e > k_c - 1 else 1
        for _ in range(n_irls):
            A = np.zeros((m_e + 1, k_c), dtype=np.float64)
            rhs = np.zeros(m_e + 1, dtype=np.float64)
            for idx_e, (iu, iv, r_uv, _, _, _) in enumerate(edges):
                sw = math.sqrt(max(1e-18, float(w_cur[idx_e])))
                A[idx_e, iu] = sw
                A[idx_e, iv] = -sw
                rhs[idx_e] = sw * r_uv
            A[m_e, :] = 1.0
            rhs[m_e] = 0.0
            x, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
            if m_e <= k_c - 1:
                break
            res = np.array([abs((x[iu] - x[iv]) - r_uv) for iu, iv, r_uv, _, _, _ in edges], dtype=np.float64)
            ord_r = np.argsort(res, kind="stable")
            cum_w = np.cumsum(w_base[ord_r])
            half_w = 0.5 * float(cum_w[-1])
            i_lo = min(ord_r.size - 1, int(np.searchsorted(cum_w, half_w * (1.0 - 1e-12), side="left")))
            i_hi = min(ord_r.size - 1, int(np.searchsorted(cum_w, half_w * (1.0 + 1e-12), side="left")))
            med_r = 0.5 * float(res[ord_r[i_lo]] + res[ord_r[i_hi]])
            scale = max(1e-3 * max(1.0, sig_pool), 1.4826 * med_r)
            w_cur = w_base * np.minimum(1.0, scale / np.maximum(res, 1e-12))
        xs = np.sort(x)
        x -= 0.5 * float(xs[(k_c - 1) // 2] + xs[k_c // 2])
        for idx, u in enumerate(comp):
            shifts[u] = float(x[idx])
    out = pd.DataFrame(M - shifts[None, :], index=prot_log2.index, columns=prot_log2.columns)
    return out, {c: float(s) for c, s in zip(prot_log2.columns, shifts.tolist())}

def build_anndata(
    prot_log2: pd.DataFrame,
    prot_counts: pd.DataFrame,
    prot_var: pd.DataFrame,
    run_obs: pd.DataFrame,
) -> Any:
    """Construct an AnnData (runs x protein_groups) compatible with Isocline and Ventris."""
    import anndata as ad

    # Align indices: obs = runs, var = protein_groups
    runs = list(prot_log2.columns)
    prots = list(prot_log2.index)
    X_log2 = prot_log2.T.to_numpy(dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        X_raw = np.where(np.isfinite(X_log2), np.power(2.0, X_log2), 0.0).astype(np.float32)
    X_cnt = prot_counts.reindex(index=prots, columns=runs).fillna(0).T.to_numpy(dtype=np.int32)
    X_det = np.isfinite(X_log2).astype(np.uint8)
    # Map TMT channel columns (e.g. 'run__126' or single-run '126') back to their parent run metadata
    # strictly for recognized TMT channel labels so unknown run columns are never misattributed.
    _tmt_channel_names = frozenset({
        "126", "127N", "127C", "128N", "128C", "129N", "129C", "130N", "130C",
        "131", "131N", "131C", "132N", "132C", "133N", "133C", "134N", "134C", "135N",
    })
    if len(runs) > 0 and len(run_obs) > 0 and not all(r in run_obs.index for r in runs):
        src_runs: list[str] = []
        tmt_chs: list[str] = []
        mapped_any = False
        idx_set = set(run_obs.index.astype(str))
        single_rid = str(run_obs.index[0]) if len(run_obs) == 1 else None
        for r in runs:
            rs = str(r)
            if rs in idx_set:
                src_runs.append(rs)
                tmt_chs.append("")
            elif "__" in rs:
                base_r, ch_r = rs.rsplit("__", 1)
                if base_r in idx_set and ch_r in _tmt_channel_names:
                    src_runs.append(base_r)
                    tmt_chs.append(ch_r)
                    mapped_any = True
                else:
                    src_runs.append(rs)
                    tmt_chs.append("")
            elif single_rid is not None and rs in _tmt_channel_names:
                src_runs.append(single_rid)
                tmt_chs.append(rs)
                mapped_any = True
            else:
                src_runs.append(rs)
                tmt_chs.append("")
        if mapped_any:
            obs = run_obs.reindex(src_runs).copy()
            obs.index = pd.Index([str(r) for r in runs], name=run_obs.index.name or "run_id")
            obs["source_run_id"] = src_runs
            obs["tmt_channel"] = tmt_chs
        else:
            obs = run_obs.reindex(runs).copy()
            obs.index = obs.index.astype(str)
    else:
        obs = run_obs.reindex(runs).copy()
        obs.index = obs.index.astype(str)
    var = prot_var.reindex(prots).copy()
    var.index = var.index.astype(str)

    # Sanitize object columns containing NaN + bool (or NaN + str) so AnnData.write_h5ad never fails.
    for _df in (obs, var):
        for _col in list(_df.columns):
            _s = _df[_col]
            if _s.dtype == object:
                _non_null = [v for v in _s.tolist() if v is not None and not (isinstance(v, float) and np.isnan(v))]
                if _non_null and all(isinstance(v, (bool, np.bool_)) for v in _non_null):
                    _df[_col] = pd.array(
                        [pd.NA if (v is None or (isinstance(v, float) and np.isnan(v))) else bool(v) for v in _s.tolist()],
                        dtype="boolean",
                    )
                elif any(v is None or (isinstance(v, float) and np.isnan(v)) for v in _s.tolist()):
                    _df[_col] = _s.fillna("").astype(str)
    adata = ad.AnnData(
        X=X_log2,
        obs=obs,
        var=var,
        layers={
            "raw_intensity": X_raw,
            "precursor_count": X_cnt,
            "is_detected": X_det,
        },
    )
    return adata


def _summary_stats_1d(arr: np.ndarray) -> dict[str, float | int | None]:
    if arr.size == 0:
        return {"min": None, "median": None, "mean": None, "max": None}
    return {
        "min": int(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": int(np.max(arr)),
    }


def pbx_qc_summary(
    source: pd.DataFrame | np.ndarray | str | os.PathLike[str] | PbxReader | Any,
    *,
    require_proteomics: bool = True,
) -> dict[str, Any]:
    """Compute proteomics matrix QC summary from a ``.pbx`` file/URL or log2 ``DataFrame``.

    Missing entries are strictly counted as ``NaN`` (not measured), never as zeros.
    Returns a plain JSON-serializable dictionary.
    """
    prot_df, pbx = _coerce_log2_dataframe(source, require_proteomics=require_proteomics)
    M = prot_df.to_numpy(dtype=np.float64, copy=False)
    n_proteins, n_samples = int(M.shape[0]), int(M.shape[1])
    obs = np.isfinite(M)
    n_observed = int(obs.sum())
    total_entries = n_proteins * n_samples
    n_missing = int(total_entries - n_observed)
    completeness = float(n_observed / total_entries) if total_entries > 0 else 0.0

    prot_per_sample = obs.sum(axis=0)
    samp_per_prot = obs.sum(axis=1)
    fin_vals = M[obs]
    if fin_vals.size > 0:
        qs = np.quantile(fin_vals, [0.05, 0.25, 0.50, 0.75, 0.95])
        quantiles: dict[str, float | None] = {
            "p05": float(qs[0]),
            "p25": float(qs[1]),
            "p50": float(qs[2]),
            "p75": float(qs[3]),
            "p95": float(qs[4]),
        }
    else:
        quantiles = {"p05": None, "p25": None, "p50": None, "p75": None, "p95": None}

    n_runs: int | None = None
    n_cell_types: int | None = None
    cell_type_counts: dict[str, int] = {}
    meta_out: dict[str, Any] = {}
    if pbx is not None:
        meta_out = dict(pbx.meta)
        if "run" in pbx.obs.columns:
            n_runs = int(pbx.obs["run"].nunique(dropna=True))
        if "cell_type" in pbx.obs.columns:
            vc = pbx.obs["cell_type"].astype(str).value_counts()
            n_cell_types = int(len(vc))
            cell_type_counts = {str(k): int(v) for k, v in vc.items()}

    return {
        "n_proteins": n_proteins,
        "n_samples": n_samples,
        "n_observed": n_observed,
        "n_missing": n_missing,
        "completeness": completeness,
        "missing_fraction": float(1.0 - completeness),
        "proteins_per_sample": _summary_stats_1d(prot_per_sample),
        "samples_per_protein": _summary_stats_1d(samp_per_prot),
        "intensity_quantiles_log2": quantiles,
        "n_runs": n_runs,
        "n_cell_types": n_cell_types,
        "cell_type_counts": cell_type_counts,
        "meta": meta_out,
    }


def _solve_trigamma_inverse(target: float) -> float:
    """Solve ``polygamma(1, y) == target`` for ``y > 0`` via bracketed Newton's method."""
    from scipy import special
    if not math.isfinite(target) or target <= 0.0:
        return math.inf
    if target > 1e7:
        return 1.0 / math.sqrt(target)
    if target < 1e-7:
        return 1.0 / target
    y = 0.5 + 1.0 / target if target < 1.0 else 1.0 / math.sqrt(target)
    for _ in range(30):
        g = float(special.polygamma(1, y)) - target
        if abs(g) <= 1e-12 * max(1.0, target):
            break
        dg = float(special.polygamma(2, y))
        if dg == 0.0 or not math.isfinite(dg):
            break
        # Newton step in log(y) keeps y strictly positive and monotone-convergent
        step = g / (y * dg)
        log_y = math.log(y) - max(-5.0, min(5.0, step))
        y_new = math.exp(log_y)
        if abs(y_new - y) <= 1e-12 * max(1.0, y):
            y = y_new
            break
        y = y_new
    return y


def _fit_f_dist_smyth(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """Smyth (2004) empirical-Bayes moment estimator for scaled inverse-chi-square variance prior."""
    from scipy import special
    valid = np.isfinite(s2) & (s2 > 0.0) & np.isfinite(df) & (df >= 1.0)
    s2_v = s2[valid]
    df_v = df[valid]
    if s2_v.size < 3:
        s0_2 = float(np.median(s2_v)) if s2_v.size > 0 else 1.0
        return 0.0, s0_2
    half_df = 0.5 * df_v
    e = np.log(s2_v) - special.digamma(half_df) + np.log(half_df)
    emean = float(np.mean(e))
    evar = float(np.var(e, ddof=1) - np.mean(special.polygamma(1, half_df)))
    if evar <= 0.0:
        return math.inf, float(math.exp(emean))
    y = _solve_trigamma_inverse(evar)
    d0 = 2.0 * y
    s0_2 = float(math.exp(emean + float(special.digamma(y)) - math.log(y)))
    return d0, s0_2


def _bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg step-up FDR q-values over finite p-values (NaN preserved)."""
    q = np.full(pvals.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(pvals)
    m = int(fin.sum())
    if m == 0:
        return q
    idx = np.flatnonzero(fin)
    pv = np.clip(pvals[idx], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj = ranked * (float(m) / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    q[idx[order]] = adj
    return q


def pbx_differential_abundance(
    source: pd.DataFrame | np.ndarray | str | os.PathLike[str] | PbxReader | Any,
    group_col: str = "cell_type",
    *,
    group_a: str | None = None,
    group_b: str | None = None,
    groups: Sequence[Any] | pd.Series | np.ndarray | None = None,
    normalize: bool = True,
    runs: Sequence[Any] | np.ndarray | pd.Series | None = None,
    within_run: bool = False,
    donor_col: str | None = None,
    donors: Sequence[Any] | np.ndarray | pd.Series | None = None,
    require_proteomics: bool = True,
) -> pd.DataFrame:
    """Empirical-Bayes moderated two-group differential abundance on ``.pbx`` or log2 ``DataFrame``.

    Strictly treats absent entries as ``NaN`` (never imputes zeros). Estimates proteome-wide
    empirical-Bayes prior variance ``(d0, s0^2)`` analytically via Smyth (2004) digamma/trigamma
    moment matching, applies EB-moderated Welch-Satterthwaite two-sample t-tests (or exact
    run-stratified additive OLS contrasts when ``within_run=True``), and computes Benjamini-Hochberg
    FDR ``q_value`` across tested proteins.
    """
    prot_df, pbx = _coerce_log2_dataframe(source, require_proteomics=require_proteomics)
    n_proteins, n_samples = prot_df.shape

    if groups is not None:
        labels = np.asarray(list(groups), dtype=object)
        if labels.size != n_samples:
            raise ValueError(f"groups length ({labels.size}) != number of samples ({n_samples})")
    elif pbx is not None:
        if group_col not in pbx.obs.columns:
            avail = sorted(str(c) for c in pbx.obs.columns)
            raise ValueError(f"Column {group_col!r} not found in .pbx obs (available: {avail})")
        labels = pbx.obs[group_col].astype(str).to_numpy(dtype=object)
    else:
        raise ValueError("Pass `groups` aligned to DataFrame columns, or pass a .pbx source with `group_col`")

    valid_lbl = np.array([v is not None and not (isinstance(v, float) and math.isnan(v)) for v in labels], dtype=bool)
    lbl_str = np.where(valid_lbl, np.array([str(v) for v in labels], dtype=object), "")
    unique_groups, counts = np.unique(lbl_str[valid_lbl], return_counts=True)
    if unique_groups.size < 2:
        raise ValueError(f"Need at least 2 distinct groups for differential abundance, found {unique_groups.tolist()}")

    # Deterministic selection: largest groups first, tie-broken lexicographically
    order_g = sorted(range(unique_groups.size), key=lambda i: (-int(counts[i]), str(unique_groups[i])))
    ordered_names = [str(unique_groups[i]) for i in order_g]
    ga = str(group_a) if group_a is not None else ordered_names[0]
    if group_b is not None:
        gb = str(group_b)
    else:
        gb = next((g for g in ordered_names if g != ga), None)
        if gb is None:
            raise ValueError(f"Could not pick a second group distinct from {ga!r}")
    if ga == gb:
        raise ValueError(f"group_a and group_b must be distinct, both are {ga!r}")
    if ga not in set(ordered_names) or gb not in set(ordered_names):
        raise ValueError(f"Requested groups ({ga!r}, {gb!r}) not found in available groups {ordered_names}")

    work_df = delayed_normalize_runs(prot_df, require_proteomics=require_proteomics)[0] if normalize else prot_df
    M = work_df.to_numpy(dtype=np.float64, copy=False)
    mask_a = valid_lbl & (lbl_str == ga)
    mask_b = valid_lbl & (lbl_str == gb)

    gene_names = (
        pbx.var["gene_name"].reindex(work_df.index).astype(str).to_numpy(dtype=object)
        if (pbx is not None and "gene_name" in pbx.var.columns)
        else work_df.index.astype(str).to_numpy(dtype=object)
    )

    n_a_arr = np.zeros(n_proteins, dtype=np.int32)
    n_b_arr = np.zeros(n_proteins, dtype=np.int32)
    mean_a = np.full(n_proteins, np.nan, dtype=np.float64)
    mean_b = np.full(n_proteins, np.nan, dtype=np.float64)
    log2_fc = np.full(n_proteins, np.nan, dtype=np.float64)
    t_stat = np.full(n_proteins, np.nan, dtype=np.float64)
    df_out = np.full(n_proteins, np.nan, dtype=np.float64)
    p_vals = np.full(n_proteins, np.nan, dtype=np.float64)

    from scipy import stats
    run_vals: np.ndarray | None = None
    if within_run:
        if runs is not None:
            run_arr = np.asarray(list(runs), dtype=object)
            if run_arr.shape[0] != n_samples:
                raise ValueError(f"runs length {run_arr.shape[0]} != n_samples {n_samples}")
            run_vals = np.asarray([str(x) for x in run_arr], dtype=object)
        elif pbx is not None and "run" in pbx.obs.columns:
            run_vals = pbx.obs["run"].astype(str).to_numpy(dtype=object)
        else:
            raise ValueError(
                "within_run=True requires run labels via `runs=` or a .pbx file containing `cell/run`"
            )

    # Optional per-donor pseudobulk aggregation (prevents cell-level pseudoreplication in multi-donor SCP cohorts)
    if donor_col is not None or donors is not None:
        if donors is not None:
            donor_arr = np.asarray(list(donors), dtype=object)
            if donor_arr.shape[0] != n_samples:
                raise ValueError(f"donors length ({donor_arr.shape[0]}) != number of samples ({n_samples})")
        else:
            if pbx is None or donor_col not in pbx.obs.columns:
                avail = sorted(str(c) for c in pbx.obs.columns) if pbx is not None else []
                raise ValueError(f"donor_col {donor_col!r} not found in .pbx obs (available: {avail})")
            donor_arr = pbx.obs[donor_col].to_numpy(dtype=object)
        by_dg: dict[tuple[str, str], list[int]] = {}
        donor_runs: dict[str, set[str]] = {}
        all_donors_set: set[str] = set()
        for ci in np.flatnonzero(mask_a | mask_b).tolist():
            dv = donor_arr[ci]
            if dv is None or (isinstance(dv, float) and math.isnan(dv)) or pd.isna(dv):
                continue
            ds = str(dv)
            gs = str(lbl_str[ci])
            all_donors_set.add(ds)
            by_dg.setdefault((ds, gs), []).append(ci)
            if run_vals is not None:
                donor_runs.setdefault(ds, set()).add(str(run_vals[ci]))
        shared_donors = sorted(d for d in all_donors_set if (d, ga) in by_dg and (d, gb) in by_dg)
        unshared_donors = sorted(d for d in all_donors_set if d not in set(shared_donors))
        paired_donor_mode = False
        if shared_donors and unshared_donors:
            raise ValueError(
                f"Mixed paired and unpaired donor design between {ga!r} and {gb!r}: "
                f"{len(shared_donors)} donor(s) span multiple conditions ({shared_donors[:3]}) while "
                f"{len(unshared_donors)} donor(s) appear in only one condition ({unshared_donors[:3]}). "
                "All donors in the contrast must appear in both conditions (paired) or each be nested within a single condition (unpaired)."
            )
        elif len(shared_donors) == 1:
            raise ValueError(
                f"Donor {shared_donors[0]!r} spans multiple conditions ({ga!r} vs {gb!r}) with only 1 paired donor; "
                "need >= 2 paired donors for a within-donor contrast."
            )
        elif len(shared_donors) >= 2:
            # Strict within-donor paired contrast (all donors present in both A and B; cross-run paired donors allowed):
            # per-(donor, group) nanmean pseudobulk -> paired differences d_i = x_{i,A} - x_{i,B} ->
            # Smyth (2004) EB-moderated paired 1-sample t-test.
            paired_donor_mode = True
            n_pd = len(shared_donors)
            pb_A = np.full((n_proteins, n_pd), np.nan, dtype=np.float64)
            pb_B = np.full((n_proteins, n_pd), np.nan, dtype=np.float64)
            for j, ds in enumerate(shared_donors):
                for dst, grp_k in ((pb_A, ga), (pb_B, gb)):
                    sub_m = M[:, by_dg[(ds, grp_k)]]
                    fin_j = np.isfinite(sub_m)
                    cnt_j = fin_j.sum(axis=1)
                    sum_j = np.where(fin_j, sub_m, 0.0).sum(axis=1)
                    np.divide(sum_j, cnt_j, out=dst[:, j], where=cnt_j > 0)
            D_pair = pb_A - pb_B
            fin_d = np.isfinite(D_pair)
            n_pair = fin_d.sum(axis=1)
            n_a_arr = n_pair.astype(np.int32)
            n_b_arr = n_pair.astype(np.int32)
            # Compute mean_a and mean_b strictly over the exact paired finite subset fin_d so mean_a - mean_b == log2_fc identically
            np.divide(np.where(fin_d, pb_A, 0.0).sum(axis=1), n_pair, out=mean_a, where=n_pair > 0)
            np.divide(np.where(fin_d, pb_B, 0.0).sum(axis=1), n_pair, out=mean_b, where=n_pair > 0)
            tested = n_pair >= 2
            sum_d = np.where(fin_d, D_pair, 0.0).sum(axis=1)
            np.divide(sum_d, n_pair, out=log2_fc, where=tested)
            md_col = np.where(tested, log2_fc, 0.0)[:, None]
            ss_d = np.where(fin_d, (D_pair - md_col) ** 2, 0.0).sum(axis=1)
            df_d = (n_pair - 1).astype(np.float64)
            s2_d = np.full(n_proteins, np.nan, dtype=np.float64)
            np.divide(ss_d, df_d, out=s2_d, where=tested)
            d0, s0_2 = _fit_f_dist_smyth(s2_d[tested], df_d[tested])
            if math.isinf(d0):
                s2_post = np.where(tested, s0_2, np.nan)
                df_tot = np.where(tested, math.inf, np.nan)
            else:
                s2_post = np.where(tested, (d0 * s0_2 + df_d * s2_d) / (d0 + df_d), np.nan)
                df_tot = np.where(tested, df_d + d0, np.nan)
            se_d = np.where(tested & (s2_post > 0.0), np.sqrt(s2_post / np.maximum(n_pair, 1)), np.nan)
            ok_t = tested & np.isfinite(se_d) & (se_d > 0.0)
            t_stat[ok_t] = log2_fc[ok_t] / se_d[ok_t]
            df_out[ok_t] = df_tot[ok_t]
            if math.isinf(d0):
                p_vals[ok_t] = 2.0 * stats.norm.sf(np.abs(t_stat[ok_t]))
            else:
                p_vals[ok_t] = 2.0 * stats.t.sf(np.abs(t_stat[ok_t]), df=df_tot[ok_t])
        else:
            uniq_donors = sorted(all_donors_set)
            if run_vals is not None:
                for ds in uniq_donors:
                    rset = sorted(donor_runs.get(ds, ()))
                    if len(rset) > 1:
                        raise ValueError(
                            f"Donor {ds!r} spans multiple runs ({rset[0]!r} vs {rset[1]!r}) under within_run=True; "
                            "pass within_run=False for cross-run donor pseudobulk."
                        )
            pb_M = np.full((n_proteins, len(uniq_donors)), np.nan, dtype=np.float64)
            pb_grps_list: list[str] = []
            for j, ds in enumerate(uniq_donors):
                gs = ga if (ds, ga) in by_dg else gb
                pb_grps_list.append(gs)
                sub_m = M[:, by_dg[(ds, gs)]]
                fin_j = np.isfinite(sub_m)
                cnt_j = fin_j.sum(axis=1)
                sum_j = np.where(fin_j, sub_m, 0.0).sum(axis=1)
                np.divide(sum_j, cnt_j, out=pb_M[:, j], where=cnt_j > 0)
            M = pb_M
            pb_grps = np.asarray(pb_grps_list, dtype=object)
            mask_a = pb_grps == ga
            mask_b = pb_grps == gb
            if run_vals is not None:
                run_vals = np.asarray([next(iter(donor_runs[ds])) for ds in uniq_donors], dtype=object)
    else:
        paired_donor_mode = False

    if paired_donor_mode:
        pass
    elif within_run:
        assert run_vals is not None
        uniq_runs = np.unique(run_vals[mask_a | mask_b])
        W_sum = np.zeros(n_proteins, dtype=np.float64)
        wd_sum = np.zeros(n_proteins, dtype=np.float64)
        ss_within = np.zeros(n_proteins, dtype=np.float64)
        n_runs_eff = np.zeros(n_proteins, dtype=np.int32)
        run_na_list: list[np.ndarray] = []
        run_nb_list: list[np.ndarray] = []
        run_dr_list: list[np.ndarray] = []
        run_wr_list: list[np.ndarray] = []

        for rname in uniq_runs:
            ra = mask_a & (run_vals == rname)
            rb = mask_b & (run_vals == rname)
            if not (ra.any() and rb.any()):
                continue
            Ma = M[:, ra]
            Mb = M[:, rb]
            fa = np.isfinite(Ma)
            fb = np.isfinite(Mb)
            na_r = fa.sum(axis=1)
            nb_r = fb.sum(axis=1)
            both_r = (na_r >= 1) & (nb_r >= 1)
            if not both_r.any():
                continue
            sa = np.where(fa, Ma, 0.0).sum(axis=1)
            sb = np.where(fb, Mb, 0.0).sum(axis=1)
            ma_r = np.divide(sa, na_r, out=np.zeros(n_proteins, dtype=np.float64), where=both_r)
            mb_r = np.divide(sb, nb_r, out=np.zeros(n_proteins, dtype=np.float64), where=both_r)
            dr = np.where(both_r, ma_r - mb_r, 0.0)
            wr = np.divide(
                na_r.astype(np.float64) * nb_r.astype(np.float64),
                (na_r + nb_r).astype(np.float64),
                out=np.zeros(n_proteins, dtype=np.float64),
                where=both_r,
            )
            ss_a = np.where(fa, (Ma - ma_r[:, None]) ** 2, 0.0).sum(axis=1)
            ss_b = np.where(fb, (Mb - mb_r[:, None]) ** 2, 0.0).sum(axis=1)
            W_sum += wr
            wd_sum += wr * dr
            ss_within += np.where(both_r, ss_a + ss_b, 0.0)
            n_runs_eff += both_r.astype(np.int32)
            n_a_arr += np.where(both_r, na_r, 0).astype(np.int32)
            n_b_arr += np.where(both_r, nb_r, 0).astype(np.int32)
            run_na_list.append(na_r)
            run_nb_list.append(nb_r)
            run_dr_list.append(dr)
            run_wr_list.append(wr)

        # Compute overall raw group means on observed entries for reporting
        Ma_all = M[:, mask_a]
        Mb_all = M[:, mask_b]
        fa_all = np.isfinite(Ma_all)
        fb_all = np.isfinite(Mb_all)
        ca_all = fa_all.sum(axis=1)
        cb_all = fb_all.sum(axis=1)
        np.divide(np.where(fa_all, Ma_all, 0.0).sum(axis=1), ca_all, out=mean_a, where=ca_all > 0)
        np.divide(np.where(fb_all, Mb_all, 0.0).sum(axis=1), cb_all, out=mean_b, where=cb_all > 0)

        df_ols = (n_a_arr + n_b_arr - n_runs_eff - 1).astype(np.float64)
        tested = (W_sum > 0.0) & (df_ols >= 2.0)
        np.divide(wd_sum, W_sum, out=log2_fc, where=tested)

        ss_het = np.zeros(n_proteins, dtype=np.float64)
        for wr, dr in zip(run_wr_list, run_dr_list):
            ss_het += np.where(tested & (wr > 0.0), wr * (dr - log2_fc) ** 2, 0.0)
        s2_ols = np.full(n_proteins, np.nan, dtype=np.float64)
        np.divide(ss_within + ss_het, df_ols, out=s2_ols, where=tested)

        d0, s0_2 = _fit_f_dist_smyth(s2_ols[tested], df_ols[tested])
        if math.isinf(d0):
            s2_post = np.where(tested, s0_2, np.nan)
            df_tot = np.where(tested, math.inf, np.nan)
        else:
            s2_post = np.where(tested, (d0 * s0_2 + df_ols * s2_ols) / (d0 + df_ols), np.nan)
            df_tot = np.where(tested, df_ols + d0, np.nan)

        se = np.where(tested & (s2_post > 0.0), np.sqrt(s2_post / np.where(tested, W_sum, 1.0)), np.nan)
        ok_t = tested & np.isfinite(se) & (se > 0.0)
        t_stat[ok_t] = log2_fc[ok_t] / se[ok_t]
        df_out[ok_t] = df_tot[ok_t]
        if math.isinf(d0):
            p_vals[ok_t] = 2.0 * stats.norm.sf(np.abs(t_stat[ok_t]))
        else:
            p_vals[ok_t] = 2.0 * stats.t.sf(np.abs(t_stat[ok_t]), df=df_tot[ok_t])
    else:
        Ma = M[:, mask_a]
        Mb = M[:, mask_b]
        fa = np.isfinite(Ma)
        fb = np.isfinite(Mb)
        na = fa.sum(axis=1)
        nb = fb.sum(axis=1)
        n_a_arr = na.astype(np.int32)
        n_b_arr = nb.astype(np.int32)

        sa = np.where(fa, Ma, 0.0).sum(axis=1)
        sb = np.where(fb, Mb, 0.0).sum(axis=1)
        np.divide(sa, na, out=mean_a, where=na > 0)
        np.divide(sb, nb, out=mean_b, where=nb > 0)

        tested = (na >= 2) & (nb >= 2)
        log2_fc[tested] = mean_a[tested] - mean_b[tested]

        # Vectorized within-group sample variances strictly on observed entries
        ma_col = np.where(na > 0, mean_a, 0.0)[:, None]
        mb_col = np.where(nb > 0, mean_b, 0.0)[:, None]
        ss_a = np.where(fa, (Ma - ma_col) ** 2, 0.0).sum(axis=1)
        ss_b = np.where(fb, (Mb - mb_col) ** 2, 0.0).sum(axis=1)
        df_a = (na - 1).astype(np.float64)
        df_b = (nb - 1).astype(np.float64)

        va = np.full(n_proteins, np.nan, dtype=np.float64)
        vb = np.full(n_proteins, np.nan, dtype=np.float64)
        np.divide(ss_a, df_a, out=va, where=tested)
        np.divide(ss_b, df_b, out=vb, where=tested)

        # Fit independent Smyth (2004) empirical-Bayes priors per arm so a larger low-variance
        # group never over-shrinks a smaller high-variance group, preserving exact role-swap
        # antisymmetry (A/B == -B/A) and nominal Welch-Satterthwaite calibration.
        d0_a, s0_a2 = _fit_f_dist_smyth(va[tested], df_a[tested])
        d0_b, s0_b2 = _fit_f_dist_smyth(vb[tested], df_b[tested])
        if math.isinf(d0_a):
            va_post = np.where(tested, s0_a2, np.nan)
            df_a_post = np.where(tested, math.inf, np.nan)
        else:
            df_a_post = df_a + d0_a
            va_post = np.where(tested, (d0_a * s0_a2 + df_a * va) / df_a_post, np.nan)
        if math.isinf(d0_b):
            vb_post = np.where(tested, s0_b2, np.nan)
            df_b_post = np.where(tested, math.inf, np.nan)
        else:
            df_b_post = df_b + d0_b
            vb_post = np.where(tested, (d0_b * s0_b2 + df_b * vb) / df_b_post, np.nan)

        se_a2 = np.where(tested, va_post / np.maximum(na, 1), np.nan)
        se_b2 = np.where(tested, vb_post / np.maximum(nb, 1), np.nan)
        se2 = se_a2 + se_b2
        both_inf = math.isinf(d0_a) and math.isinf(d0_b)
        if both_inf:
            df_eff = np.where(tested, math.inf, np.nan)
        else:
            term_a = (
                np.zeros(n_proteins, dtype=np.float64)
                if math.isinf(d0_a)
                else (se_a2 ** 2) / np.where(tested, df_a_post, 1.0)
            )
            term_b = (
                np.zeros(n_proteins, dtype=np.float64)
                if math.isinf(d0_b)
                else (se_b2 ** 2) / np.where(tested, df_b_post, 1.0)
            )
            denom_w = term_a + term_b
            df_eff = np.full(n_proteins, np.nan, dtype=np.float64)
            np.divide(se2 ** 2, denom_w, out=df_eff, where=tested & (denom_w > 0.0))
            df_eff[tested & (denom_w == 0.0) & np.isfinite(se2) & (se2 > 0.0)] = math.inf

        se = np.where(tested & np.isfinite(se2) & (se2 > 0.0), np.sqrt(se2), np.nan)
        ok_t = tested & np.isfinite(se) & (se > 0.0)
        t_stat[ok_t] = log2_fc[ok_t] / se[ok_t]
        df_out[ok_t] = df_eff[ok_t]
        if both_inf:
            p_vals[ok_t] = 2.0 * stats.norm.sf(np.abs(t_stat[ok_t]))
        else:
            p_vals[ok_t] = 2.0 * stats.t.sf(np.abs(t_stat[ok_t]), df=df_eff[ok_t])

    q_vals = _bh_qvalues(p_vals)
    res_df = pd.DataFrame(
        {
            "gene_name": gene_names,
            "group_a": ga,
            "group_b": gb,
            "n_a": n_a_arr,
            "n_b": n_b_arr,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "log2_fc": log2_fc,
            "t_stat": t_stat,
            "df": df_out,
            "p_value": p_vals,
            "q_value": q_vals,
        },
        index=work_df.index.copy(),
    )
    res_df.index.name = "protein_group"
    res_df = res_df.sort_values(
        by=["q_value", "p_value"],
        ascending=[True, True],
        na_position="last",
        kind="mergesort",
    )
    return res_df
