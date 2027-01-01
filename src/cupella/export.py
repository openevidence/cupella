"""Downstream proteomics exporters: DIA-NN 2.0, MSstats CSV, and HUPO-PSI mzIdentML 1.2."""

from __future__ import annotations

import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

SUPPORTED_EXPORTS = frozenset({"diann", "msstats", "mzid"})

DIANN_REPORT_COLUMNS = [
    "File.Name",
    "Run",
    "Protein.Group",
    "Protein.Ids",
    "Protein.Names",
    "Genes",
    "First.Protein.Description",
    "Proteotypic",
    "Stripped.Sequence",
    "Modified.Sequence",
    "Precursor.Id",
    "Precursor.Charge",
    "Q.Value",
    "Global.Q.Value",
    "Protein.Q.Value",
    "PG.Q.Value",
    "Global.PG.Q.Value",
    "PG.MaxLFQ",
    "Precursor.Quantity",
    "Precursor.Normalised",
    "RT",
    "IM",
    "Lib.Q.Value",
    "PEP",
    "PTM.Q.Value",
    "PTM.Site.Confidence",
]

MSSTATS_COLUMNS = [
    "ProteinName",
    "PeptideSequence",
    "PrecursorCharge",
    "FragmentIon",
    "ProductCharge",
    "IsotopeLabelType",
    "Condition",
    "BioReplicate",
    "Run",
    "Intensity",
]


def _atomic_write_text(path: Path, text: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_df(path: Path, df: pd.DataFrame, *, sep: str = "\t") -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            df.to_csv(f, sep=sep, index=False, na_rep="")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> bool:
    """Write report.parquet when pyarrow is available; return True if written."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def parse_export_formats(export: str | Sequence[str] | None) -> list[str]:
    """Normalize comma-separated or list export specification into canonical unique format names."""
    if export is None:
        return []
    raw_items: list[str] = []
    if isinstance(export, str):
        raw_items.extend(export.split(","))
    else:
        for item in export:
            raw_items.extend(str(item).split(","))
    out: list[str] = []
    seen: set[str] = set()
    aliases = {"diann2": "diann", "dia-nn": "diann", "mzidentml": "mzid"}
    for tok in raw_items:
        k = tok.strip().lower()
        if not k:
            continue
        k = aliases.get(k, k)
        if k not in SUPPORTED_EXPORTS:
            raise ValueError(f"Unsupported export format {tok!r} (expected one of {sorted(SUPPORTED_EXPORTS)})")
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _target_psms(result: Any, max_q: float | None = None) -> pd.DataFrame:
    psms = result.psms
    if psms is None or psms.empty:
        return pd.DataFrame()
    df = psms
    if "is_target" in df.columns:
        df = df[df["is_target"].astype(bool)]
    fdr_lim = float(max_q) if max_q is not None else float(result.diagnostics.get("fdr_target", 0.01))
    q_col = "precursor_q" if (result.mode == "dia" and "precursor_q" in df.columns) else "spectrum_q"
    if q_col in df.columns and fdr_lim < 1.0:
        qv = pd.to_numeric(df[q_col], errors="coerce")
        keep = qv <= fdr_lim
        if result.mode == "dia" and "run_precursor_q" in df.columns:
            keep &= pd.to_numeric(df["run_precursor_q"], errors="coerce") <= fdr_lim
        df = df[keep]
    return df.reset_index(drop=True)


def _protein_meta_fields(
    pg: str,
    gene_map: dict[str, str] | None = None,
    desc_map: dict[str, str] | None = None,
) -> tuple[str, str, str, str]:
    """Derive DIA-NN Protein.Ids, Protein.Names, Genes (from canonical FASTA GN= or explicit library Genes), and First.Protein.Description."""
    ids = str(pg)
    first = ids.split(";")[0] if ids else ""
    parts = first.split("|")
    if len(parts) >= 3:
        acc = parts[1]
        entry_name = parts[2]
    else:
        acc = first
        entry_name = first
    gm = gene_map or {}
    dm = desc_map or {}
    gene = gm.get(ids) or gm.get(first) or gm.get(acc) or ""
    desc = dm.get(ids) or dm.get(first) or dm.get(acc) or acc
    return ids, entry_name, gene, desc


def _resolve_protein_meta_maps(result: Any, df: pd.DataFrame) -> tuple[dict[str, str] | None, dict[str, str] | None]:
    """Return (gene_map, desc_map): canonical FASTA GN= when FASTA metadata is present; explicit library Genes when absent."""
    diag = result.diagnostics if isinstance(getattr(result, "diagnostics", None), dict) else {}
    priv_gm = getattr(result, "_protein_genes", None)
    priv_dm = getattr(result, "_protein_descriptions", None)
    has_fasta_meta = ("fasta" in diag) or isinstance(priv_gm, dict) or ("protein_genes" in diag)
    gene_map: dict[str, str] | None = (
        priv_gm if isinstance(priv_gm, dict)
        else (diag.get("protein_genes") if isinstance(diag.get("protein_genes"), dict) else None)
    )
    desc_map: dict[str, str] | None = (
        priv_dm if isinstance(priv_dm, dict)
        else (diag.get("protein_descriptions") if isinstance(diag.get("protein_descriptions"), dict) else None)
    )
    if not has_fasta_meta:
        lib_obj = getattr(result, "own_library", None)
        lib_gm = getattr(lib_obj, "protein_genes", None) if lib_obj is not None else None
        if isinstance(lib_gm, dict) and lib_gm:
            gene_map = lib_gm
        elif not df.empty:
            g_col = "Genes" if "Genes" in df.columns else ("genes" if "genes" in df.columns else None)
            p_col = "protein_group" if "protein_group" in df.columns else ("proteins" if "proteins" in df.columns else None)
            if g_col is not None and p_col is not None:
                inferred: dict[str, str] = {}
                for pv, gv in zip(df[p_col].tolist(), df[g_col].tolist()):
                    if pd.notna(pv) and pd.notna(gv):
                        ps = str(pv).strip()
                        gs = str(gv).strip()
                        if ps and gs and gs.lower() not in ("nan", "none"):
                            inferred.setdefault(ps, gs)
                            first = ps.split(";")[0]
                            inferred.setdefault(first, gs)
                            pp = first.split("|")
                            if len(pp) >= 3 and pp[1]:
                                inferred.setdefault(pp[1], gs)
                if inferred:
                    gene_map = inferred
    return gene_map, desc_map


def _collapse_and_quantify_rows(result: Any, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """For DDA export_diann/export_msstats, collapse duplicate (Run, Precursor.Id) rows and join exact MS1 precursor amounts."""
    if df.empty:
        return df, np.zeros(0, dtype=np.float64)
    raw_qty = _compute_row_precursor_qty(df)
    is_dda = (getattr(result, "mode", "") != "dia")
    if not is_dda:
        return df, raw_qty

    prec_df = getattr(result, "precursors", None)
    amt_by_mod: dict[tuple[str, str, int], float] = {}
    amt_by_seq: dict[tuple[str, str, int], float] = {}
    has_prec_mod = bool(prec_df is not None and not prec_df.empty and "mod_sequence" in prec_df.columns)
    if prec_df is not None and not prec_df.empty and "amount" in prec_df.columns:
        for _, prow in prec_df.iterrows():
            val = float(prow["amount"]) if pd.notna(prow["amount"]) else 0.0
            if not (np.isfinite(val) and val > 0.0):
                continue
            rid = str(prow["run_id"]) if "run_id" in prec_df.columns else "run_0"
            z_p = int(prow["charge"]) if "charge" in prec_df.columns and pd.notna(prow["charge"]) else 2
            sq = str(prow["sequence"]) if "sequence" in prec_df.columns else ""
            if has_prec_mod:
                ms = str(prow["mod_sequence"])
                k_m = (rid, ms, z_p)
                if val > amt_by_mod.get(k_m, 0.0):
                    amt_by_mod[k_m] = val
            else:
                k_s = (rid, sq, z_p)
                if val > amt_by_seq.get(k_s, 0.0):
                    amt_by_seq[k_s] = val

    n = len(df)
    runs = df["run_id"].astype(str).tolist() if "run_id" in df.columns else ["run_0"] * n
    seqs = df["sequence"].astype(str).tolist() if "sequence" in df.columns else [""] * n
    mseqs = df["mod_sequence"].astype(str).tolist() if "mod_sequence" in df.columns else seqs
    charges = pd.to_numeric(df["charge"], errors="coerce").fillna(2).astype(int).tolist() if "charge" in df.columns else [2] * n
    pa_col = (
        pd.to_numeric(df["precursor_amount"], errors="coerce").to_numpy(dtype=np.float64)
        if "precursor_amount" in df.columns
        else np.zeros(n, dtype=np.float64)
    )
    use_mod_key = bool(has_prec_mod and "mod_sequence" in df.columns)
    qty = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if use_mod_key:
            # Strict (run, mod_sequence, charge) join: never fall back to unmodified amt_by_seq!
            v = amt_by_mod.get((runs[i], mseqs[i], charges[i]), 0.0)
        else:
            v = amt_by_seq.get((runs[i], seqs[i], charges[i]), 0.0)
        if not (v > 0.0) and np.isfinite(pa_col[i]) and pa_col[i] > 0.0:
            v = float(pa_col[i])
        if not (v > 0.0) and np.isfinite(raw_qty[i]) and raw_qty[i] > 0.0:
            v = float(raw_qty[i])
        if np.isfinite(v) and v > 0.0:
            qty[i] = v

    scores = pd.to_numeric(df["score"], errors="coerce").fillna(-1e18).to_numpy(dtype=np.float64) if "score" in df.columns else np.zeros(n)
    qvals = pd.to_numeric(df["spectrum_q"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64) if "spectrum_q" in df.columns else np.zeros(n)
    best_idx: dict[tuple[str, str], int] = {}
    for i in range(n):
        key = (runs[i], f"{mseqs[i]}{charges[i]}")
        prev = best_idx.get(key)
        if prev is None:
            best_idx[key] = i
        else:
            has_i = bool(np.isfinite(qty[i]) and qty[i] > 0.0)
            has_p = bool(np.isfinite(qty[prev]) and qty[prev] > 0.0)
            if (has_i, scores[i], -qvals[i]) > (has_p, scores[prev], -qvals[prev]):
                best_idx[key] = i
    keep = sorted(best_idx.values())
    return df.iloc[keep].reset_index(drop=True), qty[keep]


def _linear_from_log2(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    if fin.any():
        with np.errstate(over="ignore", under="ignore"):
            out[fin] = np.exp2(np.clip(arr[fin], -1000.0, 1000.0))
    return out


def _compute_row_precursor_qty(df: pd.DataFrame) -> np.ndarray:
    fa_cols = [f"fa_{i}" for i in range(6) if f"fa_{i}" in df.columns]
    if fa_cols:
        mat = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in fa_cols])
        pos = np.where(np.isfinite(mat) & (mat > 0.0), mat, 0.0)
        return pos.sum(axis=1)
    for cand in ("xic_area", "ms1_area", "amount"):
        if cand in df.columns:
            v = pd.to_numeric(df[cand], errors="coerce").to_numpy(dtype=np.float64)
            return np.where(np.isfinite(v) & (v > 0.0), v, 0.0)
    return np.zeros(len(df), dtype=np.float64)


def _result_fixed_mod_spec(result: Any) -> tuple[bool, list[tuple[str, float]]]:
    """Return (fixed_carbamidomethyl, static_modifications) for export annotation."""
    diag = result.diagnostics if isinstance(getattr(result, "diagnostics", None), dict) else {}
    fixed_carbam = bool(diag.get("fixed_carbamidomethyl", True))
    static_raw = diag.get("static_modifications") or []
    static_mods: list[tuple[str, float]] = []
    if isinstance(static_raw, (list, tuple)):
        for item in static_raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                try:
                    mv = float(item[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(mv) and mv != 0.0:
                    static_mods.append((str(item[0]), mv))
    return fixed_carbam, static_mods


def _tag_for_static_mass(dm: float) -> str:
    if abs(dm - 57.021464) < 0.01:
        return "(UniMod:4)"
    if abs(dm - 229.162932) < 0.01:
        return "(UniMod:737)"
    if abs(dm - 304.207146) < 0.01:
        return "(UniMod:2016)"
    if abs(dm - 42.010565) < 0.01:
        return "(UniMod:1)"
    return f"({dm:+.6f})"


def _tag_mass_delta(tok: str) -> float | None:
    t = tok.strip()
    m_um = re.match(r"(?i)unimod:(\d+)$", t)
    if m_um:
        meta = _UNIMOD_META.get(m_um.group(1))
        return meta[0] if meta is not None else None
    low = t.lower()
    if low in _SHORT_MOD_META:
        return _SHORT_MOD_META[low][1]
    t_num = t[:-2].strip() if low.endswith("da") else t
    try:
        v = float(t_num)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _annotate_fixed_mods(
    mod_seq: str,
    *,
    fixed_carbam: bool = True,
    static_mods: Sequence[tuple[str, float]] | None = None,
) -> str:
    """Ensure fixed Cysteine Carbamidomethyl (UniMod:4) and any static/TMT mods are explicitly annotated."""
    s = str(mod_seq)
    if not s:
        return s
    sm_list = list(static_mods) if static_mods else []
    if not fixed_carbam and not sm_list:
        return s

    res_static: dict[str, list[float]] = {}
    nterm_static: list[float] = []
    cterm_static: list[float] = []
    if fixed_carbam:
        res_static.setdefault("C", []).append(57.021464)
    for tgt, dm in sm_list:
        tl = tgt.strip().lower()
        if tl in ("n-term", "nterm", "^"):
            nterm_static.append(float(dm))
        elif tl in ("c-term", "cterm", "$"):
            cterm_static.append(float(dm))
        else:
            for ch in tgt.upper():
                if ch.isalpha():
                    res_static.setdefault(ch, []).append(float(dm))

    # Parse leading N-term tags, then each (residue, trailing_tags)
    n = len(s)
    i = 0
    lead_tags: list[str] = []
    while i < n and s[i] in "([":
        close = ")" if s[i] == "(" else "]"
        j = s.find(close, i + 1)
        if j < 0:
            break
        lead_tags.append(s[i : j + 1])
        i = j + 1

    parts: list[str] = []
    lead_masses = [_tag_mass_delta(t[1:-1]) for t in lead_tags]
    for dm in nterm_static:
        if not any(lm is not None and abs(lm - dm) < 0.02 for lm in lead_masses):
            parts.append(_tag_for_static_mass(dm))
    parts.extend(lead_tags)

    while i < n:
        ch = s[i]
        if ch.isalpha():
            i += 1
            r_tags: list[str] = []
            while i < n and s[i] in "([":
                close = ")" if s[i] == "(" else "]"
                j = s.find(close, i + 1)
                if j < 0:
                    break
                r_tags.append(s[i : j + 1])
                i = j + 1
            parts.append(ch)
            want = res_static.get(ch.upper())
            if want:
                r_masses = [_tag_mass_delta(t[1:-1]) for t in r_tags]
                for dm in want:
                    if not any(rm is not None and abs(rm - dm) < 0.02 for rm in r_masses):
                        parts.append(_tag_for_static_mass(dm))
            parts.extend(r_tags)
        else:
            parts.append(ch)
            i += 1

    if cterm_static:
        tail_tags: list[str] = []
        for tok in reversed(parts):
            if len(tok) >= 2 and tok[0] in "([":
                tail_tags.append(tok)
            else:
                break
        tail_masses = [_tag_mass_delta(t[1:-1]) for t in tail_tags]
        for dm in cterm_static:
            if not any(tm is not None and abs(tm - dm) < 0.02 for tm in tail_masses):
                parts.append(_tag_for_static_mass(dm))
    return "".join(parts)


def _strip_carbam_tags(mod_seq: str) -> str:
    s = str(mod_seq).replace("_", "")
    s = re.sub(r"(?i)[\(\[](?:unimod:4|carbamidomethyl|cam|\+?57\.021\d*)[\)\]]", "", s)
    return s


def _count_phospho_mods(mod_seq: str) -> int:
    s = str(mod_seq)
    if "(" not in s and "[" not in s:
        return 0
    cnt = 0
    i = 0
    n = len(s)
    while i < n:
        if s[i] in "([":
            close = ")" if s[i] == "(" else "]"
            j = s.find(close, i + 1)
            if j < 0:
                break
            dm = _tag_mass_delta(s[i + 1 : j])
            if dm is not None and abs(dm - 79.966331) < 0.02:
                cnt += 1
            i = j + 1
        else:
            i += 1
    return cnt


def _join_ptm_sites(
    result: Any,
    df: pd.DataFrame,
    run_s: list[str],
    stripped: list[str],
    mod_seq_raw: list[str],
    charges: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Join localized site confidence & PTM FLR from result.ptm_sites onto report rows (NaN when unmodified/unlocalized)."""
    n = len(df)
    ptm_q = (
        pd.to_numeric(df["ptm_q"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        if "ptm_q" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    ptm_sc = (
        pd.to_numeric(df["site_prob"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        if "site_prob" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    ptm_df = getattr(result, "ptm_sites", None)
    if ptm_df is None or ptm_df.empty or n == 0:
        return ptm_q, ptm_sc

    sub = ptm_df
    if "is_target" in sub.columns:
        sub = sub[sub["is_target"].astype(bool)]
    if "is_pala_decoy" in sub.columns:
        sub = sub[~sub["is_pala_decoy"].astype(bool)]
    if sub.empty:
        return ptm_q, ptm_sc

    def _upd(d: dict[Any, tuple[float, float]], key: Any, qv: float, sc: float) -> None:
        prev = d.get(key)
        if prev is None:
            d[key] = (qv, sc)
        else:
            pq, ps = prev
            nq = qv if not math.isfinite(pq) else (min(pq, qv) if math.isfinite(qv) else pq)
            ns = sc if not math.isfinite(ps) else (max(ps, sc) if math.isfinite(sc) else ps)
            d[key] = (nq, ns)

    by_prec_idx: dict[tuple[str, int], tuple[float, float]] = {}
    by_mod_scan: dict[tuple[str, str, int, int], tuple[float, float]] = {}
    by_seq_scan: dict[tuple[str, str, int, int, int], tuple[float, float]] = {}
    by_mod: dict[tuple[str, str, int], tuple[float, float]] = {}
    by_seq: dict[tuple[str, str, int, int], tuple[float, float]] = {}

    p_cols = set(sub.columns)
    for _, prow in sub.iterrows():
        sc_v = float(prow["site_prob"]) if ("site_prob" in p_cols and pd.notna(prow["site_prob"])) else math.nan
        qv_v = math.nan
        if "global_flr" in p_cols and pd.notna(prow["global_flr"]):
            qv_v = float(prow["global_flr"])
        elif "lflr" in p_cols and pd.notna(prow["lflr"]):
            qv_v = float(prow["lflr"])
        if not (math.isfinite(sc_v) or math.isfinite(qv_v)):
            continue
        rid = str(prow["run_id"]) if ("run_id" in p_cols and pd.notna(prow["run_id"])) else "run_0"
        seq = str(prow["sequence"]) if ("sequence" in p_cols and pd.notna(prow["sequence"])) else ""
        z = int(prow["charge"]) if ("charge" in p_cols and pd.notna(prow["charge"])) else -1
        kp = int(prow["k_phospho"]) if ("k_phospho" in p_cols and pd.notna(prow["k_phospho"])) else 0
        if kp <= 0 and "localized_residues" in p_cols and pd.notna(prow["localized_residues"]):
            kp = max(1, len(str(prow["localized_residues"]).strip()))
        if kp <= 0:
            kp = 1
        if "prec_idx" in p_cols and pd.notna(prow["prec_idx"]):
            _upd(by_prec_idx, (rid, int(prow["prec_idx"])), qv_v, sc_v)
        has_ms = "mod_sequence" in p_cols and pd.notna(prow["mod_sequence"]) and str(prow["mod_sequence"]).strip() != ""
        ms_norm = _strip_carbam_tags(str(prow["mod_sequence"])) if has_ms else ""
        has_scan = "scan_num" in p_cols and pd.notna(prow["scan_num"])
        scan_v = int(prow["scan_num"]) if has_scan else -1
        if ms_norm and z >= 0:
            _upd(by_mod, (rid, ms_norm, z), qv_v, sc_v)
            if has_scan:
                _upd(by_mod_scan, (rid, ms_norm, z, scan_v), qv_v, sc_v)
        if seq and z >= 0:
            _upd(by_seq, (rid, seq, z, kp), qv_v, sc_v)
            if has_scan:
                _upd(by_seq_scan, (rid, seq, z, kp, scan_v), qv_v, sc_v)

    df_cols = set(df.columns)
    has_df_pidx = "prec_idx" in df_cols
    has_df_scan = "scan_num" in df_cols
    pidx_arr = pd.to_numeric(df["prec_idx"], errors="coerce").to_numpy() if has_df_pidx else None
    scan_arr = pd.to_numeric(df["scan_num"], errors="coerce").to_numpy() if has_df_scan else None

    for i in range(n):
        if math.isfinite(ptm_q[i]) and math.isfinite(ptm_sc[i]):
            continue
        rid = run_s[i]
        seq = stripped[i]
        ms_norm = _strip_carbam_tags(mod_seq_raw[i])
        z = charges[i]
        kp_i = _count_phospho_mods(mod_seq_raw[i])
        hit: tuple[float, float] | None = None
        if pidx_arr is not None and pd.notna(pidx_arr[i]):
            hit = by_prec_idx.get((rid, int(pidx_arr[i])))
        if hit is None and kp_i > 0:
            if scan_arr is not None and pd.notna(scan_arr[i]):
                sv = int(scan_arr[i])
                hit = by_mod_scan.get((rid, ms_norm, z, sv)) or by_seq_scan.get((rid, seq, z, kp_i, sv))
            if hit is None:
                hit = by_mod.get((rid, ms_norm, z)) or by_seq.get((rid, seq, z, kp_i))
        if hit is not None:
            if not math.isfinite(ptm_q[i]):
                ptm_q[i] = hit[0]
            if not math.isfinite(ptm_sc[i]):
                ptm_sc[i] = hit[1]
    return ptm_q, ptm_sc


def _annotate_pid_fixed_mods(
    pid: str,
    *,
    fixed_carbam: bool,
    static_mods: Sequence[tuple[str, float]] | None,
) -> str:
    if pid and pid[-1].isdigit():
        return _annotate_fixed_mods(pid[:-1], fixed_carbam=fixed_carbam, static_mods=static_mods) + pid[-1]
    return _annotate_fixed_mods(pid, fixed_carbam=fixed_carbam, static_mods=static_mods)


def export_diann(result: Any, output_dir: str | Path, *, max_q: float | None = None) -> dict[str, Path]:
    """Export DIA-NN 2.0-compatible report.tsv (and report.parquet if pyarrow installed), pg_matrix, and pr_matrix."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df_raw = _target_psms(result, max_q=max_q)
    df, collapsed_qty = _collapse_and_quantify_rows(result, df_raw)
    gene_map, desc_map = _resolve_protein_meta_maps(result, df)
    fixed_carbam, static_mods = _result_fixed_mod_spec(result)

    run_file_map: dict[str, str] = {}
    if result.run_metadata is not None and not result.run_metadata.empty and "file" in result.run_metadata.columns:
        for rid, row in result.run_metadata.iterrows():
            run_file_map[str(rid)] = str(row["file"])

    # Build PG.MaxLFQ lookup (linear scale) from result.protein_matrix
    pg_lin_lookup: dict[tuple[str, str], float] = {}
    pm = result.protein_matrix
    if pm is not None and not pm.empty:
        pm_lin = _linear_from_log2(pm.to_numpy(dtype=np.float64, copy=False))
        r_names = [str(c) for c in pm.columns]
        p_names = [str(idx) for idx in pm.index]
        for pi, pg in enumerate(p_names):
            for ri, rid in enumerate(r_names):
                val = float(pm_lin[pi, ri])
                if np.isfinite(val):
                    pg_lin_lookup[(pg, rid)] = val

    # Run normalization shifts (linear scale divisor 2**shift)
    shifts_diag = result.diagnostics.get("run_norm_shifts") or {}
    if not isinstance(shifts_diag, dict):
        shifts_diag = {}

    if df.empty:
        report = pd.DataFrame(columns=DIANN_REPORT_COLUMNS)
    else:
        n = len(df)
        run_s = df["run_id"].astype(str).tolist() if "run_id" in df.columns else ["run_0"] * n
        file_s = [run_file_map.get(r, r) for r in run_s]
        pg_s = (
            df["protein_group"].astype(str).tolist()
            if "protein_group" in df.columns
            else (df["proteins"].astype(str).tolist() if "proteins" in df.columns else [""] * n)
        )
        prots_s = df["proteins"].astype(str).tolist() if "proteins" in df.columns else pg_s
        meta_rows = [_protein_meta_fields(pg, gene_map, desc_map) for pg in pg_s]
        p_ids = [m[0] for m in meta_rows]
        p_names = [m[1] for m in meta_rows]
        genes = [m[2] for m in meta_rows]
        descs = [m[3] for m in meta_rows]
        proteotypic = [1 if (";" not in p and p != "") else 0 for p in prots_s]
        stripped = df["sequence"].astype(str).tolist() if "sequence" in df.columns else [""] * n
        mod_seq_raw = df["mod_sequence"].astype(str).tolist() if "mod_sequence" in df.columns else stripped
        mod_seq = [
            _annotate_fixed_mods(ms, fixed_carbam=fixed_carbam, static_mods=static_mods)
            for ms in mod_seq_raw
        ]
        charges = pd.to_numeric(df["charge"], errors="coerce").fillna(2).astype(int).tolist() if "charge" in df.columns else [2] * n
        prec_ids = [f"{ms}{z}" for ms, z in zip(mod_seq, charges)]

        q_run = pd.to_numeric(df["run_precursor_q"], errors="coerce").to_numpy(dtype=np.float64) if "run_precursor_q" in df.columns else (
            pd.to_numeric(df["precursor_q"], errors="coerce").to_numpy(dtype=np.float64) if "precursor_q" in df.columns else
            pd.to_numeric(df["spectrum_q"], errors="coerce").to_numpy(dtype=np.float64) if "spectrum_q" in df.columns else np.zeros(n)
        )
        q_glob = pd.to_numeric(df["precursor_q"], errors="coerce").to_numpy(dtype=np.float64) if "precursor_q" in df.columns else q_run
        pg_q_glob = pd.to_numeric(df["protein_q"], errors="coerce").to_numpy(dtype=np.float64) if "protein_q" in df.columns else q_glob
        pg_q_run = pd.to_numeric(df["run_protein_q"], errors="coerce").to_numpy(dtype=np.float64) if "run_protein_q" in df.columns else pg_q_glob

        raw_qty = collapsed_qty
        norm_qty = np.array(
            [q / (2.0 ** float(shifts_diag.get(r, 0.0))) if np.isfinite(q) else np.nan for q, r in zip(raw_qty.tolist(), run_s)],
            dtype=np.float64,
        )
        pg_maxlfq = np.array([pg_lin_lookup.get((pg, r), np.nan) for pg, r in zip(pg_s, run_s)], dtype=np.float64)

        rt_v = (
            pd.to_numeric(df["rt_apex"], errors="coerce").to_numpy(dtype=np.float64)
            if "rt_apex" in df.columns
            else (pd.to_numeric(df["rt_min"], errors="coerce").to_numpy(dtype=np.float64) if "rt_min" in df.columns else np.full(n, np.nan))
        )
        im_v = (
            pd.to_numeric(df["mobility"], errors="coerce").to_numpy(dtype=np.float64)
            if "mobility" in df.columns
            else np.zeros(n, dtype=np.float64)
        )
        pep_v = pd.to_numeric(df["pep"], errors="coerce").to_numpy(dtype=np.float64) if "pep" in df.columns else np.full(n, np.nan, dtype=np.float64)
        ptm_q, ptm_sc = _join_ptm_sites(result, df, run_s, stripped, mod_seq_raw, charges)

        report = pd.DataFrame(
            {
                "File.Name": file_s,
                "Run": run_s,
                "Protein.Group": pg_s,
                "Protein.Ids": p_ids,
                "Protein.Names": p_names,
                "Genes": genes,
                "First.Protein.Description": descs,
                "Proteotypic": proteotypic,
                "Stripped.Sequence": stripped,
                "Modified.Sequence": mod_seq,
                "Precursor.Id": prec_ids,
                "Precursor.Charge": charges,
                "Q.Value": q_run,
                "Global.Q.Value": q_glob,
                "Protein.Q.Value": pg_q_run,
                "PG.Q.Value": pg_q_run,
                "Global.PG.Q.Value": pg_q_glob,
                "PG.MaxLFQ": pg_maxlfq,
                "Precursor.Quantity": raw_qty,
                "Precursor.Normalised": norm_qty,
                "RT": rt_v,
                "IM": im_v,
                "Lib.Q.Value": q_glob,
                "PEP": pep_v,
                "PTM.Q.Value": ptm_q,
                "PTM.Site.Confidence": ptm_sc,
            },
            columns=DIANN_REPORT_COLUMNS,
        )

    written: dict[str, Path] = {}
    p_tsv = out / "report.tsv"
    _atomic_write_df(p_tsv, report, sep="\t")
    written["report_tsv"] = p_tsv

    p_pq = out / "report.parquet"
    if _atomic_write_parquet(p_pq, report):
        written["report_parquet"] = p_pq

    # DIA-NN report.pg_matrix.tsv (linear intensities)
    run_cols = [str(c) for c in pm.columns] if (pm is not None and len(pm.columns) > 0) else []
    if pm is not None and not pm.empty:
        pg_idx_s = [str(x) for x in pm.index]
        m_pg = [_protein_meta_fields(x, gene_map, desc_map) for x in pg_idx_s]
        pg_lin_df = pd.DataFrame(_linear_from_log2(pm.to_numpy(dtype=np.float64, copy=False)), columns=run_cols)
        pg_mat = pd.concat(
            [
                pd.DataFrame(
                    {
                        "Protein.Group": pg_idx_s,
                        "Protein.Ids": [x[0] for x in m_pg],
                        "Protein.Names": [x[1] for x in m_pg],
                        "Genes": [x[2] for x in m_pg],
                        "First.Protein.Description": [x[3] for x in m_pg],
                    }
                ),
                pg_lin_df,
            ],
            axis=1,
        )
    else:
        pg_mat = pd.DataFrame(columns=["Protein.Group", "Protein.Ids", "Protein.Names", "Genes", "First.Protein.Description", *run_cols])
    p_pgm = out / "report.pg_matrix.tsv"
    _atomic_write_df(p_pgm, pg_mat, sep="\t")
    written["pg_matrix_tsv"] = p_pgm

    # DIA-NN report.pr_matrix.tsv (linear intensities)
    pr_meta_cols = [
        "Protein.Group", "Protein.Ids", "Protein.Names", "Genes", "First.Protein.Description",
        "Proteotypic", "Stripped.Sequence", "Modified.Sequence", "Precursor.Id", "Precursor.Charge",
    ]
    prm = getattr(result, "precursor_matrix", None)
    if prm is not None and not prm.empty:
        pr_run_cols = [str(c) for c in prm.columns]
        pr_lin = _linear_from_log2(prm.to_numpy(dtype=np.float64, copy=False))
        # Map Precursor.Id -> metadata from report
        meta_by_pid: dict[str, dict[str, Any]] = {}
        if not report.empty:
            for _, row in report.drop_duplicates("Precursor.Id").iterrows():
                meta_by_pid[str(row["Precursor.Id"])] = {c: row[c] for c in pr_meta_cols}
        rows_meta = []
        for raw_pid in [str(x) for x in prm.index]:
            ann_pid = _annotate_pid_fixed_mods(raw_pid, fixed_carbam=fixed_carbam, static_mods=static_mods)
            if ann_pid in meta_by_pid:
                rows_meta.append(meta_by_pid[ann_pid])
            elif raw_pid in meta_by_pid:
                rows_meta.append(meta_by_pid[raw_pid])
            else:
                z_val = int(ann_pid[-1]) if (ann_pid and ann_pid[-1].isdigit()) else 2
                seq_part = ann_pid[:-1] if (ann_pid and ann_pid[-1].isdigit()) else ann_pid
                rows_meta.append({
                    "Protein.Group": "", "Protein.Ids": "", "Protein.Names": "", "Genes": "",
                    "First.Protein.Description": "", "Proteotypic": 1, "Stripped.Sequence": re.sub(r"[\(\[][^\)\]]*[\)\]]", "", seq_part),
                    "Modified.Sequence": seq_part, "Precursor.Id": ann_pid, "Precursor.Charge": z_val,
                })
        pr_mat = pd.concat([pd.DataFrame(rows_meta, columns=pr_meta_cols), pd.DataFrame(pr_lin, columns=pr_run_cols)], axis=1)
    elif not report.empty:
        uniq_meta = report.drop_duplicates("Precursor.Id").set_index("Precursor.Id", drop=False)
        piv = report.pivot_table(index="Precursor.Id", columns="Run", values="Precursor.Normalised", aggfunc="max", dropna=False)
        piv = piv.reindex(index=uniq_meta.index)
        if run_cols:
            piv = piv.reindex(columns=run_cols)
        meta_df = uniq_meta.loc[piv.index, pr_meta_cols].reset_index(drop=True)
        pr_mat = pd.concat([meta_df, piv.reset_index(drop=True)], axis=1)
    else:
        pr_mat = pd.DataFrame(columns=[*pr_meta_cols, *run_cols])
    p_prm = out / "report.pr_matrix.tsv"
    _atomic_write_df(p_prm, pr_mat, sep="\t")
    written["pr_matrix_tsv"] = p_prm
    return written


def export_msstats(result: Any, output_dir: str | Path, *, max_q: float | None = None) -> Path:
    """Export exact 10-column MSstats input CSV (msstats.csv)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df_raw = _target_psms(result, max_q=max_q)
    df, collapsed_qty = _collapse_and_quantify_rows(result, df_raw)

    cond_map: dict[str, str] = {}
    rep_map: dict[str, str] = {}
    if result.run_metadata is not None and not result.run_metadata.empty:
        cols_low = {c.lower(): c for c in result.run_metadata.columns}
        c_cond = cols_low.get("condition") or cols_low.get("group")
        c_rep = cols_low.get("bioreplicate") or cols_low.get("replicate") or cols_low.get("sample")
        for rid, row in result.run_metadata.iterrows():
            r_s = str(rid)
            cond_map[r_s] = str(row[c_cond]) if (c_cond is not None and pd.notna(row[c_cond])) else "Condition1"
            rep_map[r_s] = str(row[c_rep]) if (c_rep is not None and pd.notna(row[c_rep])) else r_s

    if df.empty:
        ms_df = pd.DataFrame(columns=MSSTATS_COLUMNS)
    else:
        n = len(df)
        runs = df["run_id"].astype(str).tolist() if "run_id" in df.columns else ["run_0"] * n
        prots = (
            df["protein_group"].astype(str).tolist()
            if "protein_group" in df.columns
            else (df["proteins"].astype(str).tolist() if "proteins" in df.columns else [""] * n)
        )
        fixed_carbam, static_mods = _result_fixed_mod_spec(result)
        peps_raw = (
            df["mod_sequence"].astype(str).tolist()
            if "mod_sequence" in df.columns
            else (df["sequence"].astype(str).tolist() if "sequence" in df.columns else [""] * n)
        )
        peps = [_annotate_fixed_mods(ms, fixed_carbam=fixed_carbam, static_mods=static_mods) for ms in peps_raw]
        charges = pd.to_numeric(df["charge"], errors="coerce").fillna(2).astype(int).tolist() if "charge" in df.columns else [2] * n
        qty = collapsed_qty
        ms_df = pd.DataFrame(
            {
                "ProteinName": prots,
                "PeptideSequence": peps,
                "PrecursorCharge": charges,
                "FragmentIon": ["sum"] * n,
                "ProductCharge": [0] * n,
                "IsotopeLabelType": ["L"] * n,
                "Condition": [cond_map.get(r, "Condition1") for r in runs],
                "BioReplicate": [rep_map.get(r, r) for r in runs],
                "Run": runs,
                "Intensity": qty,
            },
            columns=MSSTATS_COLUMNS,
        )
    p_csv = out / "msstats.csv"
    _atomic_write_df(p_csv, ms_df, sep=",")
    return p_csv


_UNIMOD_META: dict[str, tuple[float, str]] = {
    "1": (42.010565, "Acetyl"),
    "4": (57.021464, "Carbamidomethyl"),
    "5": (43.005814, "Carbamyl"),
    "7": (0.984016, "Deamidated"),
    "21": (79.966331, "Phospho"),
    "23": (-18.010565, "Dehydrated"),
    "27": (-18.010565, "Glu->pyro-Glu"),
    "28": (-17.026549, "Gln->pyro-Glu"),
    "34": (14.015650, "Methyl"),
    "35": (15.994915, "Oxidation"),
    "36": (28.031300, "Dimethyl"),
    "37": (42.046950, "Trimethyl"),
    "39": (45.987721, "Methylthio"),
    "40": (79.956815, "Sulfo"),
    "121": (114.042927, "GG"),
    "122": (27.994915, "Formyl"),
    "214": (144.102063, "iTRAQ4plex"),
    "259": (8.014199, "Label:13C(6)15N(2)"),
    "267": (10.008269, "Label:13C(6)15N(4)"),
    "385": (-17.026549, "Ammonia-loss"),
    "425": (31.989829, "Dioxidation"),
    "737": (229.162932, "TMT6plex"),
    "2016": (304.207146, "TMTpro"),
}

_SHORT_MOD_META: dict[str, tuple[str, float, str]] = {
    "ox": ("35", 15.994915, "Oxidation"),
    "oxidation": ("35", 15.994915, "Oxidation"),
    "ph": ("21", 79.966331, "Phospho"),
    "phospho": ("21", 79.966331, "Phospho"),
    "cam": ("4", 57.021464, "Carbamidomethyl"),
    "carbamidomethyl": ("4", 57.021464, "Carbamidomethyl"),
    "ac": ("1", 42.010565, "Acetyl"),
    "acetyl": ("1", 42.010565, "Acetyl"),
    "deamidated": ("7", 0.984016, "Deamidated"),
    "carbamyl": ("5", 43.005814, "Carbamyl"),
    "ammonia-loss": ("385", -17.026549, "Ammonia-loss"),
    "glu->pyro-glu": ("27", -18.010565, "Glu->pyro-Glu"),
    "gln->pyro-glu": ("28", -17.026549, "Gln->pyro-Glu"),
    "methyl": ("34", 14.015650, "Methyl"),
    "dimethyl": ("36", 28.031300, "Dimethyl"),
    "trimethyl": ("37", 42.046950, "Trimethyl"),
    "sulfo": ("40", 79.956815, "Sulfo"),
    "gg": ("121", 114.042927, "GG"),
    "glygly": ("121", 114.042927, "GG"),
    "formyl": ("122", 27.994915, "Formyl"),
    "tmt6plex": ("737", 229.162932, "TMT6plex"),
    "tmtpro": ("2016", 304.207146, "TMTpro"),
}

_UNMOD_AA_MASS: dict[str, float] = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427,
    "P": 97.05276384885, "V": 99.06841391299, "T": 101.04767846841,
    "C": 103.00918478471, "I": 113.08406397713, "L": 113.08406397713,
    "N": 114.04292744114, "D": 115.02694302383, "Q": 128.05857750528,
    "K": 128.09496301400, "E": 129.04259308797, "M": 131.04048491299,
    "H": 137.05891185750, "F": 147.06841391299, "R": 156.10111102360,
    "Y": 163.06332853255, "W": 186.07931294986,
}


def _parse_mzid_modifications(seq: str, mod_seq: str) -> list[tuple[int, float, str | None, str]]:
    """Parse (location, mass_delta, unimod_id_or_None, name) tuples from CUPELLA/UniMod modified sequence."""
    if not mod_seq or mod_seq == seq:
        return []
    mods: list[tuple[int, float, str | None, str]] = []
    pos = 0
    i = 0
    n = len(mod_seq)
    while i < n:
        ch = mod_seq[i]
        if ch in "([":
            close = ")" if ch == "(" else "]"
            j = mod_seq.find(close, i + 1)
            if j < 0:
                break
            tok = mod_seq[i + 1:j].strip()
            m_um = re.match(r"(?i)unimod:(\d+)$", tok)
            if m_um:
                uid = m_um.group(1)
                dm, nm = _UNIMOD_META.get(uid, (0.0, f"UniMod:{uid}"))
                mods.append((pos, dm, uid, nm))
            elif tok.lower() in _SHORT_MOD_META:
                uid, dm, nm = _SHORT_MOD_META[tok.lower()]
                mods.append((pos, dm, uid, nm))
            else:
                tok_num = tok[:-2].strip() if tok.lower().endswith("da") else tok
                try:
                    dm = float(tok_num)
                    if math.isfinite(dm):
                        mods.append((pos, dm, None, tok))
                except ValueError:
                    pass
            i = j + 1
        elif ch.isalpha():
            pos += 1
            i += 1
        else:
            i += 1
    return mods


def _row_mz_for_mzid(row: Any, cols: Any, seq: str, mods: list[tuple[int, float, str | None, str]], z: int) -> tuple[float, float]:
    """Return (experimental_mz, calculated_mz) guaranteed finite and > 0 for every mzIdentML SII row."""
    z_pos = max(1, int(z))
    calc_neut = sum(_UNMOD_AA_MASS.get(c, 0.0) for c in seq) + 18.01056468403 + sum(m[1] for m in mods)
    calc_mz = (calc_neut + z_pos * 1.007276466621) / z_pos
    if "calc_mass" in cols and pd.notna(row["calc_mass"]):
        cm = float(row["calc_mass"])
        if np.isfinite(cm) and cm > 0.0:
            calc_mz = (cm + z_pos * 1.007276466621) / z_pos
    exp_mz = calc_mz
    for cand in ("prec_mz", "precursor_mz", "exp_mz", "mz"):
        if cand in cols and pd.notna(row[cand]):
            v = float(row[cand])
            if np.isfinite(v) and v > 0.0:
                exp_mz = v
                break
    return exp_mz, calc_mz


def export_mzidentml(result: Any, output_dir: str | Path, *, max_q: float | None = None) -> Path:
    """Export strictly XSD-valid, strictly PSM-level HUPO-PSI mzIdentML 1.2.0 XML (results.mzid)."""
    from . import __version__

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Strictly PSM-level: NEVER collapse repeated DDA PSMs in mzIdentML!
    df = _target_psms(result, max_q=max_q)

    run_file_map: dict[str, str] = {}
    if result.run_metadata is not None and not result.run_metadata.empty and "file" in result.run_metadata.columns:
        for rid, rrow in result.run_metadata.iterrows():
            run_file_map[str(rid)] = str(rrow["file"])

    run_ids_ordered: list[str] = []
    if not df.empty and "run_id" in df.columns:
        for rid in df["run_id"].astype(str).tolist():
            if rid not in run_ids_ordered:
                run_ids_ordered.append(rid)
    for rid in run_file_map:
        if rid not in run_ids_ordered:
            run_ids_ordered.append(rid)
    if not run_ids_ordered:
        run_ids_ordered = ["run_0"]
    sd_id_by_run: dict[str, str] = {rid: f"SD_{i}" for i, rid in enumerate(run_ids_ordered, 1)}

    ns = "http://psidev.info/psi/pi/mzIdentML/1.2"
    root = ET.Element(
        "MzIdentML",
        {
            "xmlns": ns,
            "id": "CUPELLA_MZID_1_2",
            "version": "1.2.0",
        },
    )

    cv_list = ET.SubElement(root, "cvList")
    ET.SubElement(cv_list, "cv", {"id": "PSI-MS", "fullName": "Proteomics Standards Initiative Mass Spectrometry Ontology", "uri": "https://raw.githubusercontent.com/HUPO-PSI/psi-ms-CV/master/psi-ms.obo"})
    ET.SubElement(cv_list, "cv", {"id": "UNIMOD", "fullName": "UNIMOD", "uri": "http://www.unimod.org/obo/unimod.obo"})

    sw_list = ET.SubElement(root, "AnalysisSoftwareList")
    sw = ET.SubElement(sw_list, "AnalysisSoftware", {"id": "SW_CUPELLA", "name": "CUPELLA", "version": str(__version__)})
    sw_nm = ET.SubElement(sw, "SoftwareName")
    ET.SubElement(sw_nm, "userParam", {"name": "CUPELLA", "value": str(__version__)})

    seq_col = ET.SubElement(root, "SequenceCollection")
    db_map: dict[str, str] = {}
    pep_map: dict[tuple[str, str], str] = {}
    pep_mods_map: dict[tuple[str, str], list[tuple[int, float, str | None, str]]] = {}
    pe_map: dict[tuple[str, str], str] = {}

    prots_df = result.proteins
    pt_filtered = pd.DataFrame()
    if prots_df is not None and not prots_df.empty:
        pt_tmp = prots_df[prots_df["is_target"].astype(bool)] if "is_target" in prots_df.columns else prots_df
        if "protein_q" in pt_tmp.columns:
            fdr_lim = float(max_q) if max_q is not None else float(result.diagnostics.get("fdr_target", 0.01))
            pt_tmp = pt_tmp[pd.to_numeric(pt_tmp["protein_q"], errors="coerce") <= fdr_lim]
        pt_filtered = pt_tmp

    fixed_carbam, static_mods = _result_fixed_mod_spec(result)

    def _split_accessions(pg: str, fallback: str = "UNKNOWN") -> list[str]:
        accs: list[str] = []
        seen_a: set[str] = set()
        for tok in str(pg).split(";"):
            t = tok.strip()
            if t and t not in seen_a:
                seen_a.add(t)
                accs.append(t)
        return accs if accs else [fallback]

    # Pass 1: register ALL <DBSequence> elements first (strict mzIdentML 1.2.0 XSD order), preserving every accession in multi-protein groups
    prots_col = "protein_group" if (not df.empty and "protein_group" in df.columns) else ("proteins" if (not df.empty and "proteins" in df.columns) else None)
    if not df.empty:
        for _, row in df.iterrows():
            pg = str(row[prots_col]) if prots_col is not None else "UNKNOWN"
            for acc in _split_accessions(pg, "UNKNOWN"):
                if acc not in db_map:
                    db_id = f"DBSeq_{len(db_map) + 1}"
                    db_map[acc] = db_id
                    ET.SubElement(seq_col, "DBSequence", {"id": db_id, "accession": acc, "searchDatabase_ref": "SDB_1"})
    if not pt_filtered.empty:
        for gi, (_, prow) in enumerate(pt_filtered.iterrows(), 1):
            pg_name = str(prow["protein_group"]) if "protein_group" in pt_filtered.columns else f"PG_{gi}"
            for acc in _split_accessions(pg_name, f"PG_{gi}"):
                if acc not in db_map:
                    db_id = f"DBSeq_{len(db_map) + 1}"
                    db_map[acc] = db_id
                    ET.SubElement(seq_col, "DBSequence", {"id": db_id, "accession": acc, "searchDatabase_ref": "SDB_1"})

    # Pass 2: emit ALL <Peptide> elements with strict <PeptideSequence> -> <Modification>* order
    row_ann_mseqs: list[str] = []
    if df.empty:
        p0 = ET.SubElement(seq_col, "Peptide", {"id": "Pep_0"})
        ET.SubElement(p0, "PeptideSequence")
    else:
        for _, row in df.iterrows():
            seq = str(row["sequence"]) if "sequence" in df.columns else ""
            raw_mseq = str(row["mod_sequence"]) if "mod_sequence" in df.columns else seq
            mseq = _annotate_fixed_mods(raw_mseq, fixed_carbam=fixed_carbam, static_mods=static_mods)
            row_ann_mseqs.append(mseq)
            pk = (seq, mseq)
            if pk not in pep_map:
                pid = f"Pep_{len(pep_map) + 1}"
                pep_map[pk] = pid
                p_el = ET.SubElement(seq_col, "Peptide", {"id": pid})
                ET.SubElement(p_el, "PeptideSequence").text = seq
                parsed_mods = _parse_mzid_modifications(seq, mseq)
                pep_mods_map[pk] = parsed_mods
                for loc, dm, uid, nm in parsed_mods:
                    m_attr: dict[str, str] = {"location": str(loc)}
                    if 1 <= loc <= len(seq) and seq[loc - 1].isalpha():
                        m_attr["residues"] = seq[loc - 1].upper()
                    m_attr["monoisotopicMassDelta"] = f"{dm:.6f}"
                    m_el = ET.SubElement(p_el, "Modification", m_attr)
                    if uid is not None:
                        ET.SubElement(m_el, "cvParam", {
                            "cvRef": "UNIMOD",
                            "accession": f"UNIMOD:{uid}",
                            "name": nm,
                        })
                    else:
                        ET.SubElement(m_el, "cvParam", {
                            "cvRef": "PSI-MS",
                            "accession": "MS:1001460",
                            "name": "unknown modification",
                            "value": nm,
                        })

    # Pass 3: emit ALL <PeptideEvidence> elements for every accession in each protein group
    if not df.empty:
        for idx_i, (_, row) in enumerate(df.iterrows()):
            pg = str(row[prots_col]) if prots_col is not None else "UNKNOWN"
            seq = str(row["sequence"]) if "sequence" in df.columns else ""
            mseq = row_ann_mseqs[idx_i]
            pid = pep_map[(seq, mseq)]
            for acc in _split_accessions(pg, "UNKNOWN"):
                ek = (pid, db_map[acc])
                if ek not in pe_map:
                    pe_id = f"PE_{len(pe_map) + 1}"
                    pe_map[ek] = pe_id
                    ET.SubElement(seq_col, "PeptideEvidence", {
                        "id": pe_id, "peptide_ref": ek[0], "dBSequence_ref": ek[1], "isDecoy": "false",
                    })

    ac = ET.SubElement(root, "AnalysisCollection")
    si = ET.SubElement(ac, "SpectrumIdentification", {
        "id": "SI_1", "spectrumIdentificationProtocol_ref": "SIP_1", "spectrumIdentificationList_ref": "SIL_1",
    })
    for rid in run_ids_ordered:
        ET.SubElement(si, "InputSpectra", {"spectraData_ref": sd_id_by_run[rid]})
    ET.SubElement(si, "SearchDatabaseRef", {"searchDatabase_ref": "SDB_1"})
    pd_act = ET.SubElement(ac, "ProteinDetection", {
        "id": "PD_1", "proteinDetectionProtocol_ref": "PDP_1", "proteinDetectionList_ref": "PDL_1",
    })
    ET.SubElement(pd_act, "InputSpectrumIdentifications", {"spectrumIdentificationList_ref": "SIL_1"})

    apc = ET.SubElement(root, "AnalysisProtocolCollection")
    sip = ET.SubElement(apc, "SpectrumIdentificationProtocol", {"id": "SIP_1", "analysisSoftware_ref": "SW_CUPELLA"})
    st = ET.SubElement(sip, "SearchType")
    ET.SubElement(st, "cvParam", {"cvRef": "PSI-MS", "accession": "MS:1001083", "name": "ms-ms search"})
    thr = ET.SubElement(sip, "Threshold")
    if max_q == 1.0:
        ET.SubElement(thr, "cvParam", {"cvRef": "PSI-MS", "accession": "MS:1001494", "name": "no threshold"})
    else:
        ET.SubElement(thr, "cvParam", {
            "cvRef": "PSI-MS", "accession": "MS:1002354", "name": "PSM-level q-value",
            "value": str(max_q if max_q is not None else result.diagnostics.get("fdr_target", 0.01)),
        })
    pdp = ET.SubElement(apc, "ProteinDetectionProtocol", {"id": "PDP_1", "analysisSoftware_ref": "SW_CUPELLA"})
    p_thr = ET.SubElement(pdp, "Threshold")
    ET.SubElement(p_thr, "cvParam", {
        "cvRef": "PSI-MS", "accession": "MS:1002369", "name": "protein group-level q-value",
        "value": str(result.diagnostics.get("fdr_target", 0.01)),
    })

    dc = ET.SubElement(root, "DataCollection")
    inp = ET.SubElement(dc, "Inputs")
    # Strict XSD order inside <SearchDatabase>: <FileFormat>? -> <DatabaseName> -> <cvParam>*
    diag_d = result.diagnostics if isinstance(getattr(result, "diagnostics", None), dict) else {}
    fasta_raw = diag_d.get("fasta")
    if fasta_raw:
        fasta_loc = str(fasta_raw)
        sdb = ET.SubElement(inp, "SearchDatabase", {"id": "SDB_1", "location": fasta_loc})
        sdb_ff = ET.SubElement(sdb, "FileFormat")
        ET.SubElement(sdb_ff, "cvParam", {"cvRef": "PSI-MS", "accession": "MS:1001348", "name": "FASTA format"})
        sdb_nm = ET.SubElement(sdb, "DatabaseName")
        ET.SubElement(sdb_nm, "userParam", {"name": "FASTA", "value": Path(fasta_loc).name})
    else:
        lib_loc = str(diag_d.get("library") or "")
        sdb = ET.SubElement(inp, "SearchDatabase", {"id": "SDB_1", "location": lib_loc})
        sdb_ff = ET.SubElement(sdb, "FileFormat")
        ET.SubElement(sdb_ff, "cvParam", {"cvRef": "PSI-MS", "accession": "MS:1000914", "name": "tab delimited text format"})
        sdb_nm = ET.SubElement(sdb, "DatabaseName")
        ET.SubElement(sdb_nm, "userParam", {
            "name": "SpectralLibrary",
            "value": Path(lib_loc).name if lib_loc else "SpectralLibrary",
        })

    for rid in run_ids_ordered:
        rloc = run_file_map.get(rid, f"{rid}.mzML")
        rloc_low = rloc.rstrip("/\\").lower()
        if rloc_low.endswith(".mgf") or rloc_low.endswith(".mgf.gz"):
            ff_acc, ff_name = "MS:1001062", "Mascot MGF format"
            sid_acc, sid_name = "MS:1000774", "multiple peak list nativeID format"
        elif rloc_low.endswith(".d"):
            ff_acc, ff_name = "MS:1002817", "Bruker TDF format"
            sid_acc, sid_name = "MS:1002818", "Bruker TDF nativeID format"
        else:
            ff_acc, ff_name = "MS:1000584", "mzML format"
            sid_acc, sid_name = "MS:1000776", "scan number only nativeID format"
        sd = ET.SubElement(inp, "SpectraData", {"id": sd_id_by_run[rid], "location": rloc})
        ff = ET.SubElement(sd, "FileFormat")
        ET.SubElement(ff, "cvParam", {"cvRef": "PSI-MS", "accession": ff_acc, "name": ff_name})
        sid_fmt = ET.SubElement(sd, "SpectrumIDFormat")
        ET.SubElement(sid_fmt, "cvParam", {"cvRef": "PSI-MS", "accession": sid_acc, "name": sid_name})

    ad = ET.SubElement(dc, "AnalysisData")
    sil = ET.SubElement(ad, "SpectrumIdentificationList", {"id": "SIL_1"})
    pe_siis_by_db: dict[str, dict[str, list[str]]] = {}
    if df.empty:
        # mzIdentML 1.2.0 XSD requires minOccurs="1" <SpectrumIdentificationResult> AND minOccurs="1" <SpectrumIdentificationItem>
        sir0 = ET.SubElement(sil, "SpectrumIdentificationResult", {
            "id": "SIR_0", "spectrumID": "scan=0", "spectraData_ref": sd_id_by_run[run_ids_ordered[0]],
        })
        ET.SubElement(sir0, "SpectrumIdentificationItem", {
            "id": "SII_0_1",
            "rank": "0",
            "chargeState": "0",
            "experimentalMassToCharge": "0.0",
            "peptide_ref": "Pep_0",
            "passThreshold": "false",
        })
    else:
        q_col = "precursor_q" if (result.mode == "dia" and "precursor_q" in df.columns) else "spectrum_q"
        cols = set(df.columns)
        for idx_i, (idx_r, row) in enumerate(df.iterrows()):
            rid = str(row["run_id"]) if "run_id" in cols else run_ids_ordered[0]
            if "scan_num" in cols and pd.notna(row["scan_num"]):
                scan = str(int(row["scan_num"]))
            elif "apex_scan_idx" in cols and pd.notna(row["apex_scan_idx"]):
                scan = str(int(row["apex_scan_idx"]))
            elif "spec_idx" in cols and pd.notna(row["spec_idx"]):
                scan = str(int(row["spec_idx"]))
            else:
                scan = str(idx_i + 1)
            sd_ref = sd_id_by_run.get(rid, "SD_1")
            sir = ET.SubElement(sil, "SpectrumIdentificationResult", {
                "id": f"SIR_{idx_i + 1}", "spectrumID": f"scan={scan}", "spectraData_ref": sd_ref,
            })
            seq = str(row["sequence"]) if "sequence" in cols else ""
            mseq = row_ann_mseqs[idx_i]
            pg = str(row[prots_col]) if prots_col is not None else "UNKNOWN"
            accs = _split_accessions(pg, "UNKNOWN")
            pid = pep_map[(seq, mseq)]
            z = int(row["charge"]) if ("charge" in cols and pd.notna(row["charge"])) else 2
            exp_mz, calc_mz = _row_mz_for_mzid(row, cols, seq, pep_mods_map.get((seq, mseq), []), z)
            sii_id = f"SII_{idx_i + 1}_1"
            sii = ET.SubElement(sir, "SpectrumIdentificationItem", {
                "id": sii_id,
                "rank": "1",
                "chargeState": str(z),
                "experimentalMassToCharge": f"{exp_mz:.6f}",
                "calculatedMassToCharge": f"{calc_mz:.6f}",
                "peptide_ref": pid,
                "passThreshold": "true",
            })
            for acc in accs:
                db_id = db_map[acc]
                pe_id = pe_map[(pid, db_id)]
                ET.SubElement(sii, "PeptideEvidenceRef", {"peptideEvidence_ref": pe_id})
                pe_siis_by_db.setdefault(db_id, {}).setdefault(pe_id, []).append(sii_id)
            # Strict XSD order inside SII: PeptideEvidenceRef* -> cvParam* -> userParam*
            if q_col in cols and pd.notna(row[q_col]):
                ET.SubElement(sii, "cvParam", {
                    "cvRef": "PSI-MS", "accession": "MS:1002354", "name": "PSM-level q-value",
                    "value": f"{float(row[q_col]):.6g}",
                })
            if "score" in cols and pd.notna(row["score"]):
                ET.SubElement(sii, "userParam", {"name": "CUPELLA:score", "value": f"{float(row['score']):.6f}"})

    pdl = ET.SubElement(ad, "ProteinDetectionList", {"id": "PDL_1"})
    if not pt_filtered.empty:
        pag_idx = 0
        for gi, (_, prow) in enumerate(pt_filtered.iterrows(), 1):
            pg_name = str(prow["protein_group"]) if "protein_group" in pt_filtered.columns else f"PG_{gi}"
            member_evs: list[tuple[str, dict[str, list[str]]]] = []
            for acc in _split_accessions(pg_name, f"PG_{gi}"):
                db_id = db_map.get(acc)
                ev_map = pe_siis_by_db.get(db_id or "", {})
                if db_id is not None and ev_map:
                    member_evs.append((db_id, ev_map))
            if not member_evs:
                continue
            pag_idx += 1
            pag = ET.SubElement(pdl, "ProteinAmbiguityGroup", {"id": f"PAG_{pag_idx}"})
            for m_i, (db_id, ev_map) in enumerate(member_evs, 1):
                pdh = ET.SubElement(pag, "ProteinDetectionHypothesis", {
                    "id": f"PDH_{pag_idx}_{m_i}", "dBSequence_ref": db_id, "passThreshold": "true",
                })
                for pe_id, sii_ids in ev_map.items():
                    ph = ET.SubElement(pdh, "PeptideHypothesis", {"peptideEvidence_ref": pe_id})
                    for sii_id in sii_ids:
                        ET.SubElement(ph, "SpectrumIdentificationItemRef", {"spectrumIdentificationItem_ref": sii_id})
                if "protein_q" in pt_filtered.columns and pd.notna(prow["protein_q"]):
                    ET.SubElement(pdh, "cvParam", {
                        "cvRef": "PSI-MS", "accession": "MS:1002369", "name": "protein group-level q-value",
                        "value": f"{float(prow['protein_q']):.6g}",
                    })

    ET.indent(root, space="  ")
    xml_text = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    p_mzid = out / "results.mzid"
    _atomic_write_text(p_mzid, xml_text)
    return p_mzid
