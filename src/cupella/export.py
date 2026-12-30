"""Downstream proteomics exporters: DIA-NN 2.0, MSstats CSV, and HUPO-PSI mzIdentML 1.2."""

from __future__ import annotations

import os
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


def _protein_meta_fields(pg: str) -> tuple[str, str, str, str]:
    """Derive DIA-NN Protein.Ids, Protein.Names, Genes, First.Protein.Description from accession string."""
    ids = str(pg)
    first = ids.split(";")[0] if ids else ""
    parts = first.split("|")
    if len(parts) >= 3:
        acc = parts[1]
        entry_name = parts[2]
        gene = entry_name.split("_")[0]
    else:
        acc = first
        entry_name = first
        gene = first.split("_")[0]
    return ids, entry_name, gene, acc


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


def export_diann(result: Any, output_dir: str | Path, *, max_q: float | None = None) -> dict[str, Path]:
    """Export DIA-NN 2.0-compatible report.tsv (and report.parquet if pyarrow installed), pg_matrix, and pr_matrix."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = _target_psms(result, max_q=max_q)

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
        meta_rows = [_protein_meta_fields(pg) for pg in pg_s]
        p_ids = [m[0] for m in meta_rows]
        p_names = [m[1] for m in meta_rows]
        genes = [m[2] for m in meta_rows]
        descs = [m[3] for m in meta_rows]
        proteotypic = [1 if (";" not in p and p != "") else 0 for p in prots_s]
        stripped = df["sequence"].astype(str).tolist() if "sequence" in df.columns else [""] * n
        mod_seq = df["mod_sequence"].astype(str).tolist() if "mod_sequence" in df.columns else stripped
        charges = pd.to_numeric(df["charge"], errors="coerce").fillna(2).astype(int).tolist() if "charge" in df.columns else [2] * n
        prec_ids = [f"{ms}{z}" for ms, z in zip(mod_seq, charges)]

        q_run = pd.to_numeric(df["run_precursor_q"], errors="coerce").to_numpy(dtype=np.float64) if "run_precursor_q" in df.columns else (
            pd.to_numeric(df["precursor_q"], errors="coerce").to_numpy(dtype=np.float64) if "precursor_q" in df.columns else
            pd.to_numeric(df["spectrum_q"], errors="coerce").to_numpy(dtype=np.float64) if "spectrum_q" in df.columns else np.zeros(n)
        )
        q_glob = pd.to_numeric(df["precursor_q"], errors="coerce").to_numpy(dtype=np.float64) if "precursor_q" in df.columns else q_run
        pg_q_glob = pd.to_numeric(df["protein_q"], errors="coerce").to_numpy(dtype=np.float64) if "protein_q" in df.columns else q_glob
        pg_q_run = pd.to_numeric(df["run_protein_q"], errors="coerce").to_numpy(dtype=np.float64) if "run_protein_q" in df.columns else pg_q_glob

        raw_qty = _compute_row_precursor_qty(df)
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
        pep_v = pd.to_numeric(df["pep"], errors="coerce").to_numpy(dtype=np.float64) if "pep" in df.columns else q_run
        ptm_q = pd.to_numeric(df["ptm_q"], errors="coerce").to_numpy(dtype=np.float64) if "ptm_q" in df.columns else np.zeros(n, dtype=np.float64)
        ptm_sc = pd.to_numeric(df["site_prob"], errors="coerce").to_numpy(dtype=np.float64) if "site_prob" in df.columns else np.zeros(n, dtype=np.float64)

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
        m_pg = [_protein_meta_fields(x) for x in pg_idx_s]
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
        for pid in [str(x) for x in prm.index]:
            if pid in meta_by_pid:
                rows_meta.append(meta_by_pid[pid])
            else:
                z_val = int(pid[-1]) if (pid and pid[-1].isdigit()) else 2
                seq_part = pid[:-1] if (pid and pid[-1].isdigit()) else pid
                rows_meta.append({
                    "Protein.Group": "", "Protein.Ids": "", "Protein.Names": "", "Genes": "",
                    "First.Protein.Description": "", "Proteotypic": 1, "Stripped.Sequence": seq_part,
                    "Modified.Sequence": seq_part, "Precursor.Id": pid, "Precursor.Charge": z_val,
                })
        pr_mat = pd.concat([pd.DataFrame(rows_meta, columns=pr_meta_cols), pd.DataFrame(pr_lin, columns=pr_run_cols)], axis=1)
    elif not report.empty:
        piv = report.pivot_table(index="Precursor.Id", columns="Run", values="Precursor.Normalised", aggfunc="max")
        if run_cols:
            piv = piv.reindex(columns=run_cols)
        meta_df = report.drop_duplicates("Precursor.Id").set_index("Precursor.Id", drop=False).loc[piv.index, pr_meta_cols].reset_index(drop=True)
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
    df = _target_psms(result, max_q=max_q)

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
        peps = (
            df["mod_sequence"].astype(str).tolist()
            if "mod_sequence" in df.columns
            else (df["sequence"].astype(str).tolist() if "sequence" in df.columns else [""] * n)
        )
        charges = pd.to_numeric(df["charge"], errors="coerce").fillna(2).astype(int).tolist() if "charge" in df.columns else [2] * n
        qty = _compute_row_precursor_qty(df)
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


def export_mzidentml(result: Any, output_dir: str | Path, *, max_q: float | None = None) -> Path:
    """Export schema-consistent HUPO-PSI mzIdentML 1.2 XML (results.mzid)."""
    from . import __version__

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = _target_psms(result, max_q=max_q)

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
    pe_map: dict[tuple[str, str], str] = {}

    # Pre-filter confident target proteins so ALL DBSequence elements are registered first (strict mzIdentML 1.2 XSD order!)
    prots_df = result.proteins
    pt_filtered = pd.DataFrame()
    if prots_df is not None and not prots_df.empty:
        pt_tmp = prots_df[prots_df["is_target"].astype(bool)] if "is_target" in prots_df.columns else prots_df
        if "protein_q" in pt_tmp.columns:
            fdr_lim = float(max_q) if max_q is not None else float(result.diagnostics.get("fdr_target", 0.01))
            pt_tmp = pt_tmp[pd.to_numeric(pt_tmp["protein_q"], errors="coerce") <= fdr_lim]
        pt_filtered = pt_tmp

    # Pass 1: register ALL <DBSequence> elements first
    if not df.empty:
        prots_col = "protein_group" if "protein_group" in df.columns else ("proteins" if "proteins" in df.columns else None)
        for _, row in df.iterrows():
            pg = str(row[prots_col]) if prots_col is not None else "UNKNOWN"
            first_acc = pg.split(";")[0] if pg else "UNKNOWN"
            if first_acc not in db_map:
                db_id = f"DBSeq_{len(db_map) + 1}"
                db_map[first_acc] = db_id
                ET.SubElement(seq_col, "DBSequence", {"id": db_id, "accession": first_acc, "searchDatabase_ref": "SDB_1"})
    if not pt_filtered.empty:
        for gi, (_, prow) in enumerate(pt_filtered.iterrows(), 1):
            pg_name = str(prow["protein_group"]) if "protein_group" in pt_filtered.columns else f"PG_{gi}"
            first_acc = pg_name.split(";")[0] if pg_name else f"PG_{gi}"
            if first_acc not in db_map:
                db_id = f"DBSeq_{len(db_map) + 1}"
                db_map[first_acc] = db_id
                ET.SubElement(seq_col, "DBSequence", {"id": db_id, "accession": first_acc, "searchDatabase_ref": "SDB_1"})

    # Pass 2: emit ALL <Peptide> elements
    if not df.empty:
        for _, row in df.iterrows():
            seq = str(row["sequence"]) if "sequence" in df.columns else ""
            mseq = str(row["mod_sequence"]) if "mod_sequence" in df.columns else seq
            pk = (seq, mseq)
            if pk not in pep_map:
                pid = f"Pep_{len(pep_map) + 1}"
                pep_map[pk] = pid
                p_el = ET.SubElement(seq_col, "Peptide", {"id": pid})
                ET.SubElement(p_el, "PeptideSequence").text = seq
                if mseq != seq:
                    ET.SubElement(p_el, "userParam", {"name": "ModifiedSequence", "value": mseq})

    # Pass 3: emit ALL <PeptideEvidence> elements
    if not df.empty:
        prots_col = "protein_group" if "protein_group" in df.columns else ("proteins" if "proteins" in df.columns else None)
        for _, row in df.iterrows():
            pg = str(row[prots_col]) if prots_col is not None else "UNKNOWN"
            first_acc = pg.split(";")[0] if pg else "UNKNOWN"
            seq = str(row["sequence"]) if "sequence" in df.columns else ""
            mseq = str(row["mod_sequence"]) if "mod_sequence" in df.columns else seq
            ek = (pep_map[(seq, mseq)], db_map[first_acc])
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
    ET.SubElement(si, "InputSpectra", {"spectraData_ref": "SD_1"})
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
    sdb = ET.SubElement(inp, "SearchDatabase", {"id": "SDB_1", "location": "database.fasta"})
    ET.SubElement(sdb, "DatabaseName").append(ET.Element("userParam", {"name": "FASTA"}))
    sd = ET.SubElement(inp, "SpectraData", {"id": "SD_1", "location": "spectra.mzML"})
    ff = ET.SubElement(sd, "FileFormat")
    ET.SubElement(ff, "cvParam", {"cvRef": "PSI-MS", "accession": "MS:1000584", "name": "mzML format"})

    ad = ET.SubElement(dc, "AnalysisData")
    sil = ET.SubElement(ad, "SpectrumIdentificationList", {"id": "SIL_1"})
    if not df.empty:
        q_col = "precursor_q" if (result.mode == "dia" and "precursor_q" in df.columns) else "spectrum_q"
        prots_col = "protein_group" if "protein_group" in df.columns else ("proteins" if "proteins" in df.columns else None)
        for idx_r, row in df.iterrows():
            rid = str(row["run_id"]) if "run_id" in df.columns else "run_0"
            scan = str(row["scan_num"]) if "scan_num" in df.columns else str(idx_r + 1)
            sir = ET.SubElement(sil, "SpectrumIdentificationResult", {
                "id": f"SIR_{idx_r + 1}", "spectrumID": f"run={rid} scan={scan}", "spectraData_ref": "SD_1",
            })
            seq = str(row["sequence"]) if "sequence" in df.columns else ""
            mseq = str(row["mod_sequence"]) if "mod_sequence" in df.columns else seq
            pg = str(row[prots_col]) if prots_col is not None else "UNKNOWN"
            first_acc = pg.split(";")[0] if pg else "UNKNOWN"
            pid = pep_map[(seq, mseq)]
            pe_id = pe_map[(pid, db_map[first_acc])]
            z = int(row["charge"]) if ("charge" in df.columns and pd.notna(row["charge"])) else 2
            sii = ET.SubElement(sir, "SpectrumIdentificationItem", {
                "id": f"SII_{idx_r + 1}_1", "rank": "1", "chargeState": str(z),
                "experimentalMassToCharge": f"{float(row['calc_mass']) / max(1, z) + 1.007276:.6f}" if ("calc_mass" in df.columns and pd.notna(row["calc_mass"])) else "0.0",
                "peptide_ref": pid, "passThreshold": "true",
            })
            ET.SubElement(sii, "PeptideEvidenceRef", {"peptideEvidence_ref": pe_id})
            if "score" in df.columns and pd.notna(row["score"]):
                ET.SubElement(sii, "userParam", {"name": "CUPELLA:score", "value": f"{float(row['score']):.6f}"})
            if q_col in df.columns and pd.notna(row[q_col]):
                ET.SubElement(sii, "cvParam", {
                    "cvRef": "PSI-MS", "accession": "MS:1002354", "name": "PSM-level q-value",
                    "value": f"{float(row[q_col]):.6g}",
                })

    pdl = ET.SubElement(ad, "ProteinDetectionList", {"id": "PDL_1"})
    if not pt_filtered.empty:
        for gi, (_, prow) in enumerate(pt_filtered.iterrows(), 1):
            pg_name = str(prow["protein_group"]) if "protein_group" in pt_filtered.columns else f"PG_{gi}"
            first_acc = pg_name.split(";")[0] if pg_name else f"PG_{gi}"
            pag = ET.SubElement(pdl, "ProteinAmbiguityGroup", {"id": f"PAG_{gi}"})
            pdh = ET.SubElement(pag, "ProteinDetectionHypothesis", {
                "id": f"PDH_{gi}_1", "dBSequence_ref": db_map[first_acc], "passThreshold": "true",
            })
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
