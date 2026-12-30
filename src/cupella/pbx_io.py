"""Native zero-dependency Panbiota .pbx proteomics ingestion for CUPELLA.

In proteomics ``.pbx`` files, stored CSR entries represent measured linear protein
intensities and every absent CSR entry means **not measured (``NaN``), never zero**.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from ._pbx import PbxError, PbxReader, _decode_categories, is_pbx_source

if TYPE_CHECKING:
    from .engine import CupellaResult

__all__ = [
    "CupellaPbxData",
    "PbxError",
    "PbxReader",
    "combine_pbx",
    "is_pbx_source",
    "read_pbx",
]


@dataclass
class CupellaPbxData:
    """Proteomics protein-intensity matrix and metadata loaded from a Panbiota ``.pbx`` file.

    Attributes
    ----------
    protein_matrix : pd.DataFrame
        ``(n_proteins, n_samples)`` float64 DataFrame indexed by UniProt accession
        (``gene/id``, falling back to ``gene/name``) with columns from ``cell/barcode``
        (falling back to ``cell_0..``). Values are ``log2(intensity)`` when ``is_log2=True``
        else linear intensity. Absent CSR entries are strictly ``np.nan`` (never ``0.0``).
    obs : pd.DataFrame
        Per-cell/sample metadata indexed by barcode (includes ``barcode`` and available
        ``cell/*`` columns such as ``run``, ``n_proteins``, ``cell_type``, ``cluster``).
    var : pd.DataFrame
        Per-protein metadata indexed by ``protein_group`` (``gene_id``, ``gene_name``,
        ``detected``).
    meta : dict[str, Any]
        Directory metadata dictionary from the ``.pbx`` file.
    obsm : dict[str, np.ndarray]
        Optional 2D cell embeddings (such as ``X_xy`` or ``X_latent``).
    is_log2 : bool
        True when ``protein_matrix`` values are log2-transformed.
    nnz : int
        Exact number of stored sparse entries read from the ``.pbx`` file.
    """

    protein_matrix: pd.DataFrame
    obs: pd.DataFrame
    var: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)
    obsm: dict[str, np.ndarray] = field(default_factory=dict)
    is_log2: bool = True
    nnz: int = 0

    def to_result(self) -> "CupellaResult":
        """Convert this ``.pbx`` dataset into a ``CupellaResult`` with ``protein_matrix`` populated."""
        from .engine import CupellaResult

        if self.is_log2:
            prot_log2 = self.protein_matrix.copy()
        else:
            raw_vals = self.protein_matrix.to_numpy(dtype=np.float64, copy=False)
            with np.errstate(divide="ignore", invalid="ignore"):
                log2_vals = np.where(np.isfinite(raw_vals) & (raw_vals > 0.0), np.log2(raw_vals), np.nan)
            prot_log2 = pd.DataFrame(
                log2_vals,
                index=self.protein_matrix.index.copy(),
                columns=self.protein_matrix.columns.copy(),
            )

        obs_arr = np.isfinite(prot_log2.to_numpy(dtype=np.float64, copy=False)).astype(np.int32)
        prec_counts = pd.DataFrame(
            obs_arr,
            index=prot_log2.index.copy(),
            columns=prot_log2.columns.copy(),
        )
        proteins_df = self.var.copy()
        proteins_df.insert(0, "protein_group", self.var.index.astype(str))
        proteins_df["is_target"] = True
        proteins_df = proteins_df.reset_index(drop=True)

        run_meta = self.obs.copy()
        run_meta.index = pd.Index(run_meta.index.astype(str), name="run_id")

        n_prot, n_samp = prot_log2.shape
        total_entries = n_prot * n_samp
        n_obs = int(obs_arr.sum())
        diagnostics: dict[str, Any] = {
            "source_format": "pbx",
            "pbx_meta": dict(self.meta),
            "n_proteins": int(n_prot),
            "n_samples": int(n_samp),
            "nnz": int(self.nnz),
            "n_observed": n_obs,
            "n_missing": int(total_entries - n_obs),
            "completeness": float(n_obs / total_entries) if total_entries > 0 else 0.0,
        }
        return CupellaResult(
            mode="pbx",
            psms=pd.DataFrame(),
            peptides=pd.DataFrame(),
            proteins=proteins_df,
            ptm_sites=pd.DataFrame(),
            protein_matrix=prot_log2,
            precursor_counts=prec_counts,
            run_metadata=run_meta,
            diagnostics=diagnostics,
        )


def _disambiguate_single_file_labels(labels: list[str]) -> list[str]:
    """Preserve all rows/columns in a single file with guaranteed unique labels."""
    raw_set = set(labels)
    used: set[str] = set()
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in labels:
        cnt = seen.get(raw, 0)
        seen[raw] = cnt + 1
        if cnt == 0 and raw not in used:
            cand = raw
        else:
            k = cnt + 1
            cand = f"{raw}#{k}"
            while cand in used or (cand in raw_set and cand != raw):
                k += 1
                cand = f"{raw}#{k}"
        used.add(cand)
        out.append(cand)
    return out


def _load_from_reader(
    reader: PbxReader,
    *,
    log2: bool,
    require_proteomics: bool,
    cell_mask: Any = None,
) -> CupellaPbxData:
    modality = str(reader.meta.get("modality", "")).strip().lower()
    if require_proteomics and modality != "proteomics":
        raise ValueError(
            f"Expected a proteomics .pbx file (meta.modality='proteomics'), "
            f"got {reader.meta.get('modality')!r} from {reader.path!r}. "
            "Pass require_proteomics=False to load non-proteomics .pbx files."
        )

    n_cells = int(reader.n_cells)
    n_genes = int(reader.n_genes)
    if n_genes > 0 and n_cells > 0:
        has_counts = bool(reader.directory.get("counts"))
        has_gene_meta = ("gene/id" in reader.blocks) or ("gene/name" in reader.blocks)
        has_cell_meta = "cell/barcode" in reader.blocks
        if not has_counts:
            raise PbxError(
                f"Corrupt .pbx header: non-zero dimensions ({n_genes} x {n_cells}) have no 'counts' section"
            )
        if not (has_gene_meta and has_cell_meta) and (n_genes * n_cells > reader.file_length):
            raise PbxError(
                f"Corrupt .pbx header: declared dimensions ({n_genes} x {n_cells}) are unbacked by metadata blocks"
            )

    gene_names = reader.gene_names()
    raw_gene_ids = reader.gene_ids()
    protein_ids_raw = [
        gid if (isinstance(gid, str) and gid.strip()) else gname
        for gid, gname in zip(raw_gene_ids, gene_names)
    ]
    protein_ids = _disambiguate_single_file_labels(protein_ids_raw)
    barcodes_raw = reader.barcodes()
    barcodes = _disambiguate_single_file_labels(barcodes_raw)

    # Read sparse entries via pure-NumPy COO arrays (zero scipy hard dependency;
    # transparently handles Zstandard cell chunks or deflate-raw gene shards).
    cell_idx, gene_idx, data = reader.read_counts_coo_arrays()
    nnz = int(data.size)

    # CRITICAL PROTEOMICS INVARIANT: absent CSR entries are NOT MEASURED (NaN), NEVER 0.0.
    try:
        mat = np.full((n_genes, n_cells), np.nan, dtype=np.float64)
    except MemoryError as exc:
        raise PbxError(
            f"Insufficient memory to materialize dense proteomics matrix ({n_genes} x {n_cells} float64)"
        ) from exc
    if nnz > 0:
        d64 = data.astype(np.float64, copy=False)
        if log2:
            with np.errstate(divide="ignore", invalid="ignore"):
                vals = np.where(np.isfinite(d64) & (d64 > 0.0), np.log2(d64), np.nan)
        else:
            vals = d64
        mat[gene_idx, cell_idx] = vals

    prot_index = pd.Index(protein_ids, name="protein_group")
    cell_index = pd.Index(barcodes, name="barcode")
    protein_matrix = pd.DataFrame(mat, index=prot_index, columns=cell_index)

    obs_cols: dict[str, Any] = {"barcode": np.asarray(barcodes_raw, dtype=object)}
    obsm: dict[str, np.ndarray] = {}
    for col in reader.cell_columns:
        if col == "barcode":
            continue
        b = reader.blocks[f"cell/{col}"]
        arr = next(iter(reader._read_block(b["name"]).values()))
        arr_len = int(arr.shape[0]) if isinstance(arr, np.ndarray) else len(arr)
        if arr_len != n_cells:
            raise PbxError(f"Block {b['name']!r} length {arr_len} != n_cells {n_cells}")
        if "categories" in b:
            obs_cols[col] = _decode_categories(arr, b["categories"], b["name"])
        elif isinstance(arr, np.ndarray) and arr.ndim > 1:
            obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
        else:
            obs_cols[col] = arr
    lat = reader.latent()
    if lat is not None:
        if lat.ndim < 1 or int(lat.shape[0]) != n_cells:
            raise PbxError(f"Block 'latent' leading dimension {lat.shape} != n_cells {n_cells}")
        obsm["X_latent"] = lat
    obs = pd.DataFrame(obs_cols, index=cell_index)

    detected = reader.gene_detected()
    if detected is None:
        detected = np.isfinite(mat).sum(axis=1).astype(np.uint32)
    elif len(detected) != n_genes:
        raise PbxError(f"Block 'gene/detected' length {len(detected)} != n_genes {n_genes}")
    var = pd.DataFrame(
        {
            "gene_id": raw_gene_ids,
            "gene_name": gene_names,
            "detected": detected,
        },
        index=prot_index,
    )

    eff_mask: np.ndarray | None = None
    if cell_mask is not None:
        eff_mask = np.asarray(cell_mask, dtype=bool)
    elif "cell_mask" in obs.columns:
        eff_mask = np.asarray(obs["cell_mask"], dtype=bool)
    if eff_mask is not None:
        if eff_mask.ndim != 1 or eff_mask.size != n_cells:
            raise ValueError(f"cell_mask length {eff_mask.size} != n_cells {n_cells}")
        protein_matrix = protein_matrix.loc[:, eff_mask]
        obs = obs.loc[eff_mask]
        obsm = {k: v[eff_mask] for k, v in obsm.items()}
        var = var.copy()
        var["detected"] = np.isfinite(protein_matrix.to_numpy(dtype=np.float64, copy=False)).sum(axis=1).astype(np.uint32)
        nnz = int(var["detected"].sum())

    return CupellaPbxData(
        protein_matrix=protein_matrix,
        obs=obs,
        var=var,
        meta=dict(reader.meta),
        obsm=obsm,
        is_log2=bool(log2),
        nnz=nnz,
    )


def read_pbx(
    source: str | os.PathLike[str] | PbxReader | CupellaPbxData,
    *,
    log2: bool = True,
    require_proteomics: bool = True,
    cell_mask: Any = None,
) -> CupellaPbxData:
    """Read a Panbiota ``.pbx`` proteomics file or HTTP(S) Range URL into ``CupellaPbxData``.

    Parameters
    ----------
    source : str | os.PathLike | PbxReader | CupellaPbxData
        Local ``.pbx`` path, HTTP(S) Range URL, open ``PbxReader``, or existing ``CupellaPbxData``.
    log2 : bool, default True
        Return ``log2(intensity)`` values in ``protein_matrix`` (linear intensities if ``False``).
        Absent CSR entries are always ``np.nan`` (never ``0.0``).
    require_proteomics : bool, default True
        Reject non-proteomics ``.pbx`` files (where ``meta.modality != "proteomics"``) with
        ``ValueError`` unless explicitly disabled.
    """
    if isinstance(source, CupellaPbxData):
        modality = str(source.meta.get("modality", "")).strip().lower()
        if require_proteomics and modality != "proteomics":
            raise ValueError(
                f"Expected a proteomics .pbx dataset (meta.modality='proteomics'), "
                f"got {source.meta.get('modality')!r}."
            )
        base = source
        if source.is_log2 != bool(log2):
            arr = source.protein_matrix.to_numpy(dtype=np.float64, copy=False)
            if log2:
                with np.errstate(divide="ignore", invalid="ignore"):
                    conv = np.where(np.isfinite(arr) & (arr > 0.0), np.log2(arr), np.nan)
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    conv = np.where(np.isfinite(arr), np.power(2.0, arr), np.nan)
            base = CupellaPbxData(
                protein_matrix=pd.DataFrame(
                    conv,
                    index=source.protein_matrix.index.copy(),
                    columns=source.protein_matrix.columns.copy(),
                ),
                obs=source.obs.copy(),
                var=source.var.copy(),
                meta=dict(source.meta),
                obsm={k: v.copy() for k, v in source.obsm.items()},
                is_log2=bool(log2),
                nnz=int(source.nnz),
            )
        if cell_mask is not None:
            eff_mask = np.asarray(cell_mask, dtype=bool)
            if eff_mask.ndim != 1 or eff_mask.size != base.protein_matrix.shape[1]:
                raise ValueError(f"cell_mask length {eff_mask.size} != n_cells {base.protein_matrix.shape[1]}")
            pm = base.protein_matrix.loc[:, eff_mask]
            var_c = base.var.copy()
            var_c["detected"] = np.isfinite(pm.to_numpy(dtype=np.float64, copy=False)).sum(axis=1).astype(np.uint32)
            return CupellaPbxData(
                protein_matrix=pm,
                obs=base.obs.loc[eff_mask],
                var=var_c,
                meta=dict(base.meta),
                obsm={k: v[eff_mask] for k, v in base.obsm.items()},
                is_log2=base.is_log2,
                nnz=int(var_c["detected"].sum()),
            )
        return base

    if isinstance(source, PbxReader):
        return _load_from_reader(source, log2=log2, require_proteomics=require_proteomics, cell_mask=cell_mask)

    with PbxReader(source) as reader:
        return _load_from_reader(reader, log2=log2, require_proteomics=require_proteomics, cell_mask=cell_mask)


def combine_pbx(
    sources: Sequence[str | os.PathLike[str] | PbxReader | CupellaPbxData],
    *,
    log2: bool = True,
    require_proteomics: bool = True,
    join: str = "outer",
    panel_names: Sequence[str] | None = None,
) -> CupellaPbxData:
    """Combine multiple proteomics ``.pbx`` panels aligned strictly by UniProt ``gene_id``.

    Refuses ambiguous duplicate ``gene_id`` entries inside any panel with ``PbxError``
    (never silently overwrites protein rows), keeps absent entries strictly as ``NaN``,
    and preserves repeated-injection / ``cell/run`` metadata without pooling replicates.
    """
    if not sources:
        raise ValueError("combine_pbx requires at least one .pbx source")
    if join not in ("outer", "inner"):
        raise ValueError(f"join must be 'outer' or 'inner', got {join!r}")
    if panel_names is not None and len(panel_names) != len(sources):
        raise ValueError(f"panel_names length ({len(panel_names)}) != sources length ({len(sources)})")

    loaded: list[CupellaPbxData] = [
        read_pbx(src, log2=log2, require_proteomics=require_proteomics)
        for src in sources
    ]
    labels = (
        [str(p) for p in panel_names]
        if panel_names is not None
        else [f"panel_{i}" for i in range(len(loaded))]
    )

    # Strict cross-panel duplicate gene_id / protein_id guard: refuse ambiguous panels.
    panel_key_lists: list[list[str]] = []
    gene_name_map: dict[str, str] = {}
    for pname, d in zip(labels, loaded):
        raw_gids = [str(v) for v in d.var["gene_id"].tolist()]
        raw_gnames = [str(v) for v in d.var["gene_name"].tolist()]
        keys = [gid if gid.strip() else gname for gid, gname in zip(raw_gids, raw_gnames)]
        seen_k: set[str] = set()
        dups: list[str] = []
        for k, gn in zip(keys, raw_gnames):
            if k in seen_k:
                dups.append(k)
            else:
                seen_k.add(k)
                gene_name_map.setdefault(k, gn)
        if dups:
            sample_dups = sorted(set(dups))[:5]
            raise PbxError(
                f"Ambiguous duplicate protein/gene IDs in panel {pname!r}: {sample_dups}. "
                "Resolve duplicate feature IDs before cross-panel .pbx alignment."
            )
        panel_key_lists.append(keys)

    if join == "outer":
        union_keys: list[str] = []
        seen_u: set[str] = set()
        for ks in panel_key_lists:
            for k in ks:
                if k not in seen_u:
                    seen_u.add(k)
                    union_keys.append(k)
        target_keys = union_keys
    else:
        shared = set(panel_key_lists[0])
        for ks in panel_key_lists[1:]:
            shared &= set(ks)
        target_keys = [k for k in panel_key_lists[0] if k in shared]

    prot_index = pd.Index(target_keys, name="protein_group")
    mats: list[pd.DataFrame] = []
    obs_frames: list[pd.DataFrame] = []
    has_bc_overlap = sum(d.protein_matrix.shape[1] for d in loaded) != len(
        {c for d in loaded for c in d.protein_matrix.columns}
    )

    run_panel_sets = [
        set(d.obs["run"].astype(str).tolist()) if "run" in d.obs.columns else set()
        for d in loaded
    ]
    all_runs_flat = [r for s in run_panel_sets for r in s]
    has_run_overlap = len(all_runs_flat) != len(set(all_runs_flat))

    for pname, d, ks in zip(labels, loaded, panel_key_lists):
        pm = d.protein_matrix.copy()
        pm.index = pd.Index(ks, name="protein_group")
        pm = pm.reindex(prot_index)
        if has_bc_overlap:
            new_cols = pd.Index([f"{pname}:{c}" for c in pm.columns], name="barcode")
        else:
            new_cols = pd.Index(pm.columns.astype(str), name="barcode")
        pm.columns = new_cols
        mats.append(pm)

        ob = d.obs.copy()
        ob.index = new_cols
        if has_run_overlap and "run" in ob.columns:
            ob["run"] = [f"{pname}:{r}" for r in ob["run"].astype(str).tolist()]
        ob["panel"] = pname
        obs_frames.append(ob)

    combined_pm = pd.concat(mats, axis=1)
    combined_obs = pd.concat(obs_frames, axis=0)
    detected = np.isfinite(combined_pm.to_numpy(dtype=np.float64, copy=False)).sum(axis=1).astype(np.uint32)
    combined_var = pd.DataFrame(
        {
            "gene_id": target_keys,
            "gene_name": [gene_name_map.get(k, k) for k in target_keys],
            "detected": detected,
        },
        index=prot_index,
    )
    meta_out: dict[str, Any] = {
        "modality": "proteomics" if require_proteomics else str(loaded[0].meta.get("modality", "")),
        "panels": labels,
        "join": join,
    }
    return CupellaPbxData(
        protein_matrix=combined_pm,
        obs=combined_obs,
        var=combined_var,
        meta=meta_out,
        obsm={},
        is_log2=bool(log2),
        nnz=int(detected.sum()),
    )
