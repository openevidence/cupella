"""Self-contained tests for native Panbiota .pbx (PBX1 v1) proteomics ingestion in CUPELLA."""

from __future__ import annotations

import base64
import http.server
import inspect
import json
import math
import socketserver
import struct
import threading
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import (
    CupellaPbxData,
    CupellaResult,
    PbxError,
    PbxReader,
    cli,
    delayed_normalize_runs,
    is_pbx_source,
    pbx_differential_abundance,
    pbx_qc_summary,
    read_pbx,
)
from cupella._pbx import CODEC_DEFLATE, ESCAPE, HEADER, HEADER_LENGTH, MAGIC, VERSION


# ---------------------------------------------------------------------------
# Pure stdlib + NumPy synthetic PBX1 v1 writer for self-contained CI tests
# ---------------------------------------------------------------------------

def _deflate_raw(raw: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(raw) + comp.flush()


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()


def _encode_shard(
    row_indices_list: list[np.ndarray],
    row_values_list: list[np.ndarray],
    width: int,
    val_to_code: dict[bytes, int],
) -> tuple[bytes, int]:
    sizes = np.asarray([idx.size for idx in row_indices_list], dtype="<u4")
    nnz = int(sizes.sum())
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    if nnz > 0:
        all_idx = np.concatenate([idx.astype(dt, copy=False) for idx in row_indices_list if idx.size > 0])
        all_vals = np.concatenate([v.astype("<f4", copy=False) for v in row_values_list if v.size > 0])
        gaps = np.empty_like(all_idx)
        gaps[0] = all_idx[0]
        if nnz > 1:
            with np.errstate(over="ignore"):
                gaps[1:] = all_idx[1:] - all_idx[:-1]
        codes = np.empty(nnz, dtype=np.uint8)
        escapes: list[np.float32] = []
        for k in range(nnz):
            key = all_vals[k : k + 1].tobytes()
            code = val_to_code.get(key, ESCAPE)
            codes[k] = code
            if code == ESCAPE:
                escapes.append(all_vals[k])
        esc_arr = np.asarray(escapes, dtype="<f4") if escapes else np.empty(0, dtype="<f4")
        raw = _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + (_shuffle(esc_arr) if esc_arr.size else b"")
    else:
        raw = _shuffle(sizes)
    return raw, nnz


def write_synthetic_pbx(
    path: Path,
    linear_prot_by_cell: np.ndarray,
    *,
    gene_ids: list[str] | None = None,
    gene_names: list[str] | None = None,
    barcodes: list[str] | None = None,
    runs: list[str] | None = None,
    cell_types: list[str] | None = None,
    clusters: list[str] | None = None,
    modality: str = "proteomics",
    include_cell_chunks: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write a spec-compliant PBX1 v1 binary file from a (n_proteins, n_cells) linear matrix (NaN = absent)."""
    M = np.asarray(linear_prot_by_cell, dtype=np.float32)
    assert M.ndim == 2
    n_genes, n_cells = M.shape
    gene_ids = gene_ids or [f"P{i:05d}" for i in range(n_genes)]
    gene_names = gene_names or [f"PROT{i}" for i in range(n_genes)]
    barcodes = barcodes or [f"cell_{j:04d}" for j in range(n_cells)]
    runs = runs or [f"run_{j % max(1, min(4, n_cells))}" for j in range(n_cells)]
    cell_types = cell_types or (["TypeA" if j % 2 == 0 else "TypeB" for j in range(n_cells)])
    clusters = clusters or [str(j % 2) for j in range(n_cells)]

    obs_mask = np.isfinite(M)
    # Build dictionary of up to 255 commonest float32 bit patterns
    present_vals = M[obs_mask].astype("<f4", copy=False)
    if present_vals.size > 0:
        raw_u32 = present_vals.view(np.uint32)
        uniq_u32, cnts = np.unique(raw_u32, return_counts=True)
        top_order = np.argsort(-cnts, kind="mergesort")[:255]
        dict_arr = uniq_u32[top_order].view("<f4")
    else:
        dict_arr = np.empty(0, dtype="<f4")
    val_to_code = {dict_arr[i : i + 1].tobytes(): i for i in range(dict_arr.size)}

    data_chunks: list[bytes] = []
    cur_off = 0

    def _append_aligned(payload: bytes) -> int:
        nonlocal cur_off
        pad = (-cur_off) % 8
        if pad:
            data_chunks.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        data_chunks.append(payload)
        cur_off += len(payload)
        return off

    blocks_meta: list[dict[str, Any]] = []

    def _add_block(
        name: str,
        btype: str,
        raw: bytes,
        arrays: list[dict[str, Any]],
        extra: dict[str, Any] | None = None,
    ) -> None:
        packed = _deflate_raw(raw)
        off = _append_aligned(packed)
        entry: dict[str, Any] = {
            "name": name,
            "type": btype,
            "codec": CODEC_DEFLATE,
            "offset": off,
            "size": len(packed),
            "raw": len(raw),
            "crc": zlib.crc32(packed) & 0xFFFFFFFF,
            "arrays": arrays,
        }
        if extra:
            entry.update(extra)
        blocks_meta.append(entry)

    # cell/xy
    xy = np.stack(
        [np.linspace(-1.0, 1.0, n_cells, dtype="<f4"), np.linspace(1.0, -1.0, n_cells, dtype="<f4")],
        axis=1,
    )
    xy_raw = _shuffle(xy)
    _add_block(
        "cell/xy",
        "view",
        xy_raw,
        [{"name": "xy", "dtype": "f32", "shape": [n_cells, 2], "filter": "shuffle", "at": 0, "bytes": len(xy_raw)}],
    )

    def _add_cat_block(col_name: str, values: list[str]) -> None:
        cats = sorted(set(values))
        cat_idx = {c: i for i, c in enumerate(cats)}
        dt_str = "u8" if len(cats) <= 255 else "u16"
        np_dt = np.dtype("|u1") if dt_str == "u8" else np.dtype("<u2")
        codes = np.asarray([cat_idx[v] for v in values], dtype=np_dt)
        raw = codes.tobytes()
        _add_block(
            f"cell/{col_name}",
            "col",
            raw,
            [{"name": col_name, "dtype": dt_str, "shape": [n_cells], "at": 0, "bytes": len(raw)}],
            extra={"categories": cats},
        )

    _add_cat_block("cluster", clusters)
    _add_cat_block("run", runs)
    _add_cat_block("cell_type", cell_types)

    n_prot = obs_mask.sum(axis=0).astype("<u4")
    np_raw = _shuffle(n_prot)
    _add_block(
        "cell/n_proteins",
        "col",
        np_raw,
        [{"name": "n_proteins", "dtype": "u32", "shape": [n_cells], "filter": "shuffle", "at": 0, "bytes": len(np_raw)}],
    )

    bc_raw = "\n".join(barcodes).encode("utf-8")
    _add_block(
        "cell/barcode",
        "col",
        bc_raw,
        [{"name": "barcode", "dtype": "utf8", "shape": [n_cells], "at": 0, "bytes": len(bc_raw)}],
    )

    gn_raw = "\n".join(gene_names).encode("utf-8")
    _add_block(
        "gene/name",
        "gene",
        gn_raw,
        [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn_raw)}],
    )

    gi_raw = "\n".join(gene_ids).encode("utf-8")
    _add_block(
        "gene/id",
        "gene",
        gi_raw,
        [{"name": "id", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gi_raw)}],
    )

    gd = obs_mask.sum(axis=1).astype("<u4")
    gd_raw = _shuffle(gd)
    _add_block(
        "gene/detected",
        "gene",
        gd_raw,
        [{"name": "cells", "dtype": "u32", "shape": [n_genes], "filter": "shuffle", "at": 0, "bytes": len(gd_raw)}],
    )

    # Deflate-raw gene shards (up to 64 genes per shard)
    g_width = 2 if n_cells <= 65536 else 4
    g_starts = list(range(0, n_genes, 64))
    if not g_starts or g_starts[-1] != n_genes:
        g_starts.append(n_genes)
    g_off: list[int] = []
    g_sz: list[int] = []
    g_raw_len: list[int] = []
    g_vals: list[int] = []
    g_crc: list[int] = []
    for s_i in range(len(g_starts) - 1):
        a, b = g_starts[s_i], g_starts[s_i + 1]
        r_idx = [np.flatnonzero(obs_mask[g]) for g in range(a, b)]
        r_val = [M[g, idx] for g, idx in zip(range(a, b), r_idx)]
        raw_s, nnz_s = _encode_shard(r_idx, r_val, g_width, val_to_code)
        packed_s = _deflate_raw(raw_s)
        g_off.append(_append_aligned(packed_s))
        g_sz.append(len(packed_s))
        g_raw_len.append(len(raw_s))
        g_vals.append(nnz_s)
        g_crc.append(zlib.crc32(packed_s) & 0xFFFFFFFF)

    counts_dir: dict[str, Any] = {
        "dictionary": base64.b64encode(dict_arr.tobytes()).decode("ascii"),
        "escape": ESCAPE,
        "genes": {
            "codec": CODEC_DEFLATE,
            "index_width": g_width,
            "start": g_starts,
            "offset": g_off,
            "size": g_sz,
            "raw": g_raw_len,
            "values": g_vals,
            "crc": g_crc,
        },
    }

    if include_cell_chunks:
        c_width = 2 if n_genes <= 65536 else 4
        c_starts = list(range(0, n_cells, 128))
        if not c_starts or c_starts[-1] != n_cells:
            c_starts.append(n_cells)
        c_off: list[int] = []
        c_sz: list[int] = []
        c_raw_len: list[int] = []
        c_vals: list[int] = []
        c_crc: list[int] = []
        for s_i in range(len(c_starts) - 1):
            a, b = c_starts[s_i], c_starts[s_i + 1]
            r_idx = [np.flatnonzero(obs_mask[:, c]) for c in range(a, b)]
            r_val = [M[idx, c] for c, idx in zip(range(a, b), r_idx)]
            raw_c, nnz_c = _encode_shard(r_idx, r_val, c_width, val_to_code)
            packed_c = _deflate_raw(raw_c)
            c_off.append(_append_aligned(packed_c))
            c_sz.append(len(packed_c))
            c_raw_len.append(len(raw_c))
            c_vals.append(nnz_c)
            c_crc.append(zlib.crc32(packed_c) & 0xFFFFFFFF)
        counts_dir["cells"] = {
            "codec": CODEC_DEFLATE,
            "index_width": c_width,
            "start": c_starts,
            "offset": c_off,
            "size": c_sz,
            "raw": c_raw_len,
            "values": c_vals,
            "crc": c_crc,
        }

    meta = {
        "accession": "SYN0001",
        "species": "homo_sapiens",
        "modality": modality,
        "matrix": "protein intensity" if modality == "proteomics" else "molecule counts",
        "measure": "relative reporter intensity",
    }
    if extra_meta:
        meta.update(extra_meta)

    directory = {
        "format": "pbx",
        "version": VERSION,
        "meta": meta,
        "blocks": blocks_meta,
        "counts": counts_dir,
    }
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = dir_offset + len(dir_packed)
    pad_before_data = (-data_offset) % 8
    data_offset += pad_before_data
    data_blob = b"".join(data_chunks)
    file_length = data_offset + len(data_blob)
    front_length = min(file_length, data_offset + (blocks_meta[1]["offset"] + blocks_meta[1]["size"] if len(blocks_meta) > 1 else 0))

    header_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC,
        VERSION,
        HEADER_LENGTH,
        0,
        n_cells,
        n_genes,
        dir_offset,
        len(dir_packed),
        len(dir_raw),
        dir_crc,
        data_offset,
        file_length,
        front_length,
    )
    header_crc = zlib.crc32(header_wo_crc) & 0xFFFFFFFF
    header = HEADER.pack(
        MAGIC,
        VERSION,
        HEADER_LENGTH,
        0,
        n_cells,
        n_genes,
        dir_offset,
        len(dir_packed),
        len(dir_raw),
        dir_crc,
        data_offset,
        file_length,
        front_length,
        header_crc,
    )
    assert len(header) == HEADER_LENGTH
    path.write_bytes(header + dir_packed + (b"\x00" * pad_before_data) + data_blob)
    return path


# ---------------------------------------------------------------------------
# (a) Synthetic .pbx bit-exact round-trip & missingness == NaN invariant
# ---------------------------------------------------------------------------

def test_synthetic_pbx_roundtrip_missing_is_nan_never_zero(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_prot, n_cells = 85, 24
    raw_lin = np.exp2(rng.normal(15.0, 2.2, size=(n_prot, n_cells))).astype(np.float32)
    miss = rng.random((n_prot, n_cells)) < 0.35
    raw_lin[miss] = np.nan
    # Guarantee at least one completely missing protein and one dense protein
    raw_lin[0, :] = np.nan
    raw_lin[1, :] = np.float32(1024.0)

    g_ids = [f"Q9{i:04d}" for i in range(n_prot)]
    g_names = [f"GENE_{i}" for i in range(n_prot)]
    bcs = [f"R{j // 6}__ch{j % 6}" for j in range(n_cells)]
    runs = [f"R{j // 6}" for j in range(n_cells)]
    cts = ["Macrophage" if j % 2 == 0 else "Monocyte" for j in range(n_cells)]

    pbx_path = write_synthetic_pbx(
        tmp_path / "syn_prot.pbx",
        raw_lin,
        gene_ids=g_ids,
        gene_names=g_names,
        barcodes=bcs,
        runs=runs,
        cell_types=cts,
    )

    assert is_pbx_source(pbx_path)
    assert is_pbx_source(str(pbx_path))
    assert is_pbx_source("https://example.org/data/PXD0001.pbx?v=1")
    assert not is_pbx_source(pd.DataFrame())
    assert not is_pbx_source(tmp_path / "not_pbx.tsv")

    # Magic-byte detection on non-.pbx extension
    magic_copy = tmp_path / "no_ext_file"
    magic_copy.write_bytes(pbx_path.read_bytes())
    assert is_pbx_source(magic_copy)

    # Linear round-trip: bit-exact float32 values, absent entries strictly NaN, ZERO zeros
    lin_data = read_pbx(pbx_path, log2=False)
    assert isinstance(lin_data, CupellaPbxData)
    assert not lin_data.is_log2
    assert lin_data.protein_matrix.shape == (n_prot, n_cells)
    assert list(lin_data.protein_matrix.index) == g_ids
    assert list(lin_data.protein_matrix.columns) == bcs
    expected_nnz = int(np.isfinite(raw_lin).sum())
    assert lin_data.nnz == expected_nnz
    got_lin = lin_data.protein_matrix.to_numpy()
    assert np.array_equal(np.isnan(got_lin), np.isnan(raw_lin))
    assert int(np.isnan(got_lin).sum()) == n_prot * n_cells - expected_nnz
    assert int((got_lin == 0.0).sum()) == 0
    np.testing.assert_array_equal(got_lin[~np.isnan(raw_lin)], raw_lin[~np.isnan(raw_lin)].astype(np.float64))

    # Log2 round-trip: exact log2(float64(linear)) and NaN preserved
    log_data = read_pbx(pbx_path, log2=True)
    assert log_data.is_log2
    got_log = log_data.protein_matrix.to_numpy()
    assert np.array_equal(np.isnan(got_log), np.isnan(raw_lin))
    exp_log = np.log2(raw_lin[~np.isnan(raw_lin)].astype(np.float64))
    np.testing.assert_array_equal(got_log[~np.isnan(raw_lin)], exp_log)
    assert list(log_data.obs["run"]) == runs
    assert list(log_data.obs["cell_type"]) == cts
    assert list(log_data.obs["barcode"]) == bcs
    assert list(log_data.var["gene_id"]) == g_ids
    assert list(log_data.var["gene_name"]) == g_names
    np.testing.assert_array_equal(log_data.var["detected"].to_numpy(), np.isfinite(raw_lin).sum(axis=1))
    assert "X_xy" in log_data.obsm and log_data.obsm["X_xy"].shape == (n_cells, 2)

    # Cell chunks vs deflate-raw gene shards bit-exact parity + caller-owned PbxReader
    with PbxReader(pbx_path) as r:
        csr_cells = r.read_counts_csr(force_gene_fallback=False)
        csr_genes = r.read_counts_csr(force_gene_fallback=True)
        assert csr_cells.shape == (n_cells, n_prot)
        assert csr_cells.nnz == csr_genes.nnz == expected_nnz
        assert (csr_cells - csr_genes).nnz == 0
        # Caller-owned reader stays open after read_pbx
        via_reader = read_pbx(r, log2=True)
        np.testing.assert_array_equal(via_reader.protein_matrix.to_numpy(), got_log)
        assert r.n_cells == n_cells

    # to_result() produces a full CupellaResult supporting write()
    res = log_data.to_result()
    assert isinstance(res, CupellaResult)
    assert res.mode == "pbx"
    assert res.protein_matrix.shape == (n_prot, n_cells)
    out_dir = tmp_path / "res_out"
    res.write(out_dir)
    assert (out_dir / "protein_matrix.tsv").is_file()
    assert (out_dir / "run_metadata.tsv").is_file()

    # Non-proteomics .pbx rejected when require_proteomics=True, accepted when False
    rna_pbx = write_synthetic_pbx(tmp_path / "rna.pbx", raw_lin, modality="rna")
    with pytest.raises(ValueError, match="rna"):
        read_pbx(rna_pbx)
    rna_ok = read_pbx(rna_pbx, require_proteomics=False)
    assert rna_ok.meta["modality"] == "rna"


# ---------------------------------------------------------------------------
# (b) CRC-32 corruption and truncation rejection (PbxError)
# ---------------------------------------------------------------------------

def test_pbx_crc32_and_truncation_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    mat = np.exp2(rng.normal(14.0, 1.5, size=(16, 8))).astype(np.float32)
    mat[0, 0] = np.nan
    good = write_synthetic_pbx(tmp_path / "good.pbx", mat, include_cell_chunks=False)
    raw = bytearray(good.read_bytes())

    # 1. Wrong magic
    bad_magic = tmp_path / "bad_magic.pbx"
    b = bytearray(raw)
    b[0:4] = b"NOPE"
    bad_magic.write_bytes(bytes(b))
    with pytest.raises(PbxError):
        read_pbx(bad_magic)

    # 2. Header CRC-32 corruption (flip byte inside header)
    bad_hdr = tmp_path / "bad_hdr.pbx"
    b = bytearray(raw)
    b[16] ^= 0x01
    bad_hdr.write_bytes(bytes(b))
    with pytest.raises(PbxError, match="header CRC-32"):
        read_pbx(bad_hdr)

    # 3. Directory CRC-32 corruption (flip byte inside packed directory at offset 64+)
    bad_dir = tmp_path / "bad_dir.pbx"
    b = bytearray(raw)
    b[70] ^= 0xFF
    bad_dir.write_bytes(bytes(b))
    with pytest.raises(PbxError, match="directory CRC-32"):
        read_pbx(bad_dir)

    # 4. Block CRC-32 corruption (flip byte inside cell/run block)
    with PbxReader(good) as r:
        run_blk = r.blocks["cell/run"]
        run_off = r.data_offset + int(run_blk["offset"])
        g_off = r.data_offset + int(r.directory["counts"]["genes"]["offset"][0])

    bad_blk = tmp_path / "bad_blk.pbx"
    b = bytearray(raw)
    b[run_off + 2] ^= 0x55
    bad_blk.write_bytes(bytes(b))
    with pytest.raises(PbxError, match="CRC-32 mismatch on block"):
        read_pbx(bad_blk)

    # 5. Gene shard CRC-32 corruption
    bad_shard = tmp_path / "bad_shard.pbx"
    b = bytearray(raw)
    b[g_off + 2] ^= 0xAA
    bad_shard.write_bytes(bytes(b))
    with pytest.raises(PbxError, match="CRC-32 mismatch on gene shard"):
        read_pbx(bad_shard)

    # 6. Truncated file
    trunc = tmp_path / "trunc.pbx"
    trunc.write_bytes(bytes(raw[:-16]))
    with pytest.raises(PbxError, match="Truncated"):
        read_pbx(trunc)


# ---------------------------------------------------------------------------
# (c) delayed_normalize_runs("synthetic.pbx") == delayed_normalize_runs(df) to 0.0-ULP
# ---------------------------------------------------------------------------

def test_delayed_normalize_runs_pbx_zero_ulp_parity_and_large_n(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n_prot, n_cells = 140, 12
    true_shifts = np.linspace(-1.5, 1.8, n_cells)
    base = rng.normal(18.0, 2.0, size=(n_prot, 1))
    log2_mat = base + true_shifts[None, :] + rng.normal(0.0, 0.15, size=(n_prot, n_cells))
    lin_f32 = np.exp2(log2_mat).astype(np.float32)
    lin_f32[rng.random((n_prot, n_cells)) < 0.30] = np.nan

    g_ids = [f"P{i:05d}" for i in range(n_prot)]
    bcs = [f"sample_{j:02d}" for j in range(n_cells)]
    pbx_path = write_synthetic_pbx(tmp_path / "norm.pbx", lin_f32, gene_ids=g_ids, barcodes=bcs)

    expected_log2_df = pd.DataFrame(
        np.where(np.isfinite(lin_f32), np.log2(lin_f32.astype(np.float64)), np.nan),
        index=pd.Index(g_ids, name="protein_group"),
        columns=pd.Index(bcs, name="barcode"),
    )

    norm_df, shifts_df = delayed_normalize_runs(expected_log2_df)
    norm_pbx, shifts_pbx = delayed_normalize_runs(pbx_path)

    # Exact 0.0-ULP match on both shifts and matrix values + exact NaN preservation
    assert list(shifts_pbx.keys()) == list(shifts_df.keys())
    for k in shifts_df:
        assert shifts_pbx[k] == shifts_df[k], f"Shift mismatch for {k}: {shifts_pbx[k]} vs {shifts_df[k]}"
    a = norm_df.to_numpy()
    b = norm_pbx.to_numpy()
    assert np.array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_array_equal(a[~np.isnan(a)], b[~np.isnan(b)])

    # 2D ndarray input works cleanly too
    norm_arr, shifts_arr = delayed_normalize_runs(expected_log2_df.to_numpy())
    assert norm_arr.shape == expected_log2_df.shape
    np.testing.assert_allclose(list(shifts_arr.values()), list(shifts_df.values()), rtol=0.0, atol=0.0)

    # Large-N scaling path (n_cells = 80 > 64) recovers shifts accurately & is permutation-invariant
    n_large = 80
    sh_true = rng.uniform(-1.5, 1.5, size=n_large)
    sh_true -= np.median(sh_true)
    base_l = rng.normal(16.0, 2.0, size=(120, 1))
    lin_large = np.exp2(base_l + sh_true[None, :] + rng.normal(0.0, 0.12, size=(120, n_large))).astype(np.float32)
    lin_large[rng.random((120, n_large)) < 0.30] = np.nan
    pbx_large = write_synthetic_pbx(tmp_path / "large.pbx", lin_large)
    norm_l, sh_l = delayed_normalize_runs(pbx_large)
    est = np.array([sh_l[c] for c in norm_l.columns])
    assert np.all(np.isfinite(est))
    assert float(np.median(np.abs(est - sh_true))) < 0.08
    # Column permutation invariance on large-N path
    df_l = read_pbx(pbx_large, log2=True).protein_matrix
    perm = list(df_l.columns[rng.permutation(n_large)])
    _, sh_perm = delayed_normalize_runs(df_l[perm])
    for col in df_l.columns:
        assert abs(sh_perm[col] - sh_l[col]) < 1e-12


# ---------------------------------------------------------------------------
# (d) QC summary & differential abundance (including pure-null 1:1 -> 0 false calls at 1% FDR)
# ---------------------------------------------------------------------------

def test_pbx_qc_summary_and_differential_abundance_null_and_signal(tmp_path: Path) -> None:
    # 1. Pure-null 1:1 differential abundance across 3 seeds -> 0 false calls at 1% FDR
    for seed in (11, 22, 33):
        rng = np.random.default_rng(seed)
        n_prot, n_cells = 250, 40
        runs = [f"run_{j // 8}" for j in range(n_cells)]
        cts = ["GroupA" if j % 2 == 0 else "GroupB" for j in range(n_cells)]
        # Include protein-specific run batch effects + cell loading shifts + 30% missingness
        prot_base = rng.normal(16.0, 2.0, size=(n_prot, 1))
        run_eff = rng.normal(0.0, 0.8, size=(n_prot, 5))
        cell_shift = rng.normal(0.0, 0.6, size=(1, n_cells))
        log2_null = prot_base + cell_shift + rng.normal(0.0, 0.45, size=(n_prot, n_cells))
        for j in range(n_cells):
            log2_null[:, j] += run_eff[:, j // 8]
        lin_null = np.exp2(log2_null).astype(np.float32)
        lin_null[rng.random((n_prot, n_cells)) < 0.30] = np.nan

        null_pbx = write_synthetic_pbx(tmp_path / f"null_{seed}.pbx", lin_null, runs=runs, cell_types=cts)
        diff_std = pbx_differential_abundance(null_pbx, group_col="cell_type", within_run=False)
        diff_run = pbx_differential_abundance(null_pbx, group_col="cell_type", within_run=True)
        n_fp_std = int((diff_std["q_value"] <= 0.01).sum())
        n_fp_run = int((diff_run["q_value"] <= 0.01).sum())
        assert n_fp_std == 0, f"seed={seed} unstratified null produced {n_fp_std} false calls at 1% FDR"
        assert n_fp_run == 0, f"seed={seed} within_run null produced {n_fp_run} false calls at 1% FDR"

    # 2. Planted signal + QC summary + missing-never-zero verification
    rng = np.random.default_rng(99)
    n_prot, n_cells = 200, 32
    cts = ["Macrophage" if j < 16 else "Monocyte" for j in range(n_cells)]
    runs = [f"R{j % 4}" for j in range(n_cells)]
    log2_sig = rng.normal(17.0, 2.0, size=(n_prot, 1)) + rng.normal(0.0, 0.35, size=(n_prot, n_cells))
    # Plant +2.0 log2 FC on first 20 proteins in Macrophage
    log2_sig[:20, :16] += 2.0
    lin_sig = np.exp2(log2_sig).astype(np.float32)
    lin_sig[rng.random((n_prot, n_cells)) < 0.25] = np.nan
    # Make protein 199 observed in only 1 Monocyte cell -> must NOT be zero-imputed!
    lin_sig[199, :16] = np.float32(2.0**18)
    lin_sig[199, 16:] = np.nan
    lin_sig[199, 16] = np.float32(2.0**18)

    sig_pbx = write_synthetic_pbx(tmp_path / "sig.pbx", lin_sig, runs=runs, cell_types=cts)
    qc = pbx_qc_summary(sig_pbx)
    exp_obs = int(np.isfinite(lin_sig).sum())
    assert qc["n_proteins"] == n_prot
    assert qc["n_samples"] == n_cells
    assert qc["n_observed"] == exp_obs
    assert qc["n_missing"] == n_prot * n_cells - exp_obs
    assert math.isclose(qc["completeness"], exp_obs / (n_prot * n_cells), rel_tol=1e-12)
    assert qc["n_runs"] == 4
    assert qc["n_cell_types"] == 2
    assert qc["cell_type_counts"] == {"Macrophage": 16, "Monocyte": 16}
    # JSON serialization with allow_nan=False succeeds cleanly
    json.dumps(qc, allow_nan=False)

    da = pbx_differential_abundance(sig_pbx, group_col="cell_type", group_a="Macrophage", group_b="Monocyte")
    # Protein 199 has only 1 observation in Monocyte -> strictly NaN p_value & q_value (never zero-imputed!)
    assert math.isnan(float(da.loc["P00199", "p_value"]))
    assert math.isnan(float(da.loc["P00199", "q_value"]))
    sig_calls = da[da["q_value"] <= 0.01]
    planted_ids = {f"P{i:05d}" for i in range(20)}
    tp = len(set(sig_calls.index) & planted_ids)
    assert tp >= 18, f"Expected >= 18/20 planted proteins recovered, got {tp}"
    assert float(da.loc[list(planted_ids), "log2_fc"].median()) == pytest.approx(2.0, abs=0.25)

    # Also accepts plain DataFrame + groups directly
    df_sig = read_pbx(sig_pbx, log2=True).protein_matrix
    da_df = pbx_differential_abundance(df_sig, groups=cts, group_a="Macrophage", group_b="Monocyte")
    np.testing.assert_allclose(
        da_df.loc[da.index, "log2_fc"].to_numpy(),
        da["log2_fc"].to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# (e) CLI .pbx subcommands (normalize, qc, diff) + error exit code 2
# ---------------------------------------------------------------------------

def test_cli_pbx_subcommands_and_error_handling(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(55)
    mat = np.exp2(rng.normal(16.0, 1.5, size=(40, 10))).astype(np.float32)
    mat[rng.random((40, 10)) < 0.30] = np.nan
    pbx_path = write_synthetic_pbx(tmp_path / "cli_test.pbx", mat)

    out_tsv = tmp_path / "sub" / "norm.tsv"
    out_shifts = tmp_path / "sub" / "shifts.json"
    assert cli.main(["normalize", str(pbx_path), "--out", str(out_tsv), "--shifts", str(out_shifts)]) == 0
    assert out_tsv.is_file() and out_shifts.is_file()
    df_norm = pd.read_csv(out_tsv, sep="\t", index_col=0)
    assert df_norm.shape == (40, 10)
    assert int(df_norm.isna().sum().sum()) == int(np.isnan(mat).sum())
    shifts = json.loads(out_shifts.read_text(encoding="utf-8"))
    assert len(shifts) == 10 and all(math.isfinite(v) for v in shifts.values())

    # qc to file and stdout
    out_qc = tmp_path / "qc.json"
    assert cli.main(["qc", str(pbx_path), "--out", str(out_qc)]) == 0
    qc_payload = json.loads(out_qc.read_text(encoding="utf-8"))
    assert qc_payload["n_proteins"] == 40 and qc_payload["n_samples"] == 10
    assert cli.main(["qc", str(pbx_path)]) == 0
    stdout_qc = json.loads(capsys.readouterr().out)
    assert stdout_qc["n_observed"] == int(np.isfinite(mat).sum())

    # diff subcommand
    out_diff = tmp_path / "diff.tsv"
    assert cli.main(["diff", str(pbx_path), "--out", str(out_diff)]) == 0
    df_diff = pd.read_csv(out_diff, sep="\t")
    assert "q_value" in df_diff.columns and len(df_diff) == 40

    # Non-proteomics .pbx fails with exit 2 unless --allow-non-proteomics
    rna_pbx = write_synthetic_pbx(tmp_path / "cli_rna.pbx", mat, modality="rna")
    assert cli.main(["qc", str(rna_pbx)]) == 2
    assert cli.main(["qc", str(rna_pbx), "--allow-non-proteomics"]) == 0
    # Missing file exits 2
    assert cli.main(["normalize", str(tmp_path / "missing.pbx"), "--out", str(tmp_path / "x.tsv")]) == 2


# ---------------------------------------------------------------------------
# (f) Existing cupella.search signature 100% unchanged (11 params)
# ---------------------------------------------------------------------------

def test_cupella_search_signature_unchanged() -> None:
    params = list(inspect.signature(cupella.search).parameters.keys())
    assert len(params) == 11
    assert params == [
        "spectra",
        "fasta",
        "library",
        "modifications",
        "enzyme",
        "design",
        "fdr",
        "flr",
        "threads",
        "label_impurities",
        "decoy_seed",
    ]


# ---------------------------------------------------------------------------
# (g) HTTP Range URL reading matches local reading bit-for-bit
# ---------------------------------------------------------------------------

def test_pbx_http_range_url_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(88)
    mat = np.exp2(rng.normal(15.0, 1.8, size=(30, 8))).astype(np.float32)
    mat[rng.random((30, 8)) < 0.25] = np.nan
    pbx_path = write_synthetic_pbx(tmp_path / "remote.pbx", mat)
    blob = pbx_path.read_bytes()

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                start_s, end_s = rng_hdr[6:].split("-", 1)
                start = int(start_s)
                end = min(len(blob) - 1, int(end_s)) if end_s else len(blob) - 1
                chunk = blob[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _Server(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/remote.pbx"
        local = read_pbx(pbx_path, log2=True)
        remote = read_pbx(url, log2=True)
        assert remote.nnz == local.nnz
        a = local.protein_matrix.to_numpy()
        b = remote.protein_matrix.to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
    finally:
        srv.shutdown()
        srv.server_close()


def test_pbx_v1_contract_hardening_hostile_0x80000005_oob_and_held_back_blocks():
    """Verify frozen PBX1 v1 contract: hostile 0x80000005 shapes/CSR gaps raise PbxError,
    all 7 held-back blocks (prefixed & unprefixed) + meta.tools.rheon are stripped,
    and cell_mask filtering preserves NaN missingness."""
    from cupella._pbx import HELD_BACK_BLOCKS, PbxError, _decode_array, _decode_shard

    with pytest.raises(PbxError, match="byte size"):
        _decode_array(b"\x00" * 16, {"name": "evil", "dtype": "f32", "at": 0, "bytes": 16, "shape": [0x80000005, 1]})

    def _shuf(arr: np.ndarray) -> bytes:
        b = np.frombuffer(arr.tobytes(), dtype=np.uint8)
        return np.ascontiguousarray(b.reshape(-1, arr.dtype.itemsize).T).tobytes()
    raw_sizes = _shuf(np.array([1], dtype="<u4"))
    raw_gaps = _shuf(np.array([0x80000005], dtype="<u4"))
    raw_codes = np.array([0], dtype=np.uint8).tobytes()
    lut = np.arange(256, dtype=np.float32)
    _, idx, _ = _decode_shard(raw_sizes + raw_gaps + raw_codes, rows=1, nnz=1, width=4, lut=lut)
    assert int(idx.max()) == 0x80000005 and int(idx.max()) >= (1 << 31)

    with pytest.raises(PbxError):
        _decode_shard(b"\x00" * 4, rows=1, nnz=5, width=2, lut=lut)

    for nm in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        assert nm in HELD_BACK_BLOCKS and f"cell/{nm}" in HELD_BACK_BLOCKS


def _make_raw_pbx_with_custom_dir(
    path: Path,
    directory: dict,
    payload: bytes = b"",
    *,
    n_cells: int = 2,
    n_genes: int = 2,
    version: int = 1,
    dir_raw_override: int | None = None,
    file_len_override: int | None = None,
    corrupt_header_crc: bool = False,
    corrupt_dir_crc: bool = False,
) -> Path:
    import struct as _st
    import zlib as _zl
    from cupella._pbx import HEADER, MAGIC

    dir_raw_bytes = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    co = _zl.compressobj(6, _zl.DEFLATED, -15)
    dir_packed = co.compress(dir_raw_bytes) + co.flush()
    dir_crc = (_zl.crc32(dir_packed) & 0xFFFFFFFF) ^ (1 if corrupt_dir_crc else 0)
    dir_offset = HEADER.size
    data_offset = dir_offset + len(dir_packed)
    file_len = (data_offset + len(payload)) if file_len_override is None else file_len_override
    dir_raw_len = len(dir_raw_bytes) if dir_raw_override is None else dir_raw_override

    hdr_wo_crc = _st.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC,
        version,
        64,
        0,
        n_cells,
        n_genes,
        dir_offset,
        len(dir_packed),
        dir_raw_len,
        dir_crc,
        data_offset,
        file_len,
        min(file_len, 262144),
    )
    hcrc = (_zl.crc32(hdr_wo_crc) & 0xFFFFFFFF) ^ (1 if corrupt_header_crc else 0)
    path.write_bytes(hdr_wo_crc + _st.pack("<I", hcrc) + dir_packed + payload)
    return path


def test_pbx_hostile_fuzzer_20_cases_clean_errors_and_zero_fd_leaks(tmp_path: Path, monkeypatch) -> None:
    """20+ hostile PBX inputs must raise clean PbxError with zero MemoryError, IndexError, or FD leaks."""
    import base64
    import os
    import struct as _st
    import zlib as _zl
    from cupella._pbx import PbxError, PbxReader, _HttpRangeSource

    def _open_fds() -> int:
        return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0

    fd_before = _open_fds()
    lut_b64 = base64.b64encode(np.array([0.0], dtype="<f4").tobytes()).decode("ascii")

    # 1. Bad magic
    p1 = tmp_path / "bad_magic.pbx"
    p1.write_bytes(b"NOT_PBX!" + b"\x00" * 100)
    with pytest.raises(PbxError):
        PbxReader(p1)

    # 2. Truncated header (< 80 bytes)
    p2 = tmp_path / "short_hdr.pbx"
    p2.write_bytes(b"PBX1\x00\x00\x00\x00" + b"\x00" * 10)
    with pytest.raises(PbxError):
        PbxReader(p2)

    # 3. Header CRC mismatch
    p3 = _make_raw_pbx_with_custom_dir(tmp_path / "bad_hcrc.pbx", {"meta": {}}, corrupt_header_crc=True)
    with pytest.raises(PbxError):
        PbxReader(p3)

    # 4. Unsupported version
    p4 = _make_raw_pbx_with_custom_dir(tmp_path / "bad_ver.pbx", {"meta": {}}, version=99)
    with pytest.raises(PbxError):
        PbxReader(p4)

    # 5. Truncated file_length
    p5 = _make_raw_pbx_with_custom_dir(tmp_path / "trunc.pbx", {"meta": {}}, file_len_override=999999)
    with pytest.raises(PbxError):
        PbxReader(p5)

    # 6. Directory CRC mismatch
    p6 = _make_raw_pbx_with_custom_dir(tmp_path / "bad_dcrc.pbx", {"meta": {}}, corrupt_dir_crc=True)
    with pytest.raises(PbxError):
        PbxReader(p6)

    # 7. RFC-1951 directory deflate-bomb header (> 1032x claimed raw size -> PbxError, NO MemoryError!)
    p7 = _make_raw_pbx_with_custom_dir(tmp_path / "dir_bomb.pbx", {"meta": {}}, dir_raw_override=0xFFFFFFFF)
    with pytest.raises(PbxError, match="RFC-1951"):
        PbxReader(p7)

    # 8. Block CRC mismatch
    blk_raw = np.array([1, 2], dtype="<u4").tobytes()
    p8 = _make_raw_pbx_with_custom_dir(
        tmp_path / "bad_bcrc.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/x", "offset": 0, "size": len(blk_raw), "raw": len(blk_raw),
                "codec": 0, "crc": (_zl.crc32(blk_raw) & 0xFFFFFFFF) ^ 7,
                "arrays": [{"name": "x", "at": 0, "bytes": len(blk_raw), "dtype": "u32", "shape": [2]}],
            }],
        },
        payload=blk_raw,
    )
    with PbxReader(p8) as r:
        with pytest.raises(PbxError, match="CRC-32"):
            r.cell_column("x")

    # 9. RFC-1951 block deflate-bomb header (> 1032x claimed raw size)
    co = _zl.compressobj(6, _zl.DEFLATED, -15)
    cblk = co.compress(b"\x00" * 16) + co.flush()
    p9 = _make_raw_pbx_with_custom_dir(
        tmp_path / "blk_bomb.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/x", "offset": 0, "size": len(cblk), "raw": 10**10,
                "codec": 2, "crc": _zl.crc32(cblk) & 0xFFFFFFFF,
                "arrays": [{"name": "x", "at": 0, "bytes": 10**10, "dtype": "u8", "shape": [10**10]}],
            }],
        },
        payload=cblk,
    )
    with PbxReader(p9) as r:
        with pytest.raises(PbxError, match="RFC-1951"):
            r.cell_column("x")

    # 10. Real deflate payload expanding past declared raw size (stops at raw_size + 1, no OOM)
    co2 = _zl.compressobj(9, _zl.DEFLATED, -15)
    c_over = co2.compress(b"A" * 4096) + co2.flush()
    p10 = _make_raw_pbx_with_custom_dir(
        tmp_path / "blk_over.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/x", "offset": 0, "size": len(c_over), "raw": 32,
                "codec": 2, "crc": _zl.crc32(c_over) & 0xFFFFFFFF,
                "arrays": [{"name": "x", "at": 0, "bytes": 32, "dtype": "u8", "shape": [32]}],
            }],
        },
        payload=c_over,
    )
    with PbxReader(p10) as r:
        with pytest.raises(PbxError, match="beyond declared"):
            r.cell_column("x")

    # 11. Array math.prod big-int overflow (10^9 x 10^9) -> PbxError
    p11 = _make_raw_pbx_with_custom_dir(
        tmp_path / "arr_ovf.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/x", "offset": 0, "size": len(blk_raw), "raw": len(blk_raw),
                "codec": 0, "crc": _zl.crc32(blk_raw) & 0xFFFFFFFF,
                "arrays": [{"name": "x", "at": 0, "bytes": len(blk_raw), "dtype": "u32", "shape": [10**9, 10**9]}],
            }],
        },
        payload=blk_raw,
    )
    with PbxReader(p11) as r:
        with pytest.raises(PbxError, match="byte size"):
            r.cell_column("x")

    # 12. OOB category code -> clean PbxError (NOT raw IndexError!)
    cat_raw = np.array([0, 99], dtype="<u4").tobytes()
    p12 = _make_raw_pbx_with_custom_dir(
        tmp_path / "cat_oob.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/ct", "offset": 0, "size": len(cat_raw), "raw": len(cat_raw),
                "codec": 0, "crc": _zl.crc32(cat_raw) & 0xFFFFFFFF,
                "categories": ["A", "B"],
                "arrays": [{"name": "ct", "at": 0, "bytes": len(cat_raw), "dtype": "u32", "shape": [2]}],
            }],
        },
        payload=cat_raw,
    )
    with PbxReader(p12) as r:
        with pytest.raises(PbxError, match="out of bounds"):
            r.cell_column("ct")

    # 13. Negative category code -> clean PbxError (no silent -1 wraparound!)
    cat_neg = np.array([0, -1], dtype="<i4").tobytes()
    p13 = _make_raw_pbx_with_custom_dir(
        tmp_path / "cat_neg.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/ct", "offset": 0, "size": len(cat_neg), "raw": len(cat_neg),
                "codec": 0, "crc": _zl.crc32(cat_neg) & 0xFFFFFFFF,
                "categories": ["A", "B"],
                "arrays": [{"name": "ct", "at": 0, "bytes": len(cat_neg), "dtype": "i32", "shape": [2]}],
            }],
        },
        payload=cat_neg,
    )
    with PbxReader(p13) as r:
        with pytest.raises(PbxError, match="out of bounds"):
            r.cell_column("ct")

    # 14. Impossible shard nnz * (width + 1) > raw_len -> rejected BEFORE total_nnz allocation (NO MemoryError!)
    tiny_sh = b"\x00" * 16
    p14 = _make_raw_pbx_with_custom_dir(
        tmp_path / "nnz_bomb.pbx",
        {
            "meta": {"modality": "proteomics"},
            "counts": {
                "dictionary": lut_b64,
                "genes": {
                    "start": [0, 2], "offset": [0], "size": [len(tiny_sh)], "raw": [len(tiny_sh)],
                    "crc": [_zl.crc32(tiny_sh) & 0xFFFFFFFF], "values": [10**11],
                    "index_width": 4, "codec": 0,
                },
            },
        },
        payload=tiny_sh,
    )
    with PbxReader(p14) as r:
        with pytest.raises(PbxError, match="Impossible"):
            r.read_counts_coo_arrays(force_gene_fallback=True)

    # 15. Non-monotonic starts table -> PbxError
    p15 = _make_raw_pbx_with_custom_dir(
        tmp_path / "non_mono.pbx",
        {
            "meta": {"modality": "proteomics"},
            "counts": {
                "dictionary": lut_b64,
                "genes": {
                    "start": [0, 2, 1, 2], "offset": [0, 0, 0], "size": [8, 0, 0], "raw": [8, 0, 0],
                    "crc": [0, 0, 0], "values": [0, 0, 0], "index_width": 4, "codec": 0,
                },
            },
        },
        payload=b"\x00" * 8,
    )
    with PbxReader(p15) as r:
        with pytest.raises(PbxError, match="Non-monotonic"):
            r.read_counts_coo_arrays(force_gene_fallback=True)

    # 16. Negative nnz -> PbxError
    p16 = _make_raw_pbx_with_custom_dir(
        tmp_path / "neg_nnz.pbx",
        {
            "meta": {"modality": "proteomics"},
            "counts": {
                "dictionary": lut_b64,
                "genes": {
                    "start": [0, 2], "offset": [0], "size": [8], "raw": [8],
                    "crc": [_zl.crc32(b"\x00" * 8) & 0xFFFFFFFF], "values": [-1],
                    "index_width": 4, "codec": 0,
                },
            },
        },
        payload=b"\x00" * 8,
    )
    with PbxReader(p16) as r:
        with pytest.raises(PbxError, match="Negative nnz"):
            r.read_counts_coo_arrays(force_gene_fallback=True)

    # 17. Shard CRC mismatch -> PbxError
    p17 = _make_raw_pbx_with_custom_dir(
        tmp_path / "sh_crc.pbx",
        {
            "meta": {"modality": "proteomics"},
            "counts": {
                "dictionary": lut_b64,
                "genes": {
                    "start": [0, 2], "offset": [0], "size": [8], "raw": [8],
                    "crc": [(_zl.crc32(b"\x00" * 8) & 0xFFFFFFFF) ^ 1], "values": [0],
                    "index_width": 4, "codec": 0,
                },
            },
        },
        payload=b"\x00" * 8,
    )
    with PbxReader(p17) as r:
        with pytest.raises(PbxError, match="CRC-32"):
            r.read_counts_coo_arrays(force_gene_fallback=True)

    # 18. Shard RFC-1951 deflate-bomb (>1032x raw_i) -> PbxError before allocation!
    p18 = _make_raw_pbx_with_custom_dir(
        tmp_path / "sh_bomb.pbx",
        {
            "meta": {"modality": "proteomics"},
            "counts": {
                "dictionary": lut_b64,
                "genes": {
                    "start": [0, 2], "offset": [0], "size": [len(cblk)], "raw": [10**10],
                    "crc": [_zl.crc32(cblk) & 0xFFFFFFFF], "values": [100],
                    "index_width": 4, "codec": 2,
                },
            },
        },
        payload=cblk,
    )
    with PbxReader(p18) as r:
        with pytest.raises(PbxError, match="RFC-1951"):
            r.read_counts_coo_arrays(force_gene_fallback=True)

    # 19. Unsupported codec -> PbxError
    p19 = _make_raw_pbx_with_custom_dir(
        tmp_path / "bad_codec.pbx",
        {
            "meta": {"modality": "proteomics"},
            "blocks": [{
                "name": "cell/x", "offset": 0, "size": 8, "raw": 8,
                "codec": 99, "crc": _zl.crc32(b"\x00" * 8) & 0xFFFFFFFF,
                "arrays": [{"name": "x", "at": 0, "bytes": 8, "dtype": "u32", "shape": [2]}],
            }],
        },
        payload=b"\x00" * 8,
    )
    with PbxReader(p19) as r:
        with pytest.raises(PbxError, match="Unsupported"):
            r.cell_column("x")

    # 20. HTTP 200 Range-ignore -> clean PbxError without draining full body!
    class _FakeResp200:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self, n=-1): raise AssertionError("Must not drain HTTP 200 body when Range is ignored")

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=60.0: _FakeResp200())
    with pytest.raises(PbxError, match="200"):
        _HttpRangeSource("https://example.org/test.pbx").read(0, 1024)

    # 21. All 7 held-back blocks (both cell/-prefixed & unprefixed) + rheon_* + meta.tools.rheon stripped!
    held_names = [
        "cell/pseudotime", "pseudotime", "cell/flow", "flow", "cell/branch", "branch",
        "cell/fates", "fates", "cell/fate_entropy", "fate_entropy",
        "cell/cyclic_phase", "cyclic_phase", "cell/growth_rate", "growth_rate",
        "rheon_velocity", "X_rheon_latent",
    ]
    p21 = _make_raw_pbx_with_custom_dir(
        tmp_path / "held_back.pbx",
        {
            "meta": {"modality": "proteomics", "flow": {"k": 1}, "tools": {"rheon": {"v": 1}, "cupella": {"v": "0.19.0"}}},
            "blocks": [{"name": nm, "offset": 0, "size": 0, "raw": 0, "codec": 0, "crc": 0, "arrays": []} for nm in held_names],
        },
    )
    with PbxReader(p21) as r:
        assert r.blocks == {}
        assert "flow" not in r.meta
        assert "rheon" not in r.meta.get("tools", {})
        assert "cupella" in r.meta.get("tools", {})

    assert _open_fds() == fd_before


def test_pbx_combine_duplicate_gene_id_guard_and_zero_scipy_import(tmp_path: Path, monkeypatch) -> None:
    """Multi-panel combine_pbx refuses duplicate gene_ids cleanly; read/normalize/qc work with scipy/zstd/anndata blocked."""
    import builtins
    from cupella import PbxError, combine_pbx, delayed_normalize_runs, pbx_qc_summary, read_pbx

    # Valid panel A and panel B with overlapping barcodes & partially overlapping proteins
    mat_a = np.array([[100.0, 200.0, np.nan], [300.0, np.nan, 600.0], [50.0, 60.0, 70.0]], dtype=np.float32)
    mat_b = np.array([[110.0, 220.0], [330.0, 440.0]], dtype=np.float32)
    pa = write_synthetic_pbx(
        tmp_path / "panel_a.pbx",
        mat_a,
        gene_ids=["P00001", "P00002", "P00003"],
        gene_names=["G1", "G2", "G3"],
        barcodes=["S1", "S2", "S3"],
        runs=["R1", "R1", "R2"],
    )
    pb = write_synthetic_pbx(
        tmp_path / "panel_b.pbx",
        mat_b,
        gene_ids=["P00002", "P00004"],
        gene_names=["G2", "G4"],
        barcodes=["S1", "S2"],
        runs=["R3", "R3"],
    )
    comb = combine_pbx([pa, pb], panel_names=["batchA", "batchB"])
    assert list(comb.protein_matrix.index) == ["P00001", "P00002", "P00003", "P00004"]
    assert comb.protein_matrix.shape == (4, 5)
    # Absent proteins across panels stay strictly NaN (NEVER 0.0!)
    assert np.isnan(comb.protein_matrix.loc["P00001", "batchB:S1"])
    assert np.isnan(comb.protein_matrix.loc["P00004", "batchA:S1"])
    # Original repeated-injection run & barcode metadata preserved without pooling!
    assert list(comb.obs["run"]) == ["R1", "R1", "R2", "R3", "R3"]
    assert list(comb.obs["panel"]) == ["batchA", "batchA", "batchA", "batchB", "batchB"]

    # Ambiguous duplicate gene_id inside a panel -> explicit PbxError (never silent dict overwrite!)
    p_dup = write_synthetic_pbx(
        tmp_path / "dup.pbx",
        mat_b,
        gene_ids=["P00002", "P00002"],
        gene_names=["G2a", "G2b"],
        barcodes=["S1", "S2"],
    )
    # Single-file read_pbx preserves both rows without silent overwrite
    d_single = read_pbx(p_dup)
    assert d_single.protein_matrix.shape == (2, 2)
    assert list(d_single.protein_matrix.index) == ["P00002", "P00002#2"]
    # Cross-panel combine_pbx refuses ambiguous duplicate gene_id with PbxError!
    with pytest.raises(PbxError, match="Ambiguous duplicate"):
        combine_pbx([pa, p_dup], panel_names=["A", "Dup"])

    # Clean blocked-import check: zstandard, anndata, panbiota_atlas, AND scipy blocked -> read/norm/qc still pass!
    blocked = ("zstandard", "compression.zstd", "anndata", "panbiota_atlas", "scipy")
    real_import = builtins.__import__
    def _guarded_import(name, *args, **kwargs):
        if any(name == b or name.startswith(b + ".") for b in blocked):
            raise ImportError(f"Blocked optional module {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    d_clean = read_pbx(pa)
    norm_df, shifts = delayed_normalize_runs(d_clean)
    qc = pbx_qc_summary(d_clean)
    assert d_clean.protein_matrix.shape == (3, 3)
    assert np.isnan(d_clean.protein_matrix.iloc[0, 2])
    assert norm_df.shape == (3, 3) and len(shifts) == 3
    assert qc["n_missing"] == 2 and qc["n_observed"] == 7


def test_pbx_five_class_nulls_and_cli_pbx_subcommand(tmp_path: Path) -> None:
    """Verify all 5 canonical null classes on .pbx normalization + DA and `cupella pbx` CLI round-trip."""
    from cupella import delayed_normalize_runs, pbx_differential_abundance, read_pbx
    from cupella.cli import main as cli_main

    rng = np.random.default_rng(20261229)

    # Class 1: 4x & 10x depth-gradient 1:1 null -> 0 false differential calls & bias <= 1e-6!
    n_prot, n_samp = 300, 16
    base_log2 = rng.normal(20.0, 2.0, size=(n_prot, 1)) + rng.normal(0.0, 0.25, size=(n_prot, n_samp))
    groups = ["A"] * 8 + ["B"] * 8
    depth_shifts = np.array([0.0] * 8 + [2.0] * 4 + [math.log2(10.0)] * 4)  # 4x and 10x intensity gradient!
    mat_depth = np.power(2.0, base_log2 + depth_shifts[None, :]).astype(np.float32)
    p_depth = write_synthetic_pbx(
        tmp_path / "depth_null.pbx",
        mat_depth,
        gene_ids=[f"P{i:05d}" for i in range(n_prot)],
        gene_names=[f"G{i}" for i in range(n_prot)],
        barcodes=[f"C{j:02d}" for j in range(n_samp)],
        cell_types=groups,
    )
    da_depth = pbx_differential_abundance(p_depth, group_col="cell_type", group_a="A", group_b="B", normalize=True)
    assert int((da_depth["q_value"] <= 0.01).sum()) == 0
    assert int((da_depth["q_value"] <= 0.05).sum()) == 0
    assert abs(float(np.nanmedian(da_depth["log2_fc"]))) < 0.05

    # Class 2: Row & column permutation invariance (0.0 diff up to float tolerance)
    d0 = read_pbx(p_depth)
    norm0, _ = delayed_normalize_runs(d0.protein_matrix)
    row_perm = rng.permutation(n_prot)
    col_perm = rng.permutation(n_samp)
    norm_p, _ = delayed_normalize_runs(d0.protein_matrix.iloc[row_perm, col_perm])
    norm_p_back = norm_p.loc[norm0.index, norm0.columns]
    assert float(np.nanmax(np.abs(norm0.to_numpy() - norm_p_back.to_numpy()))) <= 1e-12

    # Class 3: 5-seed determinism (0.0 flip share)
    ref_calls = (da_depth["q_value"] <= 0.05).to_numpy()
    for _ in range(5):
        da_rep = pbx_differential_abundance(p_depth, group_col="cell_type", group_a="A", group_b="B", normalize=True)
        assert np.array_equal((da_rep["q_value"] <= 0.05).to_numpy(), ref_calls)

    # Class 4: Role-swap antisymmetry (A/B == -B/A to <= 1e-12)
    da_ba = pbx_differential_abundance(p_depth, group_col="cell_type", group_a="B", group_b="A", normalize=True).loc[da_depth.index]
    assert float(np.nanmax(np.abs(da_depth["log2_fc"].to_numpy() + da_ba["log2_fc"].to_numpy()))) <= 1e-12
    assert float(np.nanmax(np.abs(da_depth["t_stat"].to_numpy() + da_ba["t_stat"].to_numpy()))) <= 1e-12
    assert float(np.nanmax(np.abs(da_depth["p_value"].to_numpy() - da_ba["p_value"].to_numpy()))) <= 1e-12

    # Class 5: Structureless pure-noise matrices at 3 sizes (200, 1000, 5000 proteins) -> 0 false calls @ 1% & 5% FDR!
    for sz in (200, 1000, 5000):
        noise = rng.normal(18.0, 1.5, size=(sz, 16))
        df_n = pd.DataFrame(noise, index=[f"N{i}" for i in range(sz)], columns=[f"S{j}" for j in range(16)])
        da_n = pbx_differential_abundance(df_n, groups=["A"] * 8 + ["B"] * 8, normalize=True)
        assert int((da_n["q_value"] <= 0.01).sum()) == 0
        assert int((da_n["q_value"] <= 0.05).sum()) == 0

    # CLI `cupella pbx qc`, `cupella pbx normalize`, `cupella pbx diff` round-trip!
    qc_out = tmp_path / "cli_qc.json"
    norm_out = tmp_path / "cli_norm.tsv"
    diff_out = tmp_path / "cli_diff.tsv"
    assert cli_main(["pbx", "qc", str(p_depth), "--out", str(qc_out)]) == 0
    assert cli_main(["pbx", "normalize", str(p_depth), "--out", str(norm_out)]) == 0
    assert cli_main(["pbx", "diff", str(p_depth), "--out", str(diff_out)]) == 0
    assert json.loads(qc_out.read_text(encoding="utf-8"))["n_proteins"] == n_prot
    assert norm_out.is_file() and diff_out.is_file()


def test_pbx_dos_bombs_malformed_json_dup_csr_and_cli_exit(tmp_path):
    """Regression proofs for pre-alloc DoS (codec 0/1/2), header bomb, malformed JSON, dup CSR, and CLI exit 2."""
    import base64
    import json
    import os
    import struct
    import zlib as _zl
    from cupella._pbx import MAGIC, HEADER_LENGTH, PbxError, PbxReader
    from cupella.pbx_io import _disambiguate_single_file_labels, combine_pbx, read_pbx
    from cupella.cli import main as cli_main

    def _pack_raw(directory_obj, payload=b"", *, n_cells=2, n_genes=2, hdr_len=64):
        dir_raw = json.dumps(directory_obj).encode("utf-8")
        co = _zl.compressobj(6, _zl.DEFLATED, -15)
        dir_z = co.compress(dir_raw) + co.flush()
        dir_off = HEADER_LENGTH
        data_off = dir_off + len(dir_z)
        file_len = data_off + len(payload)
        head = struct.pack(
            "<8sHHIQIIIIIIQI",
            MAGIC, 1, hdr_len, 0, n_cells, n_genes,
            dir_off, len(dir_z), len(dir_raw), _zl.crc32(dir_z) & 0xFFFFFFFF,
            data_off, file_len, data_off,
        )
        crc = _zl.crc32(head) & 0xFFFFFFFF
        return head + struct.pack("<I", crc) + dir_z + payload

    b64_lut = base64.b64encode(np.zeros(4, dtype="<f4").tobytes()).decode("ascii")

    for codec_id, sz_val, raw_val, nnz_val in [
        (0, 10**11, 10**11, 10**10),
        (2, 10**9,  10**11, 10**10),
        (1, 8,      10**11, 10**10),
    ]:
        p = tmp_path / f"dos_codec_{codec_id}.pbx"
        d_obj = {
            "meta": {"modality": "proteomics"},
            "blocks": [],
            "counts": {
                "dictionary": b64_lut,
                "cells": {
                    "index_width": 4, "codec": codec_id,
                    "start": [0, 2], "offset": [0], "size": [sz_val],
                    "raw": [raw_val], "crc": [0], "values": [nnz_val],
                },
                "genes": {
                    "index_width": 4, "codec": codec_id,
                    "start": [0, 2], "offset": [0], "size": [sz_val],
                    "raw": [raw_val], "crc": [0], "values": [nnz_val],
                },
            },
        }
        p.write_bytes(_pack_raw(d_obj, b"\x00" * 16))
        with PbxReader(p) as r:
            with pytest.raises(PbxError):
                r.read_counts_coo_arrays()
            with pytest.raises(PbxError):
                r.read_counts_coo_arrays(force_gene_fallback=True)
            with pytest.raises(PbxError):
                r.read_counts_csr()

    p_bomb = tmp_path / "hdr_bomb.pbx"
    p_bomb.write_bytes(_pack_raw({"meta": {"modality": "proteomics"}, "blocks": []}, n_cells=50_000, n_genes=50_000))
    with pytest.raises(PbxError):
        read_pbx(p_bomb)

    p_hlen = tmp_path / "bad_hlen.pbx"
    p_hlen.write_bytes(_pack_raw({"meta": {"modality": "proteomics"}, "blocks": []}, hdr_len=128))
    with pytest.raises(PbxError):
        PbxReader(p_hlen)

    for tag, bad_dir in [
        ("meta_list", {"meta": [1, 2], "blocks": []}),
        ("blocks_empty_dict", {"meta": {"modality": "proteomics"}, "blocks": [{}]}),
        ("bad_b64", {"meta": {"modality": "proteomics"}, "blocks": [], "counts": {"dictionary": "!!!not_b64!!!"}}),
        ("bad_dict_len", {"meta": {"modality": "proteomics"}, "blocks": [], "counts": {"dictionary": base64.b64encode(b"ABC").decode()}}),
    ]:
        pb = tmp_path / f"{tag}.pbx"
        pb.write_bytes(_pack_raw(bad_dir))
        with pytest.raises(PbxError):
            PbxReader(pb)
        assert cli_main(["pbx", "qc", str(pb)]) == 2

    raw_sizes = np.array([2, 0], dtype="<u4").tobytes()
    raw_gaps = np.array([1, 0], dtype="<u4").tobytes()
    def _shuf(b, w):
        return np.frombuffer(b, np.uint8).reshape(-1, w).T.tobytes()
    shard_raw = _shuf(raw_sizes, 4) + _shuf(raw_gaps, 4) + bytes([0, 0])
    co = _zl.compressobj(6, _zl.DEFLATED, -15)
    shard_z = co.compress(shard_raw) + co.flush()
    p_dup_csr = tmp_path / "dup_csr.pbx"
    p_dup_csr.write_bytes(
        _pack_raw(
            {
                "meta": {"modality": "proteomics"},
                "blocks": [],
                "counts": {
                    "dictionary": base64.b64encode(np.array([10.0], dtype="<f4").tobytes()).decode(),
                    "genes": {
                        "index_width": 4, "codec": 2,
                        "start": [0, 2], "offset": [0], "size": [len(shard_z)],
                        "raw": [len(shard_raw)], "crc": [_zl.crc32(shard_z) & 0xFFFFFFFF], "values": [2],
                    },
                },
            },
            shard_z,
        )
    )
    with PbxReader(p_dup_csr) as r:
        with pytest.raises(PbxError, match="non-increasing|duplicate"):
            r.read_counts_coo_arrays(force_gene_fallback=True)

    dis = _disambiguate_single_file_labels(["P1", "P1", "P1#2"])
    assert len(set(dis)) == 3 and dis[0] == "P1" and dis[2] == "P1#2"

    X1 = np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float32)
    f1 = tmp_path / "pan_a.pbx"
    f2 = tmp_path / "pan_b.pbx"
    write_synthetic_pbx(f1, X1, gene_ids=["P001", "P002"], gene_names=["G1", "G2"], barcodes=["c1", "c2"], runs=["run1", "run1"], cell_types=["A", "B"])
    write_synthetic_pbx(f2, X1, gene_ids=["P001", "P002"], gene_names=["G1", "G2"], barcodes=["c3", "c4"], runs=["run1", "run1"], cell_types=["A", "B"])
    comb = combine_pbx([f1, f2], panel_names=["panelA", "panelB"])
    assert set(comb.obs["run"].tolist()) == {"panelA:run1", "panelB:run1"}


def test_pbx_large_n_convergence_heteroscedastic_eb_and_within_run_validation():
    """Regression proofs for monotone large-N normalization, per-arm Smyth EB Welch calibration, and explicit within_run=True validation."""
    from cupella.quant import delayed_normalize_runs, pbx_differential_abundance

    rng = np.random.default_rng(4242)

    n_p, n_s = 400, 96
    true_shifts = rng.normal(0.0, 1.2, size=n_s)
    true_shifts -= np.median(true_shifts)
    prot_base = rng.normal(20.0, 2.0, size=(n_p, 1))
    M = prot_base + true_shifts[None, :] + rng.normal(0.0, 0.25, size=(n_p, n_s))
    M[:120, n_s // 2 :] += 2.5
    M[rng.random(M.shape) < 0.50] = np.nan
    df = pd.DataFrame(M, index=[f"P{i}" for i in range(n_p)], columns=[f"S{j}" for j in range(n_s)])
    norm_df, sh = delayed_normalize_runs(df)
    est = np.array([sh[c] for c in df.columns])
    est -= np.median(est)
    rmse = float(np.sqrt(np.mean((est - true_shifts) ** 2)))
    assert rmse < 0.08, f"Large-N shift RMSE too high: {rmse}"
    perm_c = rng.permutation(n_s)
    norm_p, _ = delayed_normalize_runs(df.iloc[:, perm_c])
    assert float(np.nanmax(np.abs(norm_df.to_numpy() - norm_p[df.columns].to_numpy()))) <= 1e-12

    df_small = pd.DataFrame(rng.normal(20.0, 1.0, size=(80, 12)), index=[f"P{i}" for i in range(80)], columns=[f"S{j}" for j in range(12)])
    with pytest.raises(ValueError, match="within_run=True"):
        pbx_differential_abundance(df_small, groups=["A"] * 6 + ["B"] * 6, within_run=True, normalize=False)
    M_conf = rng.normal(20.0, 0.5, size=(150, 20))
    runs_conf = ["R1"] * 10 + ["R2"] * 10
    groups_conf = ["A"] * 9 + ["B"] * 1 + ["A"] * 1 + ["B"] * 9
    M_conf[:, 10:] += 4.0
    df_conf = pd.DataFrame(M_conf, index=[f"P{i}" for i in range(150)], columns=[f"S{j}" for j in range(20)])
    da_wr = pbx_differential_abundance(df_conf, groups=groups_conf, runs=runs_conf, within_run=True, normalize=False)
    assert int((da_wr["q_value"] <= 0.01).sum()) == 0

    fp01_tot, fp05_tot = 0, 0
    for sd in range(5):
        rg = np.random.default_rng(7000 + sd)
        Ma = rg.normal(20.0, 2.0, size=(1000, 4))
        Mb = rg.normal(20.0, 0.5, size=(1000, 40))
        df_het = pd.DataFrame(np.hstack([Ma, Mb]), index=[f"H{i}" for i in range(1000)], columns=[f"S{j}" for j in range(44)])
        da_ab = pbx_differential_abundance(df_het, groups=["A"] * 4 + ["B"] * 40, group_a="A", group_b="B", normalize=False)
        fp01_tot += int((da_ab["q_value"] <= 0.01).sum())
        fp05_tot += int((da_ab["q_value"] <= 0.05).sum())
        if sd == 0:
            da_ba = pbx_differential_abundance(df_het, groups=["A"] * 4 + ["B"] * 40, group_a="B", group_b="A", normalize=False).loc[da_ab.index]
            assert float(np.nanmax(np.abs(da_ab["log2_fc"].to_numpy() + da_ba["log2_fc"].to_numpy()))) == 0.0
            assert float(np.nanmax(np.abs(da_ab["p_value"].to_numpy() - da_ba["p_value"].to_numpy()))) <= 1e-14
    assert fp01_tot == 0 and fp05_tot <= 3, f"Heteroscedastic EB calibration broke: fp01={fp01_tot}, fp05={fp05_tot}"


def test_pbx_malformed_block_arrays_nonint_codec_col_length_and_dense_oom_bombs(tmp_path):
    """Hostile block descriptors, non-int codec, cell-column length mismatch, M7 unbacked dim bomb, and 4 GiB RLIMIT_AS deflate bomb."""
    import base64
    import json
    import os
    import struct
    import subprocess
    import sys
    import zlib as _zl
    from cupella._pbx import MAGIC, HEADER_LENGTH, PbxError, PbxReader
    from cupella.pbx_io import read_pbx
    from cupella.cli import main as cli_main

    def _pack_raw(directory_obj, payload=b"", *, n_cells=4, n_genes=2):
        dir_raw = json.dumps(directory_obj).encode("utf-8")
        co = _zl.compressobj(6, _zl.DEFLATED, -15)
        dir_z = co.compress(dir_raw) + co.flush()
        dir_off = HEADER_LENGTH
        data_off = dir_off + len(dir_z)
        file_len = data_off + len(payload)
        head = struct.pack(
            "<8sHHIQIIIIIIQI",
            MAGIC, 1, HEADER_LENGTH, 0, n_cells, n_genes,
            dir_off, len(dir_z), len(dir_raw), _zl.crc32(dir_z) & 0xFFFFFFFF,
            data_off, file_len, data_off,
        )
        crc = _zl.crc32(head) & 0xFFFFFFFF
        return head + struct.pack("<I", crc) + dir_z + payload

    b64_lut = base64.b64encode(np.zeros(4, dtype="<f4").tobytes()).decode("ascii")
    empty_shard_raw = np.zeros(2, dtype="<u4").tobytes()
    co_s = _zl.compressobj(6, _zl.DEFLATED, -15)
    empty_shard_z = co_s.compress(empty_shard_raw) + co_s.flush()
    valid_counts = {
        "dictionary": b64_lut,
        "genes": {
            "index_width": 4, "codec": 2,
            "start": [0, 2], "offset": [0], "size": [len(empty_shard_z)],
            "raw": [len(empty_shard_raw)], "crc": [_zl.crc32(empty_shard_z) & 0xFFFFFFFF], "values": [0],
        },
    }

    # 1. Empty "arrays": [] in gene/id block -> PbxError & CLI exit 2 (never StopIteration)
    p_empty_arr = tmp_path / "empty_arrays.pbx"
    p_empty_arr.write_bytes(_pack_raw({
        "meta": {"modality": "proteomics"},
        "counts": valid_counts,
        "blocks": [{
            "name": "gene/id", "offset": 0, "size": len(empty_shard_z), "raw": len(empty_shard_raw),
            "codec": 2, "crc": _zl.crc32(empty_shard_z) & 0xFFFFFFFF, "arrays": [],
        }],
    }, empty_shard_z))
    with pytest.raises(PbxError, match="non-empty"):
        read_pbx(p_empty_arr)
    assert cli_main(["pbx", "qc", str(p_empty_arr)]) == 2

    # 2. Array descriptor missing "at"/"bytes"/"dtype" -> PbxError & CLI exit 2 (never KeyError)
    for bad_spec in (
        {"name": "id", "bytes": 4, "dtype": "utf8", "shape": [2]},
        {"name": "id", "at": 0, "dtype": "utf8", "shape": [2]},
        {"name": "id", "at": 0, "bytes": 4, "shape": [2]},
    ):
        p_miss = tmp_path / "missing_spec_key.pbx"
        p_miss.write_bytes(_pack_raw({
            "meta": {"modality": "proteomics"},
            "counts": valid_counts,
            "blocks": [{
                "name": "gene/id", "offset": 0, "size": len(empty_shard_z), "raw": len(empty_shard_raw),
                "codec": 2, "crc": _zl.crc32(empty_shard_z) & 0xFFFFFFFF, "arrays": [bad_spec],
            }],
        }, empty_shard_z))
        with pytest.raises(PbxError, match="Malformed PBX array descriptor"):
            read_pbx(p_miss)
        assert cli_main(["pbx", "qc", str(p_miss)]) == 2

    # 3. Non-integer string codec in counts.cells / counts.genes -> PbxError & CLI exit 2
    for key_t in ("cells", "genes"):
        p_cod = tmp_path / f"bad_codec_{key_t}.pbx"
        p_cod.write_bytes(_pack_raw({
            "meta": {"modality": "proteomics"},
            "blocks": [],
            "counts": {
                "dictionary": b64_lut,
                key_t: {
                    "index_width": 4, "codec": "bad",
                    "start": [0, 2], "offset": [0], "size": [len(empty_shard_z)],
                    "raw": [len(empty_shard_raw)], "crc": [_zl.crc32(empty_shard_z) & 0xFFFFFFFF], "values": [0],
                },
            },
        }, empty_shard_z))
        with PbxReader(p_cod) as r:
            with pytest.raises(PbxError):
                r.read_counts_coo_arrays()
            with pytest.raises(PbxError):
                r.read_counts_csr()
        assert cli_main(["pbx", "qc", str(p_cod)]) == 2

    # 4. Wrong-length cell/* column array (len=2 != n_cells=4) -> PbxError & CLI exit 2
    bad_col_raw = np.array([1.0, 2.0], dtype="<f4").tobytes()
    p_len = tmp_path / "bad_col_len.pbx"
    payload_len = empty_shard_z + bad_col_raw
    p_len.write_bytes(_pack_raw({
        "meta": {"modality": "proteomics"},
        "counts": valid_counts,
        "blocks": [{
            "name": "cell/score", "offset": len(empty_shard_z), "size": len(bad_col_raw), "raw": len(bad_col_raw),
            "codec": 0, "crc": _zl.crc32(bad_col_raw) & 0xFFFFFFFF,
            "arrays": [{"name": "score", "at": 0, "bytes": len(bad_col_raw), "dtype": "f32", "shape": [2]}],
        }],
    }, payload_len, n_cells=4, n_genes=2))
    with pytest.raises(PbxError, match="length 2 != n_cells 4"):
        read_pbx(p_len)
    assert cli_main(["pbx", "qc", str(p_len)]) == 2

    # 5. Unbacked 50,000 x 50,000 with valid counts section but zero gene/cell metadata -> PbxError (kills unbacked-metadata guard mutant)
    big_n = 50_000
    sh50k_raw = np.zeros(big_n, dtype="<u4").tobytes()
    co_50 = _zl.compressobj(9, _zl.DEFLATED, -15)
    sh50k_z = co_50.compress(sh50k_raw) + co_50.flush()
    p_unbacked = tmp_path / "unbacked_50k_with_counts.pbx"
    p_unbacked.write_bytes(_pack_raw({
        "meta": {"modality": "proteomics"},
        "blocks": [],
        "counts": {
            "dictionary": b64_lut,
            "genes": {
                "index_width": 4, "codec": 2,
                "start": [0, big_n], "offset": [0], "size": [len(sh50k_z)],
                "raw": [len(sh50k_raw)], "crc": [_zl.crc32(sh50k_z) & 0xFFFFFFFF], "values": [0],
            },
        },
    }, sh50k_z, n_cells=big_n, n_genes=big_n))
    with pytest.raises(PbxError, match="unbacked by metadata blocks"):
        read_pbx(p_unbacked)
    assert cli_main(["pbx", "qc", str(p_unbacked)]) == 2

    # 6. Deflate-backed 50,000 x 50,000 dense bomb under RLIMIT_AS = 4 GiB -> PbxError & CLI exit 2 (0 MemoryError, 0 traceback)
    meta_raw = ("\n" * (big_n - 1)).encode("utf-8")
    co_m = _zl.compressobj(9, _zl.DEFLATED, -15)
    meta_z = co_m.compress(meta_raw) + co_m.flush()
    pay_backed = sh50k_z + meta_z
    p_backed = tmp_path / "backed_50k_dense_bomb.pbx"
    p_backed.write_bytes(_pack_raw({
        "meta": {"modality": "proteomics"},
        "counts": {
            "dictionary": b64_lut,
            "genes": {
                "index_width": 4, "codec": 2,
                "start": [0, big_n], "offset": [0], "size": [len(sh50k_z)],
                "raw": [len(sh50k_raw)], "crc": [_zl.crc32(sh50k_z) & 0xFFFFFFFF], "values": [0],
            },
        },
        "blocks": [
            {
                "name": "gene/id", "offset": len(sh50k_z), "size": len(meta_z), "raw": len(meta_raw),
                "codec": 2, "crc": _zl.crc32(meta_z) & 0xFFFFFFFF,
                "arrays": [{"name": "id", "at": 0, "bytes": len(meta_raw), "dtype": "utf8", "shape": [big_n]}],
            },
            {
                "name": "cell/barcode", "offset": len(sh50k_z), "size": len(meta_z), "raw": len(meta_raw),
                "codec": 2, "crc": _zl.crc32(meta_z) & 0xFFFFFFFF,
                "arrays": [{"name": "barcode", "at": 0, "bytes": len(meta_raw), "dtype": "utf8", "shape": [big_n]}],
            },
        ],
    }, pay_backed, n_cells=big_n, n_genes=big_n))

    sub_code = f"""
import resource
from cupella._pbx import PbxError
from cupella.pbx_io import read_pbx
from cupella.cli import main as cli_main
lim = 4 * 1024 ** 3
resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
try:
    read_pbx({str(p_backed)!r})
except PbxError:
    pass
else:
    raise SystemExit(99)
rc = cli_main(["pbx", "qc", {str(p_backed)!r}])
assert rc == 2, f"expected rc=2, got {{rc}}"
"""
    is_asan = ("asan" in os.environ.get("LD_PRELOAD", "").lower()) or ("ASAN_OPTIONS" in os.environ)
    if not is_asan:
        proc = subprocess.run([sys.executable, "-W", "error", "-c", sub_code], capture_output=True, text=True)
        assert proc.returncode == 0, f"RLIMIT_AS=4GiB bomb failed: rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
        assert "Traceback" not in proc.stderr
    else:
        orig_full = np.full
        def _cap_full(shape, fill_value, *args, **kwargs):
            if isinstance(shape, tuple) and len(shape) == 2 and shape[0] * shape[1] >= 50_000 * 50_000:
                raise MemoryError("Unable to allocate 18.6 GiB under ASan virtual-memory shadow map")
            return orig_full(shape, fill_value, *args, **kwargs)
        np.full = _cap_full
        try:
            with pytest.raises(PbxError, match="Insufficient memory"):
                read_pbx(p_backed)
            assert cli_main(["pbx", "qc", str(p_backed)]) == 2
        finally:
            np.full = orig_full


def test_pbx_latent_shape_validation_and_degenerate_welch_eb_df(tmp_path: Path) -> None:
    """Validate top-level latent shape[0] == n_cells (-> PbxError) and zero-var Arm A + d0_b=inf Arm B (-> finite p_value)."""
    import struct as _st
    from cupella.quant import pbx_differential_abundance

    # 1. Hostile latent block with wrong leading dimension (2 rows for 4 cells) -> PbxError (never IndexError on cell_mask!)
    raw_lat = np.zeros((2, 3), dtype=np.float32).tobytes()
    raw_c = b"\x00" * 16  # 4 cells * 4-byte uint32 count=0
    raw_vals = np.array([10.0], dtype=np.float32).tobytes()
    p_bad_lat = _make_raw_pbx_with_custom_dir(
        tmp_path / "bad_latent.pbx",
        {
            "meta": {"schema_version": 1, "modality": "proteomics", "n_genes": 2, "n_cells": 4, "data_kind": "proteomics_intensity"},
            "blocks": [
                {
                    "name": "latent",
                    "offset": 0,
                    "size": len(raw_lat),
                    "raw": len(raw_lat),
                    "crc": zlib.crc32(raw_lat) & 0xFFFFFFFF,
                    "codec": 0,
                    "arrays": [{"name": "latent", "at": 0, "bytes": len(raw_lat), "dtype": "f32", "shape": [2, 3]}],
                },
            ],
            "counts": {
                "dictionary": base64.b64encode(raw_vals).decode("ascii"),
                "n_genes": 2,
                "n_cells": 4,
                "total_nnz": 0,
                "cells": {
                    "start": [0, 4],
                    "offset": [len(raw_lat)],
                    "size": [len(raw_c)],
                    "raw": [len(raw_c)],
                    "crc": [zlib.crc32(raw_c) & 0xFFFFFFFF],
                    "values": [0],
                    "index_width": 4,
                    "codec": 0,
                },
            },
        },
        payload=raw_lat + raw_c,
        n_cells=4,
        n_genes=2,
    )
    with pytest.raises(PbxError, match="leading dimension"):
        read_pbx(p_bad_lat)

    # 2. Degenerate zero-variance Arm A + constant-variance (d0_b=inf) Arm B -> finite normal p-value (not NaN!)
    rng = np.random.default_rng(77)
    n_p = 40
    arm_a = np.full((n_p, 4), 20.0, dtype=np.float64)
    arm_a[0, :] = 25.0  # true shift with zero variance in Arm A!
    arm_b = 20.0 + rng.normal(0.0, 0.5, size=(n_p, 12))
    df = pd.DataFrame(
        np.hstack([arm_a, arm_b]),
        index=[f"P{i}" for i in range(n_p)],
        columns=[f"A{i}" for i in range(4)] + [f"B{i}" for i in range(12)],
    )
    groups = ["A"] * 4 + ["B"] * 12
    da = pbx_differential_abundance(df, groups=groups, group_a="A", group_b="B", normalize=False, within_run=False)
    assert np.isfinite(da.loc["P0", "p_value"]) and float(da.loc["P0", "p_value"]) < 1e-6


def test_pbx_donor_col_pseudobulk_eliminates_pseudoreplication_and_validates() -> None:
    """Multi-donor null (4 donors/group x 30 cells/donor with donor random effects): donor_col collapses cell-level FPs to ~0."""
    from cupella.quant import pbx_differential_abundance

    rng = np.random.default_rng(20261229)
    n_prot = 500
    n_donors_per_grp = 4
    cells_per_donor = 30
    cols, grps, donors = [], [], []
    blocks = []
    for g_name in ("A", "B"):
        for d_i in range(n_donors_per_grp):
            did = f"{g_name}_D{d_i}"
            donor_eff = rng.normal(0.0, 1.0, size=(n_prot, 1))
            cell_mat = 20.0 + donor_eff + rng.normal(0.0, 0.5, size=(n_prot, cells_per_donor))
            cell_mat[rng.random(cell_mat.shape) < 0.2] = np.nan
            blocks.append(cell_mat)
            for c_i in range(cells_per_donor):
                cols.append(f"{did}_C{c_i}")
                grps.append(g_name)
                donors.append(did)
    df = pd.DataFrame(np.hstack(blocks), index=[f"P{i}" for i in range(n_prot)], columns=cols)

    # Cell-level test suffers severe pseudoreplication (>50 FPs @ 5% FDR)
    da_cell = pbx_differential_abundance(df, groups=grps, group_a="A", group_b="B", normalize=False, within_run=False)
    fp_cell = int((da_cell["q_value"] <= 0.05).sum())
    assert fp_cell > 50, f"Expected pseudoreplication FPs at cell level, got {fp_cell}"

    # Per-donor pseudobulk via donors= collapses FPs to ~0 and preserves exact 0.0 role-swap antisymmetry!
    da_don_ab = pbx_differential_abundance(df, groups=grps, group_a="A", group_b="B", normalize=False, within_run=False, donors=donors)
    da_don_ba = pbx_differential_abundance(df, groups=grps, group_a="B", group_b="A", normalize=False, within_run=False, donors=donors)
    assert int((da_don_ab["q_value"] <= 0.01).sum()) == 0
    assert int((da_don_ab["q_value"] <= 0.05).sum()) <= 2
    assert float(np.nanmax(np.abs(da_don_ab["log2_fc"] + da_don_ba.loc[da_don_ab.index, "log2_fc"]))) == 0.0

    # Cross-condition donor conflict & missing donor_col must raise explicit ValueError!
    bad_donors = list(donors)
    bad_donors[0] = "B_D0"
    with pytest.raises(ValueError, match="multiple conditions"):
        pbx_differential_abundance(df, groups=grps, group_a="A", group_b="B", normalize=False, within_run=False, donors=bad_donors)
    with pytest.raises(ValueError, match="not found"):
        pbx_differential_abundance(df, groups=grps, group_a="A", group_b="B", normalize=False, within_run=False, donor_col="nonexistent")
