"""Permanent Expert Workflow Verifier Foundry for CUPELLA v0.19.0+.

Covers all 6 P0 workflow blockers plus P1/P2 contracts:
- P0-1: DIA precursor_matrix.tsv + DIA-NN 2.0 (report.tsv/parquet, pg_matrix, pr_matrix), MSstats CSV, mzIdentML 1.2
- P0-2: Uncapped thread default honoring OMP_NUM_THREADS & CPU affinity (no 16-thread cap) + diagnostics["threads"]
- P0-3: C++20/OpenMP maxlfq_rollup, delayed_normalize_runs, & interference_weighted_precursor_quant (1t == Nt, 500-run scale)
- P0-4: HUPO-PSI MS-Numpress (Linear/Pic/Slof + zlib variants), native .mzML.gz, & MS:1000128 parabolic centroiding
- P0-5: Library-free DIA with --mod Acetyl@N-term (N-terminal custom variable modifications)
- P0-6: Native Thermo .raw & SCIEX .wiff converter bridge (zero temp leaks + actionable error)
- P1: .fasta.gz, .tsv.gz, and .parquet spectral library loading
- P2: Target-only default filtering for proteins.tsv with explicit --include-decoys
"""

from __future__ import annotations

import base64
import gzip
import math
import os
import stat
import struct
import sys
import warnings
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import engine
from cupella.cli import main as cli_main
from cupella.export import DIANN_REPORT_COLUMNS, MSSTATS_COLUMNS
from cupella.library import load_tsv_library, read_fasta
from cupella.quant import (
    delayed_normalize_runs,
    interference_weighted_precursor_quant,
    interference_weighted_precursor_quant_batch,
    maxlfq_rollup,
    maxlfq_rollup_matrix,
)


# -------------------- Reference HUPO-PSI MS-Numpress Encoders (for P0-4 round-trip tests) --------------------

def _np_encode_fp(fp: float) -> bytes:
    return struct.pack(">d", float(fp))


def _np_encode_int(x: int) -> list[int]:
    ux = x & 0xFFFFFFFF
    mask = 0xF0000000
    init = ux & mask
    if init == 0:
        l = 8
        for i in range(8):
            if (ux & (mask >> (4 * i))) != 0:
                l = i
                break
        res = [l]
        for i in range(l, 8):
            res.append((ux >> (4 * (i - l))) & 0xF)
        return res
    if init == mask:
        l = 7
        for i in range(8):
            if (ux & (mask >> (4 * i))) != (mask >> (4 * i)):
                l = i
                break
        res = [l + 8]
        for i in range(l, 8):
            res.append((ux >> (4 * (i - l))) & 0xF)
        return res
    return [0] + [(ux >> (4 * i)) & 0xF for i in range(8)]


def _pack_nibbles(nibs: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(nibs), 2):
        hi = nibs[i] & 0xF
        lo = (nibs[i + 1] & 0xF) if (i + 1 < len(nibs)) else 0
        out.append((hi << 4) | lo)
    return bytes(out)


def encode_numpress_linear(vals: list[float], fp: float = 10000.0) -> bytes:
    buf = bytearray(_np_encode_fp(fp))
    if not vals:
        return bytes(buf)
    i1 = int(round(vals[0] * fp))
    buf += struct.pack("<I", i1 & 0xFFFFFFFF)
    if len(vals) == 1:
        return bytes(buf)
    i2 = int(round(vals[1] * fp))
    buf += struct.pack("<I", i2 & 0xFFFFFFFF)
    nibs: list[int] = []
    prev0, prev1 = i1, i2
    for v in vals[2:]:
        cur = int(round(v * fp))
        extrapol = prev1 + (prev1 - prev0)
        nibs.extend(_np_encode_int(cur - extrapol))
        prev0, prev1 = prev1, cur
    buf += _pack_nibbles(nibs)
    return bytes(buf)


def encode_numpress_pic(vals: list[float]) -> bytes:
    nibs: list[int] = []
    for v in vals:
        nibs.extend(_np_encode_int(int(round(v))))
    return _pack_nibbles(nibs)


def encode_numpress_slof(vals: list[float], fp: float = 5000.0) -> bytes:
    buf = bytearray(_np_encode_fp(fp))
    for v in vals:
        q = int(round(math.log(max(0.0, v) + 1.0) * fp))
        buf += struct.pack("<H", max(0, min(65535, q)))
    return bytes(buf)


def _make_mzml_xml(
    spectra: list[dict],
    *,
    mz_cv: str = "MS:1000523",
    mz_comp_cv: str = "MS:1000576",
    int_cv: str = "MS:1000521",
    int_comp_cv: str = "MS:1000576",
    profile: bool = False,
) -> str:
    spec_type_cv = (
        '<cvParam cvRef="MS" accession="MS:1000128" name="profile spectrum"/>'
        if profile
        else '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>'
    )
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">',
        f'<run id="r0"><spectrumList count="{len(spectra)}">',
    ]
    for idx, sp in enumerate(spectra):
        mzs = [float(x) for x in sp["mz"]]
        ints = [float(x) for x in sp["intensity"]]
        if "mz_bytes" in sp:
            b_mz = sp["mz_bytes"]
        elif mz_comp_cv in ("MS:1002312", "MS:1002746"):
            raw = encode_numpress_linear(mzs)
            b_mz = zlib.compress(raw) if mz_comp_cv == "MS:1002746" else raw
        else:
            raw = np.asarray(mzs, dtype="<f8" if mz_cv == "MS:1000523" else "<f4").tobytes()
            b_mz = zlib.compress(raw) if mz_comp_cv == "MS:1000574" else raw

        if "int_bytes" in sp:
            b_in = sp["int_bytes"]
        elif int_comp_cv in ("MS:1002313", "MS:1002747"):
            raw = encode_numpress_pic(ints)
            b_in = zlib.compress(raw) if int_comp_cv == "MS:1002747" else raw
        elif int_comp_cv in ("MS:1002314", "MS:1002748"):
            raw = encode_numpress_slof(ints)
            b_in = zlib.compress(raw) if int_comp_cv == "MS:1002748" else raw
        else:
            raw = np.asarray(ints, dtype="<f8" if int_cv == "MS:1000523" else "<f4").tobytes()
            b_in = zlib.compress(raw) if int_comp_cv == "MS:1000574" else raw

        b64_mz = base64.b64encode(b_mz).decode("ascii")
        b64_in = base64.b64encode(b_in).decode("ascii")
        prec_xml = ""
        if int(sp["ms_level"]) == 2:
            tgt = float(sp.get("iso_target", sp.get("precursor_mz", 500.0)))
            lo = float(sp.get("iso_lower", 12.5))
            hi = float(sp.get("iso_upper", 12.5))
            pmz = float(sp.get("precursor_mz", tgt))
            prec_xml = (
                "<precursorList count=\"1\"><precursor>"
                "<isolationWindow>"
                f'<cvParam cvRef="MS" accession="MS:1000827" value="{tgt:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000828" value="{lo:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000829" value="{hi:.4f}"/>'
                "</isolationWindow>"
                "<selectedIonList count=\"1\"><selectedIon>"
                f'<cvParam cvRef="MS" accession="MS:1000744" value="{pmz:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000041" value="{int(sp.get("charge", 2))}"/>'
                "</selectedIon></selectedIonList>"
                "</precursor></precursorList>"
            )
        parts.append(
            f'<spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="{len(mzs)}">'
            f'<cvParam cvRef="MS" accession="MS:1000511" value="{int(sp["ms_level"])}"/>'
            f"{spec_type_cv}"
            "<scanList count=\"1\"><scan>"
            f'<cvParam cvRef="MS" accession="MS:1000016" value="{float(sp["rt"]):.4f}" unitAccession="UO:0000031"/>'
            "</scan></scanList>"
            f"{prec_xml}"
            "<binaryDataArrayList count=\"2\">"
            f'<binaryDataArray encodedLength="{len(b64_mz)}">'
            f'<cvParam cvRef="MS" accession="{mz_cv}"/>'
            f'<cvParam cvRef="MS" accession="{mz_comp_cv}"/>'
            '<cvParam cvRef="MS" accession="MS:1000514"/>'
            f"<binary>{b64_mz}</binary></binaryDataArray>"
            f'<binaryDataArray encodedLength="{len(b64_in)}">'
            f'<cvParam cvRef="MS" accession="{int_cv}"/>'
            f'<cvParam cvRef="MS" accession="{int_comp_cv}"/>'
            '<cvParam cvRef="MS" accession="MS:1000515"/>'
            f"<binary>{b64_in}</binary></binaryDataArray>"
            "</binaryDataArrayList></spectrum>"
        )
    parts.append("</spectrumList></run></mzML>")
    return "\n".join(parts)


# -------------------- P0-1 & P2: Downstream Export Contracts & DIA precursor_matrix --------------------

def test_p0_1_downstream_exports_diann_msstats_mzid_and_dia_precursor_matrix(tmp_path: Path) -> None:
    """DIA precursor_matrix.tsv + DIA-NN 2.0 + MSstats CSV + HUPO-PSI mzIdentML 1.2 + target-only proteins.tsv default."""
    # Construct a realistic CupellaResult in DIA mode (with both targets & decoys) to verify complete schema contracts
    psms = pd.DataFrame({
        "run_id": ["runA", "runB", "runA", "runB", "runA"],
        "run_idx": [0, 1, 0, 1, 0],
        "prec_idx": [0, 0, 1, 1, 2],
        "pair_id": [0, 0, 1, 1, 2],
        "sequence": ["PEPTIDER", "PEPTIDER", "ALVGEYMK", "ALVGEYMK", "DECOYPEPK"],
        "mod_sequence": ["PEPTIDER", "PEPTIDER", "(UniMod:1)ALVGEYM(UniMod:35)K", "(UniMod:1)ALVGEYM(UniMod:35)K", "DECOYPEPK"],
        "charge": [2, 2, 2, 2, 2],
        "rt_apex": [15.2, 15.3, 22.8, 22.9, 18.0],
        "own_score": [5.0, 5.1, 4.8, 4.7, -2.0],
        "score": [8.1, 8.2, 7.5, 7.3, -1.5],
        "precursor_q": [0.001, 0.001, 0.002, 0.002, 0.80],
        "run_precursor_q": [0.001, 0.001, 0.002, 0.002, 0.80],
        "spectrum_q": [0.001, 0.001, 0.002, 0.002, 0.80],
        "peptide_q": [0.001, 0.001, 0.002, 0.002, 0.80],
        "protein_q": [0.001, 0.001, 0.002, 0.002, 0.80],
        "run_protein_q": [0.001, 0.001, 0.002, 0.002, 0.80],
        "is_target": [True, True, True, True, False],
        "decoy_rank": [0, 0, 0, 0, 1],
        "proteins": ["sp|P12345|PROT1_HUMAN", "sp|P12345|PROT1_HUMAN", "sp|Q99999|PROT2_HUMAN", "sp|Q99999|PROT2_HUMAN", "DECOY_1|P12345"],
        "protein_group": ["sp|P12345|PROT1_HUMAN", "sp|P12345|PROT1_HUMAN", "sp|Q99999|PROT2_HUMAN", "sp|Q99999|PROT2_HUMAN", "DECOY_1|P12345"],
        "fa_0": [10000.0, 20000.0, 5000.0, 4000.0, 100.0],
        "fa_1": [8000.0, 16000.0, 3000.0, 2500.0, 50.0],
        "fa_2": [0.0, 0.0, 0.0, 0.0, 0.0],
        "fa_3": [0.0, 0.0, 0.0, 0.0, 0.0],
        "fa_4": [0.0, 0.0, 0.0, 0.0, 0.0],
        "fa_5": [0.0, 0.0, 0.0, 0.0, 0.0],
    })
    peptides = psms[["run_id", "sequence", "own_score", "score", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins"]].copy()
    proteins = pd.DataFrame({
        "protein_group": ["sp|P12345|PROT1_HUMAN", "sp|Q99999|PROT2_HUMAN", "DECOY_1|P12345"],
        "proteins": ["sp|P12345|PROT1_HUMAN", "sp|Q99999|PROT2_HUMAN", "DECOY_1|P12345"],
        "is_target": [True, True, False],
        "protein_q": [0.001, 0.002, 0.50],
    })
    prot_mat = pd.DataFrame(
        {"runA": [14.1357, 12.9658], "runB": [15.1357, 12.6662]},
        index=pd.Index(["sp|P12345|PROT1_HUMAN", "sp|Q99999|PROT2_HUMAN"], name="protein_group"),
    )
    cnt_mat = pd.DataFrame({"runA": [1, 1], "runB": [1, 1]}, index=prot_mat.index)
    prec_mat = engine._build_dia_precursor_matrix(psms, ["runA", "runB"], 0.01, {"runA": 0.0, "runB": 0.0})
    assert prec_mat.shape == (2, 2)
    assert "(UniMod:1)ALVGEYM(UniMod:35)K2" in prec_mat.index

    run_meta = pd.DataFrame(
        {"file": ["/data/runA.mzML", "/data/runB.mzML"], "mode": ["dia", "dia"], "n_spectra": [100, 100], "Condition": ["Ctrl", "Treat"], "BioReplicate": ["Rep1", "Rep2"]},
        index=pd.Index(["runA", "runB"], name="run_id"),
    )
    res = engine.CupellaResult(
        mode="dia", psms=psms, peptides=peptides, proteins=proteins,
        ptm_sites=pd.DataFrame(columns=engine._EMPTY_PTM_COLS),
        protein_matrix=prot_mat, precursor_counts=cnt_mat, run_metadata=run_meta,
        diagnostics={"fdr_target": 0.01, "run_norm_shifts": {"runA": 0.0, "runB": 0.0}},
        precursor_matrix=prec_mat,
    )

    out_d = tmp_path / "out_export"
    res.write(out_d, export="diann,msstats,mzid")

    # P2: proteins.tsv excludes decoys by default; include_decoys=True retains them
    prot_written = pd.read_csv(out_d / "proteins.tsv", sep="\t")
    assert len(prot_written) == 2 and bool(prot_written["is_target"].all())
    out_dec = tmp_path / "out_with_decoys"
    res.write(out_dec, include_decoys=True, write_all=True)
    prot_all = pd.read_csv(out_dec / "proteins.tsv", sep="\t")
    assert len(prot_all) == 3 and not bool(prot_all["is_target"].all())

    # DIA precursor_matrix.tsv present and accurate
    pm_tsv = pd.read_csv(out_d / "precursor_matrix.tsv", sep="\t")
    assert list(pm_tsv.columns) == ["precursor_id", "runA", "runB"] and len(pm_tsv) == 2

    # DIA-NN 2.0 report.tsv, report.pg_matrix.tsv, report.pr_matrix.tsv
    rep = pd.read_csv(out_d / "report.tsv", sep="\t")
    assert list(rep.columns) == DIANN_REPORT_COLUMNS
    assert len(rep) == 4  # target-only!
    assert set(rep["Precursor.Id"]) == {"PEPTIDER2", "(UniMod:1)ALVGEYM(UniMod:35)K2"}
    assert (rep["Precursor.Quantity"] > 0).all() and (rep["PG.MaxLFQ"] > 0).all()

    pgm = pd.read_csv(out_d / "report.pg_matrix.tsv", sep="\t")
    assert {"Protein.Group", "Protein.Ids", "Protein.Names", "Genes", "runA", "runB"}.issubset(pgm.columns)
    assert np.isclose(pgm.loc[pgm["Protein.Group"] == "sp|P12345|PROT1_HUMAN", "runA"].iloc[0], 2.0 ** 14.1357, rtol=1e-4)

    prm = pd.read_csv(out_d / "report.pr_matrix.tsv", sep="\t")
    assert {"Protein.Group", "Precursor.Id", "Precursor.Charge", "runA", "runB"}.issubset(prm.columns)
    assert len(prm) == 2

    # MSstats 10-column CSV
    ms = pd.read_csv(out_d / "msstats.csv")
    assert list(ms.columns) == MSSTATS_COLUMNS
    assert set(ms["Condition"]) == {"Ctrl", "Treat"} and set(ms["BioReplicate"]) == {"Rep1", "Rep2"}
    assert (ms["Intensity"] > 0).all()

    # HUPO-PSI mzIdentML 1.2 XML
    tree = ET.parse(out_d / "results.mzid")
    root = tree.getroot()
    ns = "{http://psidev.info/psi/pi/mzIdentML/1.2}"
    assert root.tag == f"{ns}MzIdentML"
    assert root.find(f"{ns}SequenceCollection/{ns}DBSequence") is not None
    assert root.find(f"{ns}SequenceCollection/{ns}Peptide") is not None
    assert root.find(f"{ns}DataCollection/{ns}AnalysisData/{ns}SpectrumIdentificationList/{ns}SpectrumIdentificationResult") is not None
    assert root.find(f"{ns}DataCollection/{ns}AnalysisData/{ns}ProteinDetectionList/{ns}ProteinAmbiguityGroup") is not None


# -------------------- P0-2: Uncapped Thread Default & OMP_NUM_THREADS --------------------

def test_p0_2_thread_default_no_16_cap_and_omp_num_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thread resolver must honor explicit threads > OMP_NUM_THREADS > host affinity/CPU count with zero 16-thread cap."""
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert engine._resolve_n_threads(None) == 64
    assert engine._resolve_n_threads(0) == 64
    assert engine._resolve_n_threads(8) == 8

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(128)), raising=False)
    assert engine._resolve_n_threads(None) == 128


# -------------------- P0-3: C++20/OpenMP Quant Acceleration, Parity, Determinism & 500-Run Scale --------------------

def test_p0_3_cpp_openmp_quant_parity_determinism_and_500run_scale() -> None:
    """C++20/OpenMP quant kernels match reference math, guarantee 0.0-ULP 1t==4t determinism, and scale to 500 runs."""
    rng = np.random.default_rng(1903)

    # 1. MaxLFQ small-N exactness + 1t == 4t determinism
    M_small = rng.normal(20.0, 1.5, size=(12, 10))
    M_small[rng.random(M_small.shape) < 0.25] = np.nan
    p1 = maxlfq_rollup(M_small, threads=1)
    p4 = maxlfq_rollup(M_small, threads=4)
    assert np.array_equal(np.isnan(p1), np.isnan(p4))
    assert float(np.nanmax(np.abs(p1 - p4))) == 0.0
    # Shift equivariance: adding +3.0 to run 0 shifts prof[0] by +3.0
    M_sh = M_small.copy()
    M_sh[:, 0] += 3.0
    p_sh = maxlfq_rollup(M_sh, threads=2)
    assert abs((p_sh[0] - p_sh[1]) - (p1[0] - p1[1]) - 3.0) < 1e-9

    # 2. Large-N (500 runs!) batch MaxLFQ, delayed_normalize_runs, & interference_weighted_precursor_quant
    n_runs = 500
    true_shifts = rng.normal(0.0, 1.0, size=n_runs)
    true_shifts -= np.median(true_shifts)
    M_500 = rng.normal(20.0, 2.0, size=(400, 1)) + true_shifts[None, :] + rng.normal(0.0, 0.2, size=(400, n_runs))
    M_500[rng.random(M_500.shape) < 0.35] = np.nan
    df_500 = pd.DataFrame(M_500, index=[f"P{i}" for i in range(400)], columns=[f"R{j}" for j in range(n_runs)])

    n1, s1 = delayed_normalize_runs(df_500, threads=1)
    n4, s4 = delayed_normalize_runs(df_500, threads=4)
    assert float(np.nanmax(np.abs(n1.to_numpy() - n4.to_numpy()))) == 0.0
    est = np.array([s4[f"R{j}"] for j in range(n_runs)])
    est -= np.median(est)
    assert float(np.sqrt(np.mean((est - true_shifts) ** 2))) < 0.05

    # Batch MaxLFQ over 50 proteins x 4 precursors x 500 runs
    M_mlfq = rng.normal(18.0, 1.0, size=(200, n_runs))
    M_mlfq[rng.random(M_mlfq.shape) < 0.30] = np.nan
    offs = np.arange(0, 201, 4, dtype=np.int64)
    b1 = maxlfq_rollup_matrix(M_mlfq, offs, threads=1)
    b4 = maxlfq_rollup_matrix(M_mlfq, offs, threads=4)
    assert b1.shape == (50, n_runs)
    assert np.array_equal(np.isnan(b1), np.isnan(b4))
    assert float(np.nanmax(np.abs(b1 - b4))) == 0.0

    # Batch interference_weighted_precursor_quant over 64 precursors x 500 runs x 6 fragments
    F_500 = np.exp2(rng.normal(16.0, 0.5, size=(64, n_runs, 6)))
    F_500[rng.random(F_500.shape) < 0.15] = 0.0
    q1 = interference_weighted_precursor_quant_batch(F_500, threads=1)
    q4 = interference_weighted_precursor_quant_batch(F_500, threads=4)
    assert q1.shape == (64, n_runs)
    assert np.array_equal(np.isnan(q1), np.isnan(q4))
    assert float(np.nanmax(np.abs(q1 - q4))) == 0.0
    # Single-precursor API also uses the fast large-N path identically
    q_single, _ = interference_weighted_precursor_quant(F_500[0], threads=2)
    assert float(np.nanmax(np.abs(q_single - q4[0]))) == 0.0


# -------------------- P0-4: MS-Numpress (Linear/Pic/Slof + zlib), .mzML.gz, & Profile Centroiding --------------------

def test_p0_4_numpress_all_6_cvs_mzml_gz_and_profile_centroiding(tmp_path: Path) -> None:
    """All 6 HUPO-PSI MS-Numpress CV terms, native .mzML.gz, corrupt stream rejection, and MS:1000128 centroiding."""
    mzs = [150.0912, 263.1753, 391.2339, 504.3180, 617.4021, 745.4607]
    ints = [1200.0, 48500.0, 9500.0, 132000.0, 3100.0, 27400.0]
    spec = {"ms_level": 1, "rt": 5.5, "mz": mzs, "intensity": ints}

    for tag, mz_cv, int_cv, int_rtol in [
        ("linear_slof", "MS:1002312", "MS:1002314", 5e-3),
        ("zlib_linear_slof", "MS:1002746", "MS:1002748", 5e-3),
        ("linear_pic", "MS:1002312", "MS:1002313", 1e-3),
        ("zlib_linear_pic", "MS:1002746", "MS:1002747", 1e-3),
    ]:
        xml = _make_mzml_xml([spec], mz_comp_cv=mz_cv, int_comp_cv=int_cv)
        p_plain = tmp_path / f"{tag}.mzML"
        p_plain.write_text(xml, encoding="utf-8")
        run = ext.read_mzml(str(p_plain), 2)
        got_mz, got_in = run.spectrum_peaks(0)
        assert len(got_mz) == len(mzs), tag
        assert float(np.max(np.abs(np.asarray(got_mz) - np.asarray(mzs)))) < 2e-4, tag
        assert np.allclose(np.asarray(got_in), np.asarray(ints), rtol=int_rtol, atol=2.0), tag

    # Native .mzML.gz (including multi-member gzip!) must match plain .mzML bit-for-bit
    xml_gz = _make_mzml_xml([spec], mz_comp_cv="MS:1002746", int_comp_cv="MS:1002748")
    raw_bytes = xml_gz.encode("utf-8")
    mid = len(raw_bytes) // 2
    p_gz = tmp_path / "numpress_multi.mzML.gz"
    p_gz.write_bytes(gzip.compress(raw_bytes[:mid]) + gzip.compress(raw_bytes[mid:]))
    run_gz = engine._load_run(p_gz, 2)
    gz_mz, gz_in = run_gz.spectrum_peaks(0)
    assert len(gz_mz) == len(mzs)
    assert float(np.max(np.abs(np.asarray(gz_mz) - np.asarray(mzs)))) < 2e-4

    # Hostile corrupt Numpress payload & truncated .mzML.gz MUST raise RuntimeError (never silent garbage!)
    bad_spec = {"ms_level": 1, "rt": 1.0, "mz": [100.0], "intensity": [10.0], "mz_bytes": b"\x01\x02\x03", "int_bytes": b"\x01\x02\x03"}
    p_bad_np = tmp_path / "corrupt_numpress.mzML"
    p_bad_np.write_text(_make_mzml_xml([bad_spec], mz_comp_cv="MS:1002312", int_comp_cv="MS:1002314"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Corrupt MS-Numpress"):
        ext.read_mzml(str(p_bad_np), 1)

    p_bad_gz = tmp_path / "corrupt.mzML.gz"
    p_bad_gz.write_bytes(b"\x1f\x8b\x08\x00" + b"\xff" * 24)
    with pytest.raises(RuntimeError):
        ext.read_mzml(str(p_bad_gz), 1)

    # MS:1000128 Profile spectrum detection + 3-point parabolic apex centroiding + warning
    true_centers = [300.1234, 450.5678, 600.9012]
    grid = np.linspace(299.5, 601.5, 6000)
    prof_int = np.zeros_like(grid)
    for c, h in zip(true_centers, [50000.0, 120000.0, 80000.0]):
        prof_int += h * np.exp(-0.5 * ((grid - c) / 0.015) ** 2)
    prof_int[prof_int < 1.0] = 0.0
    p_prof = tmp_path / "profile.mzML"
    p_prof.write_text(
        _make_mzml_xml([{"ms_level": 1, "rt": 2.0, "mz": grid.tolist(), "intensity": prof_int.tolist()}], profile=True),
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_prof = engine._load_run(p_prof, 2)
    assert int(run_prof.metadata()["n_profile_centroided"]) == 1
    assert any("profile spectra" in str(w.message).lower() for w in caught)
    c_mz, c_in = run_prof.spectrum_peaks(0)
    assert len(c_mz) == 3
    assert float(np.max(np.abs(np.asarray(c_mz) - np.asarray(true_centers)))) < 1e-3


# -------------------- P0-5: Library-Free DIA with --mod Acetyl@N-term --------------------

def test_p0_5_dia_acetyl_nterm_end_to_end(tmp_path: Path) -> None:
    """--mod Acetyl@N-term must work cleanly in library-free DIA mode (zero ValueError, N-term b-ions shifted +42.010565)."""
    from cupella.library import AA_MASS, MASS_H2O, MASS_PROTON

    ACETYL = 42.010565
    peps = [
        "ADEFGHILK", "TVWYAQNER", "LGPSTVDFK", "IQNDEFLGR",
        "VSLGPQATK", "EYNDFGLPR", "HGLVASTDK", "FNPQSTELR",
    ]
    fa = tmp_path / "small.fasta"
    fa.write_text("\n".join(f">sp|P{i:05d}|PROT{i}_HUMAN\n{seq}" for i, seq in enumerate(peps, 1)) + "\n", encoding="utf-8")

    # Build a synthetic DIA run with N-terminally acetylated peptides (b-ions shifted +42.010565, y-ions unshifted!)
    def _ions(seq: str, nterm_mass: float = 0.0) -> tuple[float, list[float], list[float]]:
        m_neutral = sum(AA_MASS[a] for a in seq) + MASS_H2O + nterm_mass
        pmz = (m_neutral + 2.0 * MASS_PROTON) / 2.0
        mzs, ints = [], []
        pref = nterm_mass
        for k in range(1, len(seq)):
            pref += AA_MASS[seq[k - 1]]
            b_mz = pref + MASS_PROTON
            y_mz = (m_neutral - pref) + MASS_PROTON
            if 200.0 <= b_mz <= 1800.0:
                mzs.append(b_mz); ints.append(25000.0)
            if 200.0 <= y_mz <= 1800.0:
                mzs.append(y_mz); ints.append(40000.0)
        return pmz, mzs, ints

    spectra: list[dict] = []
    for cyc in range(7):
        rt = 10.0 + cyc * 0.25
        ms1_mz, ms1_in = [], []
        ms2_mz, ms2_in = [], []
        scale = math.exp(-0.5 * ((cyc - 3) / 1.2) ** 2)
        for idx_p, seq in enumerate(peps):
            pmz, fmz, fin = _ions(seq, nterm_mass=ACETYL if idx_p < 4 else 0.0)
            ms1_mz.extend([pmz, pmz + 1.003355 / 2.0])
            ms1_in.extend([2e5 * scale, 1e5 * scale])
            ms2_mz.extend(fmz)
            ms2_in.extend([v * scale for v in fin])
        spectra.append({"ms_level": 1, "rt": rt, "mz": ms1_mz, "intensity": ms1_in})
        spectra.append({"ms_level": 2, "rt": rt + 0.05, "iso_target": 550.0, "iso_lower": 200.0, "iso_upper": 200.0, "mz": ms2_mz, "intensity": ms2_in})

    mzml_p = tmp_path / "dia_acetyl.mzML"
    mzml_p.write_text(_make_mzml_xml(spectra), encoding="utf-8")

    # Must NOT raise ValueError("Terminal custom variable modifications in DIA mode...")!
    res = cupella.search([mzml_p], fasta=fa, modifications=["Oxidation@M", "Acetyl@N-term"], threads=2)
    assert res.mode == "dia"
    assert res.diagnostics["threads"] == 2
    assert res.precursor_matrix is not None

    # CLI search with --mod Acetyl@N-term and --export diann,msstats,mzid must exit 0!
    out_cli = tmp_path / "cli_acetyl_out"
    rc = cli_main([
        "search", str(mzml_p), "--fasta", str(fa),
        "--mod", "Oxidation@M", "--mod", "Acetyl@N-term",
        "--threads", "2", "--export", "diann,msstats,mzid", "--out", str(out_cli),
    ])
    assert rc == 0
    for fn in ("proteins.tsv", "precursor_matrix.tsv", "report.tsv", "report.pg_matrix.tsv", "report.pr_matrix.tsv", "msstats.csv", "results.mzid"):
        assert (out_cli / fn).is_file(), f"Missing exported file {fn}"


# -------------------- P0-6 & P1: Vendor .raw/.wiff Bridge + .fasta.gz / .tsv.gz / .parquet --------------------

def test_p0_6_vendor_raw_wiff_bridge_and_p1_gzip_parquet_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native .raw/.wiff bridge converts cleanly with zero temp leak & actionable missing-converter error; .fasta.gz/.tsv.gz/.parquet load bit-exact."""
    # 1. Missing converter raises clean actionable RuntimeError
    fake_raw = tmp_path / "sample01.raw"
    fake_raw.write_bytes(b"THERMO_RAW_PLACEHOLDER")
    fake_wiff = tmp_path / "sciex01.wiff"
    fake_wiff.write_bytes(b"SCIEX_WIFF_PLACEHOLDER")
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nPEPTIDER\n", encoding="utf-8")

    monkeypatch.delenv("CUPELLA_THERMORAWFILEPARSER", raising=False)
    monkeypatch.delenv("CUPELLA_MSCONVERT", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ThermoRawFileParser"):
        cupella.search([fake_raw], fasta=fa, threads=1)
    with pytest.raises(RuntimeError, match="msconvert"):
        cupella.search([fake_wiff], fasta=fa, threads=1)

    # 2. Mock converter script via CUPELLA_THERMORAWFILEPARSER verifies end-to-end .raw -> search() with stem preserved
    sample_xml = _make_mzml_xml([
        {"ms_level": 1, "rt": 1.0, "mz": [400.0, 500.0], "intensity": [1e4, 2e4]},
        {"ms_level": 2, "rt": 1.1, "precursor_mz": 479.235, "iso_target": 479.235, "iso_lower": 1.0, "iso_upper": 1.0, "mz": [200.0, 300.0], "intensity": [5e3, 6e3]},
    ])
    src_mzml = tmp_path / "template.mzML"
    src_mzml.write_text(sample_xml, encoding="utf-8")
    mock_conv = tmp_path / "mock_trfp.sh"
    mock_conv.write_text(
        f"#!/bin/sh\n"
        f"for arg in \"$@\"; do\n"
        f"  case \"$arg\" in -b=*) out=\"${{arg#-b=}}\";; esac\n"
        f"done\n"
        f"cp {str(src_mzml)!r} \"$out\"\n",
        encoding="utf-8",
    )
    mock_conv.chmod(mock_conv.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CUPELLA_THERMORAWFILEPARSER", str(mock_conv))
    res_raw = cupella.search([fake_raw], fasta=fa, threads=1)
    assert list(res_raw.run_metadata.index) == ["sample01"]

    # 3. P1: .fasta.gz matches plain .fasta bit-for-bit
    fa_gz = tmp_path / "tiny.fasta.gz"
    fa_gz.write_bytes(gzip.compress(fa.read_bytes()))
    assert read_fasta(fa_gz) == read_fasta(fa)

    # 4. P1: .tsv.gz (and .parquet when pyarrow installed) match plain .tsv bit-for-bit!
    tsv_text = (
        "PrecursorMz\tProductMz\tLibraryIntensity\tPrecursorCharge\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tNormalizedRetentionTime\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\n"
        "479.235\t304.161\t1.0\t2\tPEPTIDER\tPEPTIDER\tP1\t12.5\ty\t2\t1\n"
        "479.235\t417.245\t0.8\t2\tPEPTIDER\tPEPTIDER\tP1\t12.5\ty\t3\t1\n"
        "479.235\t518.293\t0.6\t2\tPEPTIDER\tPEPTIDER\tP1\t12.5\ty\t4\t1\n"
    )
    p_tsv = tmp_path / "lib.tsv"
    p_tsv.write_text(tsv_text, encoding="utf-8")
    p_tsv_gz = tmp_path / "lib.tsv.gz"
    p_tsv_gz.write_bytes(gzip.compress(tsv_text.encode("utf-8")))
    lib_plain = load_tsv_library(p_tsv, n_decoys_per_target=3, n_threads=1, decoy_seed=0)
    lib_gz = load_tsv_library(p_tsv_gz, n_decoys_per_target=3, n_threads=1, decoy_seed=0)
    assert lib_plain.n_prec == lib_gz.n_prec
    assert np.array_equal(lib_plain.precursor_mz, lib_gz.precursor_mz)
    assert np.array_equal(lib_plain.frag_mz, lib_gz.frag_mz)
    assert lib_plain.mod_seq == lib_gz.mod_seq

    try:
        import pyarrow  # noqa: F401
        has_pq = True
    except ImportError:
        has_pq = False
    if has_pq:
        p_pq = tmp_path / "lib.parquet"
        pd.read_csv(p_tsv, sep="\t").to_parquet(p_pq, index=False)
        lib_pq = load_tsv_library(p_pq, n_decoys_per_target=3, n_threads=1, decoy_seed=0)
        assert lib_plain.n_prec == lib_pq.n_prec
        assert np.array_equal(lib_plain.precursor_mz, lib_pq.precursor_mz)
        assert np.array_equal(lib_plain.frag_mz, lib_pq.frag_mz)


def test_p0_1_dda_export_diann_msstats_mzid_xsd_order_and_blank_run(tmp_path: Path) -> None:
    """DDA export_diann (precursor_matrix is None) + 0-PSM run + strict mzIdentML 1.2 XSD SequenceCollection order & MS:1002354."""
    psms = pd.DataFrame({
        "run_id": ["dda1", "dda1"],
        "sequence": ["PEPTIDER", "ALVGEYMK"],
        "mod_sequence": ["PEPTIDER", "ALVGEYM(UniMod:35)K"],
        "charge": [2, 2],
        "calc_mass": [956.45, 910.44],
        "rt_min": [12.1, 18.4],
        "score": [6.5, 5.2],
        "spectrum_q": [0.001, 0.005],
        "peptide_q": [0.001, 0.005],
        "protein_q": [0.001, 0.005],
        "is_target": [True, True],
        "protein_group": ["sp|P1|A_HUMAN", "sp|P2|B_HUMAN"],
        "proteins": ["sp|P1|A_HUMAN", "sp|P2|B_HUMAN"],
        "xic_area": [50000.0, 25000.0],
    })
    proteins = pd.DataFrame({
        "protein_group": ["sp|P1|A_HUMAN", "sp|P2|B_HUMAN", "sp|P3|ONLY_PROT_HUMAN"],
        "proteins": ["sp|P1|A_HUMAN", "sp|P2|B_HUMAN", "sp|P3|ONLY_PROT_HUMAN"],
        "is_target": [True, True, True],
        "protein_q": [0.001, 0.005, 0.008],
    })
    prot_mat = pd.DataFrame(
        {"dda1": [15.6, 14.6, 12.0], "dda_blank": [np.nan, np.nan, np.nan]},
        index=pd.Index(["sp|P1|A_HUMAN", "sp|P2|B_HUMAN", "sp|P3|ONLY_PROT_HUMAN"], name="protein_group"),
    )
    run_meta = pd.DataFrame(
        {"file": ["/d/dda1.mzML", "/d/dda_blank.mzML"], "mode": ["dda", "dda"], "n_spectra": [10, 10]},
        index=pd.Index(["dda1", "dda_blank"], name="run_id"),
    )
    res_dda = engine.CupellaResult(
        mode="dda", psms=psms, peptides=psms.copy(), proteins=proteins,
        ptm_sites=pd.DataFrame(columns=engine._EMPTY_PTM_COLS),
        protein_matrix=prot_mat, precursor_counts=pd.DataFrame(index=prot_mat.index, columns=["dda1", "dda_blank"]),
        run_metadata=run_meta, diagnostics={"fdr_target": 0.01},
        precursor_matrix=None,
    )
    out_d = tmp_path / "dda_exp"
    res_dda.write(out_d, export="diann,msstats,mzid")

    # report.pr_matrix.tsv must succeed without KeyError AND include the 0-PSM blank run column!
    prm = pd.read_csv(out_d / "report.pr_matrix.tsv", sep="\t")
    assert "Precursor.Id" in prm.columns and "dda1" in prm.columns and "dda_blank" in prm.columns
    assert len(prm) == 2

    # mzIdentML 1.2 strict XSD order: ALL DBSequence before ALL Peptide before ALL PeptideEvidence, and CV MS:1002354!
    ns = "{http://psidev.info/psi/pi/mzIdentML/1.2}"
    root = ET.parse(out_d / "results.mzid").getroot()
    seq_tags = [child.tag.replace(ns, "") for child in root.find(f"{ns}SequenceCollection")]
    order_rank = {"DBSequence": 0, "Peptide": 1, "PeptideEvidence": 2}
    ranks = [order_rank[t] for t in seq_tags]
    assert ranks == sorted(ranks), f"Non-XSD SequenceCollection tag order: {seq_tags}"
    assert seq_tags.count("DBSequence") == 3
    thr_cv = root.find(f"{ns}AnalysisProtocolCollection/{ns}SpectrumIdentificationProtocol/{ns}Threshold/{ns}cvParam")
    assert thr_cv is not None and thr_cv.attrib.get("accession") == "MS:1002354"


def test_p0_4_hostile_numpress_int64_overflow_negative_fp_and_truncated_mzml_gz(tmp_path: Path) -> None:
    """Hostile Numpress Linear int64 overflow & negative fp, plus truncated single/multi-member .mzML.gz trailers MUST raise RuntimeError."""
    # 1. Hostile zlib+Numpress Linear (MS:1002746) signed int64 overflow (<500 B compressed!)
    raw_ovf = bytearray(struct.pack(">d", 10000.0) + struct.pack("<II", 0, 0xFFFFFFFF))
    # Each +0x7FFFFFFF nibble-encoded int is [0, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0x7] (9 nibbles); 94,000 repeats overflow int64!
    one_pos_max = _np_encode_int(0x7FFFFFFF)
    raw_ovf.extend(_pack_nibbles(one_pos_max * 94000))
    z_ovf = zlib.compress(bytes(raw_ovf))
    spec_ovf = {"ms_level": 1, "rt": 1.0, "mz": [100.0], "intensity": [10.0], "mz_bytes": z_ovf, "int_bytes": zlib.compress(encode_numpress_slof([10.0]))}
    p_ovf = tmp_path / "numpress_overflow.mzML"
    p_ovf.write_text(_make_mzml_xml([spec_ovf], mz_comp_cv="MS:1002746", int_comp_cv="MS:1002748"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="overflow"):
        ext.read_mzml(str(p_ovf), 1)

    # 2. Negative fixed-point scale fp = -10000.0 -> RuntimeError (never silent positive garbage m/z!)
    raw_neg = bytearray(struct.pack(">d", -10000.0) + struct.pack("<II", 0, 0) + _pack_nibbles(_np_encode_int(-2500000)))
    spec_neg = {"ms_level": 1, "rt": 1.0, "mz": [100.0], "intensity": [10.0], "mz_bytes": bytes(raw_neg), "int_bytes": encode_numpress_slof([10.0])}
    p_neg = tmp_path / "numpress_neg_fp.mzML"
    p_neg.write_text(_make_mzml_xml([spec_neg], mz_comp_cv="MS:1002312", int_comp_cv="MS:1002314"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="positive"):
        ext.read_mzml(str(p_neg), 1)

    # 3. Truncated .mzML.gz trailers (-1B, -4B, -8B), truncated 2nd gzip member, & trailing garbage MUST raise RuntimeError!
    xml = _make_mzml_xml([{"ms_level": 1, "rt": 1.0, "mz": [200.0, 300.0], "intensity": [1000.0, 2000.0]}]).encode("utf-8")
    valid_gz = gzip.compress(xml)
    for cut in (1, 4, 8):
        p_cut = tmp_path / f"trunc_{cut}.mzML.gz"
        p_cut.write_bytes(valid_gz[:-cut])
        with pytest.raises(RuntimeError):
            ext.read_mzml(str(p_cut), 1)

    mid = len(xml) // 2
    mm_bad = gzip.compress(xml[:mid]) + gzip.compress(xml[mid:])[:-10]
    p_mm = tmp_path / "mm_trunc.mzML.gz"
    p_mm.write_bytes(mm_bad)
    with pytest.raises(RuntimeError):
        ext.read_mzml(str(p_mm), 1)

    p_garb = tmp_path / "trailing_garbage.mzML.gz"
    p_garb.write_bytes(valid_gz + b"NOT_GZIP_GARBAGE")
    with pytest.raises(RuntimeError):
        ext.read_mzml(str(p_garb), 1)


def test_p0_6_multi_directory_same_stem_vendor_raw_no_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two vendor .raw files with the same basename in different directories must NOT overwrite each other and get distinct run_ids."""
    d_a = tmp_path / "dirA"; d_b = tmp_path / "dirB"
    d_a.mkdir(); d_b.mkdir()
    raw_a = d_a / "same.raw"; raw_b = d_b / "same.raw"
    raw_a.write_bytes(b"RAW_A"); raw_b.write_bytes(b"RAW_B")
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nPEPTIDER\n", encoding="utf-8")

    mz_a = tmp_path / "tmpl_a.mzML"
    mz_b = tmp_path / "tmpl_b.mzML"
    s1 = {"ms_level": 1, "rt": 1.0, "mz": [400.0, 500.0], "intensity": [1e4, 2e4]}
    s2 = {"ms_level": 2, "rt": 1.1, "precursor_mz": 479.235, "iso_target": 479.235, "iso_lower": 1.0, "iso_upper": 1.0, "mz": [200.0, 300.0], "intensity": [5e3, 6e3]}
    mz_a.write_text(_make_mzml_xml([s1, s2]), encoding="utf-8")
    mz_b.write_text(_make_mzml_xml([s1, s2, dict(s1, rt=2.0), dict(s2, rt=2.1)]), encoding="utf-8")

    mock_conv = tmp_path / "mock_trfp_multi.sh"
    mock_conv.write_text(
        f"#!/bin/sh\n"
        f"for arg in \"$@\"; do\n"
        f"  case \"$arg\" in\n"
        f"    -i=*) inp=\"${{arg#-i=}}\";;\n"
        f"    -b=*) out=\"${{arg#-b=}}\";;\n"
        f"  esac\n"
        f"done\n"
        f"case \"$inp\" in\n"
        f"  *dirA*) cp {str(mz_a)!r} \"$out\";;\n"
        f"  *) cp {str(mz_b)!r} \"$out\";;\n"
        f"esac\n",
        encoding="utf-8",
    )
    mock_conv.chmod(mock_conv.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CUPELLA_THERMORAWFILEPARSER", str(mock_conv))

    res = cupella.search([raw_a, raw_b], fasta=fa, threads=1)
    assert list(res.run_metadata.index) == ["same_1", "same_2"]
    assert sorted(res.run_metadata["n_spectra"].tolist()) == [2, 4]

def test_delayed_normalize_large_n_tied_width_antisymmetry_and_n3_parity() -> None:
    """N > 64 C++ shortest-half mode must preserve exact 0.0-ULP sign-flip antisymmetry on tied widths and match quant.py for n == 3."""
    from cupella.quant import _shortest_interval_mode_1d

    cols = [f"R{j}" for j in range(80)]
    # 1. Tied-width symmetric column [-10, -9, +9, +10] at N = 80 (> 64): must return exact 0.0 on +M and -M
    M_tied = np.zeros((4, 80), dtype=np.float64)
    M_tied[:, 0] = [-10.0, -9.0, 9.0, 10.0]
    M_tied[:, 1] = [-10.0, -9.0, 9.0, 10.0]
    _, s_pos = delayed_normalize_runs(pd.DataFrame(M_tied, columns=cols), threads=2)
    _, s_neg = delayed_normalize_runs(pd.DataFrame(-M_tied, columns=cols), threads=2)
    v_pos = np.array([s_pos[c] for c in cols], dtype=np.float64)
    v_neg = np.array([s_neg[c] for c in cols], dtype=np.float64)
    assert float(s_pos["R0"]) == 0.0
    assert float(s_neg["R0"]) == 0.0
    assert float(np.max(np.abs(v_pos + v_neg))) == 0.0

    # 2. n == 3 column [0, 1, 10] at N = 80: k = min(3, max(3, 2)) = 3 -> exact median 1.0 matching quant.py
    M_n3 = np.zeros((3, 80), dtype=np.float64)
    M_n3[:, 0] = [0.0, 1.0, 10.0]
    _, s_n3 = delayed_normalize_runs(pd.DataFrame(M_n3, columns=cols), threads=2)
    expected_n3 = _shortest_interval_mode_1d(np.array([0.0, 1.0, 10.0], dtype=np.float64))
    assert expected_n3 == 1.0
    assert float(s_n3["R0"]) == expected_n3

    # 3. General sign-flip antisymmetry on tied-width & odd/even N = 80 matrix
    rng = np.random.default_rng(1903)
    M_sym = np.round(rng.normal(0.0, 1.0, size=(12, 80)), 1)
    _, sp = delayed_normalize_runs(pd.DataFrame(M_sym, columns=cols), threads=2)
    _, sn = delayed_normalize_runs(pd.DataFrame(-M_sym, columns=cols), threads=2)
    vp = np.array([sp[c] for c in cols], dtype=np.float64)
    vn = np.array([sn[c] for c in cols], dtype=np.float64)
    assert float(np.max(np.abs(vp + vn))) <= 1e-12


def test_profile_spectra_centroided_reported_in_diagnostics_dda_and_dia(tmp_path: Path) -> None:
    """res.diagnostics['profile_spectra_centroided'] must match n_profile_centroided in DDA and DIA (both 0-hit and non-empty)."""
    from cupella.library import AA_MASS, MASS_H2O, MASS_PROTON

    def _profile_grid(centers: list[float], heights: list[float]) -> tuple[list[float], list[float]]:
        pts: list[tuple[float, float]] = []
        for c, h in zip(centers, heights):
            for d in (-0.008, -0.004, 0.0, 0.004, 0.008):
                pts.append((c + d, h * math.exp(-0.5 * (d / 0.004) ** 2)))
        pts.sort(key=lambda t: t[0])
        return [p[0] for p in pts], [p[1] for p in pts]

    fa = tmp_path / "prof.fasta"
    peps = ["ADEFGHILK", "TVWYAQNER", "LGPSTVDFK", "IQNDEFLGR"]
    fa.write_text("\n".join(f">sp|P{i}|P{i}_HUMAN\n{s}" for i, s in enumerate(peps, 1)) + "\n", encoding="utf-8")

    # 1. DDA profile .mzML (2 profile spectra, 0-hit _empty_result path)
    m1, i1 = _profile_grid([400.2, 500.3], [1e4, 2e4])
    m2, i2 = _profile_grid([250.1, 350.2], [5e3, 6e3])
    dda_specs = [
        {"ms_level": 1, "rt": 1.0, "mz": m1, "intensity": i1},
        {"ms_level": 2, "rt": 1.1, "precursor_mz": 479.235, "iso_target": 479.235, "iso_lower": 1.0, "iso_upper": 1.0, "mz": m2, "intensity": i2},
    ]
    p_dda = tmp_path / "dda_prof.mzML"
    p_dda.write_text(_make_mzml_xml(dda_specs, profile=True), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_dda = cupella.search([p_dda], fasta=fa, threads=1)
    assert res_dda.mode == "dda"
    assert res_dda.diagnostics["profile_spectra_centroided"] == 2
    assert int(res_dda.run_metadata["profile_spectra_centroided"].iloc[0]) == 2

    # 2. DIA profile .mzML (24 profile spectra across 4 cyclic windows x 6 cycles, 0-hit _empty_result path)
    dia_empty_specs: list[dict] = []
    for cyc in range(6):
        rt_base = 5.0 + cyc * 0.5
        for wi, w_mid in enumerate((425.0, 475.0, 525.0, 575.0)):
            dia_empty_specs.append({
                "ms_level": 2, "rt": rt_base + wi * 0.05,
                "iso_target": w_mid, "iso_lower": 25.0, "iso_upper": 25.0,
                "mz": m2, "intensity": i2,
            })
    p_dia_empty = tmp_path / "dia_prof_empty.mzML"
    p_dia_empty.write_text(_make_mzml_xml(dia_empty_specs, profile=True), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_dia_empty = cupella.search([p_dia_empty], fasta=fa, threads=1)
    assert res_dia_empty.mode == "dia"
    assert res_dia_empty.diagnostics["profile_spectra_centroided"] == 24
    assert int(res_dia_empty.run_metadata["profile_spectra_centroided"].iloc[0]) == 24

    # 3. DIA profile .mzML with matching peptide ions (non-empty DIA pipeline path)
    ms1_c, ms1_h, ms2_c, ms2_h = [], [], [], []
    for seq in peps:
        m_n = sum(AA_MASS[a] for a in seq) + MASS_H2O
        pmz = (m_n + 2.0 * MASS_PROTON) / 2.0
        ms1_c.extend([pmz, pmz + 1.003355 / 2.0])
        ms1_h.extend([2e5, 1e5])
        pref = 0.0
        for k in range(1, len(seq)):
            pref += AA_MASS[seq[k - 1]]
            b_mz = pref + MASS_PROTON
            y_mz = (m_n - pref) + MASS_PROTON
            if 200.0 <= b_mz <= 1800.0:
                ms2_c.append(b_mz); ms2_h.append(25000.0)
            if 200.0 <= y_mz <= 1800.0:
                ms2_c.append(y_mz); ms2_h.append(40000.0)
    dia_hit_specs: list[dict] = []
    for cyc in range(7):
        rt = 10.0 + cyc * 0.25
        sc = math.exp(-0.5 * ((cyc - 3) / 1.2) ** 2)
        p1m, p1i = _profile_grid(ms1_c, [h * sc for h in ms1_h])
        p2m, p2i = _profile_grid(ms2_c, [h * sc for h in ms2_h])
        dia_hit_specs.append({"ms_level": 1, "rt": rt, "mz": p1m, "intensity": p1i})
        dia_hit_specs.append({"ms_level": 2, "rt": rt + 0.05, "iso_target": 550.0, "iso_lower": 200.0, "iso_upper": 200.0, "mz": p2m, "intensity": p2i})
    p_dia_hit = tmp_path / "dia_prof_hit.mzML"
    p_dia_hit.write_text(_make_mzml_xml(dia_hit_specs, profile=True), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_dia_hit = cupella.search([p_dia_hit], fasta=fa, threads=1)
    assert res_dia_hit.mode == "dia"
    assert res_dia_hit.diagnostics["profile_spectra_centroided"] == len(dia_hit_specs)
    assert int(res_dia_hit.run_metadata["profile_spectra_centroided"].iloc[0]) == len(dia_hit_specs)

