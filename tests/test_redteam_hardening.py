"""Regression tests for CUPELLA v0.20.2 packaging, export, CLI, and input-validation hardening.

Every test reproduces a verified v0.20.1 failure mode (failing on v0.20.1, passing on v0.20.2).
"""

from __future__ import annotations

import base64
import gzip
import importlib.util
import json
import math
import os
import re
import struct
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import cli, engine
from cupella.export import _UNMOD_AA_MASS, export_diann, export_msstats, export_mzidentml
from cupella.library import MASS_H2O, MASS_PROTON, SpectralLibrary, load_tsv_library, read_fasta, write_tsv_library
from cupella.quant import delayed_normalize_runs
from cupella.tims import read_tims


def _make_mini_pbx(path: Path) -> Path:
    """Create a valid minimal proteomics PBX1 v1 file for CLI qc/normalize/diff tests."""
    pbx_mod_path = Path(__file__).resolve().parent / "test_pbx_ingestion.py"
    spec = importlib.util.spec_from_file_location("_test_pbx_helper", pbx_mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    vals = np.array(
        [
            [1e6, 1.1e6, 0.95e6, 4.0e6, 4.2e6, 3.9e6],
            [2e6, 2.1e6, 1.9e6, 2.0e6, 2.1e6, 1.95e6],
            [0.8e6, 0.85e6, 0.78e6, 0.82e6, 0.79e6, 0.84e6],
            [3e6, 3.1e6, 2.9e6, 3.05e6, 2.95e6, 3.0e6],
        ],
        dtype=np.float32,
    )
    return mod.write_synthetic_pbx(
        path,
        vals,
        gene_ids=[f"P0000{i}" for i in range(4)],
        barcodes=[f"run_{i}" for i in range(6)],
        runs=["b1"] * 6,
        cell_types=["Case", "Case", "Case", "Ctrl", "Ctrl", "Ctrl"],
    )

def _make_mini_mgf(path: Path) -> Path:
    path.write_text(
        "BEGIN IONS\nTITLE=s1\nRTINSECONDS=60\nPEPMASS=622.374\nCHARGE=2+\n"
        "243.134 1000\n342.202 1200\n455.286 1500\nEND IONS\n",
        encoding="utf-8",
    )
    return path


def _make_all_nan_mzml(path: Path) -> Path:
    nan_f64 = base64.b64encode(np.array([np.nan, np.inf, -np.inf], dtype="<f8").tobytes()).decode("ascii")
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml"><run id="r1"><spectrumList count="1">\n'
        '<spectrum index="0" id="scan=1" defaultArrayLength="3">\n'
        '<cvParam accession="MS:1000511" value="2"/>\n'
        '<scanList count="1"><scan><cvParam accession="MS:1000016" value="1.0" unitAccession="UO:0000031"/></scan></scanList>\n'
        '<precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>'
        '<cvParam accession="MS:1000744" value="500.0"/><cvParam accession="MS:1000041" value="2"/>'
        '</selectedIon></selectedIonList></precursor></precursorList>\n'
        '<binaryDataArrayList count="2">\n'
        f'<binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{nan_f64}</binary></binaryDataArray>\n'
        f'<binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{nan_f64}</binary></binaryDataArray>\n'
        '</binaryDataArrayList></spectrum></spectrumList></run></mzML>\n'
    )
    path.write_text(xml, encoding="utf-8")
    return path


# -------------------- P0-1: Packaging, Stripped Binary, macOS libomp, & No-OpenMP Diagnostics --------------------

def test_p0_1_no_openmp_warning_and_accurate_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text(">sp|P00001|TEST_HUMAN Test GN=TST\nELVISLIVESK\n", encoding="utf-8")
    mgf = _make_mini_mgf(tmp_path / "r.mgf")

    monkeypatch.setattr(ext, "has_openmp", lambda: False)
    with pytest.warns(UserWarning, match="without OpenMP"):
        res = cupella.search(mgf, fasta=fa, threads=8)
    assert res.diagnostics["has_openmp"] is False
    assert res.diagnostics["threads"] == 1


def test_p0_1_packaging_files_cibw_strip_and_manifest() -> None:
    root = Path(__file__).resolve().parents[1]
    setup_txt = (root / "setup.py").read_text(encoding="utf-8")
    assert "-g0" in setup_txt and "-Wl,-s" in setup_txt and "-Wl,-x" in setup_txt
    assert "/opt/homebrew/opt/libomp" in setup_txt and "/usr/local/opt/libomp" in setup_txt

    pub_path = root / ".github" / "workflows" / "publish.yml"
    if pub_path.is_file():
        pub_txt = pub_path.read_text(encoding="utf-8")
        assert "cibuildwheel@v2.23.3" in pub_txt
        assert "macos-15" in pub_txt and "ubuntu-24.04-arm" in pub_txt
        assert "has_openmp()" in pub_txt
        assert "CIBW_TEST_SKIP" not in pub_txt

    man_txt = (root / "MANIFEST.in").read_text(encoding="utf-8")
    assert "C3_CONSTANT_AUDIT.md" not in man_txt
    assert "prune figures" in man_txt
    assert "recursive-include tests *.py" in man_txt
    assert "exclude CLAIM.md" in man_txt
    assert "benchmarks/reproduce_public.py" in man_txt


# -------------------- P0-2: DIA-NN Phosphoproteomics Columns --------------------

def test_p0_2_diann_phospho_ptm_columns_joined_and_unmodified_blank(tmp_path: Path) -> None:
    psms = pd.DataFrame([
        {
            "run_id": "r1", "scan_num": 10, "is_target": True, "spectrum_q": 0.001, "protein_q": 0.001,
            "protein_group": "sp|P00001|P1_HUMAN", "proteins": "sp|P00001|P1_HUMAN",
            "sequence": "AGVLDSATEFVEK", "mod_sequence": "AGVLDS(UniMod:21)ATEFVEK", "charge": 2,
            "score": 9.5, "rt_min": 10.0, "precursor_amount": 1.2e6,
        },
        {
            "run_id": "r1", "scan_num": 11, "is_target": True, "spectrum_q": 0.002, "protein_q": 0.001,
            "protein_group": "sp|P00001|P1_HUMAN", "proteins": "sp|P00001|P1_HUMAN",
            "sequence": "AGVLDSATEFVEK", "mod_sequence": "AGVLDS(UniMod:21)ATEFVEK", "charge": 2,
            "score": 7.1, "rt_min": 10.1, "precursor_amount": 8.0e5,
        },
        {
            "run_id": "r1", "scan_num": 20, "is_target": True, "spectrum_q": 0.001, "protein_q": 0.001,
            "protein_group": "sp|P00001|P1_HUMAN", "proteins": "sp|P00001|P1_HUMAN",
            "sequence": "AGVLDSATEFVEK", "mod_sequence": "AGVLDSATEFVEK", "charge": 2,
            "score": 8.8, "rt_min": 9.5, "precursor_amount": 5.0e6,
        },
        {
            "run_id": "r1", "scan_num": 30, "is_target": True, "spectrum_q": 0.001, "protein_q": 0.001,
            "protein_group": "sp|P00002|P2_HUMAN", "proteins": "sp|P00002|P2_HUMAN",
            "sequence": "TATSEYQTFFNPR", "mod_sequence": "TATS(UniMod:21)EYQTFFNPR", "charge": 2,
            "score": 7.5, "rt_min": 12.0, "precursor_amount": 3.0e5,
        },
    ])
    ptm_sites = pd.DataFrame([
        {
            "run_id": "r1", "scan_num": 10, "sequence": "AGVLDSATEFVEK", "charge": 2, "k_phospho": 1,
            "localized_sites_1based": [6], "localized_residues": "S", "site_prob": 0.992,
            "n_isomers": 2, "is_target": True, "is_pala_decoy": False, "spectrum_q": 0.001,
            "lflr": 0.008, "global_flr": 0.004, "passes_flr": True,
        },
        {
            "run_id": "r1", "scan_num": 11, "sequence": "AGVLDSATEFVEK", "charge": 2, "k_phospho": 1,
            "localized_sites_1based": [6], "localized_residues": "S", "site_prob": 0.810,
            "n_isomers": 2, "is_target": True, "is_pala_decoy": False, "spectrum_q": 0.002,
            "lflr": 0.190, "global_flr": 0.030, "passes_flr": False,
        },
    ])
    res = cupella.CupellaResult(
        mode="dda", psms=psms, peptides=psms.iloc[[0, 2, 3]].copy(),
        proteins=pd.DataFrame([
            {"protein_group": "sp|P00001|P1_HUMAN", "is_target": True, "protein_q": 0.001},
            {"protein_group": "sp|P00002|P2_HUMAN", "is_target": True, "protein_q": 0.001},
        ]),
        ptm_sites=ptm_sites,
        protein_matrix=pd.DataFrame({"r1": [20.0, 18.0]}, index=["sp|P00001|P1_HUMAN", "sp|P00002|P2_HUMAN"]),
        precursor_counts=pd.DataFrame(),
        run_metadata=pd.DataFrame({"file": ["/d/r1.mzML"]}, index=pd.Index(["r1"], name="run_id")),
        diagnostics={"fdr_target": 0.01, "fixed_carbamidomethyl": True},
    )
    w = export_diann(res, tmp_path / "diann_ptm")
    rep = pd.read_csv(w["report_tsv"], sep="\t", keep_default_na=False)
    ph_row = rep.loc[rep["Modified.Sequence"] == "AGVLDS(UniMod:21)ATEFVEK"].iloc[0]
    un_row = rep.loc[rep["Modified.Sequence"] == "AGVLDSATEFVEK"].iloc[0]
    unloc_row = rep.loc[rep["Modified.Sequence"] == "TATS(UniMod:21)EYQTFFNPR"].iloc[0]
    assert float(ph_row["PTM.Site.Confidence"]) == pytest.approx(0.992)
    assert float(ph_row["PTM.Q.Value"]) == pytest.approx(0.004)
    assert un_row["PTM.Site.Confidence"] == "" and un_row["PTM.Q.Value"] == ""
    assert unloc_row["PTM.Site.Confidence"] == "" and unloc_row["PTM.Q.Value"] == ""


# -------------------- P0-3 & P1-4: Carbamidomethyl (UniMod:4) & mzIdentML 1.2 Compliance --------------------

def _check_mzid_mass_consistency(mzid_path: Path, max_ppm: float = 1.0) -> None:
    ns = {"m": "http://psidev.info/psi/pi/mzIdentML/1.2"}
    root = ET.parse(mzid_path).getroot()
    pep_mass: dict[str, float] = {}
    for p in root.findall(".//m:SequenceCollection/m:Peptide", ns):
        pid = p.attrib["id"]
        seq = (p.findtext("m:PeptideSequence", default="", namespaces=ns) or "").strip()
        if not seq:
            continue
        neutral = sum(_UNMOD_AA_MASS[c] for c in seq) + MASS_H2O
        for mod in p.findall("m:Modification", ns):
            neutral += float(mod.attrib["monoisotopicMassDelta"])
        pep_mass[pid] = neutral
    for sii in root.findall(".//m:SpectrumIdentificationItem", ns):
        pid = sii.attrib["peptide_ref"]
        if pid not in pep_mass:
            continue
        z = int(sii.attrib["chargeState"])
        expected_mz = (pep_mass[pid] + z * MASS_PROTON) / z
        calc_mz = float(sii.attrib["calculatedMassToCharge"])
        exp_mz = float(sii.attrib["experimentalMassToCharge"])
        ppm_calc = abs(calc_mz - expected_mz) / expected_mz * 1e6
        ppm_exp = abs(exp_mz - expected_mz) / expected_mz * 1e6
        assert ppm_calc < max_ppm, f"{pid}: calc_mz={calc_mz} vs seq+mods={expected_mz} ({ppm_calc:.2f} ppm)"
        assert ppm_exp < max_ppm, f"{pid}: exp_mz={exp_mz} vs seq+mods={expected_mz} ({ppm_exp:.2f} ppm)"


def test_p0_3_carbamidomethyl_unimod4_dda_and_dia_mass_consistency(tmp_path: Path) -> None:
    # DDA: SPIIVCQECK (2 Cys, z=2) with fixed carbamidomethyl
    seq_dda = "SPIIVCQECK"
    cm_dda = sum(_UNMOD_AA_MASS[c] for c in seq_dda) + MASS_H2O + 2 * 57.02146372057
    mz_dda = (cm_dda + 2 * MASS_PROTON) / 2.0
    psms_dda = pd.DataFrame([{
        "run_id": "r1", "scan_num": 5, "is_target": True, "spectrum_q": 0.001, "protein_q": 0.001,
        "protein_group": "sp|P00001|CYS1_HUMAN", "proteins": "sp|P00001|CYS1_HUMAN",
        "sequence": seq_dda, "mod_sequence": seq_dda, "charge": 2, "score": 9.0,
        "calc_mass": cm_dda, "exp_mz": mz_dda, "precursor_amount": 1e6,
    }])
    res_dda = cupella.CupellaResult(
        mode="dda", psms=psms_dda, peptides=psms_dda.copy(),
        proteins=pd.DataFrame([{"protein_group": "sp|P00001|CYS1_HUMAN", "is_target": True, "protein_q": 0.001}]),
        ptm_sites=pd.DataFrame(),
        protein_matrix=pd.DataFrame({"r1": [20.0]}, index=["sp|P00001|CYS1_HUMAN"]),
        precursor_counts=pd.DataFrame(),
        run_metadata=pd.DataFrame({"file": ["/d/r1.mzML"]}, index=pd.Index(["r1"], name="run_id")),
        diagnostics={"fdr_target": 0.01, "fasta": "/d/h.fasta", "fixed_carbamidomethyl": True},
    )
    w_dda = export_diann(res_dda, tmp_path / "dda_c")
    rep_dda = pd.read_csv(w_dda["report_tsv"], sep="\t")
    assert rep_dda["Modified.Sequence"].iloc[0] == "SPIIVC(UniMod:4)QEC(UniMod:4)K"
    assert rep_dda["Precursor.Id"].iloc[0] == "SPIIVC(UniMod:4)QEC(UniMod:4)K2"
    p_ms_dda = export_msstats(res_dda, tmp_path / "dda_c")
    assert pd.read_csv(p_ms_dda)["PeptideSequence"].iloc[0] == "SPIIVC(UniMod:4)QEC(UniMod:4)K"
    p_mzid_dda = export_mzidentml(res_dda, tmp_path / "dda_c")
    _check_mzid_mass_consistency(p_mzid_dda, max_ppm=1.0)
    ns = {"m": "http://psidev.info/psi/pi/mzIdentML/1.2"}
    mods_dda = ET.parse(p_mzid_dda).getroot().findall(".//m:Peptide/m:Modification", ns)
    assert [(m.attrib["location"], m.attrib.get("residues"), m.find("m:cvParam", ns).attrib["accession"]) for m in mods_dda] == [
        ("6", "C", "UNIMOD:4"), ("9", "C", "UNIMOD:4"),
    ]

    # DIA: CLWDLQEQGR (1 Cys, z=2) WITHOUT calc_mass/prec_mz fallback AND WITH prec_mz
    seq_dia = "CLWDLQEQGR"
    psms_dia = pd.DataFrame([{
        "run_id": "dia1", "is_target": True, "precursor_q": 0.001, "run_precursor_q": 0.001, "protein_q": 0.001,
        "protein_group": "sp|P00002|CYS2_HUMAN", "proteins": "sp|P00002|CYS2_HUMAN",
        "sequence": seq_dia, "mod_sequence": seq_dia, "charge": 2, "score": 8.5, "fa_0": 1e5,
    }])
    res_dia = cupella.CupellaResult(
        mode="dia", psms=psms_dia, peptides=psms_dia.copy(),
        proteins=pd.DataFrame([{"protein_group": "sp|P00002|CYS2_HUMAN", "is_target": True, "protein_q": 0.001}]),
        ptm_sites=pd.DataFrame(),
        protein_matrix=pd.DataFrame({"dia1": [19.0]}, index=["sp|P00002|CYS2_HUMAN"]),
        precursor_matrix=pd.DataFrame({"dia1": [16.6]}, index=pd.Index(["CLWDLQEQGR2"], name="precursor_id")),
        precursor_counts=pd.DataFrame(),
        run_metadata=pd.DataFrame({"file": ["/d/dia1.mzML"]}, index=pd.Index(["dia1"], name="run_id")),
        diagnostics={"fdr_target": 0.01, "fasta": "/d/h.fasta", "fixed_carbamidomethyl": True},
    )
    w_dia = export_diann(res_dia, tmp_path / "dia_c")
    pr_dia = pd.read_csv(w_dia["pr_matrix_tsv"], sep="\t")
    assert pr_dia["Modified.Sequence"].iloc[0] == "C(UniMod:4)LWDLQEQGR"
    assert pr_dia["Protein.Group"].iloc[0] == "sp|P00002|CYS2_HUMAN"
    p_mzid_dia = export_mzidentml(res_dia, tmp_path / "dia_c")
    _check_mzid_mass_consistency(p_mzid_dia, max_ppm=1.0)
    sii_dia = ET.parse(p_mzid_dia).getroot().find(".//m:SpectrumIdentificationItem", ns)
    assert float(sii_dia.attrib["experimentalMassToCharge"]) == pytest.approx(652.806237, abs=1e-3)


def test_p1_4_mzidentml_multiprotein_fileformats_libonly_and_unimod385(tmp_path: Path) -> None:
    ns = {"m": "http://psidev.info/psi/pi/mzIdentML/1.2"}
    pg = "sp|P00000|PROT0_HUMAN;sp|P99999|PROT0B_HUMAN"
    psms = pd.DataFrame([
        {
            "run_id": "mgf_r", "scan_num": 1, "is_target": True, "precursor_q": 0.001, "run_precursor_q": 0.001,
            "protein_q": 0.001, "protein_group": pg, "proteins": pg,
            "sequence": "PEPTIDEK", "mod_sequence": "(UniMod:385)PEPTIDEK", "charge": 2, "score": 8.0,
        },
        {
            "run_id": "tims_r", "scan_num": 2, "is_target": True, "precursor_q": 0.001, "run_precursor_q": 0.001,
            "protein_q": 0.001, "protein_group": pg, "proteins": pg,
            "sequence": "PEPTIDEK", "mod_sequence": "PEPTIDEK", "charge": 2, "score": 7.5,
        },
    ])
    res = cupella.CupellaResult(
        mode="dia", psms=psms, peptides=psms.copy(),
        proteins=pd.DataFrame([{"protein_group": pg, "is_target": True, "protein_q": 0.001}]),
        ptm_sites=pd.DataFrame(),
        protein_matrix=pd.DataFrame({"mgf_r": [20.0], "tims_r": [20.0]}, index=[pg]),
        precursor_counts=pd.DataFrame(),
        run_metadata=pd.DataFrame(
            {"file": ["/data/dda_ok.mgf", "/data/run1.d"]},
            index=pd.Index(["mgf_r", "tims_r"], name="run_id"),
        ),
        diagnostics={"fdr_target": 0.01, "library": "/data/my_lib.tsv", "fixed_carbamidomethyl": True},
    )
    p_mzid = export_mzidentml(res, tmp_path / "mzid_p14")
    _check_mzid_mass_consistency(p_mzid, max_ppm=1.0)
    root = ET.parse(p_mzid).getroot()

    # 1. Multi-protein group preserves BOTH accessions across DBSequence, PeptideEvidence, SII, and PDH
    accs = {el.attrib["accession"] for el in root.findall(".//m:SequenceCollection/m:DBSequence", ns)}
    assert {"sp|P00000|PROT0_HUMAN", "sp|P99999|PROT0B_HUMAN"}.issubset(accs)
    pdhs = root.findall(".//m:ProteinAmbiguityGroup/m:ProteinDetectionHypothesis", ns)
    assert len(pdhs) == 2

    # 2. Real FileFormat & SpectrumIDFormat for .mgf and .d
    sd_by_loc = {sd.attrib["location"]: sd for sd in root.findall(".//m:SpectraData", ns)}
    assert sd_by_loc["/data/dda_ok.mgf"].find("m:FileFormat/m:cvParam[@accession='MS:1001062']", ns) is not None
    assert sd_by_loc["/data/dda_ok.mgf"].find("m:SpectrumIDFormat/m:cvParam[@accession='MS:1000774']", ns) is not None
    assert sd_by_loc["/data/run1.d"].find("m:FileFormat/m:cvParam[@accession='MS:1002817']", ns) is not None

    # 3. Library-only DIA omits fictional database.fasta
    sdb = root.find(".//m:SearchDatabase", ns)
    assert sdb is not None
    assert sdb.attrib["location"] == "/data/my_lib.tsv"
    assert "database.fasta" not in p_mzid.read_text(encoding="utf-8")

    # 4. UniMod:385 has exact -17.026549 delta (not 0.000000)
    mod385 = root.find(".//m:Peptide/m:Modification", ns)
    assert mod385 is not None
    assert float(mod385.attrib["monoisotopicMassDelta"]) == pytest.approx(-17.026549, abs=1e-5)


# -------------------- P1-1 & P1-2: Real Gzip Outputs & --out - Stdout Piping --------------------

def test_p1_1_real_gzip_library_roundtrip_and_cli_pbx_gz(tmp_path: Path) -> None:
    lib = SpectralLibrary(
        n_prec=1, n_decoys_per_target=3,
        precursor_mz=np.array([500.25]), charge=np.array([2], dtype=np.int32), irt=np.array([15.0]),
        pair_id=np.array([0], dtype=np.int32), decoy_rank=np.array([0], dtype=np.int32),
        pep_seq=["ELVISLIVESK"], mod_seq=["ELVISLIVESK"], proteins=["sp|P00001|TEST_HUMAN"],
        frag_offsets=np.array([0, 3], dtype=np.int64),
        frag_mz=np.array([243.134, 342.202, 455.286]),
        frag_int=np.array([1.0, 0.8, 0.6], dtype=np.float32),
    )
    gz_lib = tmp_path / "saved_lib.tsv.gz"
    write_tsv_library(lib, gz_lib)
    assert gz_lib.read_bytes()[:2] == b"\x1f\x8b"
    reloaded = load_tsv_library(gz_lib, n_decoys_per_target=3, n_threads=1)
    assert reloaded.n_prec == 4  # 1 target + 3 decoys

    pbx = _make_mini_pbx(tmp_path / "cohort.pbx")
    qc_gz = tmp_path / "qc.json.gz"
    norm_gz = tmp_path / "norm.tsv.gz"
    shifts_gz = tmp_path / "shifts.json.gz"
    diff_gz = tmp_path / "diff.tsv.gz"
    assert cli.main(["qc", str(pbx), "--out", str(qc_gz)]) == 0
    assert cli.main(["normalize", str(pbx), "--out", str(norm_gz), "--shifts", str(shifts_gz)]) == 0
    assert cli.main(["diff", str(pbx), "--out", str(diff_gz)]) == 0
    for fp in (qc_gz, norm_gz, shifts_gz, diff_gz):
        assert fp.read_bytes()[:2] == b"\x1f\x8b", f"{fp.name} is not genuine gzip!"
    assert isinstance(json.loads(gzip.open(qc_gz, "rt").read()), dict)
    assert isinstance(json.loads(gzip.open(shifts_gz, "rt").read()), dict)
    assert len(pd.read_csv(norm_gz, sep="\t", compression="gzip")) == 4
    assert len(pd.read_csv(diff_gz, sep="\t", compression="gzip")) == 4


def test_p1_2_stdout_piping_dash_no_literal_dash_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pbx = _make_mini_pbx(tmp_path / "cohort.pbx")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["qc", str(pbx), "--out", "-"]) == 0
    qc_out = capsys.readouterr().out
    assert isinstance(json.loads(qc_out), dict)

    assert cli.main(["normalize", str(pbx), "--out", "-"]) == 0
    norm_out = capsys.readouterr().out
    assert "protein_group" in norm_out and "P00000" in norm_out

    assert cli.main(["diff", str(pbx), "--out", "-"]) == 0
    diff_out = capsys.readouterr().out
    assert "protein_group" in diff_out and "log2_fc" in diff_out

    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nELVISLIVESK\n", encoding="utf-8")
    mgf = _make_mini_mgf(tmp_path / "r.mgf")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", "-"]) == 2
    assert not (tmp_path / "-").exists(), "Literal ./- file must never be created!"


# -------------------- P1-3: Zero Raw Tracebacks (rc=2 Clean Errors) --------------------

def test_p1_3_corrupt_tims_sqlite_and_missing_optional_deps_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    corrupt_d = tmp_path / "corrupt.d"
    corrupt_d.mkdir()
    (corrupt_d / "analysis.tdf").write_bytes(b"not a valid sqlite database file at all")
    (corrupt_d / "analysis.tdf_bin").write_bytes(b"\x00" * 32)
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nELVISLIVESK\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Corrupt Bruker"):
        read_tims(ext, corrupt_d, 1)
    assert cli.main(["search", str(corrupt_d), "--fasta", str(fa), "--out", str(tmp_path / "out_d")]) == 2
    assert "cupella error:" in capsys.readouterr().err

    # Upfront --h5ad check BEFORE running search()
    mgf = _make_mini_mgf(tmp_path / "r.mgf")
    orig_find_spec = importlib.util.find_spec
    called = []
    monkeypatch.setattr(cli, "search", lambda *a, **kw: called.append(1))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: None if name in ("anndata", "pyarrow") else orig_find_spec(name, *a, **kw))
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--h5ad", "--out", str(tmp_path / "out_h")]) == 2
    assert not called, "--h5ad missing anndata must fail UP FRONT before running search()"
    assert "anndata" in capsys.readouterr().err

    pq = tmp_path / "lib.parquet"
    pq.write_bytes(b"PAR1xxxx")
    assert cli.main(["search", str(mgf), "--library", str(pq), "--out", str(tmp_path / "out_p")]) == 2
    assert not called, "missing pyarrow for .parquet library must fail UP FRONT"
    assert "pyarrow" in capsys.readouterr().err


# -------------------- P1-5: Strict Validation & Non-Finite Guards --------------------

def test_p1_5_strict_validation_threads_seed_fasta_mzml_lib_and_inf_norm(tmp_path: Path) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nELVISLIVESK\n", encoding="utf-8")
    mgf = _make_mini_mgf(tmp_path / "r.mgf")

    for bad_t in ("0", "-5"):
        assert cli.main(["search", str(mgf), "--fasta", str(fa), "--threads", bad_t, "--out", str(tmp_path / f"ot_{bad_t}")]) == 2
    for bad_s in ("-1", str(1 << 80)):
        assert cli.main(["search", str(mgf), "--fasta", str(fa), "--decoy-seed", bad_s, "--out", str(tmp_path / f"os_{bad_s[:4]}")]) == 2

    empty_fa = tmp_path / "empty_seqs.fasta"
    empty_fa.write_text(">P1\n>P2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        read_fasta(empty_fa)
    assert cli.main(["search", str(mgf), "--fasta", str(empty_fa), "--out", str(tmp_path / "oe_fa")]) == 2

    nan_mzml = _make_all_nan_mzml(tmp_path / "all_nan.mzML")
    with pytest.raises(RuntimeError, match="non-finite"):
        ext.read_mzml(str(nan_mzml), 1)
    assert cli.main(["search", str(nan_mzml), "--fasta", str(fa), "--out", str(tmp_path / "oe_mz")]) == 2

    bad_lib = tmp_path / "bad_lib.tsv"
    bad_lib.write_text(
        "PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tProductMz\tLibraryIntensity\n"
        "500.25\t2\t10.0\tELVISLIVESK\tELVISLIVESK\tP1\t243.13\t-5.0\n"
        "NaN\t2\t10.0\tELVISLIVESK\tELVISLIVESK\tP1\tinf\t0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="zero valid transitions"):
        load_tsv_library(bad_lib, n_decoys_per_target=3, n_threads=1)
    assert cli.main(["search", str(mgf), "--library", str(bad_lib), "--out", str(tmp_path / "oe_lib")]) == 2

    # delayed_normalize_runs must sanitize +/-Inf -> NaN across small (<=64), large (>64), and 1-col matrices
    for n_cols in (1, 4, 70):
        rng = np.random.default_rng(7)
        mat = rng.normal(20.0, 1.0, size=(12, n_cols))
        mat[0, 0] = np.inf
        mat[1, -1] = -np.inf
        df_in = pd.DataFrame(mat, index=[f"P{i}" for i in range(12)], columns=[f"r{j}" for j in range(n_cols)])
        norm_out, _ = delayed_normalize_runs(df_in, threads=1)
        arr_out = norm_out.to_numpy(dtype=np.float64)
        assert not np.isinf(arr_out).any(), f"Inf leaked through delayed_normalize_runs for n_cols={n_cols}"
        assert np.isnan(arr_out[0, 0]) and np.isnan(arr_out[1, -1])


# -------------------- P1-6 & P2-1: Hygiene & Private Gene Maps (Zero diagnostics.json Bloat) --------------------

def test_p1_6_and_p2_1_hygiene_and_private_protein_gene_maps(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    cli_src = (root / "src" / "cupella" / "cli.py").read_text(encoding="utf-8")
    assert "OnCourse" not in cli_src

    banned = "".join(["rh", "eon"])
    for folder in (root / "src", root / "tests"):
        for fp in folder.rglob("*.py"):
            txt = fp.read_text(encoding="utf-8", errors="replace").lower()
            assert banned not in txt, f"Unexpected legacy codename found in {fp.relative_to(root)}"

    fa = tmp_path / "uniprot.fasta"
    fa.write_text(
        ">sp|P00441|SODC_HUMAN Superoxide dismutase [Cu-Zn] OS=Homo sapiens OX=9606 GN=SOD1 PE=1 SV=2\n"
        "GDGPVQGIINFEQK\n",
        encoding="utf-8",
    )
    psms = pd.DataFrame([{
        "run_id": "r1", "is_target": True, "spectrum_q": 0.001, "protein_q": 0.001,
        "protein_group": "sp|P00441|SODC_HUMAN", "proteins": "sp|P00441|SODC_HUMAN",
        "sequence": "GDGPVQGIINFEQK", "mod_sequence": "GDGPVQGIINFEQK", "charge": 2,
        "score": 8.0, "precursor_amount": 1e6,
    }])
    res = cupella.CupellaResult(
        mode="dda", psms=psms, peptides=psms.copy(),
        proteins=pd.DataFrame([{"protein_group": "sp|P00441|SODC_HUMAN", "is_target": True, "protein_q": 0.001}]),
        ptm_sites=pd.DataFrame(),
        protein_matrix=pd.DataFrame({"r1": [20.0]}, index=["sp|P00441|SODC_HUMAN"]),
        precursor_counts=pd.DataFrame(),
        run_metadata=pd.DataFrame({"file": ["/d/r1.mzML"]}, index=pd.Index(["r1"], name="run_id")),
        diagnostics={"fdr_target": 0.01},
    )
    engine._attach_fasta_gene_meta(res, fa)
    assert "protein_genes" not in res.diagnostics
    assert "protein_descriptions" not in res.diagnostics
    assert res._protein_genes and res._protein_genes["sp|P00441|SODC_HUMAN"] == "SOD1"

    w = export_diann(res, tmp_path / "exp_priv")
    rep = pd.read_csv(w["report_tsv"], sep="\t")
    assert rep["Genes"].iloc[0] == "SOD1"
    assert "Superoxide dismutase" in rep["First.Protein.Description"].iloc[0]
