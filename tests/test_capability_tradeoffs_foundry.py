"""Permanent Verifier Foundry for CUPELLA v0.22.0 (Pillars A, B, C + all design-review invariants).

Every test here MUST fail cleanly (rc == 1, NOT import/collection rc == 4) on live v0.20.2 (e3325289)
and pass cleanly on v0.22.0.
"""
from __future__ import annotations

import inspect
import math
import pathlib

import numpy as np
import pytest

import cupella
import cupella._cupella_ext as ext
import cupella.engine as eng
from cupella.own_library import form_signatures, peptidoform_strata, signature_strata


def _write_min_mzml(path: pathlib.Path, spectra: list[dict]) -> pathlib.Path:
    """Write a minimal valid uncompressed 64-bit mzML file (zero external deps)."""
    import base64, struct
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r1">',
        f'<spectrumList count="{len(spectra)}">',
    ]
    for idx, sp in enumerate(spectra):
        mzs = np.asarray(sp["mz"], dtype="<f8")
        ints = np.asarray(sp["int"], dtype="<f8")
        b_mz = base64.b64encode(mzs.tobytes()).decode("ascii")
        b_in = base64.b64encode(ints.tobytes()).decode("ascii")
        lvl = int(sp["ms_level"])
        rt = float(sp["rt_min"])
        parts.append(f'<spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="{mzs.size}">')
        parts.append(f'<cvParam accession="MS:1000511" name="ms level" value="{lvl}"/>')
        parts.append(f'<scanList count="1"><scan><cvParam accession="MS:1000016" name="scan start time" value="{rt}" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>')
        if lvl == 2:
            tgt = float(sp["iso_target"])
            lo = float(sp.get("iso_lo", 1.0))
            hi = float(sp.get("iso_hi", 1.0))
            z = int(sp.get("charge", 0))
            parts.append('<precursorList count="1"><precursor>')
            parts.append(
                f'<isolationWindow>'
                f'<cvParam accession="MS:1000827" name="isolation window target m/z" value="{tgt}"/>'
                f'<cvParam accession="MS:1000828" name="isolation window lower offset" value="{lo}"/>'
                f'<cvParam accession="MS:1000829" name="isolation window upper offset" value="{hi}"/>'
                f'</isolationWindow>'
            )
            z_xml = f'<cvParam accession="MS:1000041" name="charge state" value="{z}"/>' if z > 0 else ""
            parts.append(f'<selectedIonList count="1"><selectedIon><cvParam accession="MS:1000744" name="selected ion m/z" value="{tgt}"/>{z_xml}</selectedIon></selectedIonList>')
            parts.append('</precursor></precursorList>')
        parts.append('<binaryDataArrayList count="2">')
        parts.append(f'<binaryDataArray><cvParam accession="MS:1000523" name="64-bit float"/><cvParam accession="MS:1000576" name="no compression"/><cvParam accession="MS:1000514" name="m/z array"/><binary>{b_mz}</binary></binaryDataArray>')
        parts.append(f'<binaryDataArray><cvParam accession="MS:1000523" name="64-bit float"/><cvParam accession="MS:1000576" name="no compression"/><cvParam accession="MS:1000515" name="intensity array"/><binary>{b_in}</binary></binaryDataArray>')
        parts.append('</binaryDataArrayList></spectrum>')
    parts.append('</spectrumList></run></mzML>')
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def test_foundry_cupella01_unified_multi_ptm_and_ns_gt_12() -> None:
    """Pillar B (CUPELLA-01): unified k=3..8 enumeration, calibrated ns>12 is_comp, default max_var=2, bijective multiset strata, TMT static mass."""
    sig = inspect.signature(cupella.search)
    assert "max_mods" in sig.parameters, "cupella.search must expose max_mods"
    assert sig.parameters["max_mods"].default is None

    names = ["P1", "P2", "P3"]
    seqs = [
        "AGSVTLYSQK",              # 4 STY -> C(4,3)=4 <= 64 exact enumerated 3x Phospho
        "AGMDMFMWMNMVMIMLMK",      # 8 M -> C(8,8)=1 exact enumerated 8x Ox@M
        "SGSATGSYTSVSQSTGSVYTSK",  # 14 STY > 12 -> C(14,2)=91 > 64 unified multiplicity-calibrated is_comp
    ]
    db8 = ext.build_digest_db(names, seqs, 6, 60, 3, 1, True, True, False, 8, True, True, 1)
    assert hasattr(db8, "get_peptidoform_mods"), "DigestDB must expose variable-width get_peptidoform_mods"
    all_ids = np.arange(db8.n_peptidoforms(), dtype=np.int32)
    mp, mt, nm, ic = db8.get_peptidoform_mods(all_ids)
    assert mp.shape[1] == 8 and mt.shape[1] == 8
    assert int(nm.max()) >= 8, "8x Oxidation@M must be represented natively without 2-slot truncation"
    assert int((nm == 3).sum()) >= 4, "3x Phospho must be enumerated natively"
    assert int(ic.sum()) >= 2, "ns > 12 composition forms must be emitted natively in unified table"

    # Bijective multiset peptidoform_strata == signature_strata(form_signatures(...))
    pair = np.array([7, 7, 7, 7], dtype=np.int32)
    kind = np.array([
        [2, 0, 0, 0],
        [2, 2, 0, 0],
        [2, 2, 2, 0],
        [1, 2, 0, 0],
    ], dtype=np.uint8)
    s_direct = peptidoform_strata(np.zeros(4, dtype=np.uint8), kind)
    s_from_sig = signature_strata(form_signatures(pair, kind))
    assert np.unique(s_direct).size == 4, f"1P/2P/3P/1Ox+1P collided: {s_direct}"
    assert np.array_equal(s_direct, s_from_sig), "peptidoform_strata and signature_strata must match identically"

    # ResidueMasses.peptide_neutral_mass honors static TMT6plex mass
    db_tmt = ext.build_digest_db(
        ["T"], ["AGSVTLYSQK"], 6, 60, 3, 1, False, True, False, 3, True, True, 1,
        [], [("K", 229.162932), ("N-term", 229.162932)],
    )
    rm = db_tmt.residue_masses()
    assert hasattr(rm, "peptide_neutral_mass")
    db_bare = ext.build_digest_db(["T"], ["AGSVTLYSQK"], 6, 60, 3, 1, False, True, False, 3, True, True, 1)
    dm_tmt = rm.peptide_neutral_mass("AGSVTLYSQK") - db_bare.residue_masses().peptide_neutral_mass("AGSVTLYSQK")
    assert abs(dm_tmt - 2.0 * 229.162932) < 1e-4, f"Expected 2x TMT6plex static mass, got {dm_tmt}"


def test_foundry_cupella02_enzymatic_6_60_3mc_hla_7_30_uncapped_sharding() -> None:
    """Pillar B (CUPELLA-02): enzymatic 6-60 AA / 3 MC, HLA/HLA-II 7-30 AA, 10 kDa ceiling, uncapped sharding."""
    assert eng._ENZYME_TABLE["trypsin"] == ("trypsin", 0, 6, 60, 3)
    assert eng._ENZYME_TABLE["hla"] == ("nonspecific", 5, 7, 30, 0)
    assert eng._ENZYME_TABLE["hla-ii"] == ("nonspecific", 5, 7, 30, 0)
    pep6 = "ACDEFK"
    pep55 = "GLSVTPLYSQDGVNAFHEILQPMTWYCGSVTPLYSQDGVNAFHEILQPMTWYCK"
    mc3_prot = "AAAKDDDKFFFKGGGK"
    db = ext.build_digest_db(["P1", "P2", "P3"], [pep6, pep55, mc3_prot], 6, 60, 3, 1, False, False, False, 0, True, True, 1)
    seqs = set(db.get_sequences(list(range(db.n_sequences()))))
    assert pep6 in seqs, "6-AA tryptic peptide missing"
    assert pep55 in seqs, "55-AA (~6 kDa) tryptic peptide missing"
    assert mc3_prot in seqs, "3-missed-cleavage peptide missing"
    src_e = inspect.getsource(eng._DdaDatabase.__init__)
    assert "min(32," not in src_e, "Hardcoded 32-shard cap must be removed"


def test_foundry_cupella03_z1_to_6_missing_m0_raw_mz_and_fz1_to_4(tmp_path: pathlib.Path) -> None:
    """Pillar A (CUPELLA-03): z=1..6, FIX A2 missing-M0 6-10 kDa, FIX A1 raw m/z shift, unified fz=1..4 (z=2->1), exact Poisson twin sync."""
    rm = ext.ResidueMasses(True)
    mt5 = ext.MatchTable([0], ["GLSVTPLYSQDGVNAFHEILQPMTWYCK"], [5], np.full((1, 2), -1, dtype=np.int16), np.zeros((1, 2)))
    codes5 = np.array([[1010, 2010, 3010, 4010, 14010]], dtype=np.int32)
    mzs5 = ext.ions_of_codes(mt5, rm, codes5, 1)
    assert np.all(mzs5 > 100.0), f"fz=1..4 ions_of_codes failed: {mzs5}"

    import cupella.twin as twin
    twin_src = inspect.getsource(twin)
    assert "min(charge - 1, 4)" in twin_src or "min(z - 1, 4)" in twin_src
    assert "expm1" in twin_src or "poisson" in twin_src.lower()

    # FIX A2: missing-M0 8.5 kDa z=6 envelope (M0 & M1 omitted completely; M+2..M+9 present) must be recovered by unmix_spectra!
    mass_8k = 8500.0
    z = 6
    iso_step = 1.0033548378
    mono_mz = (mass_8k + z * 1.007276466812) / z
    lam = mass_8k * 0.000597
    ms1_mzs, ms1_ints = [], []
    for k in range(2, 10):  # M0 and M1 completely ABSENT!
        p_k = math.exp(-lam) * (lam ** k) / math.factorial(k)
        ms1_mzs.append(mono_mz + k * iso_step / z)
        ms1_ints.append(float(p_k * 1e7))
    mzml_p = _write_min_mzml(tmp_path / "missing_m0_8k.mzML", [
        {"ms_level": 1, "rt_min": 10.0, "mz": ms1_mzs, "int": ms1_ints},
        {"ms_level": 2, "rt_min": 10.01, "iso_target": mono_mz + 4.0 * iso_step / z, "iso_lo": 5.0, "iso_hi": 5.0, "charge": 0,
         "mz": [300.1, 400.2, 500.3, 600.4], "int": [1e5, 1e5, 1e5, 1e5]},
    ])
    run = ext.read_mzml(str(mzml_p))
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)
    unm = ext.unmix_spectra(run, ext.MatchTable([], [], [], np.zeros((0, 2), dtype=np.int16), np.zeros((0, 2))), rm, tol, 0.0, 20.0, False, 1)
    assert len(unm) >= 1, f"FIX A2 failed: missing-M0 8.5 kDa z=6 envelope was dropped by unmix_spectra (len={len(unm)})"


def test_foundry_design_review_regressions() -> None:
    """All 7 design-review fixes: has_direct_col=False, zero 800k/400k cliffs, nterm_mod_mask rt_net, Evidence.drop_training_scratch, SpilledDiaChunks."""
    sig_cv = inspect.signature(eng._dia_group_cv_rescore_and_pick)
    assert "has_direct_col" in sig_cv.parameters, "Missing explicit has_direct_col parameter"
    assert sig_cv.parameters["has_direct_col"].default is False, "has_direct_col MUST default to False (never True!)"

    src_sd = inspect.getsource(eng._search_directly)
    src_sf = inspect.getsource(eng._DdaDatabase.search_further)
    assert "800_000" not in src_sd and "800000" not in src_sd, "n_envelopes > 800_000 scale cliff must be absent"
    assert "_ROUGH_WINDOW" not in src_sf, "_ROUGH_WINDOW per-window decoy pruning drift must be absent"

    assert hasattr(ext.Evidence, "drop_training_scratch"), "Evidence.drop_training_scratch missing"
    assert hasattr(ext, "SpilledDiaChunks"), "Pass-2 SpilledDiaChunks missing"
    assert hasattr(ext, "score_dia_all_strips_to_spill"), "score_dia_all_strips_to_spill missing"
    assert hasattr(ext, "materialize_dia_spill"), "materialize_dia_spill missing"

    # RtConvModel & fit_rt_conv accept variable max_k (k=3) and explicit nterm_mod_mask!
    mp3 = np.array([[0, 2, 5], [0, 3, -1]], dtype=np.int16)
    mt3 = np.array([[4, 2, 2], [2, 1, 0]], dtype=np.uint8)
    g = np.ones((2, 4), dtype=np.float32)
    mdl = ext.fit_rt_conv(["SMSVLSPTGDFQR", "SMAVLFPGDFQR"], g, np.array([10.0, 20.0]), np.array([10.0, 20.0]), np.array([0, 1], dtype=np.uint8), mp3, mt3, 2, 1, 1 << 4)
    out = mdl.predict(["SMSVLSPTGDFQR", "SMAVLFPGDFQR"], g, np.array([10.0, 20.0]), mp3, mt3, 1)
    assert out.shape == (2,) and np.all(np.isfinite(out))


def test_foundry_strata_60bit_and_dia_phys_symmetry():
    """Permanent regression guard: 60-bit peptidoform_strata (semi << 32 | sig32) preserves 7/8-mod strata without 24-bit leakage."""
    from cupella.own_library import peptidoform_strata, look_again_at_modified
    # 7-mod and 8-mod peptidoforms occupy bits 24..31 of mod_sig32; semi=0 must stay 0 under >> 32!
    semi0 = np.array([0, 0, 1], dtype=np.uint8)
    kind8 = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 2, 2],
    ], dtype=np.int64)
    st = peptidoform_strata(semi0, kind8)
    assert int(st[0] >> 32) == 0 and int(st[1] >> 32) == 0 and int(st[2] >> 32) == 1
    assert int(st[1] & 0xFFFFFFFF) != 0 and int(st[0] & 0xFFFFFFFF) == 0
    # Ensure 7-mod-only high bits (bits 24..31) are recognized as modified by look_again_at_modified's 32-bit mask
    assert int(st[1] & 0xFFFFFFFF) > 0xFFFFFF


def test_foundry_form_keys_and_max_mods_library_free_dia(tmp_path: Path, monkeypatch) -> None:
    """Pillar B regression guard: form_keys must be row-independent & charge-invariant under >> 3 for k=0..8,
    and single-shard + multi-shard max_mods=3 library-free DIA must match DirectEvidence without IndexError.
    """
    import base64
    import zlib
    import cupella.engine as eng
    from cupella import _cupella_ext as ext
    from cupella.own_library import DirectEvidence, form_keys

    AA_MASS = {
        "A": 71.037113805, "C": 160.030648505, "D": 115.026943065, "E": 129.042593135,
        "F": 147.068413945, "G": 57.021463735, "H": 137.058911875, "I": 113.084064015,
        "K": 128.094963050, "L": 113.084064015, "M": 131.040484645, "N": 114.042927470,
        "P": 97.052763875, "Q": 128.058577540, "R": 156.101111050, "S": 87.032028435,
        "T": 101.047678505, "V": 99.068413945, "W": 186.079312980, "Y": 163.063328575,
    }
    MASS_H2O = 18.010564684
    MASS_PROTON = 1.007276466812

    # (a) Unit proof: row-independence across mixed k<=2 + k>=3 batches and (key_z2 >> 3) == (key_z3 >> 3) for k=3..8
    pair_a = np.array([10, 10, 11], dtype=np.int64)
    rank_a = np.array([0, 0, 0], dtype=np.int64)
    pos_a = np.array([[-1, -1, -1], [2, -1, -1], [1, 4, -1]], dtype=np.int64)
    kind_a = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0]], dtype=np.int64)
    z_a = np.array([2, 2, 3], dtype=np.int64)
    k_no3 = form_keys(pair_a, rank_a, pos_a, kind_a, z_a, 4)

    pair_b = np.array([10, 10, 11, 12, 12], dtype=np.int64)
    rank_b = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    pos_b = np.array([[-1, -1, -1], [2, -1, -1], [1, 4, -1], [1, 3, 5], [1, 3, 5]], dtype=np.int64)
    kind_b = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [2, 2, 2], [2, 2, 2]], dtype=np.int64)
    z_b = np.array([2, 2, 3, 2, 3], dtype=np.int64)
    k_w3 = form_keys(pair_b, rank_b, pos_b, kind_b, z_b, 4)

    assert np.array_equal(k_no3, k_w3[:3]), "k<=2 rows must not change key namespace when k>=3 rows appear in the same batch"
    assert (int(k_w3[3]) >> 3) == (int(k_w3[4]) >> 3), "k>=3 form_keys must be charge-invariant under >> 3 for DirectEvidence"
    assert (int(k_w3[3]) >> 62) == 1 and (int(k_w3[0]) >> 62) == 0, "inline and overflow namespaces must be disjoint on bit 62"

    pos_8 = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    kind_8 = np.ones((2, 8), dtype=np.int64)
    k8 = form_keys(np.array([7, 7]), np.array([0, 0]), pos_8, kind_8, np.array([2, 4]), 4)
    assert (int(k8[0]) >> 3) == (int(k8[1]) >> 3)

    # (b) & (c) End-to-end single-shard AND multi-shard mixed 60 unmodified + 15 3x-phospho library-free DIA
    rng = np.random.default_rng(707)
    aa_plain = list("ACDEFGHILNPQVW")
    unmod_peps = ["".join(rng.choice(aa_plain, size=10).tolist()) + ("K" if i % 2 == 0 else "R") for i in range(60)]
    tri_peps = []
    for _ in range(36):
        body = "".join(rng.choice(aa_plain, size=6).tolist())
        tri_peps.append("AS" + body[:2] + "T" + body[2:4] + "S" + body[4:] + "K")

    bg_peps = ["".join(rng.choice(aa_plain, size=10).tolist()) + ("K" if i % 2 == 0 else "R") for i in range(180)]
    fa = tmp_path / "mixed_tri.fasta"
    fa.write_text("\n".join(f">P{i}\n{seq}" for i, seq in enumerate(unmod_peps + tri_peps + bg_peps)) + "\n", encoding="utf-8")

    mass_p = 79.966331
    entries = []
    for idx, seq in enumerate(unmod_peps):
        neutral = sum(AA_MASS[c] for c in seq) + MASS_H2O
        pmz = neutral / 2.0 + MASS_PROTON
        rt = 1.0 + 0.12 * idx
        frags, pref = [], 0.0
        for j in range(1, len(seq)):
            pref += AA_MASS[seq[j - 1]]
            frags.append((pref + MASS_PROTON, 4000.0))
            frags.append((neutral - pref + MASS_PROTON, 6000.0))
        entries.append((pmz, 2, rt, frags))
    for idx, seq in enumerate(tri_peps):
        p_sites = {1, 4, 7}
        neutral = sum(AA_MASS[c] for c in seq) + MASS_H2O + 3.0 * mass_p
        pmz = neutral / 2.0 + MASS_PROTON
        rt = 8.0 + 0.11 * idx
        frags, pref = [], 0.0
        for j in range(1, len(seq)):
            pref += AA_MASS[seq[j - 1]] + (mass_p if (j - 1) in p_sites else 0.0)
            frags.append((pref + MASS_PROTON, 4000.0))
            frags.append((neutral - pref + MASS_PROTON, 6000.0))
        entries.append((pmz, 2, rt, frags))

    wins = [(400.0 + 40.0 * k, 440.0 + 40.0 * k) for k in range(15)]
    scans, scan_num = [], 1
    for cyc in range(80):
        rt = 0.5 + cyc * 0.15
        ms1_mz, ms1_in = [350.0], [10.0]
        for pmz, z, ert, _ in entries:
            w = float(np.exp(-0.5 * ((rt - ert) / 0.18) ** 2))
            if w > 0.08:
                ms1_mz.extend([pmz, pmz + 1.003355 / z, pmz + 2.00671 / z])
                ms1_in.extend([1e5 * w, 6e4 * w, 2e4 * w])
        ord1 = np.argsort(ms1_mz)
        scans.append((scan_num, 1, rt, 0.0, 0.0, 0.0, np.asarray(ms1_mz)[ord1], np.asarray(ms1_in)[ord1]))
        scan_num += 1
        for lo, hi in wins:
            m2, i2 = [210.0], [5.0]
            for pmz, z, ert, frags in entries:
                if lo <= pmz < hi:
                    w = float(np.exp(-0.5 * ((rt - ert) / 0.18) ** 2))
                    if w > 0.08:
                        for fmz, fint in frags:
                            if 200.0 <= fmz <= 1800.0:
                                m2.append(fmz); i2.append(fint * w)
            ord2 = np.argsort(m2)
            scans.append((scan_num, 2, rt, 0.5 * (lo + hi), lo, hi, np.asarray(m2)[ord2], np.asarray(i2)[ord2]))
            scan_num += 1

    def _enc(arr: np.ndarray) -> str:
        return base64.b64encode(zlib.compress(np.asarray(arr, dtype="<f8").tobytes())).decode("ascii")

    xml_parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r1"><spectrumList count="' + str(len(scans)) + '">',
    ]
    for idx_s, (sn, lvl, rt, tgt, lo, hi, mza, ina) in enumerate(scans):
        prec_xml = ""
        if lvl == 2:
            hw = 0.5 * (hi - lo)
            prec_xml = (
                f'<precursorList count="1"><precursor><isolationWindow>'
                f'<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{tgt:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{hw:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{hw:.4f}"/>'
                f'</isolationWindow></precursor></precursorList>'
            )
        xml_parts.append(
            f'<spectrum index="{idx_s}" id="scan={sn}" defaultArrayLength="{len(mza)}">'
            f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{lvl}"/>'
            f'<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>'
            f'<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt:.4f}" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>'
            f'{prec_xml}'
            f'<binaryDataArrayList count="2">'
            f'<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/><cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/><cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/><binary>{_enc(mza)}</binary></binaryDataArray>'
            f'<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/><cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/><cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/><binary>{_enc(ina)}</binary></binaryDataArray>'
            f'</binaryDataArrayList></spectrum>'
        )
    xml_parts.append('</spectrumList></run></mzML>')
    mzml_p = tmp_path / "mixed_tri_dia.mzML"
    mzml_p.write_text("\n".join(xml_parts), encoding="utf-8")

    # (b) Single-shard: DirectEvidence.sure MUST retain unmodified + 3x-phospho peptides (not 15/75!)
    sure_sizes: list[int] = []
    orig_de_init = DirectEvidence.__init__
    def _spy_init(self, *args, **kwargs):
        orig_de_init(self, *args, **kwargs)
        sure_sizes.append(int(self.sure.size))
    monkeypatch.setattr(DirectEvidence, "__init__", _spy_init)

    res_single = cupella.search(str(mzml_p), fasta=str(fa), modifications=["Phospho@STY", "Oxidation@M"], max_mods=3, threads=2)
    assert sure_sizes and max(sure_sizes) >= 85, f"DirectEvidence dropped unmodified peptides under max_mods=3: sure_sizes={sure_sizes}"
    called_s = set(res_single.psms.loc[res_single.psms["is_target"].astype(bool) & (res_single.psms["precursor_q"] <= 0.01), "sequence"])
    assert len(called_s & set(unmod_peps)) >= 50 and len(called_s & set(tri_peps)) >= 25

    # (c) Multi-shard (n_shards >= 2): MUST complete cleanly without IndexError and retain both populations!
    monkeypatch.setattr(eng, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(eng, "_DDA_SHARD_TARGET_OCC", 8000)
    sure_sizes.clear()
    res_multi = cupella.search(str(mzml_p), fasta=str(fa), modifications=["Phospho@STY", "Oxidation@M"], max_mods=3, threads=2)
    assert sure_sizes and max(sure_sizes) >= 85, f"Multi-shard DirectEvidence dropped unmodified peptides: sure_sizes={sure_sizes}"
    called_m = set(res_multi.psms.loc[res_multi.psms["is_target"].astype(bool) & (res_multi.psms["precursor_q"] <= 0.01), "sequence"])
    assert len(called_m & set(unmod_peps)) >= 50 and len(called_m & set(tri_peps)) >= 25

def _build_synthetic_dia_mzml(
    mzml_path: pathlib.Path,
    entries: list[tuple[float, int, float, list[tuple[float, float]], bool]],
    n_cycles: int = 80,
) -> pathlib.Path:
    """Write a synthetic zlib-compressed 64-bit DIA mzML; entry[4] toggles MS1 envelope presence."""
    import base64
    import zlib

    wins = [(400.0 + 40.0 * k, 440.0 + 40.0 * k) for k in range(15)]
    scans, scan_num = [], 1
    for cyc in range(n_cycles):
        rt = 0.5 + cyc * 0.15
        ms1_mz, ms1_in = [350.0], [10.0]
        for pmz, z, ert, _, has_ms1 in entries:
            if not has_ms1:
                continue
            w = float(np.exp(-0.5 * ((rt - ert) / 0.18) ** 2))
            if w > 0.08:
                ms1_mz.extend([pmz, pmz + 1.003355 / z, pmz + 2.00671 / z])
                ms1_in.extend([1e5 * w, 6e4 * w, 2e4 * w])
        ord1 = np.argsort(ms1_mz)
        scans.append((scan_num, 1, rt, 0.0, 0.0, 0.0, np.asarray(ms1_mz)[ord1], np.asarray(ms1_in)[ord1]))
        scan_num += 1
        for lo, hi in wins:
            m2, i2 = [210.0], [5.0]
            for pmz, z, ert, frags, _ in entries:
                if lo <= pmz < hi:
                    w = float(np.exp(-0.5 * ((rt - ert) / 0.18) ** 2))
                    if w > 0.08:
                        for fmz, fint in frags:
                            if 200.0 <= fmz <= 1800.0:
                                m2.append(fmz)
                                i2.append(fint * w)
            ord2 = np.argsort(m2)
            scans.append((scan_num, 2, rt, 0.5 * (lo + hi), lo, hi, np.asarray(m2)[ord2], np.asarray(i2)[ord2]))
            scan_num += 1

    def _enc(arr: np.ndarray) -> str:
        return base64.b64encode(zlib.compress(np.asarray(arr, dtype="<f8").tobytes())).decode("ascii")

    xml_parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r1"><spectrumList count="' + str(len(scans)) + '">',
    ]
    for idx_s, (sn, lvl, rt, tgt, lo, hi, mza, ina) in enumerate(scans):
        prec_xml = ""
        if lvl == 2:
            hw = 0.5 * (hi - lo)
            prec_xml = (
                f'<precursorList count="1"><precursor><isolationWindow>'
                f'<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{tgt:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{hw:.4f}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{hw:.4f}"/>'
                f'</isolationWindow></precursor></precursorList>'
            )
        xml_parts.append(
            f'<spectrum index="{idx_s}" id="scan={sn}" defaultArrayLength="{len(mza)}">'
            f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{lvl}"/>'
            f'<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>'
            f'<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt:.4f}" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>'
            f'{prec_xml}'
            f'<binaryDataArrayList count="2">'
            f'<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/><cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/><cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/><binary>{_enc(mza)}</binary></binaryDataArray>'
            f'<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/><cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/><cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/><binary>{_enc(ina)}</binary></binaryDataArray>'
            f'</binaryDataArrayList></spectrum>'
        )
    xml_parts.append('</spectrumList></run></mzML>')
    mzml_path.write_text("\n".join(xml_parts), encoding="utf-8")
    return mzml_path


def test_foundry_v0221_sharded_every_plain_parity(tmp_path: pathlib.Path, monkeypatch) -> None:
    """v0.22.1 regression guard: sharded (n_shards > 1) library-free DIA must keep full every_plain tryptic coverage identically to n_shards == 1."""
    AA_MASS = {
        "A": 71.037113805, "C": 160.030648505, "D": 115.026943065, "E": 129.042593135,
        "F": 147.068413945, "G": 57.021463735, "H": 137.058911875, "I": 113.084064015,
        "K": 128.094963050, "L": 113.084064015, "M": 131.040484645, "N": 114.042927470,
        "P": 97.052763875, "Q": 128.058577540, "R": 156.101111050, "S": 87.032028435,
        "T": 101.047678505, "V": 99.068413945, "W": 186.079312980, "Y": 163.063328575,
    }
    MASS_H2O = 18.010564684
    MASS_PROTON = 1.007276466812

    rng = np.random.default_rng(22101)
    aa_plain = list("ACDEFGHILNPQVW")
    pass1_peps = ["".join(rng.choice(aa_plain, size=10).tolist()) + ("K" if i % 2 == 0 else "R") for i in range(55)]
    ms2_only_peps = ["".join(rng.choice(aa_plain, size=10).tolist()) + ("K" if i % 2 == 0 else "R") for i in range(35)]
    bg_peps = ["".join(rng.choice(aa_plain, size=10).tolist()) + ("K" if i % 2 == 0 else "R") for i in range(150)]
    fa = tmp_path / "sharded_plain.fasta"
    fa.write_text("\n".join(f">P{i}\n{s}" for i, s in enumerate(pass1_peps + ms2_only_peps + bg_peps)) + "\n", encoding="utf-8")

    entries = []
    for idx, seq in enumerate(pass1_peps):
        neutral = sum(AA_MASS[c] for c in seq) + MASS_H2O
        pmz = neutral / 2.0 + MASS_PROTON
        rt = 1.0 + 0.11 * idx
        frags, pref = [], 0.0
        for j in range(1, len(seq)):
            pref += AA_MASS[seq[j - 1]]
            frags.append((pref + MASS_PROTON, 4000.0))
            frags.append((neutral - pref + MASS_PROTON, 6000.0))
        entries.append((pmz, 2, rt, frags, True))
    for idx, seq in enumerate(ms2_only_peps):
        neutral = sum(AA_MASS[c] for c in seq) + MASS_H2O
        pmz = neutral / 2.0 + MASS_PROTON
        rt = 7.5 + 0.11 * idx
        frags, pref = [], 0.0
        for j in range(1, len(seq)):
            pref += AA_MASS[seq[j - 1]]
            frags.append((pref + MASS_PROTON, 4000.0))
            frags.append((neutral - pref + MASS_PROTON, 6000.0))
        entries.append((pmz, 2, rt, frags, False))  # NO MS1 -> never in Pass-1 wins; requires every_plain!

    mzml_p = _build_synthetic_dia_mzml(tmp_path / "sharded_plain.mzML", entries, n_cycles=80)

    res_single = cupella.search(str(mzml_p), fasta=str(fa), modifications=["Oxidation@M"], max_mods=2, threads=2)
    n_plain_s = int(res_single.diagnostics["own_library"]["n_plain"])
    called_s = set(res_single.psms.loc[res_single.psms["is_target"].astype(bool) & (res_single.psms["precursor_q"] <= 0.01), "sequence"])
    assert n_plain_s >= 200, f"Single-shard n_plain unexpectedly low: {n_plain_s}"
    assert len(called_s & set(ms2_only_peps)) >= 25, f"Single-shard missed MS2-only every_plain peptides: {len(called_s & set(ms2_only_peps))}"

    # Force n_shards >= 3 so sharding is exercised on the exact same tryptic FASTA
    monkeypatch.setattr(eng, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(eng, "_DDA_SHARD_TARGET_OCC", 1200.0)
    res_multi = cupella.search(str(mzml_p), fasta=str(fa), modifications=["Oxidation@M"], max_mods=3, threads=2)
    n_plain_m = int(res_multi.diagnostics["own_library"]["n_plain"])
    called_m = set(res_multi.psms.loc[res_multi.psms["is_target"].astype(bool) & (res_multi.psms["precursor_q"] <= 0.01), "sequence"])
    assert n_plain_m == n_plain_s, f"Sharded library-free DIA dropped every_plain coverage: n_plain_multi={n_plain_m} vs n_plain_single={n_plain_s}"
    assert len(called_m & set(ms2_only_peps)) >= 25, f"Sharded library-free DIA lost MS2-only peptides: {len(called_m & set(ms2_only_peps))} vs {len(called_s & set(ms2_only_peps))}"


def test_foundry_v0221_k3_proven_mod_types_and_absent_mod_zero_fp(tmp_path: pathlib.Path, monkeypatch) -> None:
    """v0.22.1 regression guard: k=3 combinations of Pass-1-proven mod types enter Pass 2 even with 0 Pass-1 k=3 hits, while absent mod types stay 0 FP."""
    AA_MASS = {
        "A": 71.037113805, "C": 160.030648505, "D": 115.026943065, "E": 129.042593135,
        "F": 147.068413945, "G": 57.021463735, "H": 137.058911875, "I": 113.084064015,
        "K": 128.094963050, "L": 113.084064015, "M": 131.040484645, "N": 114.042927470,
        "P": 97.052763875, "Q": 128.058577540, "R": 156.101111050, "S": 87.032028435,
        "T": 101.047678505, "V": 99.068413945, "W": 186.079312980, "Y": 163.063328575,
    }
    MASS_H2O = 18.010564684
    MASS_PROTON = 1.007276466812
    MASS_OX = 15.99491461957
    MASS_AC = 42.010564684

    rng = np.random.default_rng(22102)
    aa_clean = list("ACDEFGHILNPQVW")  # no M, no S/T/Y
    # 40 parent peptides with two M residues: their unmodified form is present in Pass 1 (known),
    # and their k=3 form (Acetyl@N-term + 2x Ox@M) has MS2-only (0 Pass-1 k=3 hits!)
    parent_m2_peps = []
    for i in range(40):
        body = "".join(rng.choice(aa_clean, size=7).tolist())
        parent_m2_peps.append("A" + body[:2] + "M" + body[2:5] + "M" + body[5:] + ("K" if i % 2 == 0 else "R"))
    # 25 additional unmodified peptides + 45 single-Ox@M + 45 single-Acetyl@N-term (all with MS1+MS2 -> prove Ox & Acetyl in Pass 1 at q<=0.01!)
    extra_plain = ["".join(rng.choice(aa_clean, size=10).tolist()) + ("K" if i % 2 == 0 else "R") for i in range(25)]
    ox1_peps = ["A" + "".join(rng.choice(aa_clean, size=4).tolist()) + "M" + "".join(rng.choice(aa_clean, size=4).tolist()) + "K" for _ in range(45)]
    ac1_peps = ["".join(rng.choice(aa_clean, size=10).tolist()) + "R" for _ in range(45)]
    # 120 STY-rich background peptides (unenriched: ZERO phospho spectra in mzML!)
    bg_sty = ["S" + "".join(rng.choice(list("ACDEFGHILNPQSTVY"), size=9).tolist()) + "K" for _ in range(120)]

    fa = tmp_path / "k3_proven.fasta"
    all_prots = parent_m2_peps + extra_plain + ox1_peps + ac1_peps + bg_sty
    fa.write_text("\n".join(f">P{i}\n{s}" for i, s in enumerate(all_prots)) + "\n", encoding="utf-8")

    def _make_entry(seq: str, rt: float, mod_by_pos: dict[int, float], nterm_mass: float, has_ms1: bool):
        neutral = sum(AA_MASS[c] for c in seq) + MASS_H2O + sum(mod_by_pos.values()) + nterm_mass
        pmz = neutral / 2.0 + MASS_PROTON
        frags, pref = [], nterm_mass
        for j in range(1, len(seq)):
            pref += AA_MASS[seq[j - 1]] + mod_by_pos.get(j - 1, 0.0)
            frags.append((pref + MASS_PROTON, 4000.0))
            frags.append((neutral - pref + MASS_PROTON, 6000.0))
        return (pmz, 2, rt, frags, has_ms1)

    entries = []
    t_cur = 1.0
    for seq in parent_m2_peps + extra_plain:
        entries.append(_make_entry(seq, t_cur, {}, 0.0, True))
        t_cur += 0.08
    for seq in ox1_peps:
        m_pos = seq.index("M")
        entries.append(_make_entry(seq, t_cur, {m_pos: MASS_OX}, 0.0, True))
        t_cur += 0.08
    for seq in ac1_peps:
        entries.append(_make_entry(seq, t_cur, {}, MASS_AC, True))
        t_cur += 0.08
    for seq in parent_m2_peps:
        m_idxs = [idx for idx, ch in enumerate(seq) if ch == "M"]
        # k = 3: Acetyl@N-term + 2x Oxidation@M with MS1+MS2 so it wins Pass-1 pseudo-spectra in s.wins
        entries.append(_make_entry(seq, t_cur, {m_idxs[0]: MASS_OX, m_idxs[1]: MASS_OX}, MASS_AC, True))
        t_cur += 0.09

    mzml_p = _build_synthetic_dia_mzml(tmp_path / "k3_proven.mzML", entries, n_cycles=130)

    # Simulate Pass-1 having 0 k>=3 1% FDR hits in teachers.found (while Ox & Acetyl ARE proven at 1% FDR
    # and k=3 candidates won Pass-1 envelopes in s.wins): v0.22.0 drops all k=3 from wins; v0.22.1 recovers them!
    orig_lor = eng._library_of_runs
    def _strip_pass1_k3(searches, teachers, *args, **kwargs):
        if teachers.found is not None and len(teachers.found):
            _, _kd = eng.df_mod_arrays(teachers.found)
            keep = (_kd > 0).sum(axis=1) < 3
            keep_idx = np.flatnonzero(keep).astype(np.int32)
            teachers.found = teachers.found.iloc[keep_idx].reset_index(drop=True)
            teachers.spectra = ext.take_spectra(teachers.spectra, keep_idx)
        return orig_lor(searches, teachers, *args, **kwargs)
    monkeypatch.setattr(eng, "_library_of_runs", _strip_pass1_k3)

    res = cupella.search(
        str(mzml_p), fasta=str(fa),
        modifications=["Phospho@STY", "Oxidation@M", "Acetyl@N-term"],
        max_mods=3, threads=2,
    )
    p1 = res.psms[res.psms["is_target"].astype(bool) & (res.psms["precursor_q"] <= 0.01)]
    mod_col = "mod_sequence" if "mod_sequence" in p1.columns else "modified_sequence"
    mod_seqs = p1[mod_col].astype(str)
    n_k3 = int((mod_seqs.str.contains("UniMod:1", regex=False) & (mod_seqs.str.count("UniMod:35") == 2)).sum())
    n_phos = int(mod_seqs.str.contains("UniMod:21", regex=False).sum())
    assert n_k3 >= 15, f"Expected >= 15 recovered k=3 (Acetyl + 2x Ox) precursors in Pass 2, got {n_k3}"
    assert n_phos == 0, f"Absent unenriched Phospho@STY leaked into Pass 2: {n_phos} FP"


def test_foundry_v0221_max_mods_upfront_validation(tmp_path: pathlib.Path, capsys) -> None:
    """v0.22.1 regression guard: out-of-range max_mods (<0 or >8) must raise ValueError upfront in Python API and exit non-zero in CLI."""
    import cupella.cli as cli

    for bad in (-1, -5, 9, 100, True):
        with pytest.raises(ValueError, match="between 0 and 8"):
            cupella.search(str(tmp_path / "missing.mzML"), fasta=str(tmp_path / "missing.fasta"), max_mods=bad)
        with pytest.raises(ValueError, match="between 0 and 8"):
            eng._DdaDatabase(
                ["P1"], ["ACDEFGHIK"], ("trypsin", 0, 6, 60, 3),
                True, False, False, True, [], [], 1, max_mods=bad,
            )

    for bad_s in ("-1", "9"):
        rc = cli.main(["search", str(tmp_path / "missing.mzML"), "--fasta", str(tmp_path / "missing.fasta"), "--out", str(tmp_path / "out"), "--max-mods", bad_s])
        err = capsys.readouterr().err
        assert rc == 2, f"Expected CLI exit code 2 for --max-mods {bad_s}, got {rc}"
        assert "between 0 and 8" in err, f"Expected clear range error in stderr, got: {err!r}"

    # Valid boundary values 0 and 8 must be accepted cleanly
    for good in (0, 8):
        db = eng._DdaDatabase(
            ["P1"], ["ACDEFGHIK"], ("trypsin", 0, 6, 60, 3),
            True, False, False, True, [], [], 1, max_mods=good,
        )
        assert db._args[9] == good

