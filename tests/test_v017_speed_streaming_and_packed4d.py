"""Regression tests for CUPELLA 0.17.0 pure C++20/SIMD speedups and hardened streaming infrastructure."""

from __future__ import annotations
import math

from pathlib import Path
import struct

import numpy as np
import pandas as pd
import pytest

from cupella import _cupella_ext as ext, engine, evidence, fdr


def test_load_spectra_run_rejects_corrupt_magic_length_overflow_and_bad_invariants(tmp_path: Path) -> None:
    """save_spectra_run/load_spectra_run round-trips bit-identically and rejects hostile/corrupt spill files without FD leaks or OOM."""
    # 1. Corrupt magic
    p_magic = tmp_path / "bad_magic.bin"
    p_magic.write_bytes(struct.pack("<Q", 0xDEADBEEF) + b"\x00" * 64)
    with pytest.raises(RuntimeError, match="magic"):
        ext.load_spectra_run(str(p_magic))

    # 2. Hostile vector length overflow (0xFFFFFFFFFFFFFFFFULL) — must reject BEFORE resize and not leak FILE*!
    p_huge = tmp_path / "huge_len.bin"
    p_huge.write_bytes(struct.pack("<Qq d Q", 0x4355505352554E31, 1, 0.0, 0xFFFFFFFFFFFFFFFF))
    for _ in range(8):
        with pytest.raises(RuntimeError, match="Corrupt vector length"):
            ext.load_spectra_run(str(p_huge))

    # 3. Structural invariant mismatch (n_spectra=5 with offsets=[0, 999999] and mz=[100.0])
    buf = bytearray(struct.pack("<Qqd", 0x4355505352554E31, 5, 0.0))
    buf += struct.pack("<Q2q", 2, 0, 999999)     # offsets len 2 != 6
    buf += struct.pack("<Q1d", 1, 100.0)         # mz len 1
    for _ in range(14):
        buf += struct.pack("<Q", 0)
    p_bad = tmp_path / "bad_struct.bin"
    p_bad.write_bytes(bytes(buf))
    with pytest.raises(RuntimeError, match="Corrupt SpectraRun"):
        ext.load_spectra_run(str(p_bad))

    # 4. Real non-FAIMS (empty faims_cv) bit-exact save_spectra_run -> load_spectra_run round-trip!
    from test_ms1_rt_order import _write_mzml
    mz_path = tmp_path / "non_faims_rt.mzML"
    _write_mzml(mz_path, [
        {"rt_min": 1.0, "ms_level": 1, "mz": [400.1, 500.2, 600.3], "intensity": [1000.0, 2500.0, 500.0]},
        {"rt_min": 1.1, "ms_level": 2, "precursor_mz": 500.2, "iso_target": 500.0, "iso_lower": 12.5, "iso_upper": 12.5,
         "mz": [175.119, 312.167, 488.250], "intensity": [400.0, 900.0, 1200.0]},
        {"rt_min": 1.2, "ms_level": 1, "mz": [400.1, 500.2], "intensity": [800.0, 1900.0]},
    ])
    run_orig = ext.read_mzml(str(mz_path), 1)
    assert run_orig.n_spectra == 3
    p_ok = tmp_path / "non_faims_ok.bin"
    ext.save_spectra_run(run_orig, str(p_ok))
    run_rt = ext.load_spectra_run(str(p_ok))
    assert run_rt.n_spectra == run_orig.n_spectra
    d_orig, d_rt = run_orig.to_dict(), run_rt.to_dict()
    for k in ("mz", "intensity", "offsets", "rt_min", "ms_level", "faims_cv"):
        np.testing.assert_array_equal(np.asarray(d_rt[k]), np.asarray(d_orig[k]))

    # 5. FAIMS-populated valid round-trip AND corrupt partial faims_cv rejection (len=1 != n_spectra=3)!
    raw_ok = bytearray(p_ok.read_bytes())
    # Walk binary format to locate faims_cv (vector index 12 after 24B header:
    # 0:offsets(i64), 1:mz(f64), 2:intensity(f32), 3:scan_num(i32), 4:ms_level(u8), 5:rt_min(f32),
    # 6:precursor_mz(f64), 7:iso_target(f64), 8:iso_lower(f64), 9:iso_upper(f64),
    # 10:precursor_charge(i32), 11:parent_spec_idx(i32), 12:faims_cv(f32))
    esz = [8, 8, 4, 4, 1, 4, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4]
    off = 24
    for vi in range(12):
        cnt = struct.unpack_from("<Q", raw_ok, off)[0]
        off += 8 + cnt * esz[vi]
    faims_cnt = struct.unpack_from("<Q", raw_ok, off)[0]
    assert faims_cnt == 0
    # Valid FAIMS (3 float32 CV values matching n_spectra=3) must load cleanly and match bit-exact
    faims_good = bytes(raw_ok[:off]) + struct.pack("<Q3f", 3, -45.0, -45.0, -65.0) + bytes(raw_ok[off + 8:])
    p_fg = tmp_path / "faims_good.bin"
    p_fg.write_bytes(faims_good)
    run_fg = ext.load_spectra_run(str(p_fg))
    assert run_fg.n_spectra == 3
    np.testing.assert_array_equal(np.asarray(run_fg.to_dict()["faims_cv"]), np.array([-45.0, -45.0, -65.0], dtype=np.float32))
    # Corrupt partial FAIMS (1 float32 CV value != n_spectra=3) must raise RuntimeError!
    faims_bad = bytes(raw_ok[:off]) + struct.pack("<Q1f", 1, -45.0) + bytes(raw_ok[off + 8:])
    p_fb = tmp_path / "faims_partial_bad.bin"
    p_fb.write_bytes(faims_bad)
    with pytest.raises(RuntimeError, match="faims_cv"):
        ext.load_spectra_run(str(p_fb))


def test_multi_knockoff_paired_dense_matches_python_on_nan_and_ties() -> None:
    """multi_knockoff_paired_dense matches fdr.multi_knockoff_qvalues identically including NaN scores and exact T/D ties."""
    rng = np.random.default_rng(1701)
    n_p, m = 200, 3
    pid = np.repeat(np.arange(n_p, dtype=np.int64), 1 + m)
    is_t = np.tile([True, False, False, False], n_p)
    sc = rng.normal(0.0, 2.0, n_p * (1 + m))
    sc[is_t & (pid < 80)] += 6.0
    # Inject NaNs on some decoys and targets + exact T/D ties
    sc[1] = np.nan
    sc[8] = np.nan
    sc[40] = sc[41]
    q_py, w_py = fdr.multi_knockoff_qvalues(sc, is_t, pid, m)
    q_c, w_c = ext.multi_knockoff_paired_dense(sc, is_t.astype(np.uint8), pid, n_p, m)
    np.testing.assert_allclose(q_c, q_py, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(w_c, w_py)


def test_unique_base_cols_f32_and_categorical_strings_and_least_worth_clamp() -> None:
    """std::bit_cast unique_base_cols_f32 drops constant/duplicate cols cleanly, Categorical supports .str, and least_worth handles share>=1."""
    rng = np.random.default_rng(1702)
    c0 = rng.normal(0.0, 1.0, 500).astype(np.float32)
    c1 = np.full(500, 3.14, dtype=np.float32)     # constant -> dropped
    c2 = c0.copy()                                # duplicate of c0 -> dropped
    c3 = rng.normal(1.0, 2.0, 500).astype(np.float32)
    X = np.ascontiguousarray(np.column_stack([c0, c1, c2, c3]), dtype=np.float32)
    keep = np.asarray(ext.unique_base_cols_f32(X, 2), dtype=np.int64)
    np.testing.assert_array_equal(keep, np.array([0, 3], dtype=np.int64))

    # pd.Categorical string series supports pandas .str accessor cleanly
    cat_lu = engine._build_cat_str(["PEPTIDEK", "ANOTHERR", "PEPTIDEK"])
    s = pd.Series(engine._take_str_series(cat_lu, np.array([0, 2, 1], dtype=np.int64)))
    assert s.str.startswith("PEP").tolist() == [True, True, False]

    # least_worth must never raise IndexError even when given_up >= 1.0!
    by = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    ratio = np.array([0.5, 1.0, 2.0, 5.0], dtype=np.float64)
    val = evidence.least_worth(by, ratio, 4, 1.5)
    assert np.isfinite(val)

    # _CohortSpillStore cleans up cleanly on close()
    store = engine._CohortSpillStore()
    d_path = store._dir
    store.write_dict("t0", {"x": np.arange(10, dtype=np.float64)})
    got = store.read_dict("t0", unlink=True)
    np.testing.assert_array_equal(got["x"], np.arange(10, dtype=np.float64))
    store.close()
    assert not d_path.exists()


def test_default_packed_tims_empty_safe() -> None:
    """Default-constructed PackedTims never crashes on has_mobility, n_peaks, metadata, or build_dia_run_index."""
    pt = ext.PackedTims()
    assert pt.n_spectra == 0
    assert pt.has_mobility is False
    assert pt.n_peaks() == 0
    assert pt.packed_bytes() == 0
    md = pt.metadata()
    assert md["n_spectra"] == 0 and md["n_peaks"] == 0
    idx = ext.build_dia_run_index(pt, np.empty(0, dtype=np.int32), [], [], 1)
    assert idx.n_strips() == 0 and idx.n_ms1() == 0



def test_elution_spectra_1d_mobility_raises_value_error(tmp_path: Path) -> None:
    """Passing mobility to ext.elution_spectra on a 1D SpectraRun without mobilities must raise ValueError, not SIGSEGV."""
    from test_ms1_rt_order import _write_mzml

    mzml = tmp_path / "tiny_1d.mzML"
    _write_mzml(mzml, [
        {"ms_level": 2, "rt_min": 1.0, "precursor_mz": 500.0, "iso_lo": 50.0, "iso_hi": 50.0,
         "mz": np.array([300.0, 400.0]), "intensity": np.array([100.0, 200.0])},
        {"ms_level": 2, "rt_min": 1.5, "precursor_mz": 500.0, "iso_lo": 50.0, "iso_hi": 50.0,
         "mz": np.array([300.0, 400.0]), "intensity": np.array([120.0, 220.0])},
    ])
    run = ext.read_mzml(str(mzml), 1)
    assert not run.has_mobility
    from cupella.own_library import unmodified
    masses = ext.build_digest_db(["a"], ["PEPTIDEKAAAAAAR"], 7, 30, 0, 1, False, False, False, 0, True, True).residue_masses()
    table = unmodified(["PEPTIDEK"], np.array([2], dtype=np.int32), np.array([0], dtype=np.int32))
    with pytest.raises(ValueError, match="mobilities"):
        ext.elution_spectra(
            run, table, masses, ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0),
            200.0, 1500.0, 1, 0.2, 1,
            np.array([0.9], dtype=np.float64), 0.05,
        )


def test_runs_prior_blank_runs_zero_drift() -> None:
    """Appending blank runs (zero positive identifications) must cause exact 0.000000 drift in RunsPrior."""
    from cupella import twin

    rng = np.random.default_rng(376)
    n = 60
    prot_base = rng.normal(-0.5, 1.0, size=(3, n))
    ratio_base = np.where(rng.random((3, n)) < 0.35, rng.uniform(1.5, 6.0, size=(3, n)), -np.inf)
    searched_base = np.ones((3, n), dtype=np.uint8)

    rp1 = ext.RunsPrior(n)
    for r in range(3):
        rp1.add(prot_base[r], ratio_base[r], searched_base[r], 1)
    rp1.learn(1)
    lo1 = [np.asarray(rp1.log_odds(prot_base[r], ratio_base[r], searched_base[r], 1)) for r in range(3)]

    rp2 = ext.RunsPrior(n)
    for r in range(3):
        rp2.add(prot_base[r], ratio_base[r], searched_base[r], 1)
    for _ in range(2):
        rp2.add(np.full(n, -2.0), np.full(n, -np.inf), np.ones(n, dtype=np.uint8), 1)
    rp2.learn(1)
    lo2 = [np.asarray(rp2.log_odds(prot_base[r], ratio_base[r], searched_base[r], 1)) for r in range(3)]

    for r in range(3):
        assert float(np.max(np.abs(lo1[r] - lo2[r]))) == 0.0, f"Blank-run drift on run {r}!"

    p_all = [[float(prot_base[r, i]) for r in range(3)] + [-2.0, -2.0] for i in range(n)]
    r_all = [[float(ratio_base[r, i]) for r in range(3)] + [-math.inf, -math.inf] for i in range(n)]
    s_all = [[True, True, True, True, True] for _ in range(n)]
    ref_out, _, _ = twin.ref_runs_prior(p_all, r_all, s_all)
    for r in range(3):
        ref_r = np.array([ref_out[i][r] for i in range(n)], dtype=np.float64)
        assert float(np.max(np.abs(lo2[r] - ref_r))) < 1e-6


def test_packed_run_ms1_area_and_rank_score_exact_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PackedRun DiaRunIndex must retain 100% of MS1 XIC signal (ms1_area > 0) and match flat SpectraRun 0.0-ULP bit-for-bit."""
    import cupella
    from test_tims import _experiment

    exp = _experiment(tmp_path, seed=17, present=40, absent=40, mode="dia", cycles=30)
    orig_read_tims = engine.read_tims
    seen_flags: list[bool] = []
    seen_types: list[type] = []

    def _run_with(compact_flag: bool):
        def _wrapped(ext_m, folder, n_threads=0, *, compact=None):
            seen_flags.append(compact_flag)
            obj = orig_read_tims(ext_m, folder, n_threads=n_threads, compact=compact_flag)
            seen_types.append(type(obj))
            return obj
        monkeypatch.setattr(engine, "read_tims", _wrapped)
        return cupella.search([exp["run"]], library=exp["library"], threads=1)

    res_flat = _run_with(False)
    res_pack = _run_with(True)
    assert seen_flags == [False, True], f"Monkeypatch not invoked properly: {seen_flags}"
    assert seen_types == [ext.SpectraRun, ext.PackedTims], f"Expected [SpectraRun, PackedTims], got {seen_types}"

    pf = res_flat.psms[(res_flat.psms["is_target"]) & (res_flat.psms["precursor_q"] <= 0.01)].sort_values(["sequence", "charge"]).reset_index(drop=True)
    pp = res_pack.psms[(res_pack.psms["is_target"]) & (res_pack.psms["precursor_q"] <= 0.01)].sort_values(["sequence", "charge"]).reset_index(drop=True)
    assert len(pf) >= 20, f"Expected >=20 target calls, got {len(pf)}"
    assert list(zip(pp["sequence"], pp["charge"])) == list(zip(pf["sequence"], pf["charge"])), "PackedRun target calls drifted from flat SpectraRun!"
    assert "ms1_area" in pf.columns and float(pf["ms1_area"].max()) > 0.0
    assert float(pp["ms1_area"].max()) > 0.0, "PackedRun dropped MS1 XIC signal (ms1_area == 0.0)!"
    for col in ("ms1_area", "rank_score", "score", "xic_area", "ms1_ppm", "precursor_q"):
        assert col in pf.columns and col in pp.columns, f"Missing column {col}"
        np.testing.assert_array_equal(pp[col].to_numpy(), pf[col].to_numpy(), err_msg=f"0-ULP diff in {col}")
