"""Physical strip boundaries and winner selection for repeated observations."""
from __future__ import annotations

import numpy as np

from cupella import _cupella_ext as ext
from cupella.calibration import detect_acquisition_mode


def test_mass_error_of_winning_observation_across_scan_words() -> None:
    # Each fragment has two observations in tolerance. The stronger one is
    # at +2 ppm, never the -4 ppm observation that precedes it in m/z order.
    apex = np.array([64, 128], dtype=np.int32)
    scans = np.arange(170, dtype=np.int32)
    rt = scans.astype(np.float32)
    frag = np.array([254., 313., 415., 528., 682., 846.])
    strength = np.array([35., 18., 13., 6., 4., 1.], dtype=np.float32)
    mz = (frag[:, None] * (1. + np.array([-4., 2.]) * 1e-6)).ravel()
    trace = sum(np.exp(-0.5 * ((rt - i) / 1.4) ** 2) for i in apex)
    height = (1. + 60. * trace[:, None, None]) * strength[None, :, None] * np.array([.4, 1.])
    precursor = np.full(scans.size, 510.)
    run = ext.from_arrays(
        np.arange(scans.size + 1) * mz.size, np.tile(mz, scans.size), height.ravel().astype(np.float32),
        scans, np.full(scans.size, 2, dtype=np.uint8), rt, precursor, precursor - 20., precursor + 20., scans * 0,
    )
    empty = scans[:0]
    index = ext.build_dia_run_index(run, empty, [scans], [np.zeros(scans.size, dtype=np.int8)], 1)
    ids = np.arange(257, dtype=np.int32)
    n = ids.size
    # Force overlap, clipped intervals on both sides of bits 63/64, and
    # empty requests interleaved with valid ones, in several work blocks.
    lo = np.choose(ids % 3, [31., 96., 170.]).astype(np.float32)
    hi = np.choose(ids % 3, [94., 161., 169.]).astype(np.float32)

    def extract(threads: int):
        return ext.score_dia_all_strips_packed(
            index, np.array([0, n], dtype=np.int64), ids, np.full(n, precursor[0]), ids * 0 + 2,
            lo, hi, np.arange(n + 1) * frag.size, np.tile(frag, n), np.tile(strength, n), 10., 0., 10., 0., 1.4,
            1, threads, 0., ids // 4, b"", empty, empty.astype(np.uint8), True,
            np.zeros(n, dtype=np.float32), 0., 2, 2., 2.,
        )

    one = extract(1)
    found = ids[ids % 3 != 2]
    np.testing.assert_array_equal(one["prec_idx"], found)
    np.testing.assert_array_equal(one["apex_scan_idx"], apex[found % 3])
    np.testing.assert_allclose(one["frag_med_ppm"], 2., rtol=1e-5)
    many = extract(4)
    assert many.keys() == one.keys()
    for k, v in one.items():
        assert (v.dtype, v.shape, v.tobytes()) == (many[k].dtype, many[k].shape, many[k].tobytes())


def test_dia_is_recognised_by_windows_that_return_in_a_fixed_order() -> None:
    def mode(lower: np.ndarray, upper: np.ndarray, per_cycle: int) -> str:
        """With a survey scan before every cycle."""
        level = np.full(lower.size + lower.size // per_cycle, 2)
        level[:: per_cycle + 1] = 1
        lo, hi = np.zeros(level.size), np.zeros(level.size)
        lo[level == 2], hi[level == 2] = lower, upper
        return detect_acquisition_mode({"ms_level": level, "iso_lower": lo, "iso_upper": hi})

    rng = np.random.default_rng(4)
    narrow = 380.0 + 2.0 * np.arange(300)                               # 300 windows of 2 Th
    assert mode(np.tile(narrow, 4), np.tile(narrow + 2.0, 4), 300) == "dia"
    wide = 400.0 + 25.0 * np.arange(24)
    both = np.concatenate((wide, wide + 12.5))                          # two cycles with shifted windows
    assert mode(np.tile(both, 3), np.tile(both + 25.0, 3), 24) == "dia"
    twice = np.concatenate((wide, wide[::-1]))                          # up and down: a window has two neighbours
    assert mode(np.tile(twice, 3), np.tile(twice + 25.0, 3), 24) == "dia"
    assert mode(np.full(40, 400.0), np.full(40, 1000.0), 1) == "dia"    # all ions at once
    for width in (1.6, 8.0):                                            # around what elutes; so many that windows come back by chance
        centre = rng.uniform(400.0, 1000.0, 90_000)
        assert mode(centre - width / 2, centre + width / 2, 15) == "dda"
    assert mode(np.zeros(60), np.zeros(60), 10) == "dda"                # the file does not name its windows
