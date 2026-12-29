# CUPELLA

**Zero-tuning-knob proteomics search, rescoring, PTM localization, and quantification engine for DDA, DIA, library-free DIA, 4D timsTOF, and isobaric TMT.**

CUPELLA runs one unified C++20/OpenMP and Python core across Orbitrap, Astral, TripleTOF/ZenoTOF, and Bruker timsTOF `.d` acquisitions with zero dataset-specific tuning knobs, exact thread-count determinism (`1t == 8t`), and empirically calibrated Multi-Knockoff+ FDR and FLR control.

## What's New in `0.17.0`

**Pure zero-heuristic DIA speed, multi-run disk-backed streaming with binary `SpectraRun` Pass-2 reload, and lossless 4D Bruker `timsTOF diaPASEF` `PackedRun` — with equal counts and rounded summaries across all `26 / 26` paired receipts (`0 / 307` result-metric diffs: `0` precursor, protein-group, PSM, eFDP, PTM, or ratio-bias differences anywhere):**

- **Lossless 4D Bruker `timsTOF diaPASEF` `PackedRun` (`tims_reader.hpp`, `elution.hpp`, `dia_core.hpp`, `tims.py`):** Demand-paged delta-encoded 4D peak storage cuts 4-run 200 ng HeLa `diaPASEF` peak RAM **`1.81×`** (`13857.1 -> 7637.6 MiB`, `-6.07 GiB`) and takes **`12.8%` less time** (`561.3 -> 489.5 s`, `1.15×` faster). Full MS1 preservation between `PackedRun` and flat `SpectraRun` is verified on a simulated 4D run by exact `0.0`-ULP unit-test parity across `ms1_area`, `rank_score`, `score`, `xic_area`, `ms1_ppm`, and `precursor_q` (`tests/test_v017_speed_streaming_and_packed4d.py`, asserting `[SpectraRun, PackedTims]`) and equal identification summaries across all 4D `timsTOF` benchmarks (`73,185 -> 73,185` precursors, `6,961 -> 6,961` protein groups). Also saves `-1.77 GiB` on `low_input_tims1` (`31644.5 -> 29827.0 MiB`), `-1.33 GiB` and `-84.9 s` on `low_input_tims2` (`36135.5 -> 34772.3 MiB`), and `-110.6 MiB` on `Plasma, timsTOF`.
- **Multi-run disk-backed streaming (`_CohortSpillStore`, binary `SpectraRun` scratch spill, `pd.Categorical` string columns, `malloc_trim(0)`):** In a multi-run memory-scaling test loading one 2 h HeLa DIA mzML file `2`, `6`, and `12` times (`hela_stream_01..12`; runs of distinct biological samples can add more), the **`2 -> 12` load memory slope is `1.80×` flatter** (`81.44 -> 45.28 MiB/load`), saving **`-448.0 MiB`** peak RSS (`6787.7 -> 6339.6 MiB`) and **`-204.3 s`** (`10.0%` less time, `2042.0 -> 1837.7 s`, `1.11×` faster) at `12` loads with equal summaries (`74,259 -> 74,259` precursors, `6,614 -> 6,614` PGs). Across the two single-measurement half-spans (which are noisier), peak RSS at `6` loads is `+84.9 MiB` higher (`6186.5 -> 6271.4 MiB`; `2 -> 6` grows `1.80×` faster, `53.3 -> 96.1 MiB/load`) while `6 -> 12` grows `8.81×` slower (`100.2 -> 11.4 MiB/load`). Also saves `-0.86 GiB` on `aif_6run` (`12731.4 -> 11848.1 MiB`), `-320.5 MiB` on `null_mbr`, `-220.0 MiB` on `mouse_own`, `-120.6 MiB` and `-109.8 s` on `astral_6run`, and `-92.9 MiB` on `hela_own`.
- **Zero-ULP C++20/AVX-512 DIA speedups (`spec_net.hpp`, `evidence_core.hpp`, `hgb_core.hpp`, `dia_core.hpp`, `mzml_reader.hpp`):** `6×64` register-tiled `SpecConv`, L1-tiled `score_judge_indexed` + `HeapTree4` + 16-core `Walk::fit` + `start_compact` + `avx512f` `best_split_col`, continuous work-bounded DIA wavefront with `O(1)` RT bin skip and parallel `0.1-Da` NNLS, and `16 MiB` parallel `read_mzml` run **`21` of `23` DIA searches faster** (`2` within `0.05 s`: `ecoli_own +0.04 s` and `pb_single1 -0.01 s`; up to `12.8%` less time on `tims_pasef`, `10.0%` less time on `12`-load HeLa, `7.1%` on `null_mbr`, `6.9%` on `hela_lib`, `6.3%` on `exploris4`, `5.7%` on `diaphos_plain`, `5.4%` on `diaphos_mod`, `5.0%` on `hela_own`, `4.8%` on `swath_lib`, `4.2%` on `astral_6run`). On DDA searches, `8 / 23` take less time and `15 / 23` take more time (including `+0.08–0.10 s` fixed overhead on the three half-second synthetic phospho pools).
- **Statistical & API hardening:** Exact `0.000000` blank-run invariance in `RunsPrior` (`runs_core.hpp`, `twin.py`, skipping empty `!has_pos` blank runs), safe `ValueError` guard for `elution_spectra` mobility on 1D runs (`bindings.cpp`), hardened RAII `save_spectra_run`/`load_spectra_run` handling both non-FAIMS and FAIMS runs with strict structural invariant checks, restored `int32` peak-count overflow and float-range guards in `dia_core.hpp`, and full `numpy 2.6.0` compatibility (`0` `np.append` calls anywhere in `src/` or `tests/`).

## Master Benchmarks (`0.16.0` vs `0.17.0`)

All paired numbers below were measured on Google Cloud Spot hosts with 8 threads per search, warm local NVMe, one paired timing per version in alternating run order, and exact `setup.py` flags (`-O3 -ffp-contract=off`, no `-march=native`): the `25` standard suites ran on 60-vCPU `c3d` Spot hosts and the repeated-HeLa scaling test ran on a 16-vCPU `c3d-highmem-16` Spot host (every paired `0.16.0` vs `0.17.0` comparison ran on the same host). All `307` result metrics (precursors, protein groups, PSMs, empirical FDP, PTM sites, ratio biases, and 5-seed repeatability) across all `26 / 26` paired receipts have equal counts and rounded summaries (`0` diffs).

![CUPELLA 0.17.0 compared with 0.16.0: change of the search time of 23 data-independent and 23 data-dependent searches; number of results compared, none of which differs; negative controls without any accepted call](figures/fig1_identification_calibration.png)

![CUPELLA 0.17.0 compared with 0.16.0: peak memory and time while one run is loaded 2, 6 and 12 times; change of the peak memory of data-independent and data-dependent searches](figures/fig2_quantification_blind.png)

### DIA, 4D timsTOF & Multi-Run Scaling Speed and Memory (`0.16.0 -> 0.17.0`, `21` Faster, `2` Within `0.05 s` Across `23` DIA Searches)

| Dataset | 1% Precursors (0.16.0 -> 0.17.0) | 1% Protein Groups | Wall Time (s) | Peak RSS (MiB) |
|---|---|---|---|---|
| HeLa 4-run 4D diaPASEF (library) | 73,185 -> 73,185 | 6,961 -> 6,961 | 561.3 -> 489.5 | 13857.1 -> 7637.6 |
| HeLa 12-load DIA Scaling (library) | 74,259 -> 74,259 | 6,614 -> 6,614 | 2042.0 -> 1837.7 | 6787.7 -> 6339.6 |
| Low-input timsTOF (single-run) | 8,151 -> 8,151 | 1,795 -> 1,795 | 1791.7 -> 1779.5 | 31644.5 -> 29827.0 |
| Low-input timsTOF (2-run free) | 11,079 -> 11,079 | 2,215 -> 2,215 | 4053.1 -> 3968.1 | 36135.5 -> 34772.3 |
| AIF 6-run (library-free DIA) | 112,372 -> 112,372 | 9,657 -> 9,657 | 2155.1 -> 2099.8 | 12731.4 -> 11848.1 |
| Astral 6-run (library-free DIA) | 146,910 -> 146,910 | 11,870 -> 11,870 | 2607.7 -> 2498.0 | 18984.9 -> 18864.3 |
| Exploris 4-run (library DIA) | 65,392 -> 65,392 | 8,103 -> 8,103 | 574.2 -> 538.1 | 6057.1 -> 6279.8 |
| HeLa Orbitrap (library DIA) | 74,306 -> 74,306 | 6,607 -> 6,607 | 164.9 -> 153.6 | 8238.3 -> 8309.7 |
| Kidney, SWATH (library DIA) | 21,970 -> 21,970 | 2,621 -> 2,621 | 231.7 -> 220.6 | 5809.2 -> 5987.2 |
| Mouse Orbitrap (library DIA) | 78,914 -> 78,914 | 7,105 -> 7,105 | 170.3 -> 167.9 | 8238.3 -> 8309.7 |
| E. coli Orbitrap (library DIA) | 11,079 -> 11,079 | 1,572 -> 1,572 | 33.1 -> 32.0 | 8238.3 -> 8309.7 |
| HeLa Orbitrap (library-free) | 102,996 -> 102,996 | 6,567 -> 6,567 | 833.1 -> 791.2 | 13098.9 -> 13006.0 |
| Mouse Orbitrap (library-free) | 111,779 -> 111,779 | 7,066 -> 7,066 | 930.1 -> 908.8 | 11621.9 -> 11401.9 |
| Kidney, SWATH (library-free) | 27,522 -> 27,522 | 2,649 -> 2,649 | 1300.3 -> 1285.9 | 13307.2 -> 13418.8 |
| E. coli Orbitrap (library-free) | 13,176 -> 13,176 | 1,566 -> 1,566 | 130.3 -> 130.3 | 13307.2 -> 13418.8 |
| HYE, ZenoTOF (library-free) | 82,792 -> 82,792 | 8,398 -> 8,398 | 648.0 -> 630.6 | 12960.5 -> 13847.1 |
| Astral 1-run (library-free) | 115,730 -> 115,730 | 10,661 -> 10,661 | 521.4 -> 514.6 | 16286.2 -> 16335.6 |
| AIF 1-run (library-free) | 90,321 -> 90,321 | 8,736 -> 8,736 | 468.5 -> 467.4 | 16286.2 -> 16335.6 |
| 250 pg human + yeast, Orbitrap (library-free) | 39,005 -> 39,005 | 7,779 -> 7,779 | 324.8 -> 324.8 | 6219.0 -> 6393.3 |
| Plasma, timsTOF (library-free) | 5,638 -> 5,638 | 386 -> 386 | 574.7 -> 559.3 | 12460.5 -> 12349.8 |

### Multi-Run DIA Memory Scaling (One 2 h HeLa DIA File Loaded `2`, `6`, and `12` Times, Equal Summaries)

| Multi-Run Scaling Metric (`hela_stream_01..12`) | 0.16.0 -> 0.17.0 |
|---|---|
| Peak RSS at 2 loads (MiB) | 5973.2 -> 5886.9 |
| Peak RSS at 6 loads (MiB) | 6186.5 -> 6271.4 |
| Peak RSS at 12 loads (MiB) | 6787.7 -> 6339.6 |
| 2 -> 12 Load Memory Slope (MiB/run) | 81.44 -> 45.28 |
| 6 -> 12 Load Memory Slope (MiB/run) | 100.2 -> 11.4 |
| 12-load Wall Time (s) | 2042.0 -> 1837.7 |

### Multi-Run DDA & PTM DIA Summary (`0.16.0 -> 0.17.0`, All 11 Open DDA Runs Equal!)

| Cohort | 1% Precursors (0.16.0 -> 0.17.0) | 1% Protein Groups | Wall Time (s) | Peak RSS (MiB) |
|---|---|---|---|---|
| Astral 6-run (DDA) | — | 6,841 -> 6,841 | 607.5 -> 605.0 | 8630.9 -> 8626.7 |
| QE 6-run (DDA) | — | 8,864 -> 8,864 | 515.4 -> 508.3 | 6243.4 -> 6240.9 |
| DIAphos Modified (PTM DIA) | 4,316 -> 4,316 | 1,130 -> 1,130 | 28.7 -> 27.1 | 2243.5 -> 2304.5 |
| DIAphos Plain (PTM DIA) | 676 -> 676 | 220 -> 220 | 128.4 -> 121.1 | 7923.4 -> 8043.4 |

### Five-Class Negative Controls & Exact Determinism (`0` False Calls, `0` Result-Metric Diffs)

- **All 5 canonical null classes (`0 -> 0` false calls):** Depth-ramp (`0 -> 0`), 13.19M-row library shuffle (`0 -> 0` diff) & `1t == 8t` (`0 -> 0` diff), all 5 *P. furiosus* wrong-species searches & `+10 m/z` shifted-window Astral (`0 -> 0`), and all 6 synthetic noise controls (`n = 250..4,000`, `0 -> 0`). Five-seed protein-group flip rates match `0.16.0` identically across all 3/3 repeatability cohorts.
- **Blank-run invariance (`RunsPrior`):** Appending empty blank runs produces exact `0.000000` drift on synthetic cohort matrices verified in `tests/test_v017_speed_streaming_and_packed4d.py::test_runs_prior_blank_runs_zero_drift`.

### Honest Tradeoffs & Notes (`42` Worsened Timing/RAM Metrics Across `403` Total — Zero Result-Metric Regressions)

- **Peak memory rises on some DIA and DDA process peaks:** While dense 4D `timsTOF` and multi-run DIA workloads save `-0.09 to -6.07 GiB` (`tims_pasef -6,219.5 MiB`, `low_input_tims1 -1,817.6 MiB`, `low_input_tims2 -1,363.3 MiB`, `aif_6run -883.3 MiB`, `12-load HeLa -448.0 MiB`, `null_mbr -320.5 MiB`, `mouse_own -220.0 MiB`, `astral_6run -120.6 MiB`, `pb_plasma1 -110.6 MiB`, `hela_own -92.9 MiB`), peak memory rises on **`9` of `19` DIA process peaks** (up to `+886.6 MiB` / `+6.8%` on `HYE, ZenoTOF` `12960.5 -> 13847.1 MiB`, `+222.7 MiB` on `exploris4`, `+178.0 MiB` on `swath_lib`, `+174.3 MiB` on `250 pg human + yeast, Orbitrap`, plus `+84.9 MiB` at `6` loads of HeLa before saving `-448.0 MiB` at `12` loads) and **`11` of `17` DDA process peaks** (up to `+72.9 MiB`).
- **Fixed overhead on half-second phospho pools & minor DDA timing changes:** All three half-second synthetic `PXD007058` phospho pools take a fixed `+0.08 to +0.10 s` (`+19% to +26%`, `0.4 -> 0.5 s` / `0.5 -> 0.6 s`) longer alongside `+29.7..+46.6 MiB` higher peak RSS. Across single-run open DDA, wrong-species, unmodified yeast, and `ecoli_own`, `12` additional DDA wall times rise by `+0.01 to +1.33 s` and `ecoli_own` is `+0.04 s` (`130.25 -> 130.29 s`, `+0.03%`).
- **Shared-process memory:** Grouped benchmark tasks (`dia_lib_core4`, `dia_own_swath_ecoli_seed5`, `pb_single1_astral1_aif1`, `null_mbr_and_tims4`, `ptm_pxd007058_and_unmod`, `diaphos`, `dda_open_part1/2/3`, `relatives_wrong_species_a/b`) report per-process peak `VmHWM` across that batch job.

## Installation & Quick Start

```bash
pip install cupella
```

```python
import cupella

# Library-free DIA or DDA (acquisition mode auto-detected, including 300-window Astral)
res = cupella.search(["run1.mzML", "run2.mzML"], fasta="proteome.fasta", threads=16)

# Library-based DIA (including Bruker timsTOF .d folders with automatic lossless PackedRun)
res = cupella.search(["run1.d", "run2.d"], library="library.tsv", threads=16)

print(res.psms.head())
print(res.proteins.head())
print(res.protein_matrix.head())
```

See [`METHOD.md`](METHOD.md), [`CLAIM.md`](CLAIM.md), [`C3_CONSTANT_AUDIT.md`](C3_CONSTANT_AUDIT.md), and [`CHANGELOG.md`](CHANGELOG.md) for full algorithmic derivations, provenance, and constant audits.

## License

Licensed under the **Apache-2.0 License**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
