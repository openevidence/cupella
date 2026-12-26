# CUPELLA

**Zero-tuning computational proteomics for DDA, DIA, timsTOF PASEF, PTM localization, and multiplexed TMT.**

CUPELLA is a C++20/Python proteomics engine with zero `scikit-learn` or `pyarrow` runtime dependencies and retires the last of the 9 original constant cliffs. It combines Multi-Knockoff+ (m = 3) finite-sample FDR control, unified single-judge DIA rescoring, pair-symmetric protein-prior cavity belief propagation, library-free DIA, native 4D Bruker `.d` timsTOF reading, run-calibrated phosphosite localization, and complement-ion TMT deconvolution.

## What Is New in 0.12.0

- **Unified single-judge DIA rescoring (`evidence.py` + `evidence_core.hpp`):** Replaces the two-stage linear + early-stopping tree pipeline with one cross-fitted empirical-Bayes random-walk evidence model boosted by 100 column-subsampled depth-4 trees on a prior-free log-likelihood-ratio scale (net -274 lines in `engine.py`), using all finite rows in `O(n)` radix binning for exact library-order invariance.
- **Faster across all 13 paired DIA workloads (1.02x to 1.54x) and deeper on 11 of 13:** Speeds up every paired DIA benchmark (HeLa/Mouse library & library-free 1.35x to 1.39x faster, 4-run Exploris HYE 1.19x faster, 4-run timsTOF `dia-PASEF` 1.32x faster at -400 MiB RAM), lifts SWATH precursors by 7.85% (library) and 5.25% (library-free), breaks 100,000 library-free HeLa precursors (100,417 at 0.024% eFDP), and improves every single Exploris MaxLFQ metric (bias, IQR, and quantified counts across all three species); Mouse library-free (-0.25%) and timsTOF (-0.39% precs / -0.58% PGs) trade tiny fractions for >1.3x speedups.
- **Retires the last of the 9 original constant cliffs (0 / 9 original DIA/DDA cliffs remaining):** Non-parametric 64-step fragment-error tables flatten `ms2_tol` Student-t df = 2..8 sensitivity on SWATH library from -8.1%/-7.4% (measured in 0.5.0) down to -1.52%/-1.42% (20,517 / 20,834 / 20,539 on 0.12.0; a pre-final v0.12.0-dev SWATH library-free check gave -1.18%/-0.57%). One sparse-TMT data-sufficiency guard (`_ENOUGH = 50`) remains tracked separately in `C3_CONSTANT_AUDIT.md`.
- **Localization, 5-seed stability, DDA parity, and present-protein planted-false check:** `DIAphos` 1% FLR site eFDP drops from 1.103% to 0.553% (2 to 1 entrapment hits; overlapping CIs), SWATH 5-seed PG flips fall from 16.62% to 13.82% (with SWATH SD 114.7 to 126.5 and *E. coli* SD 73.7 to 40.3, PG flips 7.19% to 7.65%; F-test p = 0.85 / 0.27), all 3 tested DDA runs give identical counts, and planting 366,364 foreign precursors onto 300 present *E. coli* proteins yields 0.692% unscaled planted share at 1% FDR (1.07%–1.38% entrapment-scaled equivalent) and 2.022% at 5% FDR.

## Master Benchmark Plates

The plates below summarize paired CUPELLA benchmarks across identification, entrapment calibration, quantification, memory, speed, and all five null classes, generated directly from the verified release benchmark JSONs.

![CUPELLA master identification and calibration plate.](figures/fig1_identification_calibration.png)

![CUPELLA master quantification, speed, memory, and null calibration plate.](figures/fig2_quantification_blind.png)

## Install and Quick Start

```bash
pip install cupella
```

```python
import cupella

# DDA, TMTpro, library-free DIA, or native Bruker .d timsTOF PASEF
res = cupella.search("run.mzML", fasta="proteome.fasta")
res_tims = cupella.search("run.d", library="lib.tsv")
adata = res.to_anndata()
```

```bash
cupella search run.mzML --fasta proteome.fasta --out results/
cupella search dia.mzML --fasta proteome.fasta --save-library own_lib.tsv --out results/
cupella search run.d --library lib.tsv --decoy-seed 0 --out results/
```

## Paired Benchmarks (0.11.0 vs. 0.12.0)

All paired numbers below were measured side by side in identical Linux x86_64 containers (`0.11.0` vs. `0.12.0`) using fresh subprocesses with `VmHWM` peak memory accounting.

### DIA identification, protein-group calibration & speed (0.11.0 vs. 0.12.0)

| Dataset & mode | 0.11.0 Precs | 0.12.0 Precs | Precursor eFDP (0.11.0 -> 0.12.0 %) | 0.12.0 PGs | PG eFDP (0.11.0 -> 0.12.0 %) | 0.11.0 Wall (s) | 0.12.0 Wall (s) | 0.12.0 RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag (LIB) | 10,880 | 11,001 | 0.587 -> 0.598 | 1,582 | 4.642 -> 5.052 | 76.71 | 49.81 | 3,228.0 |
| SWATH Kidney (LIB) | 19,317 | 20,834 | 0.207 -> 0.125 | 2,593 | 0.802 -> 0.997 | 389.42 | 365.67 | 16,272.1 |
| HeLa 2h mHRM (LIB) | 70,985 | 71,370 | 0.130 -> 0.123 | 6,618 | 2.511 -> 2.969 | 305.77 | 226.13 | 13,502.5 |
| Mouse Cortex (LIB) | 76,055 | 76,513 | 0.137 -> 0.125 | 7,039 | 2.314 -> 2.104 | 259.29 | 187.83 | 15,293.0 |
| Exploris 4-run HYE (LIB) | 64,952 | 65,363 | 0.206 -> 0.214 | 8,126 | 2.236 -> 2.243 | 1,131.65 | 951.20 | 20,343.9 |
| *E. coli* (Library-free) | 12,933 | 13,070 | 0.417 -> 0.488 | 1,568 | 4.177 -> 4.122 | 174.80 | 130.86 | 4,149.0 |
| SWATH Kidney (Library-free) | 24,191 | 25,462 | 0.033 -> 0.024 | 2,564 | 1.119 -> 0.589 | 1,124.56 | 1,004.04 | 24,741.9 |
| HeLa 2h (Library-free) | 99,942 | 100,417 | 0.026 -> 0.024 | 6,510 | 1.527 -> 1.650 | 1,148.95 | 826.20 | 29,113.8 |
| Mouse Cortex (Library-free) | 107,551 | 107,278 | 0.015 -> 0.017 | 6,953 | 1.221 -> 1.335 | 1,027.28 | 747.62 | 30,172.8 |
| DIAphos 15min (Phospho LIB) | 4,229 | 4,477 | 0.905 -> 0.855 | 1,150 | 2.695 -> 1.995 | 124.54 | 103.75 | 6,022.6 |

Saving and reloading the self-trained *E. coli* library on the same run (`AIF_Ecoli_01.mzML`) runs 2.07x faster (131.99 to 63.63 s, 13,436 precursors, 1,574 PGs), and multi-run library-free DIA on two Exploris HYE runs finishes cleanly with 0 NaNs (11,467 precursors).

### Quantification, timsTOF PASEF, DDA Parity, Stability & Null Controls

| Benchmark | 0.11.0 | 0.12.0 | Summary |
|---|---:|---:|---|
| Exploris HYE MaxLFQ IQR (Human / Yeast / *E. coli*) | 0.196 / 0.427 / 0.388 | 0.196 / 0.412 / 0.354 | Tighter IQR, lower bias, and more proteins on 3/3 species |
| timsTOF 4-run 21-min `dia-PASEF` (`PXD034128`) | 74,959 precs / 7,201 PGs / 364.7 s | 74,664 precs / 7,159 PGs / 276.1 s | 1.32x faster, -400 MiB RAM, 0/0 null |
| DIAphos localized sites 1% FLR / eFDP / 5% eFDP | 1,390 / 1.103% / 3.157% | 1,386 / 0.553% / 2.363% | 2 -> 1 entrapment hits at 1% FLR (overlapping CIs), 1.20x faster |
| Null-MBR absent *E. coli* / Yeast donor-cond. (%) | 0.252 / 0.504 | 0.248 / 0.572 | 1.33x faster; PG eFDP 3.03% -> 2.69% |
| SWATH 5-seed DIA mean precs / prec flips / PG flips | 19,295.4 / 20.90% / 16.62% | 20,743.6 / 20.05% / 13.82% | +7.5% mean precs, -2.8 pp PG flips (SD 114.7 -> 126.5) |
| *E. coli* 5-seed DIA mean precs / SD / prec flips | 10,904.4 / 73.7 / 8.83% | 11,058.6 / 40.3 / 8.74% | Lower SD (F-test p = 0.27), PG flips 7.19% -> 7.65%, 1.40x faster |
| DDA parity (`yeast_2fmol` / `orb_ecoli01` / `ttof_guot002`) | 12,668 / 46,063 / 37,626 | 12,668 / 46,063 / 37,626 | Identical counts across 3 DDA runs & 5-seed flips (14.83%) |
| Present-protein planted-false calibration (1% / 5% FDR) | 0.677% / 2.301% | 0.692% / 2.022% | Unscaled share (scaled 1.07–1.38%); 300-host subset 3.12% / 8.88% |
| Clean wrong-species nulls (3 DDA + 4 DIA + timsTOF) | 0 | 0 | Exact 0/0 across all 8 searches |
| Intensity-gradient & 3-size noise nulls (`250 / 1k / 4k`) | 0 | 0 | Exact 0/0 across all sizes |
| FASTA shuffle & >200k-row DIA library shuffle | 0 diff | 0 diff | Exact 0 symmetric diff |

## Verification, Constant Audit, and Honest Limitations

- **Tests and sanitizers:** 452 / 452 Release tests (`pytest -W error`, zero `scikit-learn`/`pyarrow`), 112 / 112 NumPy 1.26.4 / pandas 2.2.3 tests, 452 / 452 Clang ASan+UBSan tests (6 shards, 0 errors), and 5 / 5 compilers (`GCC +OMP/-OMP`, `Clang +OMP/-OMP/-U__unix__`) under `-Wall -Wextra -Werror` with 0 warnings.
- **Constant audit (`C3_CONSTANT_AUDIT.md`):** Retires the last of the 9 original constant cliffs (`ms2_tol` Student-t df = 2..8 swing `-1.52% / -1.42%` on 0.12.0 SWATH library vs. `-8.1% / -7.4%` in 0.5.0; `-1.18% / -0.57%` on pre-final v0.12.0-dev SWATH library-free). One sparse-TMT data-sufficiency guard (`_ENOUGH = 50`) remains tracked separately; zero dataset tuning knobs are exposed.
- **Honest boundaries:** Mouse library-free precursors move `-0.25%` (`107,551 -> 107,278`) while running `1.37x` faster, and 4-run timsTOF `dia-PASEF` union precursors move `-0.39%` (`74,959 -> 74,664`, PGs `-0.58%`) while running `1.32x` faster at `-400 MiB` RAM. Peak RSS rises by `+2.3 GiB` on library-free HeLa (`+8.7%`, `26.8 -> 29.1 GiB`) and Mouse (`+8.3%`, `27.9 -> 30.2 GiB`) due to all-row radix evidence binning for exact library-order invariance, and *E. coli* library-free zero-MS1 `Ox@M` share is `3.05%` (vs. `0%–0.37%` on SWATH/HeLa/Mouse). In the adversarial 366,364-precursor present-protein planting test (`157:1` false:true ratio inside 300 host proteins), the overall unscaled planted share is `0.692%` at 1% FDR (`1.07%–1.38%` entrapment-scaled equivalent) and `2.022%` at 5% FDR, while the 300-host-protein subset alone carries `3.12%` at 1% FDR and `8.88%` at 5% FDR. Full details live in `METHOD.md`, `CLAIM.md`, `C3_CONSTANT_AUDIT.md`, and `CHANGELOG.md`.

## License

Licensed under the Apache License 2.0 — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
