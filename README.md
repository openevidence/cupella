# CUPELLA

**Zero-tuning-knob proteomics search engine for DDA, DIA, library-free DIA, PTM localization, TMT quantification, and native 4D timsTOF PASEF.**

CUPELLA replaces ad-hoc tolerance flags, manual feature engineering, and fragile multi-tool scripts with one self-calibrating C++20/Python engine. Every mass tolerance, retention-time model, ion-mobility window, decoy competition, and protein-group FDR step adapts directly to each run, with zero dataset-specific tuning.

![CUPELLA Identification & Calibration Benchmarks](figures/fig1_identification_calibration.png)

![CUPELLA Quantification, Scaling & Null Controls](figures/fig2_quantification_blind.png)

## What Is New in 0.13.0

- **1.14x to 5.04x faster and 3.9% to 72.4% lower peak RAM across all 13 paired DIA workloads:** An inverted m/z peak index (`MzInvertedIndex`), a strictly fold-isolated 3-look `Promise` gate, and per-run pre-pruning fragment competition cut 4-run Exploris HYE runtime from 1244.0 s to 494.4 s (2.52x faster) and peak RAM from 22.5 GiB to 6.2 GiB (-72.4%) while tightening both precursor eFDP (0.214% -> 0.210%) and protein-group eFDP (1.97% -> 1.54%).
- **10.1x to 23.3x smaller multi-run cohort memory slope:** Streaming DIA runs one at a time cuts peak RAM growth from 549.4 to 23.6 MiB/run on *E. coli* (1 to 8 symlinked copies of one recording) and from 2842.6 to 281.5 MiB/run on HeLa (1 to 4 symlinked copies of one recording), and slashes library-free HeLa and Mouse peak RAM by 53.7% (27.5 -> 12.7 GiB) and 56.5% (28.1 -> 12.2 GiB). Across 6 distinct library-free Astral recordings, peak RAM grows ~910 MiB/run (16.4 -> 20.9 GiB).
- **Native 300-window Orbitrap Astral DIA auto-detection:** Cycle-periodicity and m/z coverage detection automatically identifies 300-window Astral DIA (147,566 global 1% precursors, 119,237 in >=3/6 runs, 78,985 in all 6/6 runs, 12,108 protein groups, 0.7294 mean pairwise replicate Jaccard across all 15 run pairs including 9 cross-mixture pairs, 20.9 GiB peak RAM across 6 runs, and 0 / 0 false calls when shifting all 293,271 isolation windows by +10 Th).
- **Hardened multi-run sparse/blank guard & exact permutation-invariant weighted HGB:** Unified leave-one-pair-out survival pooling retains 99.58% of global calls (100.00% per-run) when co-searched with 5 blank slots (2 distinct real blank Orbitrap runs entered 5 times) with 0 blank calls and 0 quantified blank cells; collapsed tie-block weighted quantiles and full-column content-hash subsampling keep exact 0-diff invariance on a 3.37M-row shuffled DIA library.

## Quick Start

```bash
pip install cupella
```

```python
import cupella

# Library-based DIA, library-free DIA (FASTA only), DDA, TMT, PTM, or Bruker .d timsTOF
res = cupella.search("sample.mzML", library="spectral_library.tsv")
res_free = cupella.search(["run1.mzML", "run2.mzML"], fasta="proteome.fasta")
res_tims = cupella.search("hela_diaPASEF.d", library="tims_lib.tsv")
```

## Paired Benchmarks (0.12.0 vs 0.13.0)

All paired numbers below were measured in fresh subprocesses on Google Cloud `c3d-standard-60` and `c3d-standard-16` machines (16 vCPUs, 8 OpenMP threads, hard cgroup memory limit; every before/after pair ran on the same machine type).

### Open DIA Benchmarks (Library & Library-Free)

| Dataset | Mode | Precursors 1% (0.12.0 -> 0.13.0) | Prec eFDP % | Protein Groups (0.12.0 -> 0.13.0) | PG eFDP % | Wall s (0.12.0 -> 0.13.0) | Peak RAM MiB (0.12.0 -> 0.13.0) |
|---|---|---:|---:|---:|---:|---:|---:|
| SWATH Kidney (lib) | Library DIA | 20,834 -> 21,962 | 0.125 -> 0.209 | 2,593 -> 2,599 | 0.921 -> 0.919 | 545.72 -> 207.36 | 14354.0 -> 7362.7 |
| HeLa 2h (lib) | Library DIA | 71,370 -> 74,231 | 0.123 -> 0.180 | 6,618 -> 6,607 | 2.742 -> 2.452 | 342.35 -> 148.04 | 13382.0 -> 6418.8 |
| Mouse Cortex (lib) | Library DIA | 76,513 -> 79,306 | 0.125 -> 0.159 | 7,039 -> 7,090 | 1.997 -> 1.817 | 307.12 -> 171.86 | 12881.1 -> 6406.7 |
| E. coli AIF (lib) | Library DIA | 11,001 -> 11,102 | 0.598 -> 0.628 | 1,582 -> 1,561 | 5.052 -> 4.141 | 46.05 -> 30.52 | 3144.6 -> 2774.6 |
| Exploris HYE 4-run | Multi-run DIA | 65,363 -> 65,662 | 0.214 -> 0.210 | 8,126 -> 8,120 | 1.974 -> 1.540 | 1243.96 -> 494.43 | 23086.8 -> 6366.2 |
| Null-MBR 3-run | Multi-run DIA | 88,188 -> 91,473 | 0.154 -> 0.210 | 9,083 -> 9,116 | 2.372 -> 2.299 | 1025.03 -> 419.80 | 21103.5 -> 7436.9 |
| DIAphos Phospho | Phospho DIA | 4,477 -> 4,358 | 0.855 -> 1.054 | 1,150 -> 1,116 | 1.995 -> 2.055 | 82.09 -> 27.45 | 6766.0 -> 2696.5 |
| DIAphos Plain Lib | Library DIA | 642 -> 677 | 0.000 -> 0.295 | 232 -> 219 | 1.709 -> 0.909 | 619.52 -> 122.98 | 10454.7 -> 7754.3 |
| timsTOF 4-run PASEF | 4D dia-PASEF | 74,664 -> 75,233 | — | 7,159 -> 7,166 | — | 592.51 -> 449.98 | 11572.9 -> 11124.1 |
| HeLa 2h (free) | Library-Free | 100,417 -> 101,209 | 0.024 -> 0.022 | 6,510 -> 6,499 | 1.524 -> 1.648 | 876.46 -> 521.62 | 28164.3 -> 13042.0 |
| Mouse Cortex (free) | Library-Free | 107,278 -> 109,489 | 0.017 -> 0.020 | 6,953 -> 6,998 | 1.315 -> 1.052 | 1028.19 -> 664.51 | 28780.2 -> 12531.7 |
| SWATH Kidney (free) | Library-Free | 25,462 -> 27,056 | 0.024 -> 0.022 | 2,564 -> 2,612 | 0.544 -> 0.687 | 1476.32 -> 1149.49 | 24103.6 -> 13566.3 |
| E. coli AIF (free) | Library-Free | 13,070 -> 13,099 | 0.488 -> 0.457 | 1,568 -> 1,556 | 4.122 -> 3.659 | 111.70 -> 98.13 | 6163.7 -> 4315.8 |

### Cohort Memory Scaling, Astral 300-Window DIA & DDA Parity

| Benchmark | Metric | 0.12.0 | 0.13.0 | Change |
|---|---|---:|---:|---:|
| E. coli Cohort (1 -> 8 runs) | Peak RAM slope (MiB/run) | 549.42 | 23.60 | 23.3x smaller |
| HeLa Cohort (1 -> 4 runs) | Peak RAM slope (MiB/run) | 2842.61 | 281.51 | 10.1x smaller |
| Astral 1-run Library-Free | 1% Protein Groups | 5,501 | 10,534 | +91.5% (DDA -> auto-DIA) |
| Astral 6-run Library-Free | Global 1% Precursors / PGs | — | 147,566 / 12,108 | 0.7294 Jaccard, 20.9 GiB |
| Cross-run Library Reuse | Beta run wall s | 301.00 | 129.01 | 2.33x faster (2.94x vs Alpha build) |
| DDA Yeast 2 fmol | 1% PSMs / Wall s | 12,668 / 10.54 | 12,668 / 8.91 | 1.18x faster |
| DDA Orbitrap E. coli | 1% PSMs / PG eFDP % | 46,063 / 4.18 | 46,110 / 3.91 | -0.26 pp PG eFDP |
| DDA TripleTOF Human | 1% PSMs / PG eFDP % | 37,626 / 2.04 | 37,673 / 1.93 | -0.11 pp PG eFDP |

### Calibration, Stability & Null Controls (5 / 5 Null Classes)

- **All 4 clean null classes return 0 false calls:** 0 calls on 100x intensity-ramp DDA, 0 diff across a 3,370,464-row shuffled DIA library, 0 diff between 1 and 8 threads, 0 diff on shuffled DDA FASTA, 0/0 across 6 disjoint wrong-species DDA/DIA/timsTOF controls, 0/0 on +10 Th shifted-window Orbitrap Astral (293,271 shifted MS2 windows, 0.13.0 only), and 0/0/0 on structureless noise at n = 250, 1,000, and 4,000 spectra.
- **Class 3 real 5-seed decoy stability (9.8%–21.1% DIA, 14.8% yeast DDA):** SWATH DIA 5-seed precursor SD was cut in half from 126.5 to 62.2 (mean 20743.6 -> 22026.8, any-flip 20.05% -> 21.08%); *E. coli* DIA 5-seed mean rose from 11058.6 to 11099.6 while SD moved 40.3 -> 46.1 (any-flip 8.74% -> 9.77%); yeast DDA 5-seed any-flip is unchanged at 14.83%.
- **Present-protein planted-false-peptide calibration:** Using combined-entrapment scaling `(1 + 1/r) * planted_share`, *E. coli* (300 present hosts, 366,364 planted precursors, r = 1.81) improved at 1% FDR (74 -> 68 hits, 0.63% unscaled / 0.97% scaled; 2.65% unscaled / 4.12% scaled at 5% FDR; 2.64% / 10.58% inside the 300 hosts). On Human HeLa (500 present hosts, 518,091 planted precursors, r = 0.75), unscaled share is 0.20% (0.47% scaled) at 1% FDR and 0.72% (1.68% scaled) at 5% FDR (3.02% / 9.97% inside the 500 hosts).

## Honest Limitations

- **Zero tuning knobs, not zero constants:** CUPELLA exposes no per-dataset tuning knobs and retains 0 of its 9 original DIA/DDA constant cliffs (re-checking `ms2_tol` Student-t `df = 2, 4, 8` on 0.13.0 SWATH library gives -0.19% / 0% / -1.51%, within the 2% sensitivity bar though -1.51% lies outside the 5-seed range), while retaining one sparse-TMT data-sufficiency guard (`_ENOUGH = 50`) and fixed infrastructure constants audited openly in `C3_CONSTANT_AUDIT.md`.
- **Empirical tradeoffs in 0.13.0:**
  - *Present-protein planted peptides (HeLa):* Planted calls rose from 84 to 148 (0.12% -> 0.20% raw; 0.28% -> 0.47% scaled) at 1% FDR and from 300 to 598 (0.38% -> 0.72% raw; 0.89% -> 1.68% scaled) at 5% FDR (non-overlapping 95% CIs).
  - *Multi-run Null-MBR (HYE + HeLa):* Precursor eFDP moved from 0.154% to 0.210% while PG eFDP improved (2.372% -> 2.299%), absent-species transfer moved from 0.491% to 0.542% (yeast) and 0.248% to 0.360% (*E. coli*), and transferred entrapment proteins moved from 5 to 7 while donor entrapment proteins rose from 15 to 25 (33.3% -> 28.0%).
  - *DIAphos 15-min & Exploris MaxLFQ:* Early Promise-gate pruning moved DIAphos precursors by -2.7% (4,477 -> 4,358) and 1% FLR site eFDP from 0.52% to 1.53% (1 -> 3 entrapment hits, overlapping CIs) while increasing 1% FLR sites (1,464 -> 1,497), 5% FLR sites (2,040 -> 2,105 at 2.90% eFDP), and speeding up 2.99x; Exploris Human/Yeast MaxLFQ IQRs ticked 2%–4% (0.196->0.199, 0.410->0.425) while *E. coli* bias tightened, *E. coli* IQR held (0.353->0.354), and all three species gained quantified proteins.
  - *1-run Astral DDA -> DIA cost:* Switching 1-run Astral from DDA fallback (0.12.0) to true 300-window DIA (0.13.0) raises runtime from 145 s to 373 s and peak RAM from 6.8 GiB to 16.4 GiB in exchange for +91.5% more protein groups.
- **Protein-group eFDP range:** Across open entrapment benchmarks, 1% protein-group eFDP spans 0.69% to 4.14% (lowest on library-free SWATH and highest on single-run *E. coli* library DIA, down from 5.05% in 0.12.0).

## Documentation & License

- Detailed mathematical reference and exact code map: [`METHOD.md`](METHOD.md)
- Complete numeric-constant sensitivity audit: [`C3_CONSTANT_AUDIT.md`](C3_CONSTANT_AUDIT.md)
- Verified claims and release history: [`CLAIM.md`](CLAIM.md), [`CHANGELOG.md`](CHANGELOG.md)
- Apache-2.0 License (`LICENSE`, `NOTICE`) — Copyright 2026 Alexander Tarashansky, OpenEvidence.
