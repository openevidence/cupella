# CUPELLA

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

Peptide, protein, and phosphosite search and quantification for mass spectrometry proteomics, with zero dataset-specific tuning knobs.

CUPELLA runs one unified C++20 and Python engine across data-dependent acquisition (DDA), data-independent acquisition (DIA), library-free DIA, 4D Bruker timsTOF ion-mobility data, and isobaric TMT experiments on standard CPUs.

![CUPELLA overview across 21 public DIA and DDA datasets at a 1% false-discovery rate.](https://raw.githubusercontent.com/openevidence/cupella/main/figures/cupella_overview.png)

***CUPELLA at a glance.** The overview plate summarizes 21 public DIA and DDA datasets evaluated on the core search engine at a 1% false-discovery rate (exact per-release numbers are tracked in `benchmarks/numbers.json` and `CHANGELOG.md`). Each search was timed once on 8 CPU threads (16 threads for the multi-load memory test in **d**). **a**, Runtimes and peak memory across Orbitrap, Astral, ZenoTOF, and timsTOF acquisitions; three memory values are upper bounds from shared-process runs. **b**, Entrapment error across 21 datasets stays below 1% for precursors and spectrum matches, while protein-group error exceeds 1% in 18 searches (up to 4.4%). **c**, Protein ratios in known three-species mixes (human, yeast, and *E. coli*); bars show interquartile range. **d**, Negative controls, cross-species checks, 5-seed decoy variability, and multi-load memory scaling.*

## Head-to-Head Open-Source Benchmarks

Independent multi-cohort evaluations compare CUPELLA against established open-source incumbents using default settings on public mass-spectrometry cohorts:

| Task & Scope | Baseline | Identification & Accuracy | Speed & Host Memory |
| :--- | :--- | :--- | :--- |
| Library-free DIA (10 public cohorts) | AlphaDIA 2.8.0 (L4 GPU) vs CUPELLA (CPU) | +9.4% protein groups (7 wins, 3 ties, 0 losses); +24.5% precursors (9 wins, 1 tie, 0 losses); 0.09% precursor entrapment error | 3.1× faster; 2.2× lower host RAM |
| DDA proteomics (12 public cohorts) | Sage 0.14.6 (CPU) | +29.9% Occam protein groups (12 wins, 0 losses); 1.01% vs 1.49% entrapment error | 2.5× lower host RAM |
| Phosphosite localization (6 synthetic pS/pT/pY pools) | pyAscore 1.0.1 | +39.9% localized sites at 1% FLR (6 wins, 0 losses); 0.79% vs 1.70% empirical FLR; 99.4% vs 88.0% pY top-1 accuracy | Unified single-pass localization |

**Baseline scope policy:** Commercial or EULA-restricted proteomics suites (**DIA-NN**, **Spectronaut**, **MSFragger/FragPipe**, **MaxQuant**) were not benchmarked under our open-source-only comparison policy. We welcome independent community benchmarks using [`benchmarks/reproduce_public.py`](benchmarks/reproduce_public.py) and [`benchmarks/reproduce.py`](benchmarks/reproduce.py).

## Install

```bash
pip install cupella
```

Building from source requires a C++20 compiler and `zlib` development headers (for example `zlib1g-dev` on Debian/Ubuntu). Optional downstream formats use `pyarrow` (for `report.parquet`) and `anndata` (for `protein_matrix.h5ad`).

## Quick Start

### Command Line

```bash
# Search DDA or DIA runs and export DIA-NN, MSstats, and mzIdentML 1.2 tables
cupella search run1.mzML --fasta proteome.fasta --export diann,msstats,mzid --out out/

# Native Panbiota .pbx proteomics QC, normalization, and differential abundance
cupella pbx qc cohort.pbx --out qc.json
cupella pbx normalize cohort.pbx --out norm.tsv
cupella pbx diff cohort.pbx --group-col cell_type --group-a Case --group-b Ctrl --out diff.tsv

# Zero-download self-contained verification (~17 seconds)
python3 benchmarks/reproduce_public.py
```

Note: `--export diann` writes `report.tsv`, `report.pg_matrix.tsv`, and `report.pr_matrix.tsv` (plus `report.parquet` when optional `pyarrow` is installed); pass `--h5ad` to also write `protein_matrix.h5ad` (requires optional `anndata`).

### Python API

```python
import cupella

# Library-free DIA or DDA (mode and acquisition geometry are detected automatically)
result = cupella.search(["run1.mzML", "run2.mzML"], fasta="proteome.fasta", threads=16)

# Library-based DIA, including Bruker timsTOF .d folders
result = cupella.search(["run1.d", "run2.d"], library="library.tsv", threads=16)

print(result.psms.head())
print(result.proteins.head())
print(result.protein_matrix.head())

# Zero-dependency Panbiota .pbx proteomics ingestion (absent entries stay NaN, never 0)
pbx = cupella.read_pbx("cohort.pbx")
diff = cupella.pbx_differential_abundance(pbx, group_col="cell_type")
```

## Highlights

- **Broad instrument coverage out of the box:** Handles Orbitrap, Astral, TripleTOF, ZenoTOF, and Bruker timsTOF `.d` acquisitions without instrument-specific presets or manual parameter sweeps, reaching up to 146,910 precursors and 11,870 protein groups in a six-run Astral mix.
- **Controlled precursor and phosphosite error:** Measured entrapment error stays below 1% at a 1% nominal false-discovery rate across all 21 entrapped DIA and DDA benchmarks, and phosphosite localization calls 1,411 sites on a 15-minute biological DIA run with a single foreign hit and zero false sites on unmodified yeast.
- **Accurate label-free quantification:** Shortest-half cross-run normalization keeps median human protein ratios within 1.3% of ground truth on three-species mixes without shifting when up to half of proteins change.
- **Bounded memory for multi-run cohorts and 4D ion mobility:** Demand-paged 4D peak storage keeps a four-run Bruker timsTOF HeLa search at 7.5 GiB of peak memory in 8.2 minutes, and disk-backed multi-run streaming holds peak memory near 6 GiB when a two-hour HeLa run is loaded 2 to 12 times.
- **Native Panbiota `.pbx` proteomics ingestion:** Reads local or remote `.pbx` proteomics matrices using only Python's standard library and NumPy, preserving missing measurements strictly as `NaN` with cross-run normalization, quality control, and per-arm empirical-Bayes differential abundance.
- **Clean negative controls and reproducible runs:** Fourteen clean negative controls (random spectra, intensity ramps, archaeal wrong-species databases, shifted isolation windows, and unmodified yeast) produce zero false calls, and switching thread counts or library row order changes zero identifications.

## Limitations and trade-offs

- **Protein-group entrapment error:** Measured protein-group entrapment exceeds the 1% nominal threshold in 18 of 21 entrapped searches (up to 4.4% on *E. coli*), even while precursor and PSM entrapment remain below 1%.
- **Related-species cross-talk:** Searching a proteome against a related foreign species can still yield false matches (up to 326 disjoint PSMs when searching *E. coli* spectra against a human database).
- **Decoy-seed variability:** Redrawing random decoy sequences across five independent seeds changes 10–20% of borderline accepted identifications.
- **Normalization and low-abundance ratio bias:** Shortest-half cross-run normalization assumes at most 50% of proteins shift in one direction; in known three-species mixes, low-abundance yeast and *E. coli* ratios can deviate by up to 1.4-fold.

## How It Works

CUPELLA reads raw `.mzML`, `.mgf`, or Bruker `.d` files into compact in-memory or disk-backed indices, builds or loads fragment-ion predictions with a lightweight neural spectrum and retention-time model, extracts co-eluting fragment traces, and scores candidates using out-of-fold gradient-boosted ensembles. Identifications and phosphosite localizations are calibrated with paired multi-decoy competition, and protein quantities are summarized across runs with robust transition-level ratio estimation.

## Documentation

- [CHANGELOG.md](CHANGELOG.md) — full version history and paired release benchmarks
- [METHOD.md](METHOD.md) — detailed mathematical and algorithmic specification
- [CLAIM.md](CLAIM.md) — benchmark scope, caveats, and reproducibility notes
- [benchmarks/reproduce_public.py](benchmarks/reproduce_public.py) — zero-download end-to-end public verification script

## Citation & License

If you use CUPELLA in published work, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{tarashansky2026cupella,
  title  = {CUPELLA: Open-Source, Zero-Tuning, Entrapment-Audited DIA/DDA Mass-Spectrometry Proteomics},
  author = {Tarashansky, Alexander and {OpenEvidence}},
  year   = {2026},
  url    = {https://github.com/openevidence/cupella},
  note   = {Corresponding author: OpenEvidence}
}
```

Licensed under the **Apache-2.0 License**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
