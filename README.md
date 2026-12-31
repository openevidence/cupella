# CUPELLA

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

Peptide, protein, and phosphosite search and quantification for mass spectrometry proteomics, with zero dataset-specific tuning knobs.

CUPELLA runs one unified C++20 and Python engine across data-dependent acquisition (DDA), data-independent acquisition (DIA), library-free DIA, 4D Bruker timsTOF ion-mobility data, and isobaric TMT experiments on standard CPUs.

![CUPELLA overview, all at a 1% false-discovery rate. a: 12 searches on Orbitrap, Astral, ZenoTOF and timsTOF data take 1 to 66 minutes and 3 to 34 GiB on 8 CPU threads; six Astral runs give 146,910 precursors and 11,870 protein groups. b: measured error is below 1% for precursors and spectrum matches in all 21 searches, but above 1% for protein groups in 18, up to 4.4%. c: in known mixes, median human protein ratios are within 1.3% of the truth; yeast and E. coli are up to 1.4-fold off. d: 14 negative controls give no false hit, 6 harder wrong-species searches give up to 326, and memory stays near 6 GiB when one run is loaded 2 to 12 times.](figures/cupella_overview.png)

***CUPELLA at a glance.** Results are accepted at a 1% false-discovery rate. Each search was timed once, with 8 threads on a machine with 60 virtual CPUs (16 for the memory test in d). **a**, The three-species mix is human, yeast and *E. coli*. Three memory values are upper bounds, because the same process had run other searches before: HeLa with a library, HeLa on timsTOF, and human DDA. **b**, Searches of 21 data sets against databases that also hold proteins from organisms absent from the sample. The 18 protein-group errors above 1% include 13 whose 95% interval lies wholly above 1%. The phosphosite error rests on one foreign hit (95% interval 0.01% to 3.0%). **c**, Protein ratios between two mixes; each set has six runs, Exploris four. Bars show the interquartile range. **d**, Left: wrong-species counts leave out peptides that both species share. The highest, 326 PSMs, is an *E. coli* sample searched against human proteins; the same run gives 46,227 PSMs against its own. Calls that change with the decoys are those accepted with some of five decoy sets but not with all. Right: copies of one file; runs of different samples can add more memory. Numbers above were measured on the unmodified search core (identical in 0.20.1).*

## Install

```bash
pip install cupella
```

## Quick Start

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

**Known limits:** Measured protein-group error exceeds 1% in 18 of 21 entrapped searches (up to 4.4% on *E. coli*), six harder cross-species searches between related organisms return up to 326 false spectrum matches, and 10–20% of accepted calls vary when decoy sequences are redrawn across five independent seeds.

## How It Works

CUPELLA reads raw `.mzML`, `.mgf`, or Bruker `.d` files into compact in-memory or disk-backed indices, builds or loads fragment-ion predictions with a lightweight neural spectrum and retention-time model, extracts co-eluting fragment traces, and scores candidates using out-of-fold gradient-boosted ensembles. Identifications and phosphosite localizations are calibrated with paired multi-decoy competition, and protein quantities are summarized across runs with robust transition-level ratio estimation.

## Documentation

- [CHANGELOG.md](CHANGELOG.md) — full version history and paired release benchmarks
- [METHOD.md](METHOD.md) — detailed mathematical and algorithmic specification
- [CLAIM.md](CLAIM.md) — benchmark scope, caveats, and reproducibility notes
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — audit of fixed internal constants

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
