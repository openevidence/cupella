# CUPELLA

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

CUPELLA is a standalone CPU mass-spectrometry proteomics engine written in Python and C++20. It identifies and quantifies peptides, proteins, and phosphorylation sites from DDA and DIA raw spectra (`.mzML`, `.mzML.gz`, `.mgf`, `.d`), reads spectral libraries (`.tsv`, `.parquet`) and Panbiota `.pbx` protein matrices, writes standard DIA-NN, MSstats, and mzIdentML outputs, and requires no GPU, Java, or .NET runtime.

![CUPELLA 0.22.0 overview, all at a 1% false-discovery rate. a: 12 searches on Orbitrap, Astral, TripleTOF, ZenoTOF and timsTOF data take 1 to 52 minutes and 4 to 23 GiB on 8 CPU threads; a low-input timsTOF search on 60 threads takes 29 minutes and 31 GiB; six Astral runs give 148,197 precursors and 11,749 protein groups. b: measured error is below 1% for precursors and spectrum matches in all 21 searches, but above 1% for protein groups in 18, up to 4.5%; for phosphosites it is 1.1%, from 2 foreign hits. c: in known mixes, median human protein ratios are within 1.1% of the truth; yeast and E. coli are up to 1.4-fold off. d: 14 negative controls give no false hit; 6 harder wrong-species searches give up to 336, five decoy sets change 9 to 20% of calls, and peak memory goes from 5.1 to 5.3 GiB when one run is loaded 2 to 12 times.](https://raw.githubusercontent.com/openevidence/cupella/main/figures/cupella_overview.png)

**CUPELLA 0.22.0 at a glance.** Results are accepted at a 1% false-discovery rate. Each search was timed once on a machine with 60 virtual CPUs (16 for the memory test in **d**), with 8 threads unless marked. **a**, The three-species mix is human, yeast and *E. coli*. Memory marked ≤ is an upper bound, because the same process had run other searches before. Not drawn: one large timsTOF run (1.2 GB), searched without a library against 47,782 human and *Arabidopsis* proteins on 8 threads, finishes under a 32 GiB memory limit in 52 minutes with a peak of 30.5 GiB; it gives 20,297 precursors, and 13 of its 18,151 peptides (0.072%) fit only *Arabidopsis*. **b**, Searches of 21 data sets against databases that also hold proteins from organisms absent from the sample. All 21 precursor and PSM errors are below 1% (highest 0.96%), but the 95% intervals of four reach above it. Of the 18 protein-group errors above 1%, 12 have a 95% interval wholly above 1%. The phosphosite error rests on two foreign hits (95% interval 0.1% to 4.1%); in the same run, the error of distinct peptides is 1.4%. **c**, Protein ratios between two mixes; each set has six runs, Exploris four. Bars show the interquartile range. **d**, Left: wrong-species counts leave out peptides that both species share. The highest, 336 PSMs, is an *E. coli* sample searched against human proteins; the same run gives 45,607 PSMs against its own. Calls that change with the decoys are those accepted with some of five decoy sets but not with all. Right: copies of one file, searched with a library; runs of different samples can add more memory.

## Install

```bash
pip install cupella
```

From source (requires a C++20 compiler, `pybind11`, and `zlib`):

```bash
git clone https://github.com/openevidence/cupella.git
cd cupella
pip install .
```

## Quick start

```bash
# Library-free DIA or DDA (mode is detected automatically)
cupella search run1.mzML run2.mzML --fasta proteome.fasta --out out/

# DIA with an external spectral library and DIA-NN / mzIdentML export
cupella search run1.mzML --library lib.tsv --export diann,mzid --out out/

# Phosphoproteomics or multi-PTM search (up to eight variable mods per peptide)
cupella search runs/*.mzML --fasta proteome.fasta --mod Oxidation@M --mod Phospho@STY --max-mods 3 --out out/
```

Python API:

```python
import cupella

res = cupella.search(
    ["run1.mzML", "run2.mzML"],
    fasta="proteome.fasta",
    modifications=["Oxidation@M", "Phospho@STY"],
    max_mods=3,
)
res.write("out/", export="diann,mzid")
```

For multi-sample Panbiota `.pbx` quantification matrices, CUPELLA also exposes `read_pbx`, `delayed_normalize_runs`, and `pbx_differential_abundance`.

## Highlights

- **Single unified engine for DDA and DIA:** Detects DDA, DIA, and 4D timsTOF PASEF runs automatically; covers enzymatic peptides from 6 to 60 amino acids with up to three missed cleavages, nonspecific and HLA peptides from 7 to 30 amino acids, precursor charges 1 to 6 (including heavy envelopes with unobserved monoisotopic peaks), fragment charges 1 to 4, and up to eight variable modifications per peptide.
- **Exact decoy competition and audited negative controls:** Every target competes directly against matched internally shuffled (DDA) or end-mutated (library) decoys using exact Poisson upper-tail hyperscore, unified multiset modification strata, and cross-validated linear-plus-tree rescoring. Four negative-control classes (depth scaling, thread and order shuffles, wrong-species / shifted-window / eight-modification mismatches, and structureless noise) return zero false calls, while changing the decoy seed shifts 9 to 20% of calls accepted with any of five decoy sets.
- **Bounded memory on large runs and multi-run cohorts:** On-disk strip spilling and single-copy materialization keep memory nearly flat when one HeLa DIA file is loaded two to twelve times (`5.1` to `5.3 GiB`, adding `27 MiB` per copy) and complete a 1.2 GB PRIDE timsTOF run against 47,782 proteins in `30.5 GiB` inside a `32 GiB` memory limit (`20,297` precursors; 13 of 18,151 peptides fit only *Arabidopsis*).

## Incumbent comparison

The head-to-head table below was measured on CUPELLA 0.16.0 against open-source baselines on identical public cohorts (AlphaDIA ran on an L4 GPU; Sage, pyAscore, and CUPELLA ran on CPU). Commercial or EULA-restricted proteomics suites (DIA-NN, Spectronaut, MSFragger/FragPipe, MaxQuant) were not benchmarked under our open-source-only comparison policy.

| Task & Scope | Baseline | Identification & Accuracy | Speed & Host Memory |
| :--- | :--- | :--- | :--- |
| Library-free DIA (10 public cohorts) | AlphaDIA 2.8.0 (L4 GPU) vs CUPELLA (CPU) | +9.4% protein groups (7 wins, 3 ties, 0 losses); +24.5% precursors (9 wins, 1 tie, 0 losses); 0.09% precursor entrapment error | 3.1× faster; 2.2× lower host RAM |
| DDA proteomics (12 public cohorts) | Sage 0.14.6 (CPU) | +29.9% Occam protein groups (12 wins, 0 losses); 1.01% vs 1.49% PSM entrapment error | 2.5× lower host RAM |
| Phosphosite localization (6 synthetic pS/pT/pY pools) | pyAscore 1.0.1 | +39.9% localized sites at 1% FLR (6 wins, 0 losses); 0.79% vs 1.70% empirical FLR; 99.4% vs 88.0% pY top-1 accuracy | Unified single-pass localization |

## Limitations and trade-offs

- **Protein-group entrapment error:** Precursor and PSM empirical entrapment error stays below 1% across all twenty-one entrapped benchmarks, whereas protein-group entrapment error exceeds 1% in eighteen of twenty-one searches (up to 4.5% on *E. coli* Orbitrap DDA and 3.9% on library-free *E. coli* DIA).
- **Runtime and memory spread:** Expanding default peptide length, charge, and missed cleavages increases runtime across library-free DIA, fixed-library DIA, and DDA. Peak memory drops by up to 34% on timsTOF plasma and up to 23% on Astral cohorts, while rising on twenty-five of forty-five timed runs, most noticeably on TripleTOF SWATH library-free DIA (`13.5` to `22.6 GiB`).
- **Recall trade-offs and decoy-seed spread:** Library-free DIA precursors fall in five of thirteen cohorts (up to 4.7% on single-run low-input timsTOF and 4.5% on TripleTOF kidney), single-run DDA PSMs fall in five of eleven files, protein-group counts dip modestly in most DDA and library-free DIA cohorts (worst -7.5% on TripleTOF DDA), and localized phosphosites drop 5% in DIA phospho (`1.1%` site error, `1.4%` distinct-peptide error) and 5 to 12% in synthetic HCD pools. Changing the decoy seed flips 9 to 20% of all identifications accepted with any of five decoy sets.
- **Cross-species searches:** Searching a sample against a distant proteome can still yield non-zero disjoint matches when near-identical sequences remain; in our six cross-species tests, human against *E. coli* gave zero disjoint PSMs, whereas *E. coli* against human gave 336 (and four other pairs gave 105 to 233).

## Documentation

- [METHOD.md](METHOD.md) — mathematical specification and source pointer map
- [CLAIM.md](CLAIM.md) — benchmark scope, caveats, and reproducibility receipts
- [CHANGELOG.md](CHANGELOG.md) — full version history

## Citation

```bibtex
@software{tarashansky2026cupella,
  author = {Tarashansky, Alexander and {OpenEvidence}},
  title = {CUPELLA: Open-Source, Zero-Tuning, Entrapment-Audited DIA/DDA Mass-Spectrometry Proteomics},
  version = {0.22.0},
  year = {2026},
  url = {https://github.com/openevidence/cupella},
  note = {Corresponding author: OpenEvidence}
}
```

Licensed under the **Apache-2.0 License**. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [CITATION.cff](CITATION.cff).
