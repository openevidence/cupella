# CUPELLA 0.20.1 — Method & Source Pointer Map

- **Version:** `0.20.1`
- **`HEAD:src` tree:** `65dd1fa6946b5f06aa4b2f010d64001e66df5504` (`56` files under `src/`: `23` Python, `33` C++20 `_core` files)
- **`src_sha256`:** `f4ac8c1e6a7fe7be70e2e7a919e692dddf810459d77293306ad255a2269d9f69`

## Core Architecture & Exact Symbol Pointers

### 1. Multi-Run DIA Second Look & Empirical-Bayes Cross-Run Prior (`v0.14.0`)
- `src/cupella/runs.py:50` — `Look`: per-run first-look target summary (`pair`, `minute`, `ratio`, `areas`, `protein`, `searched`, `at_large`, `calibrated`).
- `src/cupella/runs.py:64` — `Minutes`: cross-run monotone RT alignment (`align`) and precision-weighted RT expectation (`expect`).
- `src/cupella/runs.py:119` — `OtherRuns`: leave-one-run-out empirical-Bayes precursor prior (`RunsPrior`), strictly run-isolated peak weights, and leave-one-run-out fragment-share shrinkage (`pattern`).
- `src/cupella/runs.py:189` — `judge_again`: 3-fold family-isolated `Judge` rescoring for second-look DIA/DDA candidates.
- `src/cupella/runs.py:232` — `look_again`: pair-symmetric targeted second look, 3-fold cross-fitted `ScoreRatio` calibration, settled/open Multi-Knockoff+ competition, and safe first-look retention when uncalibrated.
- `src/cupella/_core/runs_core.hpp:20` — `RunsPrior`: C++20 OpenMP bit-exact leave-one-run-out random-effect precursor presence prior.
- `src/cupella/twin.py:370` — `ref_runs_prior`: pure-Python twin reference matching `RunsPrior`.

### 2. DDA MS1 Apex Quantification & Shifted-Nucleon Survey Second Look (`v0.14.0`)
- `src/cupella/survey.py:31` — `Precursors`: precursor m/z, charge, and mobility voltage table with nucleon-shift offsets (`_COPIES = 11, -7, 19`).
- `src/cupella/survey.py:41` — `Survey`: self-calibrating MS1 mass shift, tolerance (`learn` over MS1-detected weak ions with significance & midpoint guards), and elution peak width (`_learn_width` with monotone truncation stopping).
- `src/cupella/survey.py:131` — `look_for_missing`: shifted-nucleon cross-run DDA MS1 transfer with empirical-null FDR control.
- `src/cupella/survey.py:177` — `groups_seen`: per-run protein attestation from shifted-nucleon survey scores.
- `src/cupella/_core/survey_core.hpp:44` — `Traces`: monotone isotope-envelope trace reader with local per-isotope scan pointer and finite-signal filtering.
- `src/cupella/_core/survey_core.hpp:146` — `peak_shape`: lane-bounded Gaussian elution smoothing kernel.
- `src/cupella/_core/survey_core.hpp:159` — `survey_peaks`: parallel MS1 peak detection and 3-scan `M + M+1` apex quantification.
- `src/cupella/_core/survey_core.hpp:294` — `survey_at`: peak-climbing MS1 apex quantification at identified retention times.

### 3. Unified DIA Extraction, Inverted m/z Index, Promise Gate & Compact Per-Run Storage
- `src/cupella/_core/dia_core.hpp:174` — `MzInvertedIndex`: 10 ppm bucketed inverted m/z peak index with finite/positive filtering.
- `src/cupella/_core/dia_core.hpp:518` — `DiaRunIndex`: strip-level inverted MS2 & MS1 cache with conditional `SpectraRun` lifetime for 4D ion mobility.
- `src/cupella/_core/dia_core.hpp:676` — `CandidateGate`: 3-look early candidate pruning interface.
- `src/cupella/_core/dia_core.hpp:719` — `score_dia_strip_cached`: single-strip XIC extraction, co-elution, MS1, XBY, and NNLS scoring.
- `src/cupella/_core/dia_core.hpp:2980` — `score_dia_all_strips_packed`: parallel packed DIA strip extraction (single-strip cache bound on mobility runs).
- `src/cupella/_core/dia_core.hpp:5129` — `transition_maxlfq`: row-packed compact-storage C++20 MaxLFQ protein roll-up (raw spectra released after extraction; multi-run disk-backed spill cuts repeated-HeLa memory slope to `45.28 MiB/load` over 2->12 loads (`96.1` over 2->6, `11.4` over 6->12) in 0.17.0).
- `src/cupella/_core/elution.hpp:218` — `take_spectra`: compact elution-window spectrum slicer.

### 4. Unified Single-Judge Rescoring, Empirical-Bayes Protein Prior & Multi-Knockoff+ FDR
- `src/cupella/evidence.py:17` — `Judge`: unified calibrated evidence scorer (monotone additive main effects + Horvitz-Thompson weighted HGB interaction residual).
- `src/cupella/evidence.py:85` — `learn_promise`: strictly fold-isolated 3-look `Promise` gate trainer.
- `src/cupella/_core/evidence_core.hpp:333` — `fit_evidence`: exact radix-sorted quantile placement, empirical-Bayes Newton solver, and SplitMix64 IEEE-754 content hash.
- `src/cupella/_core/evidence_core.hpp:958` — `PromiseGate`: label-free running log-odds candidate gate.
- `src/cupella/_core/hgb_core.hpp:527` — `FlatForest`: weighted histogram gradient boosting with equal-value tie-block quantile merging and full-column content-hash subsampling.
- `src/cupella/prior.py:42` — `ScoreRatio`: non-parametric isotonic score-to-LLR converter.
- `src/cupella/prior.py:145` — `MatchOdds`: cross-fitted connected-component protein-prior & score-ratio learner.
- `src/cupella/_core/prior_core.hpp:320` — `score_ratio`: PAVA isotonic LLR solver with lower decoy-bulk anchor `max(fitted_ratio, -log(1 + m * below.rows))` floored at `-log(1 + m * below.rows)` (`prior_core.hpp:496`).
- `src/cupella/fdr.py:16` — `multi_knockoff_qvalues`: exact `m = 3` Multi-Knockoff+ q-values.
- `src/cupella/fdr.py:334` — `infer_protein_groups`: picked parsimony protein-group inference with complete-space pruning support.

### 5. Pipeline Orchestration, Readers, Calibration, Mobility, Own-Library & Quant
- `src/cupella/engine.py:494` — `_odds_without_a_law`: OOF empirical log-odds with `m * n_searched` denominator and bounded `1e-4 * tanh` tie-breaker.
- `src/cupella/engine.py:1901` — `_precursors_by_run`: cross-run DDA MS1 quantification & survey transfer driver.
- `src/cupella/engine.py:3128` — `_reference`: fingerprint tie-broken reference run selector for multi-run library-free DIA.
- `src/cupella/engine.py:3004` — `_search_directly`: library-free DIA direct spectrum unmixing and peptide search.
- `src/cupella/engine.py:3312` — `_search_dia_pipeline`: streaming per-run extraction, pre-pruning fragment competition, experiment-wide precursor list, and cross-run `look_again`.
- `src/cupella/engine.py:1534` — `_search_dda_pipeline`: DDA search, rescoring, protein grouping, and MS1/TMT quantification.
- `src/cupella/engine.py:4649` — `search`: unified public entry point across DDA, DIA, library-free DIA, PTM, TMT, and 4D timsTOF.
- `src/cupella/calibration.py:26` — `detect_acquisition_mode`: cyclic-transition & m/z-coverage DIA vs DDA auto-detector (300-window Astral supported).
- `src/cupella/tims.py:69` — `read_tims`: native Bruker `.d` timsTOF reader with canonical mobility ordering.
- `src/cupella/_core/tims_reader.hpp:405` — `tims::read`: memory-shrunk 2D TOF-mobility centroiding reader.
- `src/cupella/_core/mzml_reader.hpp:202` — `canonicalize_run_order`: zero-copy canonical spectrum ordering with mobility tie-breaking.
- `src/cupella/_core/unmix.hpp:150` — `unmix_spectra`: chimeric precursor envelope extraction.
- `src/cupella/mobility.py:35` — `MobilityModel`: cross-fitted 1/K0 ion-mobility predictor.
- `src/cupella/own_library.py:452` — `predicted_library`: empirical + learned in-silico library builder.
- `src/cupella/library.py:255` — `load_tsv_library`: compact TSV spectral library loader.
- `src/cupella/quant.py:549` — `delayed_normalize_runs`: Rousseeuw–Leroy shortest-half mode EB Fisher-Huber IRLS normalization.
- `src/cupella/_core/chemistry.hpp:148` — `compute_neutral_mass`: peptide mass and enzyme digestion definitions.
- `src/cupella/_core/bindings.cpp:1309` — `_cupella_ext`: C++20 pybind11 extension bindings.

### 6. Near-Copy Substitutions, Target-Law Competition & Two-Look Direct DIA (`v0.15.0`)
- `src/cupella/relatives.py:43` — `weigh`: BLOSUM62 1- and 2-substitution near-copy screening with Sanov binomial KL guard, monotone bisection for exchanged fraction, and sigmoid-damped conditional doubt.
- `src/cupella/relatives.py:186` — `with_relatives`: combines per-peptide near-copy doubt with decoy Multi-Knockoff+ q-values.
- `src/cupella/_core/relatives.hpp:41` — `Exchanges`: BLOSUM62 substitution index with I/L equivalence and bounded ASCII lookup.
- `src/cupella/_core/relatives.hpp:170` — `Weigher`: parallel C++20 1- and 2-substitution precursor-mass and fragment-spectrum neighbor search.
- `src/cupella/_core/target_law.hpp:129` — `TargetJudge`: C++20 3-fold empirical-Bayes Multi-Knockoff Fisher-scoring target-score competition law with finite/bounded score filtering.
- `src/cupella/engine.py:3657` — `_OOFDiaRTModel`: strictly 3-fold out-of-fold Round-0 direct-DIA retention-time calibration.
- `src/cupella/own_library.py:452` — `predicted_library`: uncapped empirical-library RT/intensity/mobility prediction and library assembly.

### 7. Self-Attention Fragment Model, Exact PTM Gauge, Shortest-Half Mode Quant & Fast Tiles (0.16.0)
- `src/cupella/_core/spec_attn.hpp:124` — `Scratch`: lazy heap-backed monotonic attention scratch (`<1 KB` stack footprint, supports peptide lengths up to `kMaxLen = 128`).
- `src/cupella/_core/spec_attn.hpp:191` — `gelu_fwd`: branchless `[4/4]` rational Padé GELU saturated at `±3.70f` (`1.32e-5` global error, zero `libm` calls).
- `src/cupella/_core/spec_attn.hpp:230` — `fast_exp_neg`: zero-`libm` IEEE-754 softmax exponential guarded against `NaN` and `>= 0` overflow.
- `src/cupella/_core/spec_attn.hpp:1360` — `max_grad_fd_error`: analytical vs finite-difference gradient self-check for `SpecAttnModel`.
- `src/cupella/_core/site_model.hpp:162` — `phos_on_frag`: exact integer phosphosite count per fragment unifying identical chemical ions across competing placements with zero floating-point bin boundaries.
- `src/cupella/_core/candidate_tiles.hpp:179` — `kBucketShift`: bit-exact `1/32 Da` candidate-tile fragment buckets.
- `src/cupella/_core/relatives.hpp:99` — `admitted_one_prefix`: mass-sorted `Exchanges` prefix sums with `peptide_.shift`-derived `gain` and `flat_known_` generation-stamped lookup table.
- `src/cupella/quant.py:447` — `_shortest_interval_mode_stats_1d`: zero-constant Rousseeuw–Leroy shortest-half (`k = n // 2 + 1`, 50% breakdown point) mode and dispersion estimator (`mode(-x) == -mode(x)` to `0.0` ULP).
- `src/cupella/quant.py:549` — `delayed_normalize_runs`: empirical-Bayes Fisher-weighted cross-run normalization with canonical byte-ordered connected components and symmetric-median MAD Huber IRLS.




### 8. Zero-ULP SIMD Kernels, Multi-Run Disk-Backed Streaming & Lossless 4D PackedRun (`0.17.0`)

- **Register-tiled `SpecConv` & indexed `TargetJudge` / `HGB`:** `src/cupella/_core/spec_net.hpp:185` — `bonds_fwd`, `src/cupella/_core/evidence_core.hpp:676` — `score_judge_indexed`, `src/cupella/_core/hgb_core.hpp:163` — `best_split_col`.
- **Work-bounded DIA wavefront, `O(1)` RT skip & parallel `read_mzml`:** `src/cupella/_core/dia_core.hpp:2980` — `score_dia_all_strips_packed`, `src/cupella/_core/dia_core.hpp:4085` — `unique_base_cols_f32`, `src/cupella/_core/dia_core.hpp:4417` — `multi_knockoff_paired_dense_cpp`, `src/cupella/_core/mzml_reader.hpp:1214` — `save_spectra_run`, `src/cupella/_core/mzml_reader.hpp:1255` — `load_spectra_run`.
- **Multi-run disk-backed streaming:** `src/cupella/engine.py:2860` — `_CohortSpillStore`, `src/cupella/engine.py:2284` — `_build_cat_str`.
- **Lossless 4D `timsTOF diaPASEF` `PackedRun` & MS1 `stub`:** `src/cupella/_core/tims_reader.hpp:122` — `PackedRun`, `src/cupella/_core/dia_core.hpp:553` — `build_ms1_inverted_index`, `src/cupella/tims.py:69` — `read_tims`.
- **Blank-run zero-drift `RunsPrior`:** `src/cupella/_core/runs_core.hpp:20` — `RunsPrior`.

### 9. Zero-Dependency Panbiota `.pbx` (`PBX1` v1) Proteomics Ingestion (`0.18.0`)

- **PBX1 v1 binary/HTTP Range reader, DoS bounds & monotonic CSR decode:** `src/cupella/_pbx.py:413` — `PbxReader`, `src/cupella/_pbx.py:105` — `_check_compressed_bound`, `src/cupella/_pbx.py:279` — `_validate_shard_table`, `src/cupella/_pbx.py:188` — `_decode_categories`.
- **Missingness-native (`NaN`) proteomics I/O & multi-panel alignment:** `src/cupella/pbx_io.py:272` — `read_pbx`, `src/cupella/pbx_io.py:346` — `combine_pbx`.
- **Monotone large-N L1/shortest-half normalization, QC & per-arm Smyth EB differential abundance:** `src/cupella/quant.py:534` — `_delayed_normalize_large_n`, `src/cupella/quant.py:769` — `pbx_qc_summary`, `src/cupella/quant.py:901` — `pbx_differential_abundance`.

## Workflow & Scaling Additions (`0.19.0`)

- **Downstream Export & Precursor Matrix Contracts:**
  - `src/cupella/engine.py:4475` — `_build_dia_precursor_matrix`
  - `src/cupella/export.py:307` — `export_diann`
  - `src/cupella/export.py:499` — `export_msstats`
  - `src/cupella/export.py:644` — `export_mzidentml`
- **Uncapped Thread Resolution & C++20/OpenMP Cohort Quantification:**
  - `src/cupella/engine.py:4631` — `_resolve_n_threads`
  - `src/cupella/engine.py:4605` — `_assign_run_ids`
  - `src/cupella/_core/quant_core.hpp:377` — `cupella::maxlfq_rollup_batch_cpp`
  - `src/cupella/_core/quant_core.hpp:412` — `cupella::delayed_normalize_large_n_cpp`
  - `src/cupella/_core/quant_core.hpp:753` — `cupella::interference_weighted_precursor_quant_large_n_batch_cpp`
- **HUPO-PSI MS-Numpress, Native `.mzML.gz`, Profile Centroiding, & Vendor Bridge:**
  - `src/cupella/_core/mzml_reader.hpp:405` — `cupella::decode_numpress_linear`
  - `src/cupella/_core/mzml_reader.hpp:454` — `cupella::decode_numpress_pic`
  - `src/cupella/_core/mzml_reader.hpp:467` — `cupella::decode_numpress_slof`
  - `src/cupella/_core/mzml_reader.hpp:486` — `cupella::centroid_profile_spectrum`
  - `src/cupella/raw_io.py:47` — `convert_vendor_to_mzml`

### 9. Surgical Export, Paired Donor DA, and Protein-N-Term Chemistry (`v0.20.1`)
- **DDA precursor collapse & strict `(run, mod_sequence, charge)` MS1 join:** `src/cupella/export.py:215` — `_collapse_and_quantify_rows` (used exclusively by `export_diann` and `export_msstats`; `export_mzidentml` stays strictly PSM-level with zero PSM collapsing).
- **Strict HUPO-PSI `mzIdentML 1.2.0` XSD exporter:** `src/cupella/export.py:644` — `export_mzidentml` (`0` errors under `xmlschema` & `lxml.etree.XMLSchema` across DDA, DIA/AIF, and 0-hit `CupellaResult` with `Pep_0`/`SII_0_1`).
- **Canonical FASTA `GN=` & library-only DIA `Genes`:** `src/cupella/library.py:85` — `read_fasta_gene_map`, `src/cupella/engine.py:4774` — `_attach_fasta_gene_meta`, `src/cupella/export.py:161` — `_protein_meta_fields`.
- **Strict paired within-donor differential abundance:** `src/cupella/quant.py:901` — `pbx_differential_abundance` (Smyth EB 1-sample paired `t`-test strictly when all contrast donors span both conditions with `n_donors >= 2`, `mean_a`/`mean_b` computed over `fin_d`, explicit `ValueError` on mixed designs).
- **Protein-N-term (`site=3`) vs Peptide-N-term (`site=1`) chemistry:** `src/cupella/_core/chemistry.hpp:221` — `DigestDB::family_is_prot_nterm`, `src/cupella/engine.py:595` — `_BUILTIN_VAR_MODS`, `src/cupella/own_library.py:130` — `_format_mod_seq`.
