# CUPELLA `0.19.0` Release Claim & Provenance

- **Base Release:** `openevidence/cupella` `v0.18.0` (`aa0b8ec7f3d9b147e4ac527968e9f8f5a59807c5`, `src_sha256 = 74abcb0c4da149492fe3ff8eb33a95418ef9d8d5cc6936d360310b3d1a9787dc`)
- **Frozen `HEAD:src`:** `536a21d296333a3502ed89d2f1a3ad347f980505` (`56` files under `src/`: `23` Python modules, `33` C++20 `_core` headers/sources)
- **Frozen `src_sha256`:** `75bc273857e80e49e79332c2f7170cbd20640ebbbf4c528598f275a4bb2c3f1b`
- **Zero-Regression Core Parity (Paired `v0.18.0` vs `v0.19.0` on exact locked trees):**
  - `dia_entrap_ecoli_sanity` (`AIF_Ecoli_01.mzML + ecoli_entrap.fasta`): **`13,204 == 13,204`** 1% precursors, **`1,601 == 1,601`** 1% protein groups.
  - `dda_entrap_ecoli_sanity` (`pxd028735_dda_ecoli_01.mzML + ecoli_entrap_foreign.fasta`): **`46,316 == 46,316`** 1% PSMs.
- **Verified Workflow & Production-Scale Capabilities (`0.19.0`):**
  - **60-vCPU 500-run Cohort Quantification (`60 vCPU`):** `delayed_normalize_runs` (`10,000 × 500`) `0.158 s`, `maxlfq_rollup_matrix` (`10,000` proteins / `40,000` precursors × `500` runs) `0.054 s`, `interference_weighted_precursor_quant_batch` (`100,000 × 500 × 6`) `2.339 s` -> **`2.551 s` total** (`< 30 s` bar) with exact `0.0`-ULP `1t == 8t == 60t` determinism.
  - **Native `.mzML.gz` & HUPO-PSI MS-Numpress Parity (`AIF_Ecoli_01.mzML`):** `lossless_mzml_gz` exact `13,204 == 13,204` precursors / `1,601 == 1,601` PGs (`8t == 60t` exact match); zlib+Numpress Linear+Slof `.mzML.gz` (`1449.2 MB -> 165.8 MB`, `8.7x` smaller) `13,182` precursors (`0.17%` diff) / `1,585` PGs (`1.00%` diff).
  - **Library-Free DIA `--mod Oxidation@M --mod Acetyl@N-term` (`LFQ_Astral_DIA_15min_50ng_Human_01.mzML + human_entrap_foreign.fasta`):** `97,277` total 1% precursors (`8` entrapments), **`954` real human `(UniMod:1)` N-terminally acetylated precursors (`0` entrapments)**.
  - **Real `.pbx` Canaries & 5-Class Nulls + Multi-Donor Pseudobulk Null (Paired Same-Host `v0.18.0` vs `v0.19.0`):**
    - `PXD020586.pbx` (`3,659 × 3,309`): `0.0`-ULP bit-exact vs `pbx_reader_reference.py`, `read_s = 0.1836 s` (`v0.18.0`: `0.1898 s`), `norm_s = 0.4633 s` (`v0.18.0`: `20.3344 s`, `43.9x` faster), `da_s = 0.3745 s` (`v0.18.0`: `0.3740 s`).
    - `PXD086832.pbx` (`1,632 × 480`): `0.0`-ULP bit-exact vs `pbx_reader_reference.py`, `read_s = 0.0144 s` (`v0.18.0`: `0.0152 s`), `norm_s = 0.0253 s` (`v0.18.0`: `1.6708 s`, `66.0x` faster), `da_s = 0.0079 s` (`v0.18.0`: `0.0066 s`).
    - `0` false calls across all 5 canonical null classes (`depth10x`, `perm`, `role_swap`, `noise` at 4 sizes incl. `n_samples=96`, `hetero_4v40`); multi-donor null (`4` donors/arm × `30` cells/donor) `325` cell-level FPs -> **`0` @ 1% FDR / `0` @ 5% FDR** with `donor_col` pseudobulk.
- **Full Verification Gate:** `593 / 593` `pytest -W error`, `593 / 593` Clang 19 ASan+UBSan+`float-cast-overflow`+`OMP_STACKSIZE=512K` (`0` sanitizer logs across 6 shards, including hostile `< 500 B` MS-Numpress Linear overflow & truncated `.mzML.gz` suites), `5/5` compilers `-Wall -Wextra -Werror`, `135/135` NumPy `1.26.4` `-W error`, PEP 639 `build=0` + `twine --strict=0`, `0555` read-only zero-optional-dep wheel `27/27` pass.
