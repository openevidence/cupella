"""Command-line interface for CUPELLA (atomic writes, Exits 0/2)."""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path

from ._pbx import PbxError
from .export import parse_export_formats

from . import (
    __version__,
    delayed_normalize_runs,
    pbx_differential_abundance,
    pbx_qc_summary,
    search,
)


def _atomic_write_json(path: Path, payload: dict) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    use_gz = path.name.lower().endswith(".gz")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        if use_gz:
            with os.fdopen(fd, "wb") as raw_f:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
                    with io.TextIOWrapper(gz_f, encoding="utf-8", newline="") as f:
                        json.dump(payload, f, indent=2, allow_nan=False)
                        f.write("\n")
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, allow_nan=False)
                f.write("\n")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_tsv(path: Path, df) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    use_gz = path.name.lower().endswith(".gz")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        if use_gz:
            with os.fdopen(fd, "wb") as raw_f:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
                    with io.TextIOWrapper(gz_f, encoding="utf-8", newline="") as f:
                        df.to_csv(f, sep="\t", index=False, na_rep="")
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                df.to_csv(f, sep="\t", index=False, na_rep="")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _is_parquet_path(path: Path) -> bool:
    if path.name.lower().endswith(".parquet"):
        return True
    if path.is_file():
        try:
            with path.open("rb") as fb:
                return fb.read(4) == b"PAR1"
        except OSError:
            return False
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cupella",
        description="CUPELLA: zero-tuning, entrapment-audited DIA/DDA proteomics engine",
    )
    ap.add_argument("--version", action="version", version=f"cupella {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("search", help="Run DDA or DIA search, PTM localization, and MaxLFQ quantification")
    sp.add_argument("spectra", nargs="+", help="Input .mzML, .mzML.gz, .mgf, .raw, .wiff file(s), or timsTOF .d folder(s)")
    sp.add_argument("--fasta", default=None, help="Protein database .fasta or .fasta.gz")
    sp.add_argument("--library", default=None, help="Optional spectral library .tsv, .tsv.gz, or .parquet")
    sp.add_argument("--mod", action="append", default=None, help="Biological modification (replaces default Oxidation@M when passed; e.g. Oxidation@M, Phospho@STY, Acetyl@N-term / Acetyl@Protein-N-term, Acetyl@Peptide-N-term, TMT10)")
    sp.add_argument("--label-impurities", default=None, help="Optional isotope table of the TMT lot (TSV or CSV: a row per channel; columns such as -13C, -15N, +15N, +13C, in percent)")
    sp.add_argument("--enzyme", default="trypsin", help="Protease/digestion assay: trypsin (default), semi-tryptic, lysc, chymotrypsin, gluc, aspn, argc, nonspecific/hla/hla-ii, none (the FASTA file lists peptides)")
    sp.add_argument("--design", default=None, help="Optional sample design TSV (must contain run_id column)")
    sp.add_argument("--fdr", type=float, default=0.01, help="Nominal FDR target (default: 0.01)")
    sp.add_argument("--flr", type=float, default=0.01, help="Nominal PTM FLR threshold; sets passes_flr in ptm_sites.tsv (default: 0.01)")
    sp.add_argument("--max-mods", type=int, default=None, help="Maximum variable modifications per peptide (default: 2; up to 8)")
    sp.add_argument("--threads", type=int, default=None, help="CPU thread count")
    sp.add_argument("--decoy-seed", type=int, default=0, help="Deterministic integer seed for paired decoy generation (default: 0)")
    sp.add_argument("--out", required=True, help="Output directory")
    sp.add_argument("--h5ad", action="store_true", help="Also write protein_matrix.h5ad AnnData")
    sp.add_argument("--save-library", default=None, help="Export the self-trained (or loaded) DIA spectral library to a reusable TSV file")
    sp.add_argument("--all-rows", action="store_true", help="Write all unfiltered rows (targets and decoys) to psms.tsv, peptides.tsv, and proteins.tsv")
    sp.add_argument("--include-decoys", action="store_true", help="Include decoy rows in proteins.tsv (psms.tsv and peptides.tsv retain q <= max(fdr, 0.05) rows including decoys for FDR verification)")
    sp.add_argument("--export", default=None, help="Comma-separated downstream export formats: diann,msstats,mzid")

    np_sp = sub.add_parser("normalize", help="Normalize a proteomics .pbx matrix via shortest-half EB cross-run normalization")
    np_sp.add_argument("pbx", help="Input .pbx file path or HTTP(S) Range URL")
    np_sp.add_argument("--out", required=True, help="Output normalized log2 protein matrix TSV path")
    np_sp.add_argument("--shifts", default=None, help="Optional output JSON path for per-sample log2 shifts")
    np_sp.add_argument("--allow-non-proteomics", action="store_true", help="Allow .pbx files whose meta.modality != 'proteomics'")

    qc_sp = sub.add_parser("qc", help="Compute missingness-aware proteomics QC summary for a .pbx file or URL")
    qc_sp.add_argument("pbx", help="Input .pbx file path or HTTP(S) Range URL")
    qc_sp.add_argument("--out", default=None, help="Optional output JSON path (prints to stdout when omitted)")
    qc_sp.add_argument("--allow-non-proteomics", action="store_true", help="Allow .pbx files whose meta.modality != 'proteomics'")

    df_sp = sub.add_parser("diff", help="Run empirical-Bayes moderated differential abundance on a proteomics .pbx file")
    df_sp.add_argument("pbx", help="Input .pbx file path or HTTP(S) Range URL")
    df_sp.add_argument("--group-col", default="cell_type", help="obs column defining groups (default: cell_type)")
    df_sp.add_argument("--group-a", default=None, help="First group label (default: largest group)")
    df_sp.add_argument("--group-b", default=None, help="Reference group label (default: second largest group)")
    df_sp.add_argument("--no-normalize", action="store_true", help="Skip delayed_normalize_runs before testing")
    df_sp.add_argument("--within-run", action="store_true", help="Stratify contrasts within cell/run instrument runs")
    df_sp.add_argument("--donor-col", default=None, help="Optional obs column for per-donor pseudobulk aggregation")
    df_sp.add_argument("--out", required=True, help="Output differential abundance TSV path")
    df_sp.add_argument("--allow-non-proteomics", action="store_true", help="Allow .pbx files whose meta.modality != 'proteomics'")

    pbx_sp = sub.add_parser("pbx", help="Panbiota .pbx proteomics ingestion subcommands (qc, normalize, diff)")
    pbx_sub = pbx_sp.add_subparsers(dest="pbx_cmd", required=True)
    p_qc = pbx_sub.add_parser("qc", help="Compute missingness-aware proteomics QC summary for a .pbx file or URL")
    p_qc.add_argument("pbx", help="Input .pbx file path or HTTP(S) Range URL")
    p_qc.add_argument("--out", default=None, help="Optional output JSON path")
    p_qc.add_argument("--allow-non-proteomics", action="store_true")
    p_np = pbx_sub.add_parser("normalize", help="Normalize a proteomics .pbx matrix")
    p_np.add_argument("pbx", help="Input .pbx file path or HTTP(S) Range URL")
    p_np.add_argument("--out", required=True)
    p_np.add_argument("--shifts", default=None)
    p_np.add_argument("--allow-non-proteomics", action="store_true")
    p_df = pbx_sub.add_parser("diff", help="Run empirical-Bayes moderated differential abundance on a .pbx file")
    p_df.add_argument("pbx", help="Input .pbx file path or HTTP(S) Range URL")
    p_df.add_argument("--group-col", default="cell_type")
    p_df.add_argument("--group-a", default=None)
    p_df.add_argument("--group-b", default=None)
    p_df.add_argument("--no-normalize", action="store_true")
    p_df.add_argument("--within-run", action="store_true")
    p_df.add_argument("--donor-col", default=None)
    p_df.add_argument("--out", required=True)
    p_df.add_argument("--allow-non-proteomics", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "pbx":
        args.cmd = args.pbx_cmd
    if args.cmd == "search":
        try:
            if args.out == "-":
                raise ValueError("search --out must be an output directory path, not '-'")
            if args.max_mods is not None and not (0 <= args.max_mods <= 8):
                raise ValueError(f"max_mods must be between 0 and 8, got {args.max_mods}")
            if args.export:
                parse_export_formats(args.export)
            if args.h5ad and importlib.util.find_spec("anndata") is None:
                raise ImportError("Writing --h5ad requires optional dependency `anndata` (`pip install anndata`).")
            if args.library and _is_parquet_path(Path(args.library)) and importlib.util.find_spec("pyarrow") is None:
                raise ImportError(
                    f"Reading .parquet spectral library {Path(args.library).name!r} requires `pyarrow` (`pip install pyarrow`)."
                )
            res = search(
                args.spectra,
                args.fasta,
                library=args.library,
                modifications=args.mod,
                enzyme=args.enzyme,
                design=args.design,
                fdr=args.fdr,
                flr=args.flr,
                threads=args.threads,
                label_impurities=args.label_impurities,
                decoy_seed=args.decoy_seed, max_mods=args.max_mods,
            )
            out_dir = Path(args.out)
            write_kw = {"write_h5ad": args.h5ad, "write_all": args.all_rows}
            if args.include_decoys:
                write_kw["include_decoys"] = True
            if args.export:
                write_kw["export"] = args.export
            res.write(out_dir, **write_kw)
            _atomic_write_json(out_dir / "diagnostics.json", res.diagnostics)
            if args.save_library:
                exported = res.export_own_library(args.save_library)
                res.diagnostics["saved_library_path"] = str(exported)
                _atomic_write_json(out_dir / "diagnostics.json", res.diagnostics)
        except (PbxError, FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
            sys.stderr.write(f"cupella error: {exc}\n")
            return 2
        return 0

    if args.cmd == "normalize":
        try:
            if args.out == "-" and args.shifts == "-":
                raise ValueError("Cannot write both --out and --shifts to stdout ('-')")
            norm_df, shifts = delayed_normalize_runs(
                args.pbx,
                require_proteomics=not args.allow_non_proteomics,
            )
            if args.out == "-":
                norm_df.reset_index().to_csv(sys.stdout, sep="\t", index=False, na_rep="")
            else:
                _atomic_write_tsv(Path(args.out), norm_df.reset_index())
            if args.shifts:
                if args.shifts == "-":
                    sys.stdout.write(json.dumps(shifts, indent=2, allow_nan=False) + "\n")
                else:
                    _atomic_write_json(Path(args.shifts), shifts)
        except (PbxError, FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
            sys.stderr.write(f"cupella error: {exc}\n")
            return 2
        return 0

    if args.cmd == "qc":
        try:
            summary = pbx_qc_summary(
                args.pbx,
                require_proteomics=not args.allow_non_proteomics,
            )
            if args.out and args.out != "-":
                _atomic_write_json(Path(args.out), summary)
            else:
                sys.stdout.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        except (PbxError, FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
            sys.stderr.write(f"cupella error: {exc}\n")
            return 2
        return 0

    if args.cmd == "diff":
        try:
            diff_df = pbx_differential_abundance(
                args.pbx,
                group_col=args.group_col,
                group_a=args.group_a,
                group_b=args.group_b,
                normalize=not args.no_normalize,
                within_run=args.within_run,
                donor_col=args.donor_col,
                require_proteomics=not args.allow_non_proteomics,
            )
            if args.out == "-":
                diff_df.reset_index().to_csv(sys.stdout, sep="\t", index=False, na_rep="")
            else:
                _atomic_write_tsv(Path(args.out), diff_df.reset_index())
        except (PbxError, FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
            sys.stderr.write(f"cupella error: {exc}\n")
            return 2
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
