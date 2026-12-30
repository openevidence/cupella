"""Vendor raw-file ingestion bridge for Thermo .raw and SCIEX .wiff files."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

VENDOR_RAW_SUFFIXES = frozenset({".raw", ".wiff"})


def is_vendor_raw_file(path: str | Path) -> bool:
    """Return True if path is a Thermo .raw or SCIEX .wiff vendor file."""
    return Path(path).suffix.lower() in VENDOR_RAW_SUFFIXES


def find_vendor_converter(suffix: str) -> tuple[str, list[str]] | None:
    """Discover an installed converter for .raw (ThermoRawFileParser / msconvert) or .wiff (msconvert)."""
    ext = suffix.lower()
    if ext == ".raw":
        env_trfp = os.environ.get("CUPELLA_THERMORAWFILEPARSER", "").strip()
        if env_trfp:
            p = Path(env_trfp)
            if p.is_file():
                if p.suffix.lower() == ".exe" and shutil.which("mono"):
                    return ("thermorawfileparser", ["mono", str(p)])
                return ("thermorawfileparser", [str(p)])
        for name in ("ThermoRawFileParser", "thermorawfileparser", "ThermoRawFileParser.sh"):
            found = shutil.which(name)
            if found:
                return ("thermorawfileparser", [found])
        exe = shutil.which("ThermoRawFileParser.exe")
        mono = shutil.which("mono")
        if exe and mono:
            return ("thermorawfileparser", [mono, exe])

    env_msc = os.environ.get("CUPELLA_MSCONVERT", "").strip()
    if env_msc and Path(env_msc).is_file():
        return ("msconvert", [env_msc])
    msc = shutil.which("msconvert")
    if msc:
        return ("msconvert", [msc])
    return None


def convert_vendor_to_mzml(src_path: str | Path, out_dir: str | Path) -> Path:
    """Convert a Thermo .raw or SCIEX .wiff file into a centroided zlib+Numpress .mzML inside out_dir."""
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Vendor raw spectra file not found: {src}")
    ext = src.suffix.lower()
    if ext not in VENDOR_RAW_SUFFIXES:
        raise ValueError(f"Not a supported vendor raw file (.raw or .wiff): {src.name}")

    conv = find_vendor_converter(ext)
    if conv is None:
        if ext == ".raw":
            raise RuntimeError(
                f"Cannot read Thermo .raw file {src.name!r}: no converter found on PATH. "
                "Install ThermoRawFileParser (`conda install -c bioconda thermorawfileparser` "
                "or set CUPELLA_THERMORAWFILEPARSER) or ProteoWizard `msconvert`."
            )
        raise RuntimeError(
            f"Cannot read SCIEX .wiff file {src.name!r}: ProteoWizard `msconvert` was not found on PATH "
            "(install ProteoWizard or set CUPELLA_MSCONVERT)."
        )

    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    out_mzml = out_d / f"{src.stem}.mzML"
    kind, cmd_prefix = conv

    if kind == "thermorawfileparser":
        # -f=2: indexed mzML (compressed binary arrays handled natively by CUPELLA)
        cmd = [*cmd_prefix, f"-i={src}", f"-b={out_mzml}", "-f=2"]
    else:
        cmd = [
            *cmd_prefix,
            str(src),
            "-o", str(out_d),
            "--outfile", out_mzml.name,
            "--mzML",
            "--zlib",
            "--numpressLinear",
            "--numpressSlof",
            "--filter", "peakPicking vendor msLevel=1-",
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_mzml.is_file():
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(f"Vendor conversion failed for {src.name!r} via {kind} (rc={proc.returncode}): {err}")
    return out_mzml
