"""CUPELLA: open-source, zero-tuning, entrapment-audited DIA/DDA proteomics."""

from __future__ import annotations

__version__ = "0.20.1"

from ._pbx import PbxError, PbxReader, is_pbx_source
from .engine import CupellaResult, export_own_library, search
from .pbx_io import CupellaPbxData, combine_pbx, read_pbx
from .quant import delayed_normalize_runs, pbx_differential_abundance, pbx_qc_summary

__all__ = [
    "__version__",
    "CupellaPbxData",
    "CupellaResult",
    "PbxError",
    "PbxReader",
    "combine_pbx",
    "delayed_normalize_runs",
    "export_own_library",
    "is_pbx_source",
    "pbx_differential_abundance",
    "pbx_qc_summary",
    "read_pbx",
    "search",
]
