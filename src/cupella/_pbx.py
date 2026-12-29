"""Zero-dependency reader for Panbiota PBX v1 (.pbx) cell files.

Implements the exact PBX1 v1 binary specification using only Python's standard
library (``zlib``, ``struct``, ``json``, ``base64``, ``urllib.request``) plus
``numpy`` (with optional ``scipy.sparse``, ``anndata``/``pandas``,
``zstandard``/``compression.zstd``, or ``panbiota_atlas`` when available).

Key guarantees:
- Works identically on local paths (``str | os.PathLike``) and HTTP(S) Range URLs.
- Verifies header, directory, and block CRC-32 checksums on every read.
- Enforces RFC-1951 exact mathematical maximum expansion bounds (``<= 1032x``)
  and structural shard bounds before allocation so hostile headers fail cleanly
  with ``PbxError`` instead of ``MemoryError``.
- Streams cell chunks via Zstandard (``compression.zstd`` on Python 3.14+ or
  ``zstandard``) when available and transparently falls back to deflate-raw
  gene shards (pure stdlib ``zlib``) for bit-identical values with zero extra
  mandatory dependencies.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import struct
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE = 0
CODEC_ZSTD = 1
CODEC_DEFLATE = 2
ESCAPE = 255
FRONT_READ = 256 * 1024
# Exact mathematical maximum expansion ratio of RFC 1951 DEFLATE (258 bytes per 2-bit symbol -> 1032x).
_RFC1951_MAX_RATIO = 1032
_RFC1951_SLACK_BYTES = 258

DTYPES = {
    "f32": "<f4",
    "f64": "<f8",
    "u8": "|u1",
    "i8": "|i1",
    "u16": "<u2",
    "u32": "<u4",
    "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "pseudotime",
    "cell/flow", "flow",
    "cell/branch", "branch",
    "cell/fates", "fates",
    "cell/fate_entropy", "fate_entropy",
    "cell/cyclic_phase", "cyclic_phase",
    "cell/growth_rate", "growth_rate",
})


class PbxError(RuntimeError):
    """Raised when a .pbx file is invalid, truncated, hostile, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when ``obj`` is a ``PbxReader``, a ``.pbx`` path/URL, or starts with PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.lower()
        if low.startswith(("http://", "https://")):
            return low.split("?", 1)[0].endswith(".pbx")
        if low.endswith(".pbx"):
            return True
        if os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # type: ignore[import-not-found]  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # type: ignore[import-not-found]  # noqa: F401
        return True
    except Exception:
        return False


def _check_compressed_bound(comp_size: int, codec: int, raw_size: int) -> None:
    """Reject mathematically impossible declared uncompressed sizes before allocating."""
    if comp_size < 0 or raw_size < 0:
        raise PbxError(f"Negative PBX block sizes: comp={comp_size}, raw={raw_size}")
    if codec == CODEC_NONE:
        if raw_size != comp_size:
            raise PbxError(f"Uncompressed PBX block size mismatch: raw={raw_size} != comp={comp_size}")
    elif codec == CODEC_DEFLATE:
        max_raw = _RFC1951_MAX_RATIO * comp_size + _RFC1951_SLACK_BYTES
        if raw_size > max_raw:
            raise PbxError(
                f"Declared deflate-raw size {raw_size} exceeds RFC-1951 maximum ({max_raw}) for {comp_size} compressed bytes"
            )
    elif codec == CODEC_ZSTD:
        pass
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    _check_compressed_bound(len(data), codec, raw_size)
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        try:
            dobj = zlib.decompressobj(-15)
            out = dobj.decompress(data, raw_size + 1)
            if dobj.unconsumed_tail:
                raise PbxError(
                    f"Deflate-raw payload expanded beyond declared directory size {raw_size}"
                )
            tail = dobj.flush(1)
            if tail:
                out += tail
            if not dobj.eof:
                raise PbxError("Truncated deflate-raw PBX stream")
        except PbxError:
            raise
        except zlib.error as exc:
            raise PbxError(f"Failed to inflate deflate-raw PBX block: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd  # type: ignore[import-not-found]
            if hasattr(_py_zstd, "ZstdDecompressor"):
                out = _py_zstd.ZstdDecompressor().decompress(data, max_length=raw_size + 1)
            else:
                out = _py_zstd.decompress(data)
        except Exception:
            pass
        if out is None:
            try:
                import zstandard  # type: ignore[import-not-found]
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            try:
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
            except Exception as exc:
                raise PbxError(f"Failed to decompress Zstandard PBX block: {exc}") from exc
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        lo = buf[:n].astype(np.uint16)
        hi = buf[n : 2 * n].astype(np.uint16) << np.uint16(8)
        lo |= hi
        return lo.view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_categories(arr: np.ndarray, categories: Any, name: str) -> np.ndarray:
    if not isinstance(categories, (list, tuple)):
        raise PbxError(f"Block {name!r} has malformed categories metadata")
    n_cats = len(categories)
    codes = np.asarray(arr)
    if codes.size > 0:
        if not np.issubdtype(codes.dtype, np.integer):
            raise PbxError(f"Block {name!r} category codes must be integer, got {codes.dtype}")
        lo, hi = int(codes.min()), int(codes.max())
        if lo < 0 or hi >= n_cats:
            raise PbxError(f"Block {name!r} category code out of bounds: [{lo}, {hi}] for {n_cats} categories")
    return np.asarray(categories, dtype=object)[codes]


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    try:
        at, size = int(spec["at"]), int(spec["bytes"])
        dt_code = spec["dtype"]
        shape_raw = spec.get("shape")
        if not isinstance(shape_raw, (list, tuple)) or not shape_raw:
            raise PbxError(f"Array {spec.get('name')!r} missing valid shape")
        shape = tuple(int(d) for d in shape_raw)
    except PbxError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise PbxError(f"Malformed PBX array descriptor {spec.get('name')!r}: {exc}") from exc
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"Array {spec.get('name')!r} bounds [{at}:{at + size}] exceed block size {len(raw)}")
    if any(d < 0 for d in shape):
        raise PbxError(f"Array {spec.get('name')!r} has negative dimension in shape {shape}")
    if dt_code == "utf8":
        n = shape[0]
        try:
            out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        except UnicodeDecodeError as exc:
            raise PbxError(f"Invalid UTF-8 in array {spec.get('name')!r}: {exc}") from exc
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    dt_code = spec.get("dtype")
    if dt_code not in DTYPES:
        raise PbxError(f"Unsupported PBX array dtype {dt_code!r} in {spec.get('name')!r}")
    dt = np.dtype(DTYPES[dt_code])
    expected_bytes = math.prod(shape) * int(dt.itemsize)
    if size != expected_bytes:
        raise PbxError(
            f"Array {spec.get('name')!r} byte size {size} != shape {shape} * {dt.itemsize} ({expected_bytes})"
        )
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid PBX shard header: rows={rows}, nnz={nnz}, width={width}")
    min_bytes = 4 * rows + nnz * (width + 1)
    if min_bytes > len(raw):
        raise PbxError(f"Truncated PBX shard: need >= {min_bytes} bytes, got {len(raw)}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.int64)) != nnz:
        raise PbxError(f"Corrupt PBX shard: row sizes sum {int(sizes.sum(dtype=np.int64))} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    esc_mask = codes == ESCAPE
    n_esc = int(np.count_nonzero(esc_mask))
    rem = b.size - (q + nnz)
    if rem != 4 * n_esc:
        raise PbxError(f"Corrupt PBX shard escape payload: {rem} bytes != 4 * {n_esc}")
    if n_esc > 0:
        values[esc_mask] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    if nnz > 1:
        indptr_chk = np.empty(rows + 1, dtype=np.int64)
        indptr_chk[0] = 0
        np.cumsum(sizes, dtype=np.int64, out=indptr_chk[1:])
        row_starts = np.zeros(nnz, dtype=np.bool_)
        row_starts[indptr_chk[:-1][sizes > 0]] = True
        same_row = ~row_starts[1:]
        if bool(np.any(same_row & (index[1:] <= index[:-1]))):
            raise PbxError("Corrupt PBX shard: non-increasing or duplicate column index within a row")
    return sizes, index, values


def _validate_shard_table(
    t: Any,
    n_major: int,
    n_minor: int,
    data_offset: int,
    file_length: int,
    label: str,
) -> int:
    """Validate shard table geometry, file bounds, & RFC-1951/payload bounds before decoding."""
    if not isinstance(t, dict):
        raise PbxError(f"Malformed {label} table: expected JSON object")
    try:
        starts = t.get("start")
        if not isinstance(starts, list) or len(starts) < 1:
            raise PbxError(f"Malformed {label} starts table")
        n_shards = len(starts) - 1
        if int(starts[0]) != 0 or int(starts[-1]) != n_major:
            raise PbxError(f"Malformed {label} starts endpoints: {starts[0]}..{starts[-1]} != 0..{n_major}")
        if "index_width" not in t or "codec" not in t:
            raise PbxError(f"Malformed {label} table: missing index_width or codec")
        width = int(t["index_width"])
        if width not in (2, 4):
            raise PbxError(f"Invalid {label} index_width {width}")
        codec = int(t["codec"])
        for req_k in ("offset", "size", "raw", "crc", "values"):
            seq = t.get(req_k)
            if not isinstance(seq, list) or len(seq) != n_shards:
                raise PbxError(f"Malformed {label} table field {req_k!r}: expected length {n_shards}")
        total_nnz = 0
        for i in range(n_shards):
            a, b = int(starts[i]), int(starts[i + 1])
            if b < a:
                raise PbxError(f"Non-monotonic {label} {i}: {a}..{b}")
            rows = b - a
            off_i = int(t["offset"][i])
            comp_sz = int(t["size"][i])
            raw_sz = int(t["raw"][i])
            nnz_i = int(t["values"][i])
            _ = int(t["crc"][i])
            if nnz_i < 0:
                raise PbxError(f"Negative nnz in {label} {i}: {nnz_i}")
            if off_i < 0 or comp_sz < 0 or raw_sz < 0:
                raise PbxError(f"Negative field in {label} {i}")
            if data_offset + off_i + comp_sz > file_length:
                raise PbxError(
                    f"{label} {i} exceeds PBX file_length ({data_offset + off_i + comp_sz} > {file_length})"
                )
            _check_compressed_bound(comp_sz, codec, raw_sz)
            max_nnz = rows * n_minor
            if nnz_i > max_nnz:
                raise PbxError(f"Impossible {label} {i} nnz={nnz_i} > rows*n_minor ({max_nnz})")
            min_raw = 4 * rows + nnz_i * (width + 1)
            max_raw = 4 * rows + nnz_i * (width + 5)
            if raw_sz < min_raw or raw_sz > max_raw:
                raise PbxError(
                    f"Impossible {label} {i} raw={raw_sz} for rows={rows}, nnz={nnz_i} (valid [{min_raw}, {max_raw}])"
                )
            total_nnz += nnz_i
        return total_nnz
    except PbxError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise PbxError(f"Malformed {label} table: {exc}") from exc


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")
        self.total_size: int | None = os.fstat(self._fh.fileno()).st_size

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self.total_size: int | None = None

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status is not None and int(status) != 206:
                raise PbxError(
                    f"HTTP server ignored Range request for {self.url!r} (status {status}, expected 206 Partial Content)"
                )
            data = resp.read(length + 1)
            if len(data) > length:
                raise PbxError(
                    f"HTTP Range response for {self.url!r} exceeded requested {length} bytes"
                )
            return data

    def close(self) -> None:
        pass


def _try_panbiota_counts_csr(path: str) -> Any | None:
    """Delegate CSR count reading to ``panbiota_atlas.PbxFile`` when installed."""
    try:
        import panbiota_atlas  # type: ignore[import-not-found]
    except ImportError:
        return None
    pbx_cls = getattr(panbiota_atlas, "PbxFile", None)
    if pbx_cls is None:
        return None
    try:
        with pbx_cls(path) as pf:
            for meth in ("read_counts_csr", "counts_csr", "to_csr"):
                fn = getattr(pf, meth, None)
                if callable(fn):
                    return fn()
            if hasattr(pf, "to_anndata"):
                return pf.to_anndata().X
    except Exception as exc:
        raise PbxError(f"panbiota_atlas failed reading {path!r}: {exc}") from exc
    return None


class PbxReader:
    """Lightweight reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source: _FileSource | _HttpRangeSource = (
            _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        )
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, hdr_len, self.flags, self.n_cells, self.n_genes = (
                int(h[1]),
                int(h[2]),
                int(h[3]),
                int(h[4]),
                int(h[5]),
            )
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if hdr_len != HEADER_LENGTH:
                raise PbxError(f"Invalid PBX header_length {hdr_len} (expected {HEADER_LENGTH})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if self._source.total_size is not None and self._source.total_size < self.file_length:
                raise PbxError(
                    f"Truncated PBX file {s!r}: size {self._source.total_size} < header file_length {self.file_length}"
                )
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise PbxError(f"Corrupt PBX directory JSON: {exc}") from exc
            if not isinstance(self.directory, dict):
                raise PbxError("Corrupt PBX directory: root JSON must be an object")
            raw_meta = self.directory.get("meta", {})
            if raw_meta is None:
                raw_meta = {}
            if not isinstance(raw_meta, dict):
                raise PbxError("Corrupt PBX directory: 'meta' must be a JSON object")
            self.meta: dict[str, Any] = dict(raw_meta)
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            if isinstance(self.meta.get("tools"), dict) and "rheon" in self.meta["tools"]:
                self.meta["tools"] = {k: v for k, v in self.meta["tools"].items() if k != "rheon"}
            raw_blocks = self.directory.get("blocks", [])
            if raw_blocks is None:
                raw_blocks = []
            if not isinstance(raw_blocks, list):
                raise PbxError("Corrupt PBX directory: 'blocks' must be a JSON list")
            self.blocks: dict[str, dict[str, Any]] = {}
            for b in raw_blocks:
                if not isinstance(b, dict) or not isinstance(b.get("name"), str) or not b["name"]:
                    raise PbxError("Corrupt PBX directory: each block entry must be an object with string 'name'")
                bname = b["name"]
                if (
                    bname in HELD_BACK_BLOCKS
                    or bname.startswith(_HELD_BACK_PREFIXES)
                    or str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
                ):
                    continue
                self.blocks[bname] = b
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c is not None:
                if not isinstance(c, dict):
                    raise PbxError("Corrupt PBX directory: 'counts' must be a JSON object")
                if c:
                    raw_dict_b64 = c.get("dictionary")
                    if not isinstance(raw_dict_b64, str):
                        raise PbxError("Corrupt PBX counts: missing base64 string 'dictionary'")
                    try:
                        raw_dict_bytes = base64.b64decode(raw_dict_b64, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise PbxError(f"Corrupt PBX counts dictionary base64: {exc}") from exc
                    if len(raw_dict_bytes) % 4 != 0:
                        raise PbxError(
                            f"Corrupt PBX counts dictionary byte length {len(raw_dict_bytes)} is not a multiple of 4"
                        )
                    d = np.frombuffer(raw_dict_bytes, "<f4")
                    if d.size > 256:
                        raise PbxError(f"PBX dictionary exceeds 256 entries: {d.size}")
                    self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0:
            raise PbxError(f"Invalid PBX read bounds: offset={offset}, size={size}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        try:
            off_b, sz_b, raw_b, codec_b, crc_b = (
                int(b["offset"]),
                int(b["size"]),
                int(b["raw"]),
                int(b["codec"]),
                int(b["crc"]),
            )
            arrays = b["arrays"]
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed PBX block descriptor {name!r}: {exc}") from exc
        if off_b < 0 or sz_b < 0 or self.data_offset + off_b + sz_b > self.file_length:
            raise PbxError(f"PBX block {name!r} exceeds file_length")
        if not isinstance(arrays, list) or not arrays:
            raise PbxError(f"Malformed PBX block {name!r}: 'arrays' must be a non-empty list")
        packed = self._fetch(self.data_offset + off_b, sz_b)
        if (zlib.crc32(packed) & 0xFFFFFFFF) != crc_b:
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, codec_b, raw_b)
        out: dict[str, Any] = {}
        for spec in arrays:
            if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
                raise PbxError(f"Malformed array descriptor in PBX block {name!r}")
            out[spec["name"]] = _decode_array(raw, spec)
        return out

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            vals = list(next(iter(self._read_block("gene/name").values())))
            if len(vals) != self.n_genes:
                raise PbxError(f"gene/name length {len(vals)} != n_genes {self.n_genes}")
            return vals
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            vals = list(next(iter(self._read_block("gene/id").values())))
            if len(vals) != self.n_genes:
                raise PbxError(f"gene/id length {len(vals)} != n_genes {self.n_genes}")
            return vals
        return self.gene_names()

    def gene_detected(self) -> np.ndarray | None:
        if "gene/detected" in self.blocks:
            arr = np.asarray(next(iter(self._read_block("gene/detected").values())), dtype=np.uint32)
            if arr.size != self.n_genes:
                raise PbxError(f"gene/detected length {arr.size} != n_genes {self.n_genes}")
            return arr
        return None

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            vals = list(next(iter(self._read_block("cell/barcode").values())))
            if len(vals) != self.n_cells:
                raise PbxError(f"cell/barcode length {len(vals)} != n_cells {self.n_cells}")
            return vals
        return [f"cell_{i}" for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def provenance(self) -> dict[str, Any] | None:
        if "provenance" not in self.blocks:
            return None
        vals = next(iter(self._read_block("provenance").values()))
        if not vals:
            return None
        try:
            return json.loads(vals[0])
        except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as exc:
            raise PbxError(f"Corrupt PBX provenance JSON: {exc}") from exc

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            return _decode_categories(arr, b["categories"], b["name"])
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(row_start, row_end, indptr, indices, data)`` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        _validate_shard_table(t, self.n_cells, self.n_genes, self.data_offset, self.file_length, "cell-chunk")
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= self.n_genes or int(idx.max()) >= (1 << 31)):
                raise PbxError(f"Out-of-bounds gene index in cell chunk {i}: max={int(idx.max())}, n_genes={self.n_genes}")
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def iter_gene_shards(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(gene_start, gene_end, indptr, cell_indices, data)`` CSC shards over genes."""
        c = self.directory.get("counts")
        if not c or "genes" not in c:
            return
        t = c["genes"]
        _validate_shard_table(t, self.n_genes, self.n_cells, self.data_offset, self.file_length, "gene-shard")
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= self.n_cells or int(idx.max()) >= (1 << 31)):
                raise PbxError(f"Out-of-bounds cell index in gene shard {i}: max={int(idx.max())}, n_cells={self.n_cells}")
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_coo_arrays(
        self, *, force_gene_fallback: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(cell_idx, gene_idx, values)`` without requiring ``scipy``."""
        c = self.directory.get("counts")
        if not c:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
            )

        t_cells = c.get("cells")
        if t_cells is not None and not isinstance(t_cells, dict):
            raise PbxError("Malformed cell-chunk table: expected JSON object")
        cells_codec: int | None = None
        if isinstance(t_cells, dict):
            try:
                cells_codec = int(t_cells["codec"])
            except (KeyError, TypeError, ValueError) as exc:
                raise PbxError(f"Malformed cell-chunk table codec: {exc}") from exc
        can_use_cells = (
            not force_gene_fallback
            and cells_codec is not None
            and (cells_codec != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            _validate_shard_table(t_cells, self.n_cells, self.n_genes, self.data_offset, self.file_length, "cell-chunk")
            c_parts: list[np.ndarray] = []
            g_parts: list[np.ndarray] = []
            v_parts: list[np.ndarray] = []
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                if sub_val.size:
                    counts_per_row = np.diff(sub_ptr)
                    c_parts.append(np.repeat(np.arange(a, b, dtype=np.int32), counts_per_row))
                    g_parts.append(sub_idx)
                    v_parts.append(sub_val)
            if not v_parts:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
            return np.concatenate(c_parts), np.concatenate(g_parts), np.concatenate(v_parts)

        t_genes = c.get("genes")
        if t_genes is None:
            raise PbxError("PBX counts table has neither readable cell chunks nor gene shards")
        _validate_shard_table(t_genes, self.n_genes, self.n_cells, self.data_offset, self.file_length, "gene-shard")
        c_parts = []
        g_parts = []
        v_parts = []
        for a, b, sub_ptr, sub_idx, sub_val in self.iter_gene_shards():
            if sub_val.size:
                counts_per_gene = np.diff(sub_ptr)
                g_parts.append(np.repeat(np.arange(a, b, dtype=np.int32), counts_per_gene))
                c_parts.append(sub_idx)
                v_parts.append(sub_val)
        if not v_parts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        return np.concatenate(c_parts), np.concatenate(g_parts), np.concatenate(v_parts)

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full ``(n_cells, n_genes)`` float32 ``scipy.sparse.csr_matrix``."""
        from scipy import sparse

        if not force_gene_fallback:
            delegated = _try_panbiota_counts_csr(self.path)
            if delegated is not None:
                return sparse.csr_matrix(delegated, dtype=np.float32)

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        if t_cells is not None and not isinstance(t_cells, dict):
            raise PbxError("Malformed cell-chunk table: expected JSON object")
        cells_codec: int | None = None
        if isinstance(t_cells, dict):
            try:
                cells_codec = int(t_cells["codec"])
            except (KeyError, TypeError, ValueError) as exc:
                raise PbxError(f"Malformed cell-chunk table codec: {exc}") from exc
        can_use_cells = (
            not force_gene_fallback
            and cells_codec is not None
            and (cells_codec != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            _validate_shard_table(t_cells, self.n_cells, self.n_genes, self.data_offset, self.file_length, "cell-chunk")
            indptr = np.zeros(self.n_cells + 1, dtype=np.int64)
            idx_parts: list[np.ndarray] = []
            val_parts: list[np.ndarray] = []
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                if sub_val.size:
                    idx_parts.append(sub_idx)
                    val_parts.append(sub_val)
                    pos += int(sub_val.size)
            indices = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int32)
            data = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float32)
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        t_genes = c.get("genes")
        if t_genes is None:
            raise PbxError("PBX counts table has neither readable cell chunks nor gene shards")
        _validate_shard_table(t_genes, self.n_genes, self.n_cells, self.data_offset, self.file_length, "gene-shard")
        g_indptr = np.zeros(self.n_genes + 1, dtype=np.int64)
        idx_parts = []
        val_parts = []
        pos = 0
        for a, b, sub_ptr, sub_idx, sub_val in self.iter_gene_shards():
            g_indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
            if sub_val.size:
                idx_parts.append(sub_idx)
                val_parts.append(sub_val)
                pos += int(sub_val.size)
        g_indices = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int32)
        g_data = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float32)
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        """Return a plain dict ``{X, obs, var, obsm, uns}`` usable without ``anndata`` or ``pandas``."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = _decode_categories(arr, b["categories"], b["name"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        gd = self.gene_detected()
        if gd is not None:
            var["detected"] = gd
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cat = svg["category"]
            if "categories" in b_svg:
                var["svg_category"] = _decode_categories(cat, b_svg["categories"], "gene/svg")
            else:
                var["svg_category"] = cat
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True):
        """Materialize as an ``anndata.AnnData`` matching ``panbiota_atlas.PbxFile.to_anndata()``."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                decoded = _decode_categories(arr, b["categories"], b["name"])
                obs[col] = pd.Categorical(decoded, categories=list(b["categories"]))
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr() if load_counts else None
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame({"gene_name": self.gene_names()}, index=pd.Index(self.gene_ids(), name="gene_id")),
            obsm=obsm,
        )
        gd = self.gene_detected()
        if gd is not None:
            a.var["detected"] = gd
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            cat = svg["category"]
            if "categories" in b_svg:
                decoded_svg = _decode_categories(cat, b_svg["categories"], "gene/svg")
                a.var["svg_category"] = pd.Categorical(decoded_svg, categories=list(b_svg["categories"]))
            else:
                a.var["svg_category"] = pd.Categorical(cat)
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a
