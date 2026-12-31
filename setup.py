from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pybind11
from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


def _darwin_libomp_prefixes() -> list[Path]:
    """Return existing Homebrew / custom libomp prefixes on macOS."""
    raw: list[str] = []
    for env_key in ("LIBOMP_PREFIX",):
        v = os.environ.get(env_key, "").strip()
        if v:
            raw.append(v)
    hb = os.environ.get("HOMEBREW_PREFIX", "").strip()
    if hb:
        raw.append(str(Path(hb) / "opt" / "libomp"))
    raw.extend(["/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"])
    out: list[Path] = []
    seen: set[str] = set()
    for item in raw:
        p = Path(item)
        key = str(p)
        if key not in seen and (p / "include" / "omp.h").is_file() and (p / "lib").is_dir():
            seen.add(key)
            out.append(p)
    return out


def _compiler_supports_openmp(compiler_bin: str) -> tuple[list[str], list[str]]:
    """Probe whether the active C++ compiler can compile and link OpenMP cleanly."""
    if os.environ.get("CUPELLA_DISABLE_OPENMP", "").strip().lower() in ("1", "true", "yes"):
        return [], []
    code = "#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n"
    candidates: list[tuple[list[str], list[str]]] = [
        (["-fopenmp"], ["-fopenmp"]),
        (["-Xpreprocessor", "-fopenmp"], ["-lomp"]),
    ]
    if sys.platform == "darwin":
        candidates = []
        for pref in _darwin_libomp_prefixes():
            inc = str(pref / "include")
            lib = str(pref / "lib")
            candidates.append(
                (["-Xpreprocessor", "-fopenmp", f"-I{inc}"], [f"-L{lib}", "-lomp", f"-Wl,-rpath,{lib}"])
            )
        candidates.extend([
            (["-Xpreprocessor", "-fopenmp"], ["-lomp"]),
            (["-fopenmp"], ["-fopenmp"]),
        ])
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe_omp.cpp"
        exe = Path(td) / "probe_omp"
        src.write_text(code, encoding="utf-8")
        for cflags, lflags in candidates:
            cmd = [compiler_bin, "-std=c++20", *cflags, str(src), "-o", str(exe), *lflags]
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=15)
                if proc.returncode == 0:
                    return cflags, lflags
            except (OSError, subprocess.SubprocessError):
                continue
    return [], []


class CupellaBuildExt(build_ext):
    def build_extensions(self) -> None:
        cc = os.environ.get("CXX") or (self.compiler.compiler_cxx[0] if self.compiler.compiler_cxx else "c++")
        omp_c, omp_l = _compiler_supports_openmp(cc)
        env_flags = f"{os.environ.get('CFLAGS', '')} {os.environ.get('CXXFLAGS', '')}"
        keep_debug = (
            os.environ.get("CUPELLA_KEEP_DEBUG", "").strip().lower() in ("1", "true", "yes")
            or "-fsanitize=" in env_flags
        )
        for ext in self.extensions:
            if sys.platform == "win32":
                ext.extra_compile_args = ["/std:c++20", "/O2"]
            else:
                strip_c = [] if keep_debug else ["-g0"]
                strip_l: list[str] = []
                if not keep_debug:
                    if sys.platform == "darwin":
                        strip_l = ["-Wl,-x"]
                    else:
                        strip_l = ["-Wl,-s"]
                ext.extra_compile_args = ["-std=c++20", "-O3", *strip_c, "-ffp-contract=off", "-fvisibility=hidden", *omp_c]
                ext.extra_link_args = [*omp_l, *strip_l]
                if sys.platform == "darwin" and not os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip():
                    ext.extra_compile_args.append("-mmacosx-version-min=11.0")
        super().build_extensions()


ext_modules = [
    Extension(
        "cupella._cupella_ext",
        sources=["src/cupella/_core/bindings.cpp"],
        include_dirs=[pybind11.get_include(), "src/cupella/_core"],
        libraries=["z"],
        language="c++",
    )
]

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": CupellaBuildExt},
    include_package_data=True,
)
