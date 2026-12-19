"""Shared ABI-checked native library loader for PARALLAX.

Search order for the CPU C++ library (ABI v10):
  1. User-compiled `parallax build-native` binary in `parallax/` (enables local AVX-512 / custom OpenMP).
  2. Precompiled portable binary bundled in the wheel at `parallax/_native/`.
Stale binaries from older releases (mismatched `parallax_native_abi_version`) are safely skipped.
"""

from __future__ import annotations
import ctypes
import sys
from pathlib import Path

NATIVE_ABI_VERSION = 10
_PKG_DIR = Path(__file__).parent
_CACHED_CPU_LIB: ctypes.CDLL | None = None
_CACHED_CPU_PATH: Path | None = None
_CPU_TRIED = False


def check_native_abi(lib: ctypes.CDLL, expected: int = NATIVE_ABI_VERSION) -> bool:
    fn = getattr(lib, "parallax_native_abi_version", None)
    if fn is None:
        return False
    fn.restype = ctypes.c_int32
    return int(fn()) == expected


def candidate_cpu_lib_paths() -> list[Path]:
    names = ("libparallax_fast.dylib", "libparallax_fast.so") if sys.platform == "darwin" else ("libparallax_fast.so",)
    paths: list[Path] = []
    # 1. User-compiled build-native library next to parallax/*.py
    for nm in names:
        paths.append(_PKG_DIR / nm)
    # 2. Precompiled portable library bundled inside the wheel at parallax/_native/
    native_dir = _PKG_DIR / "_native"
    for nm in names:
        paths.append(native_dir / nm)
    if native_dir.is_dir():
        for ext in (".dylib", ".so") if sys.platform == "darwin" else (".so",):
            for p in sorted(native_dir.glob(f"libparallax_fast*{ext}")):
                if p not in paths:
                    paths.append(p)
    return paths


def load_native_cpu_lib() -> ctypes.CDLL | None:
    global _CACHED_CPU_LIB, _CACHED_CPU_PATH, _CPU_TRIED
    if _CPU_TRIED:
        return _CACHED_CPU_LIB
    _CPU_TRIED = True
    for p in candidate_cpu_lib_paths():
        if not p.exists():
            continue
        try:
            cand = ctypes.CDLL(str(p))
            if check_native_abi(cand) and hasattr(cand, "fsw3_dual_int16_avx512") and hasattr(cand, "prefilter_unified_cpp") and hasattr(cand, "solve_joint_product_mgf_ya_cpp") and hasattr(cand, "fsw3_dual_fp32_scalar_cpp") and hasattr(cand, "build_block_seed_csr_cpp"):
                _CACHED_CPU_LIB = cand
                _CACHED_CPU_PATH = p
                return cand
        except OSError:
            continue
    return None


def loaded_cpu_lib_path() -> Path | None:
    load_native_cpu_lib()
    return _CACHED_CPU_PATH
