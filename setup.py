"""Setuptools build script compiling portable C++ native library into parallax/_native/."""

from __future__ import annotations
import os
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class ParallaxBuildExt(build_ext):
    """Compile parallax_fast.cpp as a plain C-ABI shared library (no PyInit_* symbol)."""

    def get_ext_filename(self, fullname: str) -> str:
        norm = fullname.replace("\\", "/").replace(".", "/")
        if norm.endswith("parallax/_native/libparallax_fast"):
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            return os.path.join("parallax", "_native", f"libparallax_fast{suffix}")
        return super().get_ext_filename(fullname)

    def get_ext_fullpath(self, ext_name: str) -> str:
        if ext_name == "parallax._native.libparallax_fast":
            base = self.build_lib
            if self.inplace:
                base = self.get_finalized_command("build_py").get_package_dir("parallax._native")
                suffix = ".dylib" if sys.platform == "darwin" else ".so"
                return os.path.join(base, f"libparallax_fast{suffix}")
            return os.path.join(base, self.get_ext_filename(ext_name))
        return super().get_ext_fullpath(ext_name)

    def get_export_symbols(self, ext):
        if ext.name == "parallax._native.libparallax_fast":
            return []
        return super().get_export_symbols(ext)

    def build_extension(self, ext):
        require_native = (
            os.environ.get("CIBUILDWHEEL") == "1"
            or os.environ.get("PARALLAX_REQUIRE_NATIVE") == "1"
        )
        try:
            super().build_extension(ext)
        except Exception as exc:
            if require_native:
                raise
            print(
                f"[parallax] Warning: native C++ extension build skipped ({exc}); "
                "portable Numba CPU fallback remains active."
            )
            self._skipped_exts = getattr(self, "_skipped_exts", set()) | {ext.name}

    def copy_extensions_to_source(self):
        skipped = getattr(self, "_skipped_exts", set())
        if skipped:
            orig = self.extensions
            self.extensions = [e for e in orig if e.name not in skipped]
            try:
                super().copy_extensions_to_source()
            finally:
                self.extensions = orig
        else:
            super().copy_extensions_to_source()


def _make_extensions() -> list[Extension]:
    if sys.platform == "win32":
        return []
    if sys.platform == "darwin":
        # Portable Apple Silicon / Intel build without hard libomp dependency
        # (avoids PyTorch/Numba libomp.dylib conflicts; optional `parallax build-native` adds libomp).
        compile_args = ["-O3", "-fPIC", "-std=c++17"]
        link_args: list[str] = []
    else:
        # Portable Linux x86_64 / aarch64 OpenMP build (no -march=native; auditwheel bundles libgomp).
        compile_args = ["-O3", "-fPIC", "-fopenmp", "-std=c++17"]
        link_args = ["-fopenmp"]
    return [
        Extension(
            name="parallax._native.libparallax_fast",
            sources=["src/parallax/csrc/parallax_fast.cpp"],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]


setup(
    ext_modules=_make_extensions(),
    cmdclass={"build_ext": ParallaxBuildExt},
)
