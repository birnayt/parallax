"""PARALLAX: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment."""

import os
import sys

# On macOS, importing torch loads PyTorch's bundled libomp.dylib; Numba's default OpenMP
# threading layer can then load a second libomp and abort with OMP Error #15 (SIGABRT).
if sys.platform == "darwin":
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

__version__ = "0.10.0"

from .engine import ParallaxIndex, ParallaxModels, index, search, calibrate_alp
from .modes import blastp, tblastn, tblastx

blastx = search

__all__ = [
    "__version__",
    "ParallaxModels",
    "ParallaxIndex",
    "index",
    "search",
    "blastx",
    "blastp",
    "tblastn",
    "tblastx",
    "calibrate_alp",
]
