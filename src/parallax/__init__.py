"""PARALLAX: Single-Setting Three-Phase Structural-Evolutionary Sequence Aligner (blastx, blastp, tblastn, tblastx)."""

from .engine import ParallaxIndex, ParallaxModels, index, search, calibrate_alp
from .modes import blastp, tblastn, tblastx

blastx = search
__version__ = "0.6.0"
__all__ = [
    "ParallaxIndex", "ParallaxModels", "index", "search",
    "blastx", "blastp", "tblastn", "tblastx", "calibrate_alp", "__version__",
]
