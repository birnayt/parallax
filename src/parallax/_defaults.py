"""Dependency-free CLI and engine defaults (imported before torch/OpenMP initialization)."""

DEFAULT_BLOCK_AA_LIMIT = 250_000_000  # ~250M AA per mmap block (~1.25 GB hot DP store + ~45 MB PQ-60)
DEFAULT_CHUNK_NT = 10_000_000         # ~10 Mbp per streaming query chunk (~66k 150-bp reads, <3 GB peak RAM)
