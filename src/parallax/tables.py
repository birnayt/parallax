"""Genetic code tables, Foldseek 3Di substitution matrix, BLOSUM62, and 2-strand codon bijection."""

from __future__ import annotations
import numpy as np
from numba import njit

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
STOP_IDX = 20
UNK_IDX = 21

_BASE_MAP = np.full(256, 4, dtype=np.uint8)
for ch, val in [("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3), ("U", 3), ("u", 3)]:
    _BASE_MAP[ord(ch)] = val

_COMP_BASE = np.array([3, 2, 1, 0, 4], dtype=np.uint8)

_GENETIC_CODE_STR = "KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLLEDEDAAAAGGGGVVVV*Y*YSSSS*CWCLFLF"
CODON64_TO_AA = np.full(65, UNK_IDX, dtype=np.uint8)
for idx, aa in enumerate(_GENETIC_CODE_STR):
    CODON64_TO_AA[idx] = STOP_IDX if aa == "*" else AA_TO_IDX[aa]

AA_BG_PROBS = np.array([
    0.0825, 0.0138, 0.0546, 0.0672, 0.0386,
    0.0707, 0.0227, 0.0591, 0.0580, 0.0965,
    0.0241, 0.0406, 0.0474, 0.0393, 0.0553,
    0.0665, 0.0536, 0.0686, 0.0110, 0.0292,
], dtype=np.float32)
AA_BG_PROBS /= AA_BG_PROBS.sum()

# 20x20 3Di structural alphabet log-odds substitution matrix in half-bits
# Source: van Kempen et al., Nature Biotechnology (2024), Foldseek (GPL-3.0; verify licensing compatibility before redistribution)
MAT3DI_HALFBITS = np.array([
    [  6,  -3,   1,   2,   3,  -2,  -2,  -7,  -3,  -3, -10,  -5,  -1,   1,  -4,  -7,  -5,  -6,   0,  -2],
    [ -3,   6,  -2,  -8,  -5,  -4,  -4, -12, -13,   1, -14,   0,   0,   1,  -1,   0,  -8,   1,  -7,  -9],
    [  1,  -2,   4,  -3,   0,   1,   1,  -3,  -5,  -4,  -5,  -2,   1,  -1,  -1,  -4,  -2,  -3,  -2,  -2],
    [  2,  -8,  -3,   9,  -2,  -7,  -4, -12, -10,  -7, -17,  -8,  -6,  -3,  -8, -10, -10, -13,  -6,  -3],
    [  3,  -5,   0,  -2,   7,  -3,  -3,  -5,   1,  -3,  -9,  -5,  -2,   2,  -5,  -8,  -3,  -7,   4,  -4],
    [ -2,  -4,   1,  -7,  -3,   6,   3,   0,  -7,  -7,  -1,  -2,  -2,  -4,   3,  -3,   4,  -6,  -4,  -2],
    [ -2,  -4,   1,  -4,  -3,   3,   6,  -4,  -7,  -6,  -6,   0,  -1,  -3,   1,  -3,  -1,  -5,  -5,   3],
    [ -7, -12,  -3, -12,  -5,   0,  -4,   8,  -5, -11,   7,  -7,  -6,  -6,  -3,  -9,   6, -12,  -5,  -8],
    [ -3, -13,  -5, -10,   1,  -7,  -7,  -5,   9, -11,  -8, -12,  -6,  -5,  -9, -14,  -5, -15,   5,  -8],
    [ -3,   1,  -4,  -7,  -3,  -7,  -6, -11, -11,   6, -16,  -3,  -2,   2,  -4,  -4,  -9,   0,  -8,  -9],
    [-10, -14,  -5, -17,  -9,  -1,  -6,   7,  -8, -16,  10,  -9,  -9, -10,  -5, -10,   3, -16,  -6,  -9],
    [ -5,   0,  -2,  -8,  -5,  -2,   0,  -7, -12,  -3,  -9,   7,   0,  -2,   2,   3,  -4,   0,  -8,  -5],
    [ -1,   0,   1,  -6,  -2,  -2,  -1,  -6,  -6,  -2,  -9,   0,   4,   0,   0,  -2,  -4,   0,  -4,  -5],
    [  1,   1,  -1,  -3,   2,  -4,  -3,  -6,  -5,   2, -10,  -2,   0,   5,  -2,  -4,  -5,  -1,  -2,  -5],
    [ -4,  -1,  -1,  -8,  -5,   3,   1,  -3,  -9,  -4,  -5,   2,   0,  -2,   6,   2,   0,  -1,  -6,  -3],
    [ -7,   0,  -4, -10,  -8,  -3,  -3,  -9, -14,  -4, -10,   3,  -2,  -4,   2,   6,  -6,   0, -11,  -9],
    [ -5,  -8,  -2, -10,  -3,   4,  -1,   6,  -5,  -9,   3,  -4,  -4,  -5,   0,  -6,   8,  -9,  -5,  -5],
    [ -6,   1,  -3, -13,  -7,  -6,  -5, -12, -15,   0, -16,   0,   0,  -1,  -1,   0,  -9,   3, -10, -11],
    [  0,  -7,  -2,  -6,   4,  -4,  -5,  -5,   5,  -8,  -6,  -8,  -4,  -2,  -6, -11,  -5, -10,   8,  -6],
    [ -2,  -9,  -2,  -3,  -4,  -2,   3,  -8,  -8,  -9,  -9,  -5,  -5,  -5,  -3,  -9,  -5, -11,  -6,   9],
], dtype=np.float32)
MAT3DI_NATS = (MAT3DI_HALFBITS * (np.log(2.0) / 2.0)).astype(np.float32)

BLOSUM62_HALFBITS = np.array([
    [ 4, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-2,-1,-1,-1, 1, 0, 0,-3,-2],
    [ 0, 9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2],
    [-2,-3, 6, 2,-3,-1,-1,-3,-1,-4,-3, 1,-1, 0,-2, 0,-1,-3,-4,-3],
    [-1,-4, 2, 5,-3,-2, 0,-3, 1,-3,-2, 0,-1, 2, 0, 0,-1,-2,-3,-2],
    [-2,-2,-3,-3, 6,-3,-1, 0,-3, 0, 0,-3,-4,-3,-3,-2,-2,-1, 1, 3],
    [ 0,-3,-1,-2,-3, 6,-2,-4,-2,-4,-3, 0,-2,-2,-2, 0,-2,-3,-2,-3],
    [-2,-3,-1, 0,-1,-2, 8,-3,-1,-3,-2, 1,-2, 0, 0,-1,-2,-3,-2, 2],
    [-1,-1,-3,-3, 0,-4,-3, 4,-3, 2, 1,-3,-3,-3,-3,-2,-1, 3,-3,-1],
    [-1,-3,-1, 1,-3,-2,-1,-3, 5,-2,-1, 0,-1, 1, 2, 0,-1,-2,-3,-2],
    [-1,-1,-4,-3, 0,-4,-3, 2,-2, 4, 2,-3,-3,-2,-2,-2,-1, 1,-2,-1],
    [-1,-1,-3,-2, 0,-3,-2, 1,-1, 2, 5,-2,-2, 0,-1,-1,-1, 1,-1,-1],
    [-2,-3, 1, 0,-3, 0, 1,-3, 0,-3,-2, 6,-2, 0, 0, 1, 0,-3,-4,-2],
    [-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2, 7,-1,-2,-1,-1,-2,-4,-3],
    [-1,-3, 0, 2,-3,-2, 0,-3, 1,-2, 0, 0,-1, 5, 1, 0,-1,-2,-2,-1],
    [-1,-3,-2, 0,-3,-2, 0,-3, 2,-2,-1, 0,-2, 1, 5,-1,-1,-3,-3,-2],
    [ 1,-1, 0, 0,-2, 0,-1,-2, 0,-2,-1, 1,-1, 0,-1, 4, 1,-2,-3,-2],
    [ 0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1, 0,-1,-1,-1, 1, 5, 0,-2,-2],
    [ 0,-1,-3,-2,-1,-3,-3, 3,-2, 1, 1,-3,-2,-2,-3,-2, 0, 4,-3,-1],
    [-3,-2,-4,-3, 1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11, 2],
    [-2,-2,-3,-2, 3,-3, 2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1, 2, 7],
], dtype=np.float32)
BLOSUM62_NATS = (BLOSUM62_HALFBITS * (np.log(2.0) / 2.0)).astype(np.float32)


@njit(cache=True)
def _dna_bytes_to_2strand_codons_numba(dna_u8: np.ndarray, base_map: np.ndarray, comp_base: np.ndarray, c2aa: np.ndarray):
    n = dna_u8.shape[0]
    if n < 3:
        empty = np.empty(0, dtype=np.uint8)
        return empty, empty, empty, empty
    m = n - 2
    fwd_cod = np.empty(m, dtype=np.uint8)
    fwd_aa = np.empty(m, dtype=np.uint8)
    rev_cod = np.empty(m, dtype=np.uint8)
    rev_aa = np.empty(m, dtype=np.uint8)
    for i in range(m):
        b0 = base_map[dna_u8[i]]; b1 = base_map[dna_u8[i + 1]]; b2 = base_map[dna_u8[i + 2]]
        if b0 < 4 and b1 < 4 and b2 < 4:
            c = (b0 << 4) | (b1 << 2) | b2
            fwd_cod[i] = c; fwd_aa[i] = c2aa[c]
        else:
            fwd_cod[i] = 64; fwd_aa[i] = UNK_IDX

        r0 = comp_base[base_map[dna_u8[n - 1 - i]]]
        r1 = comp_base[base_map[dna_u8[n - 2 - i]]]
        r2 = comp_base[base_map[dna_u8[n - 3 - i]]]
        if r0 < 4 and r1 < 4 and r2 < 4:
            rc = (r0 << 4) | (r1 << 2) | r2
            rev_cod[i] = rc; rev_aa[i] = c2aa[rc]
        else:
            rev_cod[i] = 64; rev_aa[i] = UNK_IDX
    return fwd_cod, fwd_aa, rev_cod, rev_aa


def dna_to_2strand_codons(dna_seq: str):
    """Encode DNA sequence into 2-strand codon-stride-1 arrays (exact bijection with 6 reading frames)."""
    arr = np.frombuffer(dna_seq.encode("ascii"), dtype=np.uint8)
    return _dna_bytes_to_2strand_codons_numba(arr, _BASE_MAP, _COMP_BASE, CODON64_TO_AA)


def protein_to_aa_idx(seq: str) -> np.ndarray:
    """Encode protein string to uint8 array (0..19 standard AA, 21 unknown)."""
    out = np.full(len(seq), UNK_IDX, dtype=np.uint8)
    for i, ch in enumerate(seq.upper()):
        idx = AA_TO_IDX.get(ch)
        if idx is not None:
            out[i] = idx
    return out
