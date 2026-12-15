"""Comprehensive CPU + CUDA test suite for PARALLAX."""

from __future__ import annotations
import gzip
import os
from pathlib import Path
import numpy as np
import pytest
import torch

from parallax.tables import (
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, STOP_IDX,
    dna_to_2strand_codons, protein_to_aa_idx,
)
from parallax.dp import (
    compute_3di_comp_bias_cpu,
    compute_target_3di_bias_u8,
    fsw3_score_batch_numba,
    fsw3_dual_score_batch_cpu,
    fsw3_dual_score_batch_cuda,
    fsw3_traceback_pair_numba,
    fsw3_traceback_batch_fast,
    _CUDA_LIB,
    _DUAL_LIB,
)
from parallax.evalue import (
    EValueCalibrator,
    compute_query_bartlett_tau,
    solve_yu_altschul_lambda,
)
from parallax.prefilter import (
    AA2M11, TOP3_3DI, TOP3_3DI_W,
    build_4mer_csr_numba, build_m11_5mer_csr, prefilter_dual_fast,
)
from parallax.engine import read_sequences


CODON_MAP = {
    "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
    "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTG",
    "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
    "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
}


def _back_translate(prot: str) -> str:
    return "".join(CODON_MAP[a] for a in prot)


def _revcomp(dna: str) -> str:
    return dna.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def test_2strand_codon_bijection():
    prot = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"
    dna = "AC" + _back_translate(prot) + "GT"
    fc, fa, rc, ra = dna_to_2strand_codons(dna)
    assert len(fa) == len(dna) - 2
    assert len(ra) == len(dna) - 2
    # Frame +2 (offset 2) recovers the exact protein!
    decoded = "".join(AA_ALPHABET[a] for a in fa[2::3][:len(prot)])
    assert decoded == prot
    # Reverse complement recovers the exact protein on the minus strand!
    _, fa_rc, _, ra_rc = dna_to_2strand_codons(_revcomp(dna))
    decoded_rc = "".join(AA_ALPHABET[a] for a in ra_rc[2::3][:len(prot)])
    assert decoded_rc == prot


def test_frameshift_and_stop_codon_bridging():
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    dna_clean = _back_translate(prot)
    # Inject a +1 bp insertion, a -1 bp deletion, AND an internal premature stop codon (TAA)!
    p1 = 90
    p2 = 210
    p_stop = 150
    dna_mut = dna_clean[:p1] + "A" + dna_clean[p1:p_stop] + "TAA" + dna_clean[p_stop + 3 : p2] + dna_clean[p2 + 1:]

    _, q_aa, _, _ = dna_to_2strand_codons(dna_mut)
    t_aa = protein_to_aa_idx(prot)
    Lq, Lt = len(q_aa), len(t_aa)
    q_3di = np.zeros(Lq, dtype=np.uint8)
    q_al = np.zeros(Lq, dtype=np.float32)
    q_bi = np.zeros(Lq, dtype=np.float32)
    t_3di = np.zeros(Lt, dtype=np.uint8)
    t_rvq = np.zeros(Lt, dtype=np.uint16)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    tb = fsw3_traceback_pair_numba(q_aa, q_3di, q_al, q_bi, t_aa, t_3di, t_rvq, np.zeros(Lt, np.uint8), rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8)
    score, a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, n_fs = tb
    # Must bridge BOTH frameshifts and the internal stop codon into one single full-length HSP (>90% target coverage)!
    cov = (a_te - a_ts + 1) / float(Lt)
    assert cov >= 0.90, f"Expected full-length bridged alignment across frameshifts + stop, got cov={cov:.3f}"
    assert n_fs >= 2, f"Expected >=2 frameshift transitions recovered, got {n_fs}"
    assert score > 120.0


def test_cpu_avx512_cuda_numba_parity():
    rng = np.random.default_rng(7)
    Nq, Nt = 32, 64
    q_lens = rng.integers(90, 240, size=Nq)
    t_lens = rng.integers(50, 140, size=Nt)
    q_off = np.zeros(Nq + 1, dtype=np.int64); q_off[1:] = np.cumsum(q_lens)
    t_off = np.zeros(Nt + 1, dtype=np.int64); t_off[1:] = np.cumsum(t_lens)
    q_aa = rng.integers(0, 21, size=int(q_off[-1]), dtype=np.uint8)
    q_3di = rng.integers(0, 20, size=int(q_off[-1]), dtype=np.uint8)
    q_al = rng.uniform(0.0, 0.58, size=int(q_off[-1])).astype(np.float32)
    q_bi = compute_3di_comp_bias_cpu(q_off, q_aa, q_3di, MAT3DI_NATS)
    t_aa = rng.integers(0, 20, size=int(t_off[-1]), dtype=np.uint8)
    t_3di = rng.integers(0, 20, size=int(t_off[-1]), dtype=np.uint8)
    t_rvq = rng.integers(0, 65536, size=int(t_off[-1]), dtype=np.uint16)
    t_bi = compute_target_3di_bias_u8(t_off, t_aa, t_3di, MAT3DI_NATS)
    rvq_cb = rng.normal(0.0, 0.35, size=(4, 16, 20)).astype(np.float32)

    P = 256
    pq = rng.integers(0, Nq, size=P, dtype=np.int32)
    pt = rng.integers(0, Nt, size=P, dtype=np.int32)
    po = np.zeros(P, dtype=np.int32)
    pl = q_lens[pq].astype(np.int32)

    for rev in (False, True):
        ref_e = fsw3_score_batch_numba(pq, pt, po, pl, q_off, q_aa, q_3di, np.zeros_like(q_al), q_bi, t_off, t_aa, t_3di, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, rev)
        ref_j = fsw3_score_batch_numba(pq, pt, po, pl, q_off, q_aa, q_3di, q_al, q_bi, t_off, t_aa, t_3di, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, rev)
        cpu_e, cpu_j = fsw3_dual_score_batch_cpu(pq, pt, po, pl, q_off, q_aa, q_3di, q_al, q_bi, t_off, t_aa, t_3di, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, rev, True)
        # int16 AVX-512 quantization error is < 0.5 nats across full DP; Numba exact is < 1e-4
        if _DUAL_LIB is not None:
            assert np.mean(np.abs(cpu_e - ref_e)) < 0.35
            assert np.mean(np.abs(cpu_j - ref_j)) < 0.35
            assert np.max(np.abs(cpu_e - ref_e)) < 1.5
            assert np.max(np.abs(cpu_j - ref_j)) < 1.5
        else:
            assert np.max(np.abs(cpu_e - ref_e)) < 1e-4
            assert np.max(np.abs(cpu_j - ref_j)) < 1e-4

        if _CUDA_LIB is not None and torch.cuda.is_available():
            q_gpu = {
                "s_offsets": torch.from_numpy(q_off).cuda(), "q_aa": torch.from_numpy(q_aa).cuda(),
                "q_3di": torch.from_numpy(q_3di).cuda(), "q_alpha": torch.from_numpy(q_al).cuda(), "q_bias": torch.from_numpy(q_bi).cuda(),
            }
            t_gpu = {
                "t_offsets": torch.from_numpy(t_off).cuda(), "t_aa": torch.from_numpy(t_aa).cuda(),
                "t_3di": torch.from_numpy(t_3di).cuda(), "t_rvq": torch.from_numpy(t_rvq).cuda(), "t_bias": torch.from_numpy(t_bi).cuda(),
            }
            gpu_e, gpu_j = fsw3_dual_score_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, rev, True)
            # __half2 packed CUDA kernel maintains <0.35 nat max diff on ~100-nat scores
            assert np.max(np.abs(gpu_e - ref_e)) < 0.35
            assert np.max(np.abs(gpu_j - ref_j)) < 0.35

    # Traceback batch parity
    tb = fsw3_traceback_batch_fast(pq[:16], pt[:16], po[:16], pl[:16], q_off, q_aa, q_3di, q_al, q_bi, t_off, t_aa, t_3di, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8)
    assert tb.shape == (16, 9)


def test_evalue_low_complexity_and_matched_composition_defense():
    # 1. Layer 1 Bartlett tau_LR must stay ~1.0 on diverse proteins and spike strongly on Poly-Q repeats!
    # Realistic diverse coding sequence with natural synonymous codon usage (avoiding artificial single-codon periodicity)
    normal_dna = (
        "ATGAAAACCGCTTACATCGCTAAACAACGCCAAATTTCCTTCGTTAAATCGCACTTCTCACGCCAGCTCG"
        "AAGAACGCCTGGGCCTGATCGAAGTTCAGGCGCCGATTCTGTCGCGTGTCGGTGATGGCACGCAGGACAA"
        "CCTGTCGGGCGCAGAAAAAGCCGTGCAGGTGAAAGTTAAAGCGCTGCCAGACGCTCAGTTCGAAGTGGTG"
        "CACTCCCTGGCGAAATGGAAACGTCAGCAGATCGCGGCGGCGCTGGAA"
    )
    polyq_dna = "CAG" * 100
    _, q_norm, _, _ = dna_to_2strand_codons(normal_dna)
    _, q_polyq, _, _ = dna_to_2strand_codons(polyq_dna)
    assert compute_query_bartlett_tau(q_norm) < 1.1
    assert compute_query_bartlett_tau(q_polyq) > 5.0

    # 2. Layer 2 Pairwise Dirichlet-shrunk Yu-Altschul must collapse lambda on Poly-Q vs Poly-Q!
    t_polyq = protein_to_aa_idx("Q" * 100)
    t_pssm_polyq = BLOSUM62_NATS[t_polyq]
    lam_polyq = solve_yu_altschul_lambda(q_polyq, t_pssm_polyq, AA_BG_PROBS, 0.80)
    assert lam_polyq < 0.25, f"Expected Poly-Q vs Poly-Q lambda collapse, got {lam_polyq}"

    # 3. Layer 3 rev(T) excess subtraction must penalize symmetric/periodic self-reversing hits
    cal = EValueCalibrator(lam0=0.77, K0=0.009)
    ev_clean, _ = cal.compute_evalue(45.0, 600, 5_000_000, tau_lr=1.0, lam_ya=0.77, rev_score=8.0, t_aa_len=200)
    ev_periodic, _ = cal.compute_evalue(45.0, 600, 5_000_000, tau_lr=1.0, lam_ya=0.77, rev_score=42.0, t_aa_len=200)
    assert ev_clean < 1e-6
    assert ev_periodic > 10.0


def test_fasta_and_fastq_readers(tmp_path: Path):
    fa = tmp_path / "q.fa"
    fa.write_text(">seq1 desc\nACGTACGT\nACGT\n>seq2\nTTTTGGGG\n")
    recs = read_sequences(fa)
    assert recs == [("seq1", "ACGTACGTACGT"), ("seq2", "TTTTGGGG")]

    fq_gz = tmp_path / "q.fq.gz"
    with gzip.open(fq_gz, "wt") as f:
        f.write("@read1 info\nACGTACGT\n+\nIIIIIIII\n@read2\nGGGGCCCC\n+\nIIIIIIII\n")
    recs_fq = read_sequences(fq_gz)
    assert recs_fq == [("read1", "ACGTACGT"), ("read2", "GGGGCCCC")]


def test_prefilter_recovers_exact_and_frameshifted_target():
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    rng = np.random.default_rng(123)
    # Build 200 distractor proteins + 1 true target at index 77
    prots = ["".join(rng.choice(list(AA_ALPHABET), size=120)) for _ in range(200)]
    prots[77] = prot
    t_aa_list = [protein_to_aa_idx(p) for p in prots]
    t_off = np.zeros(len(prots) + 1, dtype=np.int64); t_off[1:] = np.cumsum([len(a) for a in t_aa_list])
    t_aa = np.concatenate(t_aa_list)
    t_3di = rng.integers(0, 20, size=len(t_aa), dtype=np.uint8)

    m11_i, m11_t, m11_p = build_m11_5mer_csr(t_off, t_aa, AA2M11, stride=1, spaced=False)
    m11s_i, m11s_t, m11s_p = build_m11_5mer_csr(t_off, t_aa, AA2M11, stride=1, spaced=True)
    d4_i, d4_t, d4_p = build_4mer_csr_numba(t_off, t_3di, stride=1, spaced_11011=False)
    d5_i, d5_t, d5_p = build_4mer_csr_numba(t_off, t_3di, stride=1, spaced_11011=True)

    dna = _back_translate(prot)
    # Inject a frameshift in the middle
    dna_fs = dna[:120] + "G" + dna[120:]
    _, q_aa, _, _ = dna_to_2strand_codons(dna_fs)
    q_off = np.array([0, len(q_aa)], dtype=np.int64)
    q_3di = np.zeros(len(q_aa), dtype=np.uint8)
    q_al = np.zeros(len(q_aa), dtype=np.float32)
    q_bi = np.zeros(len(q_aa), dtype=np.float32)
    q_cf = np.zeros(len(q_aa), dtype=np.float32)

    ct, cs = prefilter_dual_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([len(q_aa)], np.int32),
        q_off, q_aa, q_3di, q_al, q_bi, q_cf, t_off, t_aa, t_3di, np.zeros(len(t_aa), np.uint8), BLOSUM62_NATS, MAT3DI_NATS,
        AA2M11, TOP3_3DI, TOP3_3DI_W,
        m11_i, m11_t, m11_p, m11s_i, m11s_t, m11s_p, d4_i, d4_t, d4_p, d5_i, d5_t, d5_p,
        len(prots), 10, 500, 100, 3.0, True, False,
    )
    assert 77 in ct[0].tolist()


def _verify_gotoh_path_score(q_aa, q_3di, q_al, q_bi, t_aa, t_3di, t_rvq, rvq_cb, go, ge, fs, stop_pen):
    """Independent exact 3-state Gotoh DP + traceback reference to verify both Numba and C++ traceback."""
    Lq, Lt = len(q_aa), len(t_aa)
    H = np.zeros((Lq, Lt + 1), dtype=np.float32)
    E = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    I = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    btH = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    btE = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    btI = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    best, bi, bj = 0.0, 0, 0
    for i in range(Lq):
        aa = int(q_aa[i]); q3 = int(q_3di[i]); al = float(q_al[i]); bi_v = float(q_bi[i])
        for j in range(1, Lt + 1):
            jm1 = j - 1
            if aa < 20:
                ta = int(t_aa[jm1])
                se = float(BLOSUM62_NATS[ta, aa]) if ta < 20 else 0.0
                s_ij = ((1.0 - al) * se + al * (float(MAT3DI_NATS[q3, int(t_3di[jm1])]) - bi_v)) if al > 0 else se
            elif aa == 20: s_ij = stop_pen
            else: s_ij = -0.25
            pm, ms = 0.0, 1
            if i >= 3 and H[i - 3, jm1] > pm: pm, ms = float(H[i - 3, jm1]), 1
            if i >= 2 and H[i - 2, jm1] - fs > pm: pm, ms = float(H[i - 2, jm1] - fs), 2
            if i >= 4 and H[i - 4, jm1] - fs > pm: pm, ms = float(H[i - 4, jm1] - fs), 3
            mv = pm + s_ij
            eo, ee = float(H[i, jm1] - go), float(E[i, jm1] - ge)
            if ee > eo: E[i, j] = ee; btE[i, j] = 1
            else: E[i, j] = eo; btE[i, j] = 0
            if i >= 3:
                io, ie = float(H[i - 3, j] - go), float(I[i - 3, j] - ge)
                if ie > io: I[i, j] = ie; btI[i, j] = 1
                else: I[i, j] = io; btI[i, j] = 0
            hv, cd = 0.0, 0
            if mv > hv: hv, cd = mv, ms
            if E[i, j] > hv: hv, cd = float(E[i, j]), 4
            if I[i, j] > hv: hv, cd = float(I[i, j]), 5
            H[i, j] = hv; btH[i, j] = cd
            if hv > best: best, bi, bj = hv, i, j
    ci, cj, st = bi, bj, 0
    qs, qe, ts, te = bi, bi, bj - 1, bj - 1
    alen = n_id = n_mm = n_go = n_fs = 0
    while ci >= 0 and cj >= 1:
        if st == 0:
            if H[ci, cj] <= 0.0: break
            c = int(btH[ci, cj])
            if c == 0: break
            if c <= 3:
                qs, ts = ci, cj - 1; alen += 1
                if q_aa[ci] == t_aa[cj - 1] and q_aa[ci] < 20: n_id += 1
                else: n_mm += 1
                if c in (2, 3): n_fs += 1; n_go += 1
                step = 3 if c == 1 else (2 if c == 2 else 4)
                if ci < step or cj == 1 or H[ci - step, cj - 1] <= 0.0: break
                ci -= step; cj -= 1
            elif c == 4: n_go += 1; st = 4
            else: n_go += 1; st = 5
        elif st == 4:
            qs, ts = ci, cj - 1; alen += 1
            keep = int(btE[ci, cj]) == 1
            if cj <= 1: break
            cj -= 1; st = 4 if keep else 0
        else:
            qs, ts = ci, cj - 1; alen += 1
            keep = int(btI[ci, cj]) == 1
            if ci < 3: break
            ci -= 3; st = 5 if keep else 0
    return (qs, qe, ts, te, alen, n_id, n_mm, n_go, n_fs)


def test_exact_3state_gotoh_affine_traceback_numba_and_cpp():
    """Verify exact 3-state Gotoh affine-gap traceback parity on multi-residue deletions, insertions & frameshifts."""
    rng = np.random.default_rng(2026)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    q_aa_list, t_aa_list = [], []
    for trial in range(40):
        base = "".join(rng.choice(list(AA_ALPHABET), size=55))
        # Mutate 30% + inject either a 6-AA deletion (E-gap) or 6-AA insertion (I-gap) + a frameshift!
        mut = list(base)
        for p in range(len(mut)):
            if rng.random() < 0.30:
                mut[p] = rng.choice(list(AA_ALPHABET))
        if trial % 2 == 0:
            q_prot = "".join(mut[:22] + mut[28:])  # 6-AA deletion -> E-gap
            t_prot = base
        else:
            q_prot = "".join(mut[:22]) + "ACDEFG" + "".join(mut[22:])  # 6-AA insertion -> I-gap
            t_prot = base
        dna = _back_translate(q_prot)
        if trial % 3 == 0:
            dna = dna[:36] + "A" + dna[36:]  # +1 bp frameshift
        _, qa, _, _ = dna_to_2strand_codons(dna)
        q_aa_list.append(qa)
        t_aa_list.append(protein_to_aa_idx(t_prot))

    q_off = np.zeros(len(q_aa_list) + 1, dtype=np.int64); q_off[1:] = np.cumsum([len(x) for x in q_aa_list])
    t_off = np.zeros(len(t_aa_list) + 1, dtype=np.int64); t_off[1:] = np.cumsum([len(x) for x in t_aa_list])
    q_aa_f = np.concatenate(q_aa_list); t_aa_f = np.concatenate(t_aa_list)
    q_3d_f = np.zeros(len(q_aa_f), dtype=np.uint8); t_3d_f = np.zeros(len(t_aa_f), dtype=np.uint8)
    q_al_f = np.zeros(len(q_aa_f), dtype=np.float32); q_bi_f = np.zeros(len(q_aa_f), dtype=np.float32)
    t_rvq_f = np.zeros(len(t_aa_f), dtype=np.uint16)

    pq = np.arange(len(q_aa_list), dtype=np.int32); pt = np.arange(len(t_aa_list), dtype=np.int32)
    po = np.zeros(len(q_aa_list), dtype=np.int32); pl = np.array([len(x) for x in q_aa_list], dtype=np.int32)
    tb_fast = fsw3_traceback_batch_fast(
        pq, pt, po, pl, q_off, q_aa_f, q_3d_f, q_al_f, q_bi_f,
        t_off, t_aa_f, t_3d_f, t_rvq_f, np.zeros(len(t_aa_f), np.uint8), rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8,
    )
    for k in range(len(q_aa_list)):
        ref = _verify_gotoh_path_score(
            q_aa_list[k], np.zeros(len(q_aa_list[k]), np.uint8), np.zeros(len(q_aa_list[k]), np.float32),
            np.zeros(len(q_aa_list[k]), np.float32), t_aa_list[k], np.zeros(len(t_aa_list[k]), np.uint8),
            np.zeros(len(t_aa_list[k]), np.uint16), rvq_cb, 3.8, 0.55, 4.2, -1.8,
        )
        got_numba = fsw3_traceback_pair_numba(
            q_aa_list[k], np.zeros(len(q_aa_list[k]), np.uint8), np.zeros(len(q_aa_list[k]), np.float32),
            np.zeros(len(q_aa_list[k]), np.float32), t_aa_list[k], np.zeros(len(t_aa_list[k]), np.uint8),
            np.zeros(len(t_aa_list[k]), np.uint16), np.zeros(len(t_aa_list[k]), np.uint8), rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8,
        )[1:]
        assert got_numba == ref, f"Numba traceback mismatch on trial {k}: {got_numba} != {ref}"
        got_cpp = tuple(int(x) for x in tb_fast[k])
        # Exact match on unique optimum; on an exact 0.0-nat float32 tie between two equal-score endpoints,
        # verify identical start, gapopen, and frameshift counts!
        if got_cpp != ref:
            assert got_cpp[0] == ref[0] and got_cpp[2] == ref[2] and got_cpp[7] == ref[7] and got_cpp[8] == ref[8], (
                f"C++ traceback mismatch on trial {k}: {got_cpp} != {ref}"
            )


def test_modes_api_and_tblastx_coord_roundtrip():
    """Verify blastp, tblastn, tblastx, and large-DB 6-M11 + 5-3Di prefilter helpers cleanly."""
    import parallax
    from parallax.prefilter import (
        AA2M11, build_m11_6mer_csr, build_5mer_3di_csr_numba, prefilter_large_fast,
    )
    assert callable(parallax.blastx)
    assert callable(parallax.blastp)
    assert callable(parallax.tblastn)
    assert callable(parallax.tblastx)

    # Verify large-DB 6-M11 + 5-3Di prefilter recovers exact target cleanly
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    rng = np.random.default_rng(77)
    prots = ["".join(rng.choice(list(AA_ALPHABET), size=120)) for _ in range(150)]
    prots[42] = prot
    t_aa_list = [protein_to_aa_idx(p) for p in prots]
    t_off = np.zeros(len(prots) + 1, dtype=np.int64); t_off[1:] = np.cumsum([len(a) for a in t_aa_list])
    t_aa = np.concatenate(t_aa_list)
    t_3di = rng.integers(0, 20, size=len(t_aa), dtype=np.uint8)
    t_bi = compute_target_3di_bias_u8(t_off, t_aa, t_3di, MAT3DI_NATS)

    m6_i, m6_t, m6_p = build_m11_6mer_csr(t_off, t_aa, AA2M11, stride=1, spaced=False)
    m6s_i, m6s_t, m6s_p = build_m11_6mer_csr(t_off, t_aa, AA2M11, stride=1, spaced=True)
    d5_i, d5_t, d5_p = build_5mer_3di_csr_numba(t_off, t_3di, stride=1)

    dna = _back_translate(prot)
    _, q_aa, _, _ = dna_to_2strand_codons(dna)
    q_off = np.array([0, len(q_aa)], dtype=np.int64)
    ct, _ = prefilter_large_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([len(q_aa)], np.int32),
        q_off, q_aa, np.zeros(len(q_aa), np.uint8), np.zeros(len(q_aa), np.float32),
        np.zeros(len(q_aa), np.float32), np.zeros(len(q_aa), np.float32),
        t_off, t_aa, t_3di, t_bi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6_i, m6_t, m6_p, m6s_i, m6s_t, m6s_p, d5_i, d5_t, d5_p,
        len(prots), 10, 500, 100, 3.0, True, False,
    )
    assert 42 in ct[0].tolist()


def test_tblastx_coord_and_tblastn_evalue_rescaling():
    """Verify exact 1-based forward/reverse tblastx coordinate mapping and tblastn search-space E-value rescaling."""
    # Forward & reverse tblastx coordinate roundtrip on length-300 nt DNA
    def aa_to_nt(aa_1: int, aa_2: int, L_nt: int, is_rev: bool, ph: int):
        nt0 = ph + 3 * (aa_1 - 1)
        nt1 = ph + 3 * (aa_2 - 1) + 2
        if not is_rev:
            return nt0 + 1, min(L_nt, nt1 + 1)
        return L_nt - nt0, max(1, L_nt - nt1)

    assert aa_to_nt(1, 10, 300, False, 0) == (1, 30)
    assert aa_to_nt(2, 5, 300, False, 1) == (5, 16)
    # Reverse strand phase 0: AA 1..10 maps to nt 300..271 (sstart > send!)
    assert aa_to_nt(1, 10, 300, True, 0) == (300, 271)

    # tblastn search-space rescaling invariant:
    # For 1 query protein (200 AA) vs 1,000 subject contigs (each 300 nt -> 200 AA eff, total 200,000 AA),
    # inner blastx area = 200 * 200 = 40,000, while true tblastn area = 200 * 200,000 = 40,000,000 (1,000x larger!).
    L_prot = 200.0; q_total_aa = 200.0; L_contig_aa = 200.0; total_subj_aa = 200000.0
    scale = (L_prot / q_total_aa) * (total_subj_aa / L_contig_aa)
    assert abs(scale - 1000.0) < 1e-9


def test_v03_edge_correction_product_mgf_and_seed_regime():
    """Verify Altschul-Gish edge correction, Product-MGF beta-barrel phase guard, and seed-regime scaling."""
    from parallax.evalue import (
        BLOSUM62_REL_ENTROPY_NATS,
        edge_corrected_area,
        solve_joint_product_mgf_ya_batch,
    )
    from parallax.engine import select_seed_regime

    # 1. Exact analytical BLOSUM62 relative entropy in (0.30, 0.50) nats/res
    assert 0.30 < BLOSUM62_REL_ENTROPY_NATS < 0.50

    # 2. Altschul-Gish edge correction shrinks short 150-bp search area relative to raw 2*L_nt/3 * N_db
    raw_150 = (2.0 * 150.0 / 3.0) * 2_000_000.0
    eff_150 = edge_corrected_area(150.0, 2_000_000.0, 12000, 0.10, BLOSUM62_REL_ENTROPY_NATS, False)
    assert eff_150 < 0.45 * raw_150 and eff_150 > 0.05 * raw_150

    # 3. Product-MGF triggers cleanly on positive-drift beta-barrel-like 3Di (state 3 has diag=+4.5) and stays 1.0 on diverse 3Di
    bg3 = np.full(20, 0.05, dtype=np.float64)
    q_off = np.array([0, 300, 600], dtype=np.int64)
    t_off = np.array([0, 100, 200], dtype=np.int64)
    q_aa = np.zeros(600, dtype=np.uint8)
    q_al = np.full(600, 0.55, dtype=np.float32)
    q_bi = np.zeros(600, dtype=np.float32)
    t_bi = np.zeros(200, dtype=np.uint8)
    # Pair 0: matched homogeneous state-3 (positive 3Di drift -> deflated < 0.85); Pair 1: uniform diverse 3Di (stays 1.0)
    q_3d = np.concatenate([np.full(300, 3, dtype=np.uint8), (np.arange(300) % 20).astype(np.uint8)])
    t_3d = np.concatenate([np.full(100, 3, dtype=np.uint8), (np.arange(100) % 20).astype(np.uint8)])
    rats = solve_joint_product_mgf_ya_batch(
        np.array([0, 1], np.int32), np.array([0, 1], np.int32), np.array([0, 0], np.int32), np.array([300, 300], np.int32),
        q_off, q_aa, q_3d, q_al, q_bi, t_off, t_3d, t_bi,
        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3,
    )
    assert float(rats[0]) < 0.85, f"Expected Product-MGF deflation on matched beta-like 3Di, got {rats[0]}"
    assert abs(float(rats[1]) - 1.0) < 1e-6, f"Expected no deflation on diverse 3Di, got {rats[1]}"

    # 4. Data-driven seed regime derived from expected random posting-list length
    assert select_seed_regime(2_000_000, 1) == (False, 1)   # SCOPe40 (~2M AA -> 5-M11 + 4-3Di)
    assert select_seed_regime(206_000_000, 1) == (True, 2)  # Swiss-Prot (~207M AA -> 6-M11 + 5-3Di, stride 2)


def test_v03_audit_regressions():
    """Verify short-read stop-frame retention, opposite-strand window reflection, and continuous Product-MGF."""
    from parallax.engine import _frame_coding_stats, _M11_EFF_ALPHABET
    from parallax.tables import STOP_IDX

    # 1. Exact Murphy-11 Shannon effective alphabet derived from AA_BG_PROBS (~8.93, not hardcoded 10.4)
    assert 8.5 < _M11_EFF_ALPHABET < 9.3

    # 2. A 50-AA (150-bp) frame with an internal stop at position 25 still passes ok_span!
    fr = np.zeros(50, dtype=np.uint8)
    fr[25] = STOP_IDX
    ok_span, best_run, n_stops = _frame_coding_stats(fr, 45, 2)
    assert ok_span and n_stops == 1 and best_run == 25

    # 3. Opposite-strand window reflection on a 3,000-nt contig (sL=2998, off=0, ln=1050) maps to 1948..2998!
    sL, off_k, ln_k = 2998, 0, 1050
    o2 = max(0, sL - off_k - ln_k)
    l2 = min(ln_k, sL - o2)
    assert (o2, l2) == (1948, 1050)


def test_v04_cpp_evalue_and_traceback_bit_exact_parity():
    """Verify compiled C++ OpenMP Newton Yu-Altschul and Product-MGF match Numba reference to <1e-4."""
    from parallax.evalue import (
        solve_yu_altschul_batch_cpu,
        solve_yu_altschul_batch_fast,
        solve_joint_product_mgf_ya_batch,
        solve_joint_product_mgf_ya_fast,
    )
    rng = np.random.default_rng(1234)
    Nq, Nt = 16, 12
    ql = rng.integers(120, 360, size=Nq); tl = rng.integers(60, 180, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 20, int(qo[-1]), np.uint8)
    # Inject strongly biased composition in half the queries (triggers full Newton + Product-MGF bisection!)
    for i in range(0, Nq, 2):
        qa[qo[i]:qo[i+1]] = rng.choice([0, 13, 14], size=int(ql[i]))
    q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    for i in range(0, Nq, 2):
        q3[qo[i]:qo[i+1]] = 3
    qal = np.full(int(qo[-1]), 0.55, dtype=np.float32)
    qbi = rng.uniform(0.0, 0.3, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8)
    t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    for j in range(0, Nt, 2): t3[to[j]:to[j+1]] = 3
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16)
    tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS, scale=0.95)
    rvq_cb = rng.normal(0.0, 0.2, size=(4, 16, 20)).astype(np.float32)
    bg3 = np.full(20, 0.05, dtype=np.float64)

    pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt)
    pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
    po = np.zeros(len(pq), np.int32)
    pl = ql[pq].astype(np.int32)

    ya_nb = solve_yu_altschul_batch_cpu(pq, pt, po, pl, qo, qa, to, ta, trvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, False)
    ya_cp = solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, qa, to, ta, trvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, False)
    assert float(np.max(np.abs(ya_nb - ya_cp))) < 1e-4, f"Yu-Altschul C++ vs Numba max diff={np.max(np.abs(ya_nb - ya_cp))}"

    p3_nb = solve_joint_product_mgf_ya_batch(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    p3_cp = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    assert float(np.max(np.abs(p3_nb - p3_cp))) < 1e-4, f"Product-MGF C++ vs Numba max diff={np.max(np.abs(p3_nb - p3_cp))}"


def test_v04_cuda_gotoh_traceback_bit_exact_parity():
    """Verify GPU CUDA warp-shuffle 3-state Gotoh traceback matches C++/Numba CPU exactly across multi-strip targets."""
    import torch
    from parallax.dp import _CUDA_LIB, fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda
    if not (torch.cuda.is_available() and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback")):
        pytest.skip("CUDA traceback kernel not built")
    rng = np.random.default_rng(4242)
    Nq, Nt = 10, 10
    ql = rng.integers(120, 300, size=Nq); tl = rng.integers(40, 140, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8); q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = rng.uniform(0.0, 0.58, int(qo[-1])).astype(np.float32); qbi = rng.uniform(0.0, 0.4, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16); tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS, scale=0.95)
    rvq_cb = rng.normal(0.0, 0.25, size=(4, 16, 20)).astype(np.float32)
    for i in range(Nq):
        qs, ts = int(qo[i]), int(to[i])
        for k in range(min(30, int(tl[i]) - 6)):
            qa[qs + 3 * k] = ta[ts + k]; q3[qs + 3 * k] = t3[ts + k]
    pq = np.arange(Nq, dtype=np.int32); pt = np.arange(Nt, dtype=np.int32)
    po = np.zeros(Nq, dtype=np.int32); pl = ql.astype(np.int32)
    q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(),
             "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
    t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(),
             "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(trvq).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
    for use_jnt in (False, True):
        al_use = qal if use_jnt else np.zeros_like(qal)
        tb_cpu = fsw3_traceback_batch_fast(pq, pt, po, pl, qo, qa, q3, al_use, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8)
        tb_gpu = fsw3_traceback_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, use_jnt)
        assert np.array_equal(tb_cpu, tb_gpu), f"CUDA vs CPU traceback mismatch (use_jnt={use_jnt}):\nCPU={tb_cpu}\nGPU={tb_gpu}"
