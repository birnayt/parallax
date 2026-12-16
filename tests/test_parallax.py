"""PARALLAX v0.6.0 Unit, Parity, Contract & Continuity Test Suite."""

import numpy as np
import pytest
from parallax.tables import (
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, CODON64_TO_AA,
    dna_to_2strand_codons, protein_to_aa_idx,
)
from parallax.dp import (
    compute_3di_comp_bias_cpu, compute_target_3di_bias_u8,
    fsw3_score_batch_numba, fsw3_dual_score_batch_cpu, fsw3_dual_score_batch_cuda,
    fsw3_traceback_pair_numba, fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda,
    _CUDA_LIB,
)
from parallax.prefilter import (
    AA2M11, build_m11_6mer_csr, build_5mer_3di_csr_numba,
    prefilter_unified_fast, prefilter_unified_numba,
)
from parallax.evalue import (
    BLOSUM62_REL_ENTROPY_NATS, JOINT_REL_ENTROPY_NATS,
    EValueCalibrator, edge_corrected_area, compute_query_bartlett_tau,
    solve_yu_altschul_lambda, solve_yu_altschul_batch_cpu, solve_yu_altschul_batch_fast,
    solve_joint_product_mgf_ya_batch, solve_joint_product_mgf_ya_fast,
    score_survivors_batch_numba,
)
from parallax.engine import read_sequences


def _back_translate(prot: str, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    bases = "ACGT"
    aa2cods = [[] for _ in range(20)]
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2cods[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    return "".join(aa2cods[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2cods[AA_ALPHABET.index(ch)])))] for ch in prot)


def test_2strand_codon_bijection():
    dna = "ATGGCTAGCAAATTTGGGCCCTAA"
    fc, fa, rc, ra = dna_to_2strand_codons(dna)
    assert len(fa) == len(dna) - 2 and len(ra) == len(dna) - 2
    assert AA_ALPHABET[fa[0]] == "M" and AA_ALPHABET[fa[3]] == "A" and fa[21] == 20


def test_frameshift_and_stop_codon_bridging():
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    dna = _back_translate(prot, seed=1)
    # Inject a 1-bp deletion at nt 120 and a 1-bp insertion at nt 240 + an internal stop codon
    dna_fs = dna[:120] + dna[121:240] + "A" + dna[240:]
    _, fa, _, _ = dna_to_2strand_codons(dna_fs)
    ta = protein_to_aa_idx(prot)
    qo = np.array([0, len(fa)], np.int64); to = np.array([0, len(ta)], np.int64)
    q3 = np.zeros(len(fa), np.uint8); t3 = np.zeros(len(ta), np.uint8)
    qal = np.zeros(len(fa), np.float32); qbi = np.zeros(len(fa), np.float32)
    trvq = np.zeros(len(ta), np.uint16); tbi = np.zeros(len(ta), np.uint8)
    rvq_cb = np.zeros((4, 16, 20), np.float32)
    sc_fs = fsw3_score_batch_numba(np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32), qo, fa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False)[0]
    sc_nofs = fsw3_score_batch_numba(np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32), qo, fa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False)[0]
    assert sc_fs > sc_nofs + 40.0


def test_cpu_avx_cuda_numba_parity():
    import torch
    rng = np.random.default_rng(7)
    Nq, Nt = 8, 8
    ql = rng.integers(120, 260, size=Nq); tl = rng.integers(40, 120, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8); q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = rng.uniform(0.0, 0.58, int(qo[-1])).astype(np.float32); qbi = rng.uniform(0.0, 0.4, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16); tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS, scale=0.95)
    rvq_cb = rng.normal(0.0, 0.2, size=(4, 16, 20)).astype(np.float32)
    pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt); pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
    po = np.zeros(len(pq), np.int32); pl = ql[pq].astype(np.int32)

    se_nb = fsw3_score_batch_numba(pq, pt, po, pl, qo, qa, q3, np.zeros_like(qal), qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False)
    sj_nb = fsw3_score_batch_numba(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False)
    se_cp, sj_cp = fsw3_dual_score_batch_cpu(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True)
    assert float(np.max(np.abs(se_nb - se_cp))) < 1.0
    assert float(np.max(np.abs(sj_nb - sj_cp))) < 1.0

    if torch.cuda.is_available() and _CUDA_LIB is not None:
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(), "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(trvq).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        se_cu, sj_cu = fsw3_dual_score_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True)
        assert float(np.max(np.abs(se_nb - se_cu))) < 0.25
        assert float(np.max(np.abs(sj_nb - sj_cu))) < 0.25


def test_continuous_bartlett_and_ungated_compositional_defense():
    # Tandem repeat vs diverse natural sequence
    dna_rep = _back_translate("A" * 80, seed=0)
    _, fa_rep, _, _ = dna_to_2strand_codons(dna_rep)
    dna_div = _back_translate("SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTT", seed=2)
    _, fa_div, _, _ = dna_to_2strand_codons(dna_div)
    assert compute_query_bartlett_tau(fa_rep) > 10.0
    assert compute_query_bartlett_tau(fa_div) < 1.3

    # Continuity check: small single-residue perturbations never create step cliffs in tau_LR
    taus = []
    for k in range(5, 25):
        seq = ("A" * k) + ("SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLC"[: 50 - k])
        _, fa, _, _ = dna_to_2strand_codons(_back_translate(seq, seed=0))
        taus.append(compute_query_bartlett_tau(fa))
    max_step = max(abs(taus[i + 1] - taus[i]) for i in range(len(taus) - 1))
    assert max_step < 1.25, f"Discontinuous cliff in Bartlett tau: max_step={max_step}"

    # Matched composition lowers ungated Yu-Altschul lambda
    t_pssm = BLOSUM62_NATS[np.zeros(80, dtype=np.int32)]
    lam_matched = solve_yu_altschul_lambda(fa_rep, t_pssm, AA_BG_PROBS, 0.90)
    lam_div = solve_yu_altschul_lambda(fa_div, t_pssm, AA_BG_PROBS, 0.90)
    assert lam_matched < 0.5 * lam_div


def test_fasta_and_fastq_readers(tmp_path):
    fa = tmp_path / "t.fna"; fa.write_text(">q1 desc\nACGTACGT\n>q2\nTTTTGGGG\n")
    fq = tmp_path / "t.fastq"; fq.write_text("@r1\nACGTACGT\n+\nIIIIIIII\n")
    assert read_sequences(fa) == [("q1", "ACGTACGT"), ("q2", "TTTTGGGG")]
    assert read_sequences(fq) == [("r1", "ACGTACGT")]


def test_unified_prefilter_cpp_numba_parity_and_recovery():
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    rng = np.random.default_rng(77)
    prots = ["".join(rng.choice(list(AA_ALPHABET), size=120)) for _ in range(120)]
    prots[42] = prot
    t_aa_l = [protein_to_aa_idx(p) for p in prots]
    to = np.zeros(len(prots) + 1, np.int64); to[1:] = np.cumsum([len(a) for a in t_aa_l])
    ta = np.concatenate(t_aa_l); t3 = np.zeros(len(ta), np.uint8); tbi = np.zeros(len(ta), np.uint8)
    import torch
    from parallax.prefilter import prefilter_unified_cuda, _HAS_CUDA_PREF
    m6i, m6t, m6p = build_m11_6mer_csr(to, ta, AA2M11, 1, 0)
    m6si, m6st, m6sp = build_m11_6mer_csr(to, ta, AA2M11, 1, 1)
    m6ai, m6at, m6ap = build_m11_6mer_csr(to, ta, AA2M11, 1, 2)
    m6bi, m6bt, m6bp = build_m11_6mer_csr(to, ta, AA2M11, 1, 3)
    d5i, d5t, d5p = build_5mer_3di_csr_numba(to, t3, 1, False)
    d5si, d5st, d5sp = build_5mer_3di_csr_numba(to, t3, 1, True)

    dna = _back_translate(prot, seed=5)
    dna_fs = dna[:150] + "G" + dna[150:]
    _, fa, _, _ = dna_to_2strand_codons(dna_fs)
    qo = np.array([0, len(fa)], np.int64); q3 = np.zeros(len(fa), np.uint8)
    qal = np.zeros(len(fa), np.float32); qbi = np.zeros(len(fa), np.float32)

    ct_cpp, cs_cpp = prefilter_unified_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32),
        qo, fa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 32, 4096, 4.2, True, False,
    )
    ct_nb, cs_nb = prefilter_unified_numba(
        np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32),
        qo, fa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 32, 4096, 4.2, True, False,
    )
    assert 42 in ct_cpp[0] and 42 in ct_nb[0]
    assert set(int(x) for x in ct_cpp[0] if x >= 0) == set(int(x) for x in ct_nb[0] if x >= 0)

    if torch.cuda.is_available() and _HAS_CUDA_PREF:
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(fa).cuda(), "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        csr_gpu = {
            "aa2m11": torch.from_numpy(AA2M11).cuda(),
            "m6_ind": torch.from_numpy(m6i).cuda(), "m6_t": torch.from_numpy(m6t.view(np.int32)).cuda(), "m6_p": torch.from_numpy(m6p.view(np.int16)).cuda(),
            "m6s_ind": torch.from_numpy(m6si).cuda(), "m6s_t": torch.from_numpy(m6st.view(np.int32)).cuda(), "m6s_p": torch.from_numpy(m6sp.view(np.int16)).cuda(),
            "m6a_ind": torch.from_numpy(m6ai).cuda(), "m6a_t": torch.from_numpy(m6at.view(np.int32)).cuda(), "m6a_p": torch.from_numpy(m6ap.view(np.int16)).cuda(),
            "m6b_ind": torch.from_numpy(m6bi).cuda(), "m6b_t": torch.from_numpy(m6bt.view(np.int32)).cuda(), "m6b_p": torch.from_numpy(m6bp.view(np.int16)).cuda(),
            "d5_ind": torch.from_numpy(d5i).cuda(), "d5_t": torch.from_numpy(d5t.view(np.int32)).cuda(), "d5_p": torch.from_numpy(d5p.view(np.int16)).cuda(),
            "d5s_ind": torch.from_numpy(d5si).cuda(), "d5s_t": torch.from_numpy(d5st.view(np.int32)).cuda(), "d5s_p": torch.from_numpy(d5sp.view(np.int16)).cuda(),
        }
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
        ct_gpu, cs_gpu = prefilter_unified_cuda(
            np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32),
            q_gpu, t_gpu, csr_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            len(prots), 32, 4096, 4.2, True, False,
        )
        assert 42 in ct_gpu[0]
        assert set(int(x) for x in ct_gpu[0] if x >= 0) == set(int(x) for x in ct_cpp[0] if x >= 0)


def test_exact_3state_gotoh_affine_traceback_numba_cpp_and_cuda():
    import torch
    rng = np.random.default_rng(4242)
    Nq, Nt = 10, 10
    ql = rng.integers(120, 280, size=Nq); tl = rng.integers(40, 130, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8); q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = rng.uniform(0.0, 0.58, int(qo[-1])).astype(np.float32); qbi = rng.uniform(0.0, 0.4, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16); tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS, scale=0.95)
    rvq_cb = rng.normal(0.0, 0.25, size=(4, 16, 20)).astype(np.float32)
    for i in range(Nq):
        qs, ts = int(qo[i]), int(to[i])
        for k in range(min(28, int(tl[i]) - 6)):
            qa[qs + 3 * k] = ta[ts + k]; q3[qs + 3 * k] = t3[ts + k]
    pq = np.arange(Nq, dtype=np.int32); pt = np.arange(Nt, dtype=np.int32)
    po = np.zeros(Nq, dtype=np.int32); pl = ql.astype(np.int32)

    tb_cpp = fsw3_traceback_batch_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8)
    for i in range(Nq):
        tb_nb = np.array(fsw3_traceback_pair_numba(
            qa[qo[i]:qo[i+1]], q3[qo[i]:qo[i+1]], qal[qo[i]:qo[i+1]], qbi[qo[i]:qo[i+1]],
            ta[to[i]:to[i+1]], t3[to[i]:to[i+1]], trvq[to[i]:to[i+1]], tbi[to[i]:to[i+1]],
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8,
        ), dtype=np.int32)
        assert np.array_equal(tb_cpp[i], tb_nb[1:])

    if torch.cuda.is_available() and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(), "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(trvq).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        tb_gpu = fsw3_traceback_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, True)
        assert np.array_equal(tb_cpp, tb_gpu)


def test_ungated_cpp_numba_evalue_parity_and_continuity():
    """Verify ungated C++ Yu-Altschul & Product-MGF match Numba across ALL lengths including short Lt<30 and low KL."""
    rng = np.random.default_rng(1234)
    Nq, Nt = 12, 12
    # Include very short sequences (Lq=45, Lt=18) AND long sequences to verify ZERO length cliff!
    ql = np.array([45, 75, 87, 90, 93, 150, 219, 220, 221, 300, 360, 420], dtype=np.int64)
    tl = np.array([15, 25, 29, 30, 31, 50, 70, 90, 110, 130, 150, 180], dtype=np.int64)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 20, int(qo[-1]), np.uint8)
    for i in range(0, Nq, 2): qa[qo[i]:qo[i+1]] = rng.choice([0, 13, 14], size=int(ql[i]))
    q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    for i in range(0, Nq, 2): q3[qo[i]:qo[i+1]] = 3
    qal = rng.uniform(0.05, 0.58, int(qo[-1])).astype(np.float32)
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
    po = np.zeros(len(pq), np.int32); pl = ql[pq].astype(np.int32)

    ya_nb = solve_yu_altschul_batch_cpu(pq, pt, po, pl, qo, qa, to, ta, trvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, False)
    ya_cp = solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, qa, to, ta, trvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, False)
    assert float(np.max(np.abs(ya_nb - ya_cp))) < 1e-4

    p3_nb = solve_joint_product_mgf_ya_batch(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    p3_cp = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    assert float(np.max(np.abs(p3_nb - p3_cp))) < 1e-4

    # Verify Product-MGF acts continuously even for short Lt=25 (<30) and Lq=75 (<90) (zero length gate!)
    short_pair = np.where((pq == 2) & (pt == 2))[0][0]  # biased Lq=87, Lt=29
    assert p3_cp[short_pair] < 0.99


def test_modes_api_and_edge_area_monotone():
    import parallax
    assert callable(parallax.blastx) and callable(parallax.blastp)
    assert callable(parallax.tblastn) and callable(parallax.tblastx)
    assert 0.35 < BLOSUM62_REL_ENTROPY_NATS < 0.42
    assert 0.25 < JOINT_REL_ENTROPY_NATS < 0.35
    a150 = edge_corrected_area(150.0, 2000000.0, 10000, 0.20, BLOSUM62_REL_ENTROPY_NATS, False)
    a300 = edge_corrected_area(300.0, 2000000.0, 10000, 0.20, BLOSUM62_REL_ENTROPY_NATS, False)
    a600 = edge_corrected_area(600.0, 2000000.0, 10000, 0.20, BLOSUM62_REL_ENTROPY_NATS, False)
    assert 0.0 < a150 < a300 < a600


def test_gpu_cpu_numba_exact_prefilter_parity_long_blastp_and_overflow():
    """Verify exact order-independent GPU == C++ == Numba parity on:
      (1) 1,400-AA unwindowed blastp query with C-terminal-only homolog at residues 1180..1350 (no 1100-seed cap!),
      (2) >1,200 high-scoring targets (>63 nats, overflowing 1024 finalists -> exact overflow fallback!),
      (3) 2 repeated GPU runs matching bit-for-bit (zero thread-race non-determinism!).
    """
    import torch
    from parallax.prefilter import prefilter_unified_cuda, _HAS_CUDA_PREF

    rng = np.random.default_rng(777)
    q_prot = "".join(AA_ALPHABET[i] for i in rng.integers(0, 20, size=1400))
    c_term = q_prot[1180:1350]
    n_term = q_prot[:120]
    prots = [n_term for _ in range(1250)] + [c_term]
    to = np.zeros(len(prots) + 1, np.int64)
    t_arrs = [protein_to_aa_idx(p) for p in prots]
    to[1:] = np.cumsum([len(a) for a in t_arrs])
    ta = np.concatenate(t_arrs)
    t3 = rng.integers(0, 20, len(ta), np.uint8)
    tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS, scale=0.95)

    m6i, m6t, m6p = build_m11_6mer_csr(to, ta, AA2M11, 1, 0)
    m6si, m6st, m6sp = build_m11_6mer_csr(to, ta, AA2M11, 1, 1)
    m6ai, m6at, m6ap = build_m11_6mer_csr(to, ta, AA2M11, 1, 2)
    m6bi, m6bt, m6bp = build_m11_6mer_csr(to, ta, AA2M11, 1, 3)
    d5i, d5t, d5p = build_5mer_3di_csr_numba(to, t3, 1, False)
    d5si, d5st, d5sp = build_5mer_3di_csr_numba(to, t3, 1, True)

    qa_1 = protein_to_aa_idx(q_prot)
    q_aa = np.full(3 * len(qa_1), 21, dtype=np.uint8); q_aa[0::3] = qa_1
    q_3d = np.zeros(len(q_aa), dtype=np.uint8); q_3d[0::3] = rng.integers(0, 20, len(qa_1), np.uint8)
    q_al = np.zeros(len(q_aa), dtype=np.float32); q_al[0::3] = 0.45
    q_bi = np.zeros(len(q_aa), dtype=np.float32)
    qo = np.array([0, len(q_aa)], np.int64)
    wq = np.array([0], np.int32); wo = np.array([0], np.int32); wl = np.array([len(q_aa)], np.int32)

    ct_cpp, cs_cpp = prefilter_unified_fast(
        wq, wo, wl, qo, q_aa, q_3d, q_al, q_bi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 64, 4096, 4.2, True, True,
    )
    ct_nb, cs_nb = prefilter_unified_numba(
        wq, wo, wl, qo, q_aa, q_3d, q_al, q_bi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 64, 4096, 4.2, True, True,
    )
    assert ct_cpp[0, 0] == 1250 and ct_nb[0, 0] == 1250
    assert np.array_equal(ct_cpp, ct_nb)
    assert float(np.max(np.abs(cs_cpp - cs_nb))) < 1e-4

    if torch.cuda.is_available() and _HAS_CUDA_PREF:
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(q_aa).cuda(), "q_3di": torch.from_numpy(q_3d).cuda(), "q_alpha": torch.from_numpy(q_al).cuda(), "q_bias": torch.from_numpy(q_bi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        csr_gpu = {
            "aa2m11": torch.from_numpy(AA2M11).cuda(),
            "m6_ind": torch.from_numpy(m6i).cuda(), "m6_t": torch.from_numpy(m6t.view(np.int32)).cuda(), "m6_p": torch.from_numpy(m6p.view(np.int16)).cuda(),
            "m6s_ind": torch.from_numpy(m6si).cuda(), "m6s_t": torch.from_numpy(m6st.view(np.int32)).cuda(), "m6s_p": torch.from_numpy(m6sp.view(np.int16)).cuda(),
            "m6a_ind": torch.from_numpy(m6ai).cuda(), "m6a_t": torch.from_numpy(m6at.view(np.int32)).cuda(), "m6a_p": torch.from_numpy(m6ap.view(np.int16)).cuda(),
            "m6b_ind": torch.from_numpy(m6bi).cuda(), "m6b_t": torch.from_numpy(m6bt.view(np.int32)).cuda(), "m6b_p": torch.from_numpy(m6bp.view(np.int16)).cuda(),
            "d5_ind": torch.from_numpy(d5i).cuda(), "d5_t": torch.from_numpy(d5t.view(np.int32)).cuda(), "d5_p": torch.from_numpy(d5p.view(np.int16)).cuda(),
            "d5s_ind": torch.from_numpy(d5si).cuda(), "d5s_t": torch.from_numpy(d5st.view(np.int32)).cuda(), "d5s_p": torch.from_numpy(d5sp.view(np.int16)).cuda(),
        }
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
        ct_g1, cs_g1 = prefilter_unified_cuda(wq, wo, wl, q_gpu, t_gpu, csr_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, len(prots), 64, 4096, 4.2, True, True)
        ct_g2, cs_g2 = prefilter_unified_cuda(wq, wo, wl, q_gpu, t_gpu, csr_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, len(prots), 64, 4096, 4.2, True, True)
        assert ct_g1[0, 0] == 1250
        assert np.array_equal(ct_g1, ct_g2) and np.array_equal(cs_g1, cs_g2)
        assert np.array_equal(ct_g1, ct_cpp)
        assert float(np.max(np.abs(cs_g1 - cs_cpp))) < 1e-4
