"""Additional PARALLAX alignment modes built on the unified structural-evolutionary engine:
  - `blastp`:  Protein FASTA -> Protein ParallaxIndex (1-frame direct AA+3Di+RVQ search -> BLAST outfmt 6)
  - `tblastn`: Protein FASTA -> DNA/RNA FASTA/FASTQ (native 2-strand 3-phase frameshift + stop-codon search -> BLAST outfmt 6)
  - `tblastx`: DNA/RNA FASTA/FASTQ -> DNA/RNA FASTA/FASTQ (6-frame translated coding search -> BLAST outfmt 6)
"""

from __future__ import annotations
import math
import tempfile
import time
from pathlib import Path
import numpy as np
import torch

from .tables import AA_ALPHABET, BLOSUM62_NATS, MAT3DI_NATS, STOP_IDX, dna_to_2strand_codons, protein_to_aa_idx
from .prefilter import AA2M11, TOP3_3DI, TOP3_3DI_W, prefilter_dual_fast, prefilter_large_fast
from .dp import (
    compute_3di_comp_bias_cpu,
    fsw3_dual_score_batch_cpu,
    fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast,
    fsw3_traceback_batch_cuda,
    _CUDA_LIB,
)
from .evalue import edge_corrected_area, compute_tau_batch_cpu, solve_yu_altschul_batch_fast, solve_joint_product_mgf_ya_fast, score_survivors_batch_numba
from .engine import ParallaxIndex, ParallaxModels, index, search, read_sequences, _frame_coding_stats


def blastp(
    query_fasta: str | Path,
    db: ParallaxIndex | str | Path,
    out_tsv: str | Path | None = None,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    w_3di_max: float = 0.58,
    go: float = 3.8,
    ge: float = 0.55,
    use_joint_channel: bool = True,
    return_stats: bool = False,
):
    """Protein-to-protein (`blastp`) search against a PARALLAX protein index -> BLAST outfmt 6."""
    t_all = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)
    idx = db if isinstance(db, ParallaxIndex) else ParallaxIndex(db)
    recs = read_sequences(query_fasta)
    Nq = len(recs)
    if Nq == 0:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {}) if return_stats else []

    aa_list = [protein_to_aa_idx(s) for _, s in recs]
    q_aa_lens = np.array([len(a) for a in aa_list], dtype=np.int32)
    do_dense = bool((not idx.large_mode) and (idx.t_emb_c.shape[0] == idx.n_targets) and use_joint_channel)

    t0 = time.perf_counter()
    if use_joint_channel:
        q3_list, _, qcf_list, _, q_pooled = models.runner.encode_aa_list(aa_list, need_pssm=False, need_pooled=do_dense)
    else:
        q3_list = [np.zeros(len(a), dtype=np.uint8) for a in aa_list]
        qcf_list = [np.zeros(len(a), dtype=np.float32) for a in aa_list]
        q_pooled = None

    # Embed each length-L protein cleanly into phase-0 of our stride-3 native kernel layout (fs = 500 forbids frameshifts!)
    # Non-phase-0 slots hold STOP_IDX (20) with stop_pen=-500 so only exact phase-0 protein steps occur!
    s_lens = np.array([3 * len(a) if len(a) > 0 else 0 for a in aa_list], dtype=np.int32)
    s_offsets = np.zeros(Nq + 1, dtype=np.int64)
    s_offsets[1:] = np.cumsum(s_lens)
    total_q = int(s_offsets[-1])
    q_aa_flat = np.full(total_q, STOP_IDX, dtype=np.uint8)
    q_3di_flat = np.zeros(total_q, dtype=np.uint8)
    q_conf_flat = np.zeros(total_q, dtype=np.float32)
    for qi in range(Nq):
        L = int(q_aa_lens[qi])
        if L == 0: continue
        qs = int(s_offsets[qi]); qe = int(s_offsets[qi + 1])
        q_aa_flat[qs:qe:3] = aa_list[qi]
        q_3di_flat[qs:qe:3] = q3_list[qi]
        q_conf_flat[qs:qe:3] = qcf_list[qi]

    q_alpha_joint = (w_3di_max * q_conf_flat).astype(np.float32)
    q_alpha_zero = np.zeros_like(q_alpha_joint)
    q_bias = compute_3di_comp_bias_cpu(s_offsets, q_aa_flat, q_3di_flat, MAT3DI_NATS, scale=0.95)
    t_enc = time.perf_counter() - t0

    win_q_idx = np.array([qi for qi in range(Nq) if q_aa_lens[qi] >= 5], dtype=np.int32)
    win_q_off = np.zeros(len(win_q_idx), dtype=np.int32)
    win_q_len = s_lens[win_q_idx].astype(np.int32)
    top_k_cand = 112 if idx.large_mode else int(min(180, max(96, round(11.5 * math.log2(max(16, idx.n_targets))))))
    two_hit_df = min(140, max(96, int(round(3.5 * idx.mean_aa_df)))) if idx.large_mode else max(120, min(320, int(round(6.0 * idx.mean_aa_df))))
    max_df = max(4000, int(round(200.0 * idx.mean_aa_df))) if idx.large_mode else max(350, min(1400, int(round(50.0 * idx.mean_aa_df))))

    t0 = time.perf_counter()
    if idx.large_mode:
        cand_t, _ = prefilter_large_fast(
            win_q_idx, win_q_off, win_q_len, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias, q_conf_flat,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
            idx.m6_ind, idx.m6_t, idx.m6_p, idx.m6s_ind, idx.m6s_t, idx.m6s_p, idx.d5_ind, idx.d5_t, idx.d5_p,
            idx.n_targets, top_k_cand, max_df, two_hit_df, 4.2, True, use_joint_channel,
        )
    else:
        cand_t, _ = prefilter_dual_fast(
            win_q_idx, win_q_off, win_q_len, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias, q_conf_flat,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS,
            AA2M11, TOP3_3DI, TOP3_3DI_W,
            idx.m11_ind, idx.m11_t, idx.m11_p, idx.m11s_ind, idx.m11s_t, idx.m11s_p,
            idx.d4_ind, idx.d4_t, idx.d4_p, idx.d5s_ind, idx.d5s_t, idx.d5s_p,
            idx.n_targets, top_k_cand, max_df, two_hit_df, 4.2, True, use_joint_channel,
        )
    valid = cand_t >= 0
    w_ids, _ = np.nonzero(valid)
    pq_list = [win_q_idx[w_ids]]; pt_list = [cand_t[valid]]
    po_list = [win_q_off[w_ids]]; pl_list = [win_q_len[w_ids]]

    if do_dense and q_pooled is not None:
        qp_c = q_pooled - idx.t_emb_mean
        qp_c /= np.maximum(np.linalg.norm(qp_c, axis=-1, keepdims=True), 1e-6)
        k_gemm = min(65, idx.n_targets)
        if models.device == "cuda":
            t_emb_g = idx.get_emb_gpu("cuda"); q_emb_g = torch.from_numpy(qp_c).to("cuda", dtype=torch.bfloat16)
            top_g = np.concatenate([torch.topk(q_emb_g[s0:s0 + 1024] @ t_emb_g.T, k=k_gemm, dim=1)[1].cpu().numpy() for s0 in range(0, Nq, 1024)], axis=0)
        else:
            sims = qp_c @ idx.t_emb_c.astype(np.float32).T
            top_g = np.argpartition(-sims, k_gemm - 1, axis=1)[:, :k_gemm]
        g_q, g_t, g_o, g_l = [], [], [], []
        for qi in range(Nq):
            if q_aa_lens[qi] < 5: continue
            arr_t = np.unique(top_g[qi].astype(np.int32))
            g_q.append(np.full(len(arr_t), qi, dtype=np.int32)); g_t.append(arr_t)
            g_o.append(np.zeros(len(arr_t), dtype=np.int32)); g_l.append(np.full(len(arr_t), int(s_lens[qi]), dtype=np.int32))
        if g_q:
            pq_list.append(np.concatenate(g_q)); pt_list.append(np.concatenate(g_t))
            po_list.append(np.concatenate(g_o)); pl_list.append(np.concatenate(g_l))

    pair_q = np.concatenate(pq_list); pair_t = np.concatenate(pt_list)
    pair_off = np.concatenate(po_list); pair_len = np.concatenate(pl_list)
    if len(pq_list) > 1 and len(pair_q) > 0:
        keys_d = (pair_q.astype(np.int64) << 32) | pair_t.astype(np.int64)
        _, ui = np.unique(keys_d, return_index=True)
        pair_q = pair_q[ui]; pair_t = pair_t[ui]; pair_off = pair_off[ui]; pair_len = pair_len[ui]
    t_pref = time.perf_counter() - t0

    if len(pair_q) == 0:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {"t_total_s": round(time.perf_counter() - t_all, 3), "n_hits_out": 0}) if return_stats else []

    # High frameshift & stop penalties forbid off-phase jumps -> exact protein-to-protein Smith-Waterman!
    fs_prot = 500.0; stop_prot = -500.0
    t0 = time.perf_counter()
    use_cuda_dp = (models.device == "cuda" and _CUDA_LIB is not None)
    q_gpu = None
    if use_cuda_dp:
        t_gpu = idx.get_dp_gpu("cuda")
        q_gpu = {
            "s_offsets": torch.from_numpy(s_offsets).to("cuda"), "q_aa": torch.from_numpy(q_aa_flat).to("cuda"),
            "q_3di": torch.from_numpy(q_3di_flat).to("cuda"), "q_alpha": torch.from_numpy(q_alpha_joint).to("cuda"),
            "q_bias": torch.from_numpy(q_bias).to("cuda"),
        }
        sc_evo, sc_jnt = fsw3_dual_score_batch_cuda(
            pair_q, pair_t, pair_off, pair_len, q_gpu, t_gpu,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, False, use_joint_channel,
        )
    else:
        sc_evo, sc_jnt = fsw3_dual_score_batch_cpu(
            pair_q, pair_t, pair_off, pair_len, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, False, use_joint_channel,
        )
    t_dp = time.perf_counter() - t0

    t0 = time.perf_counter()
    cal_evo, cal_joint = models.cal_evo, models.cal_joint
    tau_per_q = compute_tau_batch_cpu(s_offsets, q_aa_flat)
    # 1-frame protein search space is L_q (equivalent to q_nt = 1.5 * L_q in 2-strand formula `2*q_nt/3 = L_q`!)
    areas_e = np.array([edge_corrected_area(float(q_aa_lens[qi]), float(idx.total_aa), idx.n_targets, cal_evo.K0, cal_evo.h_entropy, True) for qi in range(Nq)], dtype=np.float64)
    areas_j = np.array([edge_corrected_area(float(q_aa_lens[qi]), float(idx.total_aa), idx.n_targets, cal_joint.K0, cal_joint.h_entropy, True) for qi in range(Nq)], dtype=np.float64)
    inv_sqrt_tau = 1.0 / np.sqrt(np.maximum(1.0, tau_per_q[pair_q].astype(np.float64)))
    bonf = 2.0 if use_joint_channel else 1.0
    ev_nom_evo = bonf * cal_evo.K0 * areas_e[pair_q] * np.exp(-np.minimum(700.0, (cal_evo.lam0 * inv_sqrt_tau) * sc_evo.astype(np.float64)))
    ev_nom_min = np.minimum(ev_nom_evo, bonf * cal_joint.K0 * areas_j[pair_q] * np.exp(-np.minimum(700.0, (cal_joint.lam0 * inv_sqrt_tau) * sc_jnt.astype(np.float64)))) if use_joint_channel else ev_nom_evo

    nom_cut = max(evalue, min(15.0, 1.25 * evalue))
    nom_idx = np.nonzero(ev_nom_min <= nom_cut)[0].astype(np.int32)
    rev_evo = np.zeros(len(nom_idx), dtype=np.float32); rev_jnt = np.zeros(len(nom_idx), dtype=np.float32)
    lam_ya_ratio = np.ones(len(nom_idx), dtype=np.float32)
    lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)
    if len(nom_idx) > 0:
        if use_cuda_dp:
            rev_evo, rev_jnt = fsw3_dual_score_batch_cuda(
                pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx], q_gpu, t_gpu,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, True, use_joint_channel,
            )
        else:
            rev_evo, rev_jnt = fsw3_dual_score_batch_cpu(
                pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx], s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
                idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, True, use_joint_channel,
            )
        lam_ya_ratio = solve_yu_altschul_batch_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx], s_offsets, q_aa_flat,
            idx.t_offsets, idx.t_aa, idx.t_rvq, models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, True,
        )
        lam_3d_ratio = solve_joint_product_mgf_ya_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
            s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS,
            models.aa_bg.astype(np.float64), idx.bg3_f64,
        ) if use_joint_channel else np.ones(len(nom_idx), dtype=np.float32)

    per_q_best = [{} for _ in range(Nq)]
    if len(nom_idx) > 0:
        ev_arr, bits_arr, chj_arr = score_survivors_batch_numba(
            nom_idx, pair_q, pair_t, pair_len, q_aa_lens, idx.t_offsets,
            sc_evo, sc_jnt, rev_evo, rev_jnt, tau_per_q, lam_ya_ratio, lam_3d_ratio,
            areas_e, areas_j,
            cal_evo.lam0, cal_evo.K0, cal_evo.h_entropy,
            cal_joint.lam0, cal_joint.K0, cal_joint.h_entropy,
            idx.n_targets, use_joint_channel, True,
        )
        pass_i = np.nonzero(ev_arr <= evalue)[0]
        for ii in pass_i:
            k = int(nom_idx[ii]); qi = int(pair_q[k]); ti = int(pair_t[k])
            ev = float(ev_arr[ii]); bits = float(bits_arr[ii]); ch_j = bool(chj_arr[ii])
            prev = per_q_best[qi].get(ti)
            if prev is None or (ev < prev[0]) or (ev == prev[0] and bits > prev[1]):
                per_q_best[qi][ti] = (ev, bits, k, ch_j)

    fin_meta = []
    for qi in range(Nq):
        for ti, (ev, bits, k, ch_j) in sorted(per_q_best[qi].items(), key=lambda kv: (kv[1][0], -kv[1][1]))[:max_target_seqs]:
            fin_meta.append((qi, ti, ev, bits, k, ch_j))

    out_lines = []
    if fin_meta:
        evo_rows = [i for i, x in enumerate(fin_meta) if not x[5]]
        jnt_rows = [i for i, x in enumerate(fin_meta) if x[5]]
        tb_all = np.zeros((len(fin_meta), 9), dtype=np.int32)
        if evo_rows:
            fk = np.array([fin_meta[i][4] for i in evo_rows], dtype=np.int32)
            fb_e = (s_offsets, q_aa_flat, q_3di_flat, q_alpha_zero, q_bias,
                    idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot)
            if use_cuda_dp and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                tb_e = fsw3_traceback_batch_cuda(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], q_gpu, t_gpu, idx.t_offsets, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, False, fb_e)
            else:
                tb_e = fsw3_traceback_batch_fast(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], *fb_e)
            for li, oi in enumerate(evo_rows): tb_all[oi] = tb_e[li]
        if jnt_rows:
            fk = np.array([fin_meta[i][4] for i in jnt_rows], dtype=np.int32)
            fb_j = (s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
                    idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot)
            if use_cuda_dp and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                tb_j = fsw3_traceback_batch_cuda(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], q_gpu, t_gpu, idx.t_offsets, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, True, fb_j)
            else:
                tb_j = fsw3_traceback_batch_fast(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], *fb_j)
            for li, oi in enumerate(jnt_rows): tb_all[oi] = tb_j[li]
        for ri, (qi, ti, ev, bits, _, _) in enumerate(fin_meta):
            a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, _ = tb_all[ri]
            if alen <= 0: continue
            pident = 100.0 * float(n_id) / float(alen)
            # Phase-0 stride-3 index -> exact 1-based protein coordinates (a_qs // 3 + 1, a_qe // 3 + 1)!
            out_lines.append(
                f"{recs[qi][0]}\t{idx.names[ti]}\t{pident:.1f}\t{int(alen)}\t{int(n_mm)}\t{int(n_go)}\t"
                f"{int(a_qs)//3 + 1}\t{int(a_qe)//3 + 1}\t{int(a_ts)+1}\t{int(a_te)+1}\t{ev:.3e}\t{bits:.1f}"
            )

    if out_tsv is not None:
        Path(out_tsv).write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
    stats = {
        "n_queries": Nq, "n_dp_pairs": int(len(pair_q)), "n_hits_out": len(out_lines),
        "t_encode_s": round(t_enc, 3), "t_prefilter_s": round(t_pref, 3),
        "t_dp_s": round(t_dp, 3), "t_evalue_tb_s": round(time.perf_counter() - t0, 3),
        "t_total_s": round(time.perf_counter() - t_all, 3),
    }
    return (out_lines, stats) if return_stats else out_lines


def tblastn(
    query_protein_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    return_stats: bool = False,
):
    """Protein-to-nucleotide (`tblastn`) native 3-phase frameshift + stop-codon search -> BLAST outfmt 6.
    Indexes query proteins and searches target DNA/RNA contigs using PARALLAX's native 3-phase frameshift DP,
    then transposes coordinates cleanly to standard tblastn orientation (qseqid=protein, sseqid=nucleotide).
    """
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)
    q_recs = read_sequences(query_protein_fasta)
    s_recs = read_sequences(subject_nuc_fasta)
    if not q_recs or not s_recs:
        if out_tsv is not None: Path(out_tsv).write_text("")
        return ([], {"t_total_s": round(time.perf_counter() - t0, 3), "n_hits_out": 0}) if return_stats else []
    prot_len_map = {h: max(10.0, float(len(s))) for h, s in q_recs}
    subj_aa_map = {h: max(10.0, 2.0 * float(len(s)) / 3.0) for h, s in s_recs}
    total_subj_aa = sum(subj_aa_map.values())
    min_prot_len = min(prot_len_map.values())
    max_subj_aa = max(subj_aa_map.values())

    with tempfile.TemporaryDirectory(prefix="parallax_tblastn_") as tmpd:
        q_idx = index(query_protein_fasta, Path(tmpd) / "q_prot_idx", models=models)
        # Compute worst-case inverse scale factor so inner blastx pass never pre-drops a valid tblastn hit
        max_inv_scale = (float(max(1, q_idx.total_aa)) / min_prot_len) * (max_subj_aa / max(1.0, total_subj_aa))
        inner_ev = min(1e6, max(evalue, evalue * max(1.0, max_inv_scale) * 1.1))
        inner_max_t = max(max_target_seqs, min(q_idx.n_targets, 5000))
        raw_lines, st = search(
            subject_nuc_fasta, q_idx, out_tsv=None, models=models,
            evalue=inner_ev, max_target_seqs=inner_max_t, return_stats=True,
        )

    # Transpose blastx (nuc_q -> prot_s) -> tblastn (prot_q -> nuc_s) and rescale E-value from
    # blastx area `(2*L_contig/3) * sum(L_prot)` to exact tblastn area `L_prot * sum(2*L_contig/3)`!
    by_prot: dict[str, list[tuple[float, float, str]]] = {}
    q_total_aa = float(max(1, q_idx.total_aa))
    for line in raw_lines:
        c = line.split("\t")
        nuc_id, prot_id = c[0], c[1]
        pident, alen, mm, go_c = c[2], c[3], c[4], c[5]
        sstart, send = c[6], c[7]
        qstart, qend = c[8], c[9]
        bits_s = c[11]
        scale = (prot_len_map.get(prot_id, 100.0) / q_total_aa) * (total_subj_aa / subj_aa_map.get(nuc_id, 100.0))
        ev_corr = float(c[10]) * scale
        if ev_corr <= evalue:
            out_l = f"{prot_id}\t{nuc_id}\t{pident}\t{alen}\t{mm}\t{go_c}\t{qstart}\t{qend}\t{sstart}\t{send}\t{ev_corr:.3e}\t{bits_s}"
            by_prot.setdefault(prot_id, []).append((ev_corr, -float(bits_s), out_l))

    out_lines = []
    for prot_id in by_prot:
        for _, _, l in sorted(by_prot[prot_id])[:max_target_seqs]:
            out_lines.append(l)
    if out_tsv is not None:
        Path(out_tsv).write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
    st["t_total_s"] = round(time.perf_counter() - t0, 3)
    st["n_hits_out"] = len(out_lines)
    return (out_lines, st) if return_stats else out_lines


def _extract_coding_frames_fasta(nuc_fasta: str | Path, out_faa: Path):
    """Extract coding-plausible 6-frame translations with exact nucleotide coordinate mapping."""
    recs = read_sequences(nuc_fasta)
    meta = {}  # frame_id -> (orig_id, nuc_len, strand_is_rev, phase)
    with open(out_faa, "w") as f:
        for seq_id, dna in recs:
            L_nt = len(dna)
            if L_nt < 15: continue
            _, fa, _, ra = dna_to_2strand_codons(dna)
            for is_rev, arr in ((False, fa), (True, ra)):
                st_ch = "r" if is_rev else "f"
                for ph in range(3):
                    fr = arr[ph::3]
                    if len(fr) >= 10 and _frame_coding_stats(fr, 45, 2)[0]:
                        fid = f"{seq_id}__px_{st_ch}{ph}"
                        pstr = "".join(AA_ALPHABET[a] if a < 20 else "X" for a in fr)
                        f.write(f">{fid}\n{pstr}\n")
                        meta[fid] = (seq_id, L_nt, is_rev, ph)
    return meta


def tblastx(
    query_nuc_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    return_stats: bool = False,
):
    """Translated nucleotide-to-nucleotide (`tblastx`) structural-evolutionary search -> BLAST outfmt 6."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)
    with tempfile.TemporaryDirectory(prefix="parallax_tblastx_") as tmpd:
        td = Path(tmpd)
        q_faa = td / "q_frames.faa"; s_faa = td / "s_frames.faa"
        q_meta = _extract_coding_frames_fasta(query_nuc_fasta, q_faa)
        s_meta = _extract_coding_frames_fasta(subject_nuc_fasta, s_faa)
        if not q_meta or not s_meta:
            if out_tsv: Path(out_tsv).write_text("")
            return ([], {"t_total_s": round(time.perf_counter() - t0, 3), "n_hits_out": 0}) if return_stats else []
        s_idx = index(s_faa, td / "s_idx", models=models)
        raw_lines, st = blastp(
            q_faa, s_idx, out_tsv=None, models=models,
            evalue=evalue, max_target_seqs=max_target_seqs, return_stats=True,
        )

    def _aa_to_nt(aa_1: int, aa_2: int, L_nt: int, is_rev: bool, ph: int):
        # 1-based AA coordinates [aa_1, aa_2] -> 1-based nucleotide coordinates!
        nt0 = ph + 3 * (aa_1 - 1)
        nt1 = ph + 3 * (aa_2 - 1) + 2
        if not is_rev:
            return nt0 + 1, min(L_nt, nt1 + 1)
        return L_nt - nt0, max(1, L_nt - nt1)

    best_pair: dict[tuple[str, str], tuple[float, float, str]] = {}
    for line in raw_lines:
        c = line.split("\t")
        qf_id, sf_id = c[0], c[1]
        q_orig, q_L, q_rev, q_ph = q_meta[qf_id]
        s_orig, s_L, s_rev, s_ph = s_meta[sf_id]
        qs_nt, qe_nt = _aa_to_nt(int(c[6]), int(c[7]), q_L, q_rev, q_ph)
        ss_nt, se_nt = _aa_to_nt(int(c[8]), int(c[9]), s_L, s_rev, s_ph)
        ev_v, bits_v = float(c[10]), float(c[11])
        out_l = f"{q_orig}\t{s_orig}\t{c[2]}\t{c[3]}\t{c[4]}\t{c[5]}\t{qs_nt}\t{qe_nt}\t{ss_nt}\t{se_nt}\t{c[10]}\t{c[11]}"
        key = (q_orig, s_orig)
        prev = best_pair.get(key)
        if prev is None or (ev_v < prev[0]) or (ev_v == prev[0] and bits_v > prev[1]):
            best_pair[key] = (ev_v, bits_v, out_l)

    by_q: dict[str, list[tuple[float, float, str]]] = {}
    for (q_orig, _), val in best_pair.items():
        by_q.setdefault(q_orig, []).append(val)
    out_lines = []
    for q_orig in by_q:
        for _, _, l in sorted(by_q[q_orig], key=lambda x: (x[0], -x[1]))[:max_target_seqs]:
            out_lines.append(l)

    if out_tsv is not None:
        Path(out_tsv).write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
    st["t_total_s"] = round(time.perf_counter() - t0, 3)
    st["n_hits_out"] = len(out_lines)
    return (out_lines, st) if return_stats else out_lines
