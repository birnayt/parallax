"""PARALLAX v0.7 Multi-Mode Alignment Engine: `blastp`, `tblastn`, and `tblastx`.
Reuses the exact same distilled structural-evolutionary encoder, unified 6-M11 + 5-3Di
1-hit index + always-on dense retrieval, native CUDA/AVX-512/AVX2/Numba kernels, and
continuous 3-layer E-value engine as `blastx` — writing standard 12-column BLAST `outfmt 6`.
"""

from __future__ import annotations
import tempfile
import time
from pathlib import Path
import numpy as np
import torch

from .tables import (
    AA_ALPHABET, BLOSUM62_NATS, MAT3DI_NATS, STOP_IDX,
    dna_to_2strand_codons, protein_to_aa_idx,
)
from .prefilter import AA2M11, prefilter_unified_fast, prefilter_unified_cuda
from .dp import (
    compute_3di_comp_bias_cpu,
    fsw3_dual_score_batch_cpu,
    fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast,
    fsw3_traceback_batch_cuda,
    _CUDA_LIB,
)
from .evalue import (
    edge_corrected_area,
    compute_tau_batch_cpu,
    solve_yu_altschul_batch_fast,
    solve_joint_product_mgf_ya_fast,
    score_survivors_batch_numba,
)
from .engine import (
    SPARSE_TOP_K, DENSE_TOP_K, MAX_POSTING_DF, MIN_UNGAPPED_SCORE,
    ParallaxModels, ParallaxIndex, index, search, read_sequences,
)


def blastp(
    query_fasta: str | Path,
    idx: ParallaxIndex | str | Path,
    out_tsv: str | Path | None = None,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    use_joint_channel: bool = True,
    w_3di_max: float = 0.58,
    go: float = 3.8,
    ge: float = 0.55,
    return_stats: bool = False,
):
    """Protein -> Protein (`blastp`) structural-evolutionary search on one unified pipeline."""
    t_total0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)
    if not isinstance(idx, ParallaxIndex):
        idx = ParallaxIndex(idx)

    recs = read_sequences(query_fasta)
    Nq = len(recs)
    q_names = [h for h, _ in recs]
    if Nq == 0 or idx.n_targets == 0:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {"n_queries": Nq, "n_hits_out": 0, "t_total_s": 0.0}) if return_stats else []

    # 1. Encode query proteins (3Di + always-on pooled embeddings)
    t0 = time.perf_counter()
    aa_list = [protein_to_aa_idx(seq) for _, seq in recs]
    q_aa_lens = np.array([len(a) for a in aa_list], dtype=np.int32)
    do_dense = bool(use_joint_channel and (idx.t_emb_c.shape[0] == idx.n_targets))
    if use_joint_channel:
        s3_1, _, cf_l, _, pooled = models.runner.encode_aa_list(aa_list, need_pssm=False, need_pooled=do_dense)
    else:
        s3_1 = [np.zeros(len(a), dtype=np.uint8) for a in aa_list]
        cf_l = [np.zeros(len(a), dtype=np.float32) for a in aa_list]
        pooled = None

    # Embed each length-L protein into phase-0 of stride-3 native kernel layout (fs=500 forbids frameshifts)
    s_lens = (3 * q_aa_lens).astype(np.int64)
    s_offsets = np.zeros(Nq + 1, dtype=np.int64)
    s_offsets[1:] = np.cumsum(s_lens)
    tot_s = int(s_offsets[-1])
    q_aa_flat = np.full(tot_s, STOP_IDX, dtype=np.uint8)
    q_3di_flat = np.zeros(tot_s, dtype=np.uint8)
    q_conf_flat = np.zeros(tot_s, dtype=np.float32)
    for qi, a in enumerate(aa_list):
        if len(a) == 0: continue
        o0 = int(s_offsets[qi]); o1 = int(s_offsets[qi + 1])
        q_aa_flat[o0:o1:3] = a
        q_3di_flat[o0:o1:3] = s3_1[qi]
        q_conf_flat[o0:o1:3] = cf_l[qi]

    q_alpha_joint = (w_3di_max * q_conf_flat).astype(np.float32) if use_joint_channel else np.zeros(tot_s, dtype=np.float32)
    q_alpha_zero = np.zeros(tot_s, dtype=np.float32)
    q_bias = compute_3di_comp_bias_cpu(s_offsets, q_aa_flat, q_3di_flat, MAT3DI_NATS, scale=0.95) if use_joint_channel else np.zeros(tot_s, dtype=np.float32)
    t_encode = time.perf_counter() - t0

    # 2. Unified sparse 1-hit prefilter + always-on dense pooled-embedding retrieval
    t0 = time.perf_counter()
    win_q_idx = np.array([qi for qi in range(Nq) if s_lens[qi] >= 9], dtype=np.int32)
    win_q_off = np.zeros(len(win_q_idx), dtype=np.int32)
    win_q_len = s_lens[win_q_idx].astype(np.int32) if len(win_q_idx) else np.empty(0, dtype=np.int32)

    use_cuda_dp = (str(models.device).startswith("cuda") and _CUDA_LIB is not None and len(win_q_idx) > 0)
    q_gpu = None; t_gpu = None
    if use_cuda_dp:
        t_gpu = idx.get_dp_gpu(models.device)
        q_gpu = {
            "s_offsets": torch.from_numpy(s_offsets).to(models.device),
            "q_aa": torch.from_numpy(q_aa_flat).to(models.device),
            "q_3di": torch.from_numpy(q_3di_flat).to(models.device),
            "q_alpha": torch.from_numpy(q_alpha_joint).to(models.device),
            "q_bias": torch.from_numpy(q_bias).to(models.device),
        }
    csr_gpu = idx.get_csr_gpu(models.device) if use_cuda_dp else None
    if csr_gpu is not None:
        cand_t, _ = prefilter_unified_cuda(
            win_q_idx, win_q_off, win_q_len, q_gpu, t_gpu, csr_gpu,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            idx.n_targets, SPARSE_TOP_K, MAX_POSTING_DF, MIN_UNGAPPED_SCORE, True, use_joint_channel,
        )
    else:
        cand_t, _ = prefilter_unified_fast(
            win_q_idx, win_q_off, win_q_len,
            s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias,
            BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
            idx.m6_ind, idx.m6_t, idx.m6_p, idx.m6s_ind, idx.m6s_t, idx.m6s_p,
            idx.m6a_ind, idx.m6a_t, idx.m6a_p, idx.m6b_ind, idx.m6b_t, idx.m6b_p,
            idx.d5_ind, idx.d5_t, idx.d5_p, idx.d5s_ind, idx.d5s_t, idx.d5s_p,
            idx.n_targets, SPARSE_TOP_K, MAX_POSTING_DF, MIN_UNGAPPED_SCORE, True, use_joint_channel,
        )

    valid_m = cand_t >= 0
    w_ids, _ = np.nonzero(valid_m)
    pair_q = win_q_idx[w_ids].astype(np.int32)
    pair_t = cand_t[valid_m].astype(np.int32)
    pair_off = np.zeros(len(pair_q), dtype=np.int32)
    pair_len = s_lens[pair_q].astype(np.int32) if len(pair_q) else np.empty(0, dtype=np.int32)

    if do_dense and pooled is not None and len(win_q_idx) > 0:
        d_k = min(DENSE_TOP_K, idx.n_targets)
        use_gpu_gemm = str(models.device).startswith("cuda")
        t_emb_m = idx.get_emb_gpu(models.device) if use_gpu_gemm else torch.from_numpy(idx.t_emb_c.astype(np.float32))
        q_mean = idx.t_emb_mean.reshape(1, -1)
        d_pq, d_pt = [], []
        chunk_q = 512 if use_gpu_gemm else 64
        with torch.no_grad():
            for qst in range(0, len(win_q_idx), chunk_q):
                qen = min(len(win_q_idx), qst + chunk_q)
                q_ids = win_q_idx[qst:qen]
                qc = pooled[q_ids] - q_mean
                qc /= np.maximum(np.linalg.norm(qc, axis=-1, keepdims=True), 1e-6)
                qt = torch.from_numpy(qc).to(device=models.device if use_gpu_gemm else "cpu", dtype=t_emb_m.dtype)
                top_idx = torch.topk(torch.mm(qt, t_emb_m.T), k=d_k, dim=1).indices.cpu().numpy()
                d_pq.append(np.repeat(q_ids, d_k))
                d_pt.append(top_idx.reshape(-1).astype(np.int32))
        if d_pq:
            dpq = np.concatenate(d_pq); dpt = np.concatenate(d_pt)
            pair_q = np.concatenate([pair_q, dpq])
            pair_t = np.concatenate([pair_t, dpt])
            pair_off = np.zeros(len(pair_q), dtype=np.int32)
            pair_len = s_lens[pair_q].astype(np.int32)

    if len(pair_q) > 0:
        order = np.lexsort((pair_t, pair_q))
        pq_s, pt_s, pl_s = pair_q[order], pair_t[order], pair_len[order]
        keep = np.empty(len(pq_s), dtype=bool); keep[0] = True
        keep[1:] = (pq_s[1:] != pq_s[:-1]) | (pt_s[1:] != pt_s[:-1])
        pair_q, pair_t, pair_len = pq_s[keep], pt_s[keep], pl_s[keep]
        pair_off = np.zeros(len(pair_q), dtype=np.int32)
    t_prefilter = time.perf_counter() - t0

    # 3. Exact phase-0 protein-to-protein SW DP (fs=500, stop=-500)
    t0 = time.perf_counter()
    fs_prot = 500.0; stop_prot = -500.0
    if use_cuda_dp and len(pair_q) > 0:
        sc_evo, sc_jnt = fsw3_dual_score_batch_cuda(
            pair_q, pair_t, pair_off, pair_len, q_gpu, t_gpu,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, False, use_joint_channel,
        )
    else:
        sc_evo, sc_jnt = fsw3_dual_score_batch_cpu(
            pair_q, pair_t, pair_off, pair_len,
            s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, False, use_joint_channel,
        )
    t_dp = time.perf_counter() - t0

    # 4. Exact branch-and-bound nominal filter + continuous 3-layer E-values + traceback
    t0 = time.perf_counter()
    tau_per_q = compute_tau_batch_cpu(s_offsets, q_aa_flat)
    cal_evo, cal_joint = models.cal_evo, models.cal_joint
    bonf = 2.0 if use_joint_channel else 1.0

    areas_e = np.array([
        edge_corrected_area(float(q_aa_lens[qi]), float(idx.total_aa), idx.n_targets, cal_evo.K0, cal_evo.h_entropy, True)
        for qi in range(Nq)
    ], dtype=np.float64)
    areas_j = np.array([
        edge_corrected_area(float(q_aa_lens[qi]), float(idx.total_aa), idx.n_targets, cal_joint.K0, cal_joint.h_entropy, True)
        for qi in range(Nq)
    ], dtype=np.float64)

    if len(pair_q) > 0:
        inv_sq = 1.0 / np.sqrt(np.maximum(1.0, tau_per_q[pair_q].astype(np.float64)))
        ev_ne = bonf * cal_evo.K0 * areas_e[pair_q] * np.exp(-np.minimum(700.0, (cal_evo.lam0 * inv_sq) * sc_evo.astype(np.float64)))
        if use_joint_channel:
            ev_nj = bonf * cal_joint.K0 * areas_j[pair_q] * np.exp(-np.minimum(700.0, (cal_joint.lam0 * inv_sq) * sc_jnt.astype(np.float64)))
            ev_nm = np.minimum(ev_ne, ev_nj)
        else:
            ev_nm = ev_ne
        nom_idx = np.nonzero(ev_nm <= evalue)[0].astype(np.int32)
    else:
        nom_idx = np.empty(0, dtype=np.int32)

    if len(nom_idx) > 0:
        if use_cuda_dp:
            rev_evo, rev_jnt = fsw3_dual_score_batch_cuda(
                pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx], q_gpu, t_gpu,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, True, use_joint_channel,
            )
        else:
            rev_evo, rev_jnt = fsw3_dual_score_batch_cpu(
                pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
                s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
                idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_prot, stop_prot, True, use_joint_channel,
            )
        lam_ya_ratio = solve_yu_altschul_batch_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
            s_offsets, q_aa_flat, idx.t_offsets, idx.t_aa, idx.t_rvq,
            models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, True,
        )
        lam_3d_ratio = solve_joint_product_mgf_ya_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
            s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS,
            models.aa_bg.astype(np.float64), idx.bg3_f64,
        ) if use_joint_channel else np.ones(len(nom_idx), dtype=np.float32)
    else:
        rev_evo = np.empty(0, dtype=np.float32); rev_jnt = np.empty(0, dtype=np.float32)
        lam_ya_ratio = np.empty(0, dtype=np.float32); lam_3d_ratio = np.empty(0, dtype=np.float32)

    per_q_best = [{} for _ in range(Nq)]
    if len(nom_idx) > 0:
        ev_arr, bits_arr, chj_arr = score_survivors_batch_numba(
            nom_idx, pair_q, pair_t, q_aa_lens, idx.t_offsets,
            sc_evo, sc_jnt, rev_evo, rev_jnt, tau_per_q, lam_ya_ratio, lam_3d_ratio,
            areas_e, areas_j,
            cal_evo.lam0, cal_evo.K0, cal_evo.h_entropy, cal_evo.lam_rev, cal_evo.K_rev,
            cal_joint.lam0, cal_joint.K0, cal_joint.h_entropy, cal_joint.lam_rev, cal_joint.K_rev,
            use_joint_channel, True,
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
        items = sorted(per_q_best[qi].items(), key=lambda x: (x[1][0], -x[1][1]))[:max_target_seqs]
        for ti, (ev, bits, k, ch_j) in items:
            fin_meta.append((qi, ti, ev, bits, k, ch_j))

    out_lines = []
    if fin_meta:
        evo_rows = [i for i, m in enumerate(fin_meta) if not m[5]]
        jnt_rows = [i for i, m in enumerate(fin_meta) if m[5]]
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

        for idx_r, (qi, ti, ev, bits, k, ch_j) in enumerate(fin_meta):
            a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, _ = [int(v) for v in tb_all[idx_r]]
            if alen <= 0: continue
            pident = 100.0 * n_id / float(alen)
            out_lines.append(
                f"{q_names[qi]}\t{idx.names[ti]}\t{pident:.1f}\t{alen}\t{n_mm}\t{n_go}\t"
                f"{a_qs // 3 + 1}\t{a_qe // 3 + 1}\t{a_ts + 1}\t{a_te + 1}\t{ev:.3e}\t{bits:.1f}\n"
            )
    t_evalue_tb = time.perf_counter() - t0
    if out_tsv is not None:
        Path(out_tsv).write_text("".join(out_lines))
    stats = {
        "n_queries": Nq, "n_dp_pairs": int(len(pair_q)),
        "n_nom_survivors": int(len(nom_idx)), "n_hits_out": len(out_lines),
        "t_encode_s": round(t_encode, 3), "t_prefilter_s": round(t_prefilter, 3),
        "t_dp_s": round(t_dp, 3), "t_evalue_tb_s": round(t_evalue_tb, 3),
        "t_total_s": round(time.perf_counter() - t_total0, 3),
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
    use_joint_channel: bool = True,
    return_stats: bool = False,
):
    """Protein -> Translated DNA/RNA (`tblastn`) search with exact search-space E-value rescaling."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)

    q_prots = read_sequences(query_protein_fasta)
    subj_nucs = read_sequences(subject_nuc_fasta)
    if not q_prots or not subj_nucs:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {"n_queries": len(q_prots), "n_hits_out": 0, "t_total_s": 0.0}) if return_stats else []

    prot_len_map = {h: max(1.0, float(len(s))) for h, s in q_prots}
    subj_aa_map = {h: max(1.0, (2.0 * float(len(s))) / 3.0) for h, s in subj_nucs}
    total_subj_aa = float(sum(subj_aa_map.values()))

    with tempfile.TemporaryDirectory(prefix="parallax_tblastn_") as tmpd:
        q_idx = index(query_protein_fasta, Path(tmpd) / "q_prot_idx", models=models)
        q_total_aa = max(1.0, float(q_idx.total_aa))
        min_scale = (min(prot_len_map.values()) / q_total_aa) * (total_subj_aa / max(subj_aa_map.values()))
        max_inv_scale = 1.0 / max(1e-12, min_scale)
        inner_ev = min(1e6, max(evalue, evalue * max(1.0, max_inv_scale) * 1.1))
        inner_max_t = max(max_target_seqs, min(q_idx.n_targets, 5000))
        raw_lines, st = search(
            subject_nuc_fasta, q_idx, out_tsv=None, models=models,
            evalue=inner_ev, max_target_seqs=inner_max_t,
            use_joint_channel=use_joint_channel, keep_nonoverlapping_hsps=True, return_stats=True,
        )

    per_prot: dict[str, list[tuple[float, float, str]]] = {}
    for line in raw_lines:
        cols = line.rstrip("\n").split("\t")
        nuc_id, prot_id = cols[0], cols[1]
        pident, alen, n_mm, n_go = cols[2], cols[3], cols[4], cols[5]
        nuc_s, nuc_e, prot_s, prot_e = cols[6], cols[7], cols[8], cols[9]
        ev_raw, bits_s = float(cols[10]), cols[11]
        scale = (prot_len_map.get(prot_id, 100.0) / q_total_aa) * (total_subj_aa / subj_aa_map.get(nuc_id, 100.0))
        ev_corr = ev_raw * scale
        if ev_corr <= evalue:
            tline = f"{prot_id}\t{nuc_id}\t{pident}\t{alen}\t{n_mm}\t{n_go}\t{prot_s}\t{prot_e}\t{nuc_s}\t{nuc_e}\t{ev_corr:.3e}\t{bits_s}\n"
            per_prot.setdefault(prot_id, []).append((ev_corr, float(bits_s), tline))

    out_lines = []
    for prot_id, _ in q_prots:
        hits = sorted(per_prot.get(prot_id, []), key=lambda x: (x[0], -x[1]))[:max_target_seqs]
        out_lines.extend(h[2] for h in hits)

    if out_tsv is not None:
        Path(out_tsv).write_text("".join(out_lines))
    stats = {
        "n_queries": len(q_prots), "n_subjects": len(subj_nucs),
        "n_hits_out": len(out_lines), "t_total_s": round(time.perf_counter() - t0, 3),
    }
    return (out_lines, stats) if return_stats else out_lines


def tblastx(
    query_nuc_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    use_joint_channel: bool = True,
    return_stats: bool = False,
):
    """Translated DNA/RNA -> Translated DNA/RNA (`tblastx`) searching ALL 6 frames uniformly."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)

    subj_recs = read_sequences(subject_nuc_fasta)
    q_recs = read_sequences(query_nuc_fasta)
    if not subj_recs or not q_recs:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {"n_queries": len(q_recs), "n_hits_out": 0, "t_total_s": 0.0}) if return_stats else []

    def _aa_to_nt(strand: int, ph: int, aa_s: int, aa_e: int, nt_len: int) -> tuple[int, int]:
        if strand == 0:
            return ph + 3 * (aa_s - 1) + 1, ph + 3 * (aa_e - 1) + 3
        return nt_len - (ph + 3 * (aa_s - 1)), nt_len - (ph + 3 * (aa_e - 1) + 2)

    def _write_6f(recs, out_fa: Path) -> dict[str, tuple[str, int, int, int]]:
        meta: dict[str, tuple[str, int, int, int]] = {}
        with open(out_fa, "w") as fw:
            for rid, dna in recs:
                nt_len = len(dna)
                _, fa, _, ra = dna_to_2strand_codons(dna)
                for strand, arr in ((0, fa), (1, ra)):
                    for ph in range(3):
                        fr = arr[ph::3]
                        if len(fr) >= 3:
                            fid = f"{rid}__s{strand}_f{ph}"
                            meta[fid] = (rid, strand, ph, nt_len)
                            pstr = "".join(AA_ALPHABET[a] if a < 20 else ("*" if a == STOP_IDX else "X") for a in fr)
                            fw.write(f">{fid}\n{pstr}\n")
        return meta

    q_len_map = {h: max(1.0, float(len(s))) for h, s in q_recs}
    s_len_map = {h: max(1.0, float(len(s))) for h, s in subj_recs}
    tot_q_nt = float(sum(q_len_map.values()))
    tot_s_nt = float(sum(s_len_map.values()))

    with tempfile.TemporaryDirectory(prefix="parallax_tblastx_") as tmpd:
        tmpd_p = Path(tmpd)
        s_prot_fa = tmpd_p / "subj_6f.faa"
        s_meta = _write_6f(subj_recs, s_prot_fa)
        q_prot_fa = tmpd_p / "query_6f.faa"
        q_meta = _write_6f(q_recs, q_prot_fa)
        if not s_meta or not q_meta:
            if out_tsv: Path(out_tsv).write_text("")
            return ([], {"n_queries": len(q_recs), "n_hits_out": 0, "t_total_s": round(time.perf_counter() - t0, 3)}) if return_stats else []

        # Direction 1: query DNA (frameshift-capable) -> subject 6-frame proteins
        s_idx = index(s_prot_fa, tmpd_p / "subj_idx", models=models)
        raw_fwd, _ = search(
            query_nuc_fasta, s_idx, out_tsv=None, models=models,
            evalue=evalue, max_target_seqs=max_target_seqs * 6,
            use_joint_channel=use_joint_channel, keep_nonoverlapping_hsps=True, return_stats=True,
        )
        # Direction 2: subject DNA (frameshift-capable) -> query 6-frame proteins (bridges subject-side frameshifts!)
        q_idx = index(q_prot_fa, tmpd_p / "query_idx", models=models)
        min_sc = (min(q_len_map.values()) / max(1.0, tot_q_nt)) * (tot_s_nt / max(1.0, max(s_len_map.values())))
        rev_inner_ev = min(1e6, max(evalue, evalue * max(1.0, 1.0 / max(1e-12, min_sc)) * 1.1))
        raw_rev, _ = search(
            subject_nuc_fasta, q_idx, out_tsv=None, models=models,
            evalue=rev_inner_ev, max_target_seqs=max(max_target_seqs * 6, min(q_idx.n_targets, 5000)),
            use_joint_channel=use_joint_channel, keep_nonoverlapping_hsps=True, return_stats=True,
        )

    # Merge both directions, retaining non-overlapping HSPs per (qid, sid) and keeping best E/bits on overlap!
    cand_per_q: dict[str, list[tuple[float, float, str, int, int, int, int, str]]] = {}
    for line in raw_fwd:
        cols = line.rstrip("\n").split("\t")
        qid, sfid = cols[0], cols[1]
        if sfid not in s_meta: continue
        sid, strand, ph, nt_len = s_meta[sfid]
        qs, qe = int(cols[6]), int(cols[7])
        ss, se = _aa_to_nt(strand, ph, int(cols[8]), int(cols[9]), nt_len)
        ev_v, bits_v = float(cols[10]), float(cols[11])
        out_l = f"{qid}\t{sid}\t{cols[2]}\t{cols[3]}\t{cols[4]}\t{cols[5]}\t{qs}\t{qe}\t{ss}\t{se}\t{ev_v:.3e}\t{bits_v:.1f}\n"
        cand_per_q.setdefault(qid, []).append((ev_v, bits_v, sid, qs, qe, ss, se, out_l))

    for line in raw_rev:
        cols = line.rstrip("\n").split("\t")
        sid, qfid = cols[0], cols[1]
        if qfid not in q_meta: continue
        qid, strand, ph, nt_len = q_meta[qfid]
        ss, se = int(cols[6]), int(cols[7])
        qs, qe = _aa_to_nt(strand, ph, int(cols[8]), int(cols[9]), nt_len)
        scale = (q_len_map.get(qid, 100.0) / max(1.0, tot_q_nt)) * (tot_s_nt / s_len_map.get(sid, 100.0))
        ev_v = float(cols[10]) * scale
        bits_v = float(cols[11])
        if ev_v <= evalue:
            out_l = f"{qid}\t{sid}\t{cols[2]}\t{cols[3]}\t{cols[4]}\t{cols[5]}\t{qs}\t{qe}\t{ss}\t{se}\t{ev_v:.3e}\t{bits_v:.1f}\n"
            cand_per_q.setdefault(qid, []).append((ev_v, bits_v, sid, qs, qe, ss, se, out_l))

    out_lines = []
    for qid, _ in q_recs:
        cands = sorted(cand_per_q.get(qid, []), key=lambda x: (x[0], -x[1]))
        kept_by_sid: dict[str, list[tuple[int, int, int, int]]] = {}
        n_q_kept = 0
        for ev_v, bits_v, sid, qs, qe, ss, se, out_l in cands:
            if n_q_kept >= max_target_seqs: break
            qlo, qhi = (qs, qe) if qs <= qe else (qe, qs)
            slo, shi = (ss, se) if ss <= se else (se, ss)
            sp = kept_by_sid.setdefault(sid, [])
            ov_dup = False
            for pq0, pq1, ps0, ps1 in sp:
                ov_q = min(qhi, pq1) - max(qlo, pq0) + 1
                ov_s = min(shi, ps1) - max(slo, ps0) + 1
                if ov_q >= 0.5 * max(1, min(qhi - qlo + 1, pq1 - pq0 + 1)) and ov_s >= 0.5 * max(1, min(shi - slo + 1, ps1 - ps0 + 1)):
                    ov_dup = True; break
            if ov_dup: continue
            sp.append((qlo, qhi, slo, shi))
            out_lines.append(out_l)
            n_q_kept += 1

    if out_tsv is not None:
        Path(out_tsv).write_text("".join(out_lines))
    stats = {
        "n_queries": len(q_recs), "n_subjects": len(subj_recs),
        "n_hits_out": len(out_lines), "t_total_s": round(time.perf_counter() - t0, 3),
    }
    return (out_lines, stats) if return_stats else out_lines
