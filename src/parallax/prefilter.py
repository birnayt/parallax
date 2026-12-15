"""PARALLAX v0.3 Dual-Alphabet Prefilter:
  - Standard DBs (<= 50k proteins): Murphy-11 5-AA (`11111` + `110111`) + 4-3Di (`1111` + `11011` + top-1 neighbor)
  - Large DBs (> 50k proteins, e.g. 571k Swiss-Prot): high-specificity Murphy-11 6-AA (`111111` + `1101111`, 1.77M buckets)
    + 5-3Di (`11111`, 3.20M buckets) -> 11x-20x shorter posting lists, zero abundant-family starvation!
  - Bidirectional 3Di compBias-adjusted ungapped X-drop extension + Top-2 distinct frameshift diagonals.
"""

from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np
from numba import njit, prange
from .tables import AA_ALPHABET, MAT3DI_NATS

V_4MER = 20 ** 4      # 160,000
V_5MER = 20 ** 5      # 3,200,000
V_M11 = 11 ** 5       # 161,051
V_M11_6 = 11 ** 6     # 1,771,561

M11_GROUPS = ["A", "C", "DE", "FYW", "G", "H", "ILVM", "KR", "NQ", "P", "ST"]
AA2M11 = np.full(22, 11, dtype=np.uint8)
for _gi, _grp in enumerate(M11_GROUPS):
    for _ch in _grp:
        AA2M11[AA_ALPHABET.index(_ch)] = _gi

# Derive top-3 structural substitution neighbors purely from our MIT MAT3DI_NATS matrix
TOP3_3DI = np.zeros((20, 3), dtype=np.uint8)
TOP3_3DI_W = np.zeros((20, 3), dtype=np.float32)
for _s in range(20):
    _row = MAT3DI_NATS[_s].copy()
    _row[_s] = -999.0
    _ord = np.argsort(-_row)[:3]
    TOP3_3DI[_s] = _ord
    _sc = max(0.5, float(MAT3DI_NATS[_s, _s]))
    for _k in range(3):
        TOP3_3DI_W[_s, _k] = max(0.0, (float(MAT3DI_NATS[_s, _ord[_k]]) + 0.7) / (_sc + 0.7))


@njit(cache=True)
def build_4mer_csr_numba(t_offsets: np.ndarray, seq_flat: np.ndarray, stride: int = 1, spaced_11011: bool = False):
    Nt = t_offsets.shape[0] - 1
    span = 5 if spaced_11011 else 4
    counts = np.zeros(V_4MER, dtype=np.int32)
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            a0 = int(seq_flat[s + pos]); a1 = int(seq_flat[s + pos + 1])
            a2 = int(seq_flat[s + pos + (3 if spaced_11011 else 2)])
            a3 = int(seq_flat[s + pos + (4 if spaced_11011 else 3)])
            if a0 < 20 and a1 < 20 and a2 < 20 and a3 < 20:
                counts[((a0 * 20 + a1) * 20 + a2) * 20 + a3] += 1
    indptr = np.zeros(V_4MER + 1, dtype=np.int64); tot = 0
    for k in range(V_4MER): indptr[k] = tot; tot += counts[k]
    indptr[V_4MER] = tot
    pt = np.empty(tot, dtype=np.uint32); pp = np.empty(tot, dtype=np.uint16); cur = indptr[:-1].copy()
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            a0 = int(seq_flat[s + pos]); a1 = int(seq_flat[s + pos + 1])
            a2 = int(seq_flat[s + pos + (3 if spaced_11011 else 2)])
            a3 = int(seq_flat[s + pos + (4 if spaced_11011 else 3)])
            if a0 < 20 and a1 < 20 and a2 < 20 and a3 < 20:
                key = ((a0 * 20 + a1) * 20 + a2) * 20 + a3
                i = cur[key]; pt[i] = ti; pp[i] = pos if pos < 65535 else 65535; cur[key] = i + 1
    return indptr, pt, pp


@njit(cache=True)
def build_5mer_3di_csr_numba(t_offsets: np.ndarray, seq_flat: np.ndarray, stride: int = 1):
    Nt = t_offsets.shape[0] - 1
    counts = np.zeros(V_5MER, dtype=np.int32)
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < 5: continue
        for pos in range(0, L - 4, stride):
            a0 = int(seq_flat[s + pos]); a1 = int(seq_flat[s + pos + 1]); a2 = int(seq_flat[s + pos + 2])
            a3 = int(seq_flat[s + pos + 3]); a4 = int(seq_flat[s + pos + 4])
            if a0 < 20 and a1 < 20 and a2 < 20 and a3 < 20 and a4 < 20:
                counts[(((a0 * 20 + a1) * 20 + a2) * 20 + a3) * 20 + a4] += 1
    indptr = np.zeros(V_5MER + 1, dtype=np.int64); tot = 0
    for k in range(V_5MER): indptr[k] = tot; tot += counts[k]
    indptr[V_5MER] = tot
    pt = np.empty(tot, dtype=np.uint32); pp = np.empty(tot, dtype=np.uint16); cur = indptr[:-1].copy()
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < 5: continue
        for pos in range(0, L - 4, stride):
            a0 = int(seq_flat[s + pos]); a1 = int(seq_flat[s + pos + 1]); a2 = int(seq_flat[s + pos + 2])
            a3 = int(seq_flat[s + pos + 3]); a4 = int(seq_flat[s + pos + 4])
            if a0 < 20 and a1 < 20 and a2 < 20 and a3 < 20 and a4 < 20:
                key = (((a0 * 20 + a1) * 20 + a2) * 20 + a3) * 20 + a4
                i = cur[key]; pt[i] = ti; pp[i] = pos if pos < 65535 else 65535; cur[key] = i + 1
    return indptr, pt, pp


@njit(cache=True)
def build_m11_5mer_csr(t_offsets: np.ndarray, t_aa_flat: np.ndarray, aa2m11: np.ndarray, stride: int = 1, spaced: bool = False):
    Nt = t_offsets.shape[0] - 1
    span = 6 if spaced else 5
    counts = np.zeros(V_M11, dtype=np.int32)
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = int(aa2m11[t_aa_flat[s + pos]]); c1 = int(aa2m11[t_aa_flat[s + pos + 1]])
            c2 = int(aa2m11[t_aa_flat[s + pos + (3 if spaced else 2)]])
            c3 = int(aa2m11[t_aa_flat[s + pos + (4 if spaced else 3)]])
            c4 = int(aa2m11[t_aa_flat[s + pos + (5 if spaced else 4)]])
            if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11:
                counts[((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4)] += 1
    indptr = np.zeros(V_M11 + 1, dtype=np.int64); tot = 0
    for k in range(V_M11): indptr[k] = tot; tot += counts[k]
    indptr[V_M11] = tot
    pt = np.empty(tot, dtype=np.uint32); pp = np.empty(tot, dtype=np.uint16); cur = indptr[:-1].copy()
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = int(aa2m11[t_aa_flat[s + pos]]); c1 = int(aa2m11[t_aa_flat[s + pos + 1]])
            c2 = int(aa2m11[t_aa_flat[s + pos + (3 if spaced else 2)]])
            c3 = int(aa2m11[t_aa_flat[s + pos + (4 if spaced else 3)]])
            c4 = int(aa2m11[t_aa_flat[s + pos + (5 if spaced else 4)]])
            if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11:
                k = ((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4)
                i = cur[k]; pt[i] = ti; pp[i] = pos if pos < 65535 else 65535; cur[k] = i + 1
    return indptr, pt, pp


@njit(cache=True)
def build_m11_6mer_csr(t_offsets: np.ndarray, t_aa_flat: np.ndarray, aa2m11: np.ndarray, stride: int = 1, spaced: bool = False):
    Nt = t_offsets.shape[0] - 1
    span = 7 if spaced else 6
    counts = np.zeros(V_M11_6, dtype=np.int32)
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = int(aa2m11[t_aa_flat[s + pos]]); c1 = int(aa2m11[t_aa_flat[s + pos + 1]])
            c2 = int(aa2m11[t_aa_flat[s + pos + (3 if spaced else 2)]])
            c3 = int(aa2m11[t_aa_flat[s + pos + (4 if spaced else 3)]])
            c4 = int(aa2m11[t_aa_flat[s + pos + (5 if spaced else 4)]])
            c5 = int(aa2m11[t_aa_flat[s + pos + (6 if spaced else 5)]])
            if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
                counts[(((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5)] += 1
    indptr = np.zeros(V_M11_6 + 1, dtype=np.int64); tot = 0
    for k in range(V_M11_6): indptr[k] = tot; tot += counts[k]
    indptr[V_M11_6] = tot
    pt = np.empty(tot, dtype=np.uint32); pp = np.empty(tot, dtype=np.uint16); cur = indptr[:-1].copy()
    for ti in range(Nt):
        s = t_offsets[ti]; e = t_offsets[ti + 1]; L = e - s
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = int(aa2m11[t_aa_flat[s + pos]]); c1 = int(aa2m11[t_aa_flat[s + pos + 1]])
            c2 = int(aa2m11[t_aa_flat[s + pos + (3 if spaced else 2)]])
            c3 = int(aa2m11[t_aa_flat[s + pos + (4 if spaced else 3)]])
            c4 = int(aa2m11[t_aa_flat[s + pos + (5 if spaced else 4)]])
            c5 = int(aa2m11[t_aa_flat[s + pos + (6 if spaced else 5)]])
            if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
                k = (((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5)
                i = cur[k]; pt[i] = ti; pp[i] = pos if pos < 65535 else 65535; cur[k] = i + 1
    return indptr, pt, pp


@njit(fastmath=True, cache=True)
def _ungapped_diag_score_dual(q_aa, q_3di, q_al, q_bias, q_pos_nt, t_aa, t_3di, t_bias_u8, t_pos, b62, m3di):
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    has_tb = t_bias_u8.shape[0] == Lt
    sce = 0.0; ble = 0.0; scj = 0.0; blj = 0.0
    qi = q_pos_nt; ti = t_pos
    while qi >= 0 and ti >= 0:
        qa = int(q_aa[qi]); ta = int(t_aa[ti])
        if qa >= 20 or ta >= 20: se = -2.0; sj = -2.0
        else:
            se = b62[ta, qa]; al = q_al[qi]
            bi = (0.5 * (q_bias[qi] + float(t_bias_u8[ti]) * 0.02)) if has_tb else q_bias[qi]
            sj = (1.0 - al) * se + al * (m3di[int(q_3di[qi]), int(t_3di[ti])] - bi)
        sce += se; scj += sj
        if sce > ble: ble = sce
        if scj > blj: blj = scj
        if (ble - sce > 5.5) and (blj - scj > 5.5): break
        qi -= 3; ti -= 1
    sce = 0.0; bre = 0.0; scj = 0.0; brj = 0.0
    qi = q_pos_nt + 3; ti = t_pos + 1
    while qi < Lq and ti < Lt:
        qa = int(q_aa[qi]); ta = int(t_aa[ti])
        if qa >= 20 or ta >= 20: se = -2.0; sj = -2.0
        else:
            se = b62[ta, qa]; al = q_al[qi]
            bi = (0.5 * (q_bias[qi] + float(t_bias_u8[ti]) * 0.02)) if has_tb else q_bias[qi]
            sj = (1.0 - al) * se + al * (m3di[int(q_3di[qi]), int(t_3di[ti])] - bi)
        sce += se; scj += sj
        if sce > bre: bre = sce
        if scj > brj: brj = scj
        if (bre - sce > 5.5) and (brj - scj > 5.5): break
        qi += 3; ti += 1
    ue = ble + bre; uj = blj + brj
    return ue if ue > uj else uj


@njit(fastmath=True, cache=True)
def _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched):
    if seen_stamp[tid] != stamp:
        seen_stamp[tid] = stamp
        b1_sc[tid] = u; b1_diag[tid] = diag; b2_sc[tid] = 0.0; b2_diag[tid] = -999999; last_diag[tid] = diag
        touched[n_touched] = tid
        return n_touched + 1
    last_diag[tid] = diag
    dd1 = abs(diag - b1_diag[tid])
    if dd1 <= 3:
        if u > b1_sc[tid]: b1_sc[tid] = u; b1_diag[tid] = diag
    elif dd1 <= 60:
        if u > b1_sc[tid]:
            b2_sc[tid] = b1_sc[tid]; b2_diag[tid] = b1_diag[tid]; b1_sc[tid] = u; b1_diag[tid] = diag
        elif u > b2_sc[tid]:
            b2_sc[tid] = u; b2_diag[tid] = diag
    elif u > b1_sc[tid]:
        b1_sc[tid] = u; b1_diag[tid] = diag; b2_sc[tid] = 0.0; b2_diag[tid] = -999999
    return n_touched


@njit(parallel=True, fastmath=True, cache=True)
def prefilter_numba_cpu(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat, q_conf_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di,
    aa2m11, top3_3di, top3_3di_w,
    m11_ind, m11_t, m11_p, m11s_ind, m11s_t, m11s_p,
    d4_ind, d4_t, d4_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, two_hit_df, min_u_score, use_aa, use_3di,
):
    W = win_q_idx.shape[0]
    cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
    cand_s = np.zeros((W, top_k_out), dtype=np.float32)
    if W == 0 or n_targets == 0: return cand_t, cand_s
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)

    n_workers = min(32, max(1, W))
    for worker in prange(n_workers):
        b1_sc = np.zeros(n_targets, dtype=np.float32); b2_sc = np.zeros(n_targets, dtype=np.float32)
        b1_diag = np.zeros(n_targets, dtype=np.int32); b2_diag = np.full(n_targets, -999999, dtype=np.int32)
        seen_stamp = np.zeros(n_targets, dtype=np.int32); last_diag = np.full(n_targets, -999999, dtype=np.int32)
        hit_stamp = np.zeros(n_targets, dtype=np.int32); hit_diag = np.full(n_targets, -999999, dtype=np.int32)
        touched = np.empty(n_targets, dtype=np.int32)
        stamp = 0

        for wi in range(worker, W, n_workers):
            stamp += 1; n_touched = 0
            qi = win_q_idx[wi]; q_off = win_q_off[wi]; q_len = win_q_len[wi]
            qs = q_offsets[qi] + q_off
            q_aa_w = q_aa_flat[qs:qs + q_len]; q_3d_w = q_3di_flat[qs:qs + q_len]
            q_al_w = q_alpha_flat[qs:qs + q_len]; q_bi_w = q_bias_flat[qs:qs + q_len]; q_cf_w = q_conf_flat[qs:qs + q_len]

            if use_aa and q_len >= 18:
                for pos in range(0, q_len - 15):
                    c0 = int(aa2m11[q_aa_w[pos]]); c1 = int(aa2m11[q_aa_w[pos + 3]])
                    if c0 >= 11 or c1 >= 11: continue
                    c2 = int(aa2m11[q_aa_w[pos + 6]]); c3 = int(aa2m11[q_aa_w[pos + 9]])
                    c4 = int(aa2m11[q_aa_w[pos + 12]]); c5 = int(aa2m11[q_aa_w[pos + 15]])
                    q_aa_pos = pos // 3
                    if c2 < 11 and c3 < 11 and c4 < 11:
                        k1 = (((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4
                        ls = m11_ind[k1]; le = m11_ind[k1 + 1]; df = le - ls
                        if 0 < df <= max_df:
                            need2 = df > two_hit_df
                            for ip in range(ls, le):
                                tid = int(m11_t[ip]); tpos = int(m11_p[ip]); diag = q_aa_pos - tpos
                                if need2:
                                    if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                    ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                    if ddh > 24: continue
                                if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                                u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                                n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)
                    if c3 < 11 and c4 < 11 and c5 < 11:
                        k2 = (((c0 * 11 + c1) * 11 + c3) * 11 + c4) * 11 + c5
                        ls = m11s_ind[k2]; le = m11s_ind[k2 + 1]; df = le - ls
                        if 0 < df <= max_df:
                            need2 = df > two_hit_df
                            for ip in range(ls, le):
                                tid = int(m11s_t[ip]); tpos = int(m11s_p[ip]); diag = q_aa_pos - tpos
                                if need2:
                                    if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                    ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                    if ddh > 24: continue
                                if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                                u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                                n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)

            if use_3di and q_len >= 15:
                for pos in range(0, q_len - 12):
                    if q_aa_w[pos] >= 20 or q_aa_w[pos + 3] >= 20 or q_aa_w[pos + 6] >= 20 or q_aa_w[pos + 9] >= 20: continue
                    cm = 0.25 * (q_cf_w[pos] + q_cf_w[pos + 3] + q_cf_w[pos + 6] + q_cf_w[pos + 9])
                    if cm < 0.25: continue
                    s0 = int(q_3d_w[pos]); s1 = int(q_3d_w[pos + 3]); s2 = int(q_3d_w[pos + 6]); s3 = int(q_3d_w[pos + 9])
                    q_aa_pos = pos // 3
                    for m_slot in range(5):
                        if m_slot == 0: k = ((s0 * 20 + s1) * 20 + s2) * 20 + s3
                        elif m_slot == 1:
                            if top3_3di_w[s0, 0] < 0.35: continue
                            k = ((int(top3_3di[s0, 0]) * 20 + s1) * 20 + s2) * 20 + s3
                        elif m_slot == 2:
                            if top3_3di_w[s1, 0] < 0.35: continue
                            k = ((s0 * 20 + int(top3_3di[s1, 0])) * 20 + s2) * 20 + s3
                        elif m_slot == 3:
                            if top3_3di_w[s2, 0] < 0.35: continue
                            k = ((s0 * 20 + s1) * 20 + int(top3_3di[s2, 0])) * 20 + s3
                        else:
                            if top3_3di_w[s3, 0] < 0.35: continue
                            k = ((s0 * 20 + s1) * 20 + s2) * 20 + int(top3_3di[s3, 0])
                        ls = d4_ind[k]; le = d4_ind[k + 1]; df = le - ls
                        if 0 < df <= max_df:
                            need2 = df > two_hit_df
                            for ip in range(ls, le):
                                tid = int(d4_t[ip]); tpos = int(d4_p[ip]); diag = q_aa_pos - tpos
                                if need2:
                                    if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                    ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                    if ddh > 24: continue
                                if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                                u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                                n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)

                    if q_aa_w[pos + 12] < 20:
                        s4 = int(q_3d_w[pos + 12])
                        k_sp = ((s0 * 20 + s1) * 20 + s3) * 20 + s4
                        ls = d5s_ind[k_sp]; le = d5s_ind[k_sp + 1]; df = le - ls
                        if 0 < df <= max_df:
                            need2 = df > two_hit_df
                            for ip in range(ls, le):
                                tid = int(d5s_t[ip]); tpos = int(d5s_p[ip]); diag = q_aa_pos - tpos
                                if need2:
                                    if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                    ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                    if ddh > 24: continue
                                if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                                u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                                n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)

            bt = cand_t[wi]; bs = cand_s[wi]
            nk = 0; mi = 0; mv = 0.0
            for ti_i in range(n_touched):
                tid = touched[ti_i]
                sc = b1_sc[tid] + (0.65 * b2_sc[tid] if b2_sc[tid] > 2.8 else 0.0)
                if sc < min_u_score: continue
                if nk < top_k_out:
                    bt[nk] = tid; bs[nk] = sc; nk += 1
                    if nk == top_k_out:
                        mv = bs[0]; mi = 0
                        for k in range(1, top_k_out):
                            if bs[k] < mv: mv = bs[k]; mi = k
                elif sc > mv:
                    bt[mi] = tid; bs[mi] = sc
                    mv = bs[0]; mi = 0
                    for k in range(1, top_k_out):
                        if bs[k] < mv: mv = bs[k]; mi = k
    return cand_t, cand_s


@njit(parallel=True, fastmath=True, cache=True)
def prefilter_large_numba_cpu(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat, q_conf_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, d5_ind, d5_t, d5_p,
    n_targets, top_k_out, max_df, two_hit_df, min_u_score, use_aa, use_3di,
):
    W = win_q_idx.shape[0]
    cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
    cand_s = np.zeros((W, top_k_out), dtype=np.float32)
    if W == 0 or n_targets == 0: return cand_t, cand_s
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    n_workers = min(32, max(1, W))
    for worker in prange(n_workers):
        b1_sc = np.zeros(n_targets, dtype=np.float32); b2_sc = np.zeros(n_targets, dtype=np.float32)
        b1_diag = np.zeros(n_targets, dtype=np.int32); b2_diag = np.full(n_targets, -999999, dtype=np.int32)
        seen_stamp = np.zeros(n_targets, dtype=np.int32); last_diag = np.full(n_targets, -999999, dtype=np.int32)
        hit_stamp = np.zeros(n_targets, dtype=np.int32); hit_diag = np.full(n_targets, -999999, dtype=np.int32)
        touched = np.empty(n_targets, dtype=np.int32); stamp = 0
        for wi in range(worker, W, n_workers):
            stamp += 1; n_touched = 0
            qi = win_q_idx[wi]; q_off = win_q_off[wi]; q_len = win_q_len[wi]
            qs = q_offsets[qi] + q_off
            q_aa_w = q_aa_flat[qs:qs + q_len]; q_3d_w = q_3di_flat[qs:qs + q_len]
            q_al_w = q_alpha_flat[qs:qs + q_len]; q_bi_w = q_bias_flat[qs:qs + q_len]; q_cf_w = q_conf_flat[qs:qs + q_len]
            if use_aa and q_len >= 21:
                for pos in range(0, q_len - 18):
                    c0 = int(aa2m11[q_aa_w[pos]]); c1 = int(aa2m11[q_aa_w[pos + 3]])
                    if c0 >= 11 or c1 >= 11: continue
                    c2 = int(aa2m11[q_aa_w[pos + 6]]); c3 = int(aa2m11[q_aa_w[pos + 9]])
                    c4 = int(aa2m11[q_aa_w[pos + 12]]); c5 = int(aa2m11[q_aa_w[pos + 15]]); c6 = int(aa2m11[q_aa_w[pos + 18]])
                    q_aa_pos = pos // 3
                    if c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
                        k1 = ((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5
                        ls = m6_ind[k1]; le = m6_ind[k1 + 1]; df = le - ls
                        if 0 < df <= max_df:
                            need2 = df > two_hit_df
                            for ip in range(ls, le):
                                tid = int(m6_t[ip]); tpos = int(m6_p[ip]); diag = q_aa_pos - tpos
                                if need2:
                                    if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                    ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                    if ddh > 24: continue
                                if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                                u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                                n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)
                    if c3 < 11 and c4 < 11 and c5 < 11 and c6 < 11:
                        k2 = ((((c0 * 11 + c1) * 11 + c3) * 11 + c4) * 11 + c5) * 11 + c6
                        ls = m6s_ind[k2]; le = m6s_ind[k2 + 1]; df = le - ls
                        if 0 < df <= max_df:
                            need2 = df > two_hit_df
                            for ip in range(ls, le):
                                tid = int(m6s_t[ip]); tpos = int(m6s_p[ip]); diag = q_aa_pos - tpos
                                if need2:
                                    if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                    ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                    if ddh > 24: continue
                                if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                                u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                                n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)
            if use_3di and q_len >= 15:
                for pos in range(0, q_len - 12):
                    if q_aa_w[pos] >= 20 or q_aa_w[pos + 3] >= 20 or q_aa_w[pos + 6] >= 20 or q_aa_w[pos + 9] >= 20 or q_aa_w[pos + 12] >= 20: continue
                    cm = 0.2 * (q_cf_w[pos] + q_cf_w[pos + 3] + q_cf_w[pos + 6] + q_cf_w[pos + 9] + q_cf_w[pos + 12])
                    if cm < 0.25: continue
                    s0 = int(q_3d_w[pos]); s1 = int(q_3d_w[pos + 3]); s2 = int(q_3d_w[pos + 6]); s3 = int(q_3d_w[pos + 9]); s4 = int(q_3d_w[pos + 12])
                    k5 = (((s0 * 20 + s1) * 20 + s2) * 20 + s3) * 20 + s4
                    ls = d5_ind[k5]; le = d5_ind[k5 + 1]; df = le - ls
                    if 0 < df <= max_df:
                        need2 = df > two_hit_df
                        q_aa_pos = pos // 3
                        for ip in range(ls, le):
                            tid = int(d5_t[ip]); tpos = int(d5_p[ip]); diag = q_aa_pos - tpos
                            if need2:
                                if hit_stamp[tid] != stamp: hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue
                                ddh = abs(diag - hit_diag[tid]); hit_diag[tid] = diag
                                if ddh > 24: continue
                            if seen_stamp[tid] == stamp and abs(diag - last_diag[tid]) <= 2: continue
                            ts = t_offsets[tid]; te = t_offsets[tid + 1]
                            tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
                            u = _ungapped_diag_score_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], tb_s, tpos, b62, m3di)
                            n_touched = _update_top2_diag(tid, diag, u, stamp, seen_stamp, b1_sc, b1_diag, b2_sc, b2_diag, last_diag, touched, n_touched)
            bt = cand_t[wi]; bs = cand_s[wi]; nk = 0; mi = 0; mv = 0.0
            for ti_i in range(n_touched):
                tid = touched[ti_i]
                sc = b1_sc[tid] + (0.65 * b2_sc[tid] if b2_sc[tid] > 2.8 else 0.0)
                if sc < min_u_score: continue
                if nk < top_k_out:
                    bt[nk] = tid; bs[nk] = sc; nk += 1
                    if nk == top_k_out:
                        mv = bs[0]; mi = 0
                        for k in range(1, top_k_out):
                            if bs[k] < mv: mv = bs[k]; mi = k
                elif sc > mv:
                    bt[mi] = tid; bs[mi] = sc; mv = bs[0]; mi = 0
                    for k in range(1, top_k_out):
                        if bs[k] < mv: mv = bs[k]; mi = k
    return cand_t, cand_s


_FAST_PREF_LIB = None
_FAST_SO = Path(__file__).with_name("libparallax_fast.so")
if _FAST_SO.exists():
    try:
        _FAST_PREF_LIB = ctypes.CDLL(str(_FAST_SO))
        _FAST_PREF_LIB.prefilter_v4_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        _FAST_PREF_LIB.prefilter_v5_large_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
    except (OSError, AttributeError):
        _FAST_PREF_LIB = None


def prefilter_dual_fast(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat, q_conf_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di,
    aa2m11, top3_3di, top3_3di_w,
    m11_ind, m11_t, m11_p, m11s_ind, m11s_t, m11s_p,
    d4_ind, d4_t, d4_p, d5s_ind, d5s_t, d5s_p,
    n_targets: int, top_k_out: int, max_df: int, two_hit_df: int, min_u_score: float,
    use_aa: bool, use_3di: bool,
):
    W = int(win_q_idx.shape[0])
    if _FAST_PREF_LIB is not None and W > 0:
        win_q_idx = np.ascontiguousarray(win_q_idx, dtype=np.int32)
        win_q_off = np.ascontiguousarray(win_q_off, dtype=np.int32)
        win_q_len = np.ascontiguousarray(win_q_len, dtype=np.int32)
        q_offsets = np.ascontiguousarray(q_offsets, dtype=np.int64)
        q_aa_flat = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        q_3di_flat = np.ascontiguousarray(q_3di_flat, dtype=np.uint8)
        q_alpha_flat = np.ascontiguousarray(q_alpha_flat, dtype=np.float32)
        q_bias_flat = np.ascontiguousarray(q_bias_flat, dtype=np.float32)
        q_conf_flat = np.ascontiguousarray(q_conf_flat, dtype=np.float32)
        t_offsets = np.ascontiguousarray(t_offsets, dtype=np.int64)
        t_aa_flat = np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        t_3di_flat = np.ascontiguousarray(t_3di_flat, dtype=np.uint8)
        t_bias_c = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if (t_bias_flat is not None and len(t_bias_flat) == len(t_aa_flat)) else None
        tb_ptr = t_bias_c.ctypes.data if t_bias_c is not None else 0
        b62 = np.ascontiguousarray(b62, dtype=np.float32)
        m3di = np.ascontiguousarray(m3di, dtype=np.float32)
        cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
        cand_s = np.zeros((W, top_k_out), dtype=np.float32)
        _FAST_PREF_LIB.prefilter_v4_cpp(
            W, win_q_idx.ctypes.data, win_q_off.ctypes.data, win_q_len.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data, q_conf_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data, tb_ptr,
            b62.ctypes.data, m3di.ctypes.data,
            aa2m11.ctypes.data, top3_3di.ctypes.data, top3_3di_w.ctypes.data,
            m11_ind.ctypes.data, m11_t.ctypes.data, m11_p.ctypes.data,
            m11s_ind.ctypes.data, m11s_t.ctypes.data, m11s_p.ctypes.data,
            d4_ind.ctypes.data, d4_t.ctypes.data, d4_p.ctypes.data,
            d5s_ind.ctypes.data, d5s_t.ctypes.data, d5s_p.ctypes.data,
            int(n_targets), int(top_k_out), int(max_df), int(two_hit_df),
            float(min_u_score), 1 if use_aa else 0, 1 if use_3di else 0,
            cand_t.ctypes.data, cand_s.ctypes.data,
        )
        return cand_t, cand_s
    tb_arr = t_bias_flat if t_bias_flat is not None else np.empty(0, dtype=np.uint8)
    return prefilter_numba_cpu(
        win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat, q_conf_flat,
        t_offsets, t_aa_flat, t_3di_flat, tb_arr, b62, m3di,
        aa2m11, top3_3di, top3_3di_w,
        m11_ind, m11_t, m11_p, m11s_ind, m11s_t, m11s_p,
        d4_ind, d4_t, d4_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, two_hit_df, min_u_score, use_aa, use_3di,
    )


def prefilter_large_fast(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat, q_conf_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, d5_ind, d5_t, d5_p,
    n_targets: int, top_k_out: int, max_df: int, two_hit_df: int, min_u_score: float,
    use_aa: bool, use_3di: bool,
):
    W = int(win_q_idx.shape[0])
    if _FAST_PREF_LIB is not None and W > 0:
        win_q_idx = np.ascontiguousarray(win_q_idx, dtype=np.int32)
        win_q_off = np.ascontiguousarray(win_q_off, dtype=np.int32)
        win_q_len = np.ascontiguousarray(win_q_len, dtype=np.int32)
        q_offsets = np.ascontiguousarray(q_offsets, dtype=np.int64)
        q_aa_flat = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        q_3di_flat = np.ascontiguousarray(q_3di_flat, dtype=np.uint8)
        q_alpha_flat = np.ascontiguousarray(q_alpha_flat, dtype=np.float32)
        q_bias_flat = np.ascontiguousarray(q_bias_flat, dtype=np.float32)
        q_conf_flat = np.ascontiguousarray(q_conf_flat, dtype=np.float32)
        t_offsets = np.ascontiguousarray(t_offsets, dtype=np.int64)
        t_aa_flat = np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        t_3di_flat = np.ascontiguousarray(t_3di_flat, dtype=np.uint8)
        t_bias_c = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if (t_bias_flat is not None and len(t_bias_flat) == len(t_aa_flat)) else None
        tb_ptr = t_bias_c.ctypes.data if t_bias_c is not None else 0
        b62 = np.ascontiguousarray(b62, dtype=np.float32)
        m3di = np.ascontiguousarray(m3di, dtype=np.float32)
        cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
        cand_s = np.zeros((W, top_k_out), dtype=np.float32)
        _FAST_PREF_LIB.prefilter_v5_large_cpp(
            W, win_q_idx.ctypes.data, win_q_off.ctypes.data, win_q_len.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data, q_conf_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data, tb_ptr,
            b62.ctypes.data, m3di.ctypes.data, aa2m11.ctypes.data,
            m6_ind.ctypes.data, m6_t.ctypes.data, m6_p.ctypes.data,
            m6s_ind.ctypes.data, m6s_t.ctypes.data, m6s_p.ctypes.data,
            d5_ind.ctypes.data, d5_t.ctypes.data, d5_p.ctypes.data,
            int(n_targets), int(top_k_out), int(max_df), int(two_hit_df),
            float(min_u_score), 1 if use_aa else 0, 1 if use_3di else 0,
            cand_t.ctypes.data, cand_s.ctypes.data,
        )
        return cand_t, cand_s
    tb_arr = t_bias_flat if t_bias_flat is not None else np.empty(0, dtype=np.uint8)
    return prefilter_large_numba_cpu(
        win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat, q_conf_flat,
        t_offsets, t_aa_flat, t_3di_flat, tb_arr, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, d5_ind, d5_t, d5_p,
        n_targets, top_k_out, max_df, two_hit_df, min_u_score, use_aa, use_3di,
    )
