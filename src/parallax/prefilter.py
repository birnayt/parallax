"""PARALLAX v0.5 Unified Dual-Alphabet Prefilter (6-M11 + 5-3Di, uniform 1-hit).
Uses one single indexing and seeding recipe across all database sizes with smooth continuous
secondary-diagonal accumulation and automatic Numba fallback if libparallax_fast.so is absent.
"""

from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np
from numba import njit, prange
from .tables import AA_ALPHABET

# Murphy-11 reduced amino-acid alphabet (11 physico-chemical equivalence classes)
M11_GROUPS = ["LVIM", "C", "A", "G", "S", "T", "P", "FYW", "EDNQ", "KR", "H"]
AA2M11 = np.full(22, 11, dtype=np.uint8)
for _gi, _grp in enumerate(M11_GROUPS):
    for _ch in _grp:
        AA2M11[AA_ALPHABET.index(_ch)] = _gi


@njit(cache=True)
def build_m11_6mer_csr(t_offsets: np.ndarray, t_aa_flat: np.ndarray, aa2m11: np.ndarray, stride: int = 1, spaced: bool = False):
    """Build CSR index over 11^6 = 1,771,561 Murphy-11 6-mers (contiguous 111111 or spaced 1101111)."""
    K = 1771561
    Nt = t_offsets.shape[0] - 1
    span = 7 if spaced else 6
    counts = np.zeros(K, dtype=np.int64)
    for ti in range(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = aa2m11[t_aa_flat[ts + pos]]; c1 = aa2m11[t_aa_flat[ts + pos + 1]]
            if spaced:
                c2 = aa2m11[t_aa_flat[ts + pos + 3]]; c3 = aa2m11[t_aa_flat[ts + pos + 4]]
                c4 = aa2m11[t_aa_flat[ts + pos + 5]]; c5 = aa2m11[t_aa_flat[ts + pos + 6]]
            else:
                c2 = aa2m11[t_aa_flat[ts + pos + 2]]; c3 = aa2m11[t_aa_flat[ts + pos + 3]]
                c4 = aa2m11[t_aa_flat[ts + pos + 4]]; c5 = aa2m11[t_aa_flat[ts + pos + 5]]
            if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
                counts[((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5] += 1
    indptr = np.zeros(K + 1, dtype=np.int64)
    for k in range(K): indptr[k + 1] = indptr[k] + counts[k]
    tot = indptr[K]
    pt = np.empty(tot, dtype=np.uint32)
    pp = np.empty(tot, dtype=np.uint16)
    cur = indptr[:-1].copy()
    for ti in range(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = aa2m11[t_aa_flat[ts + pos]]; c1 = aa2m11[t_aa_flat[ts + pos + 1]]
            if spaced:
                c2 = aa2m11[t_aa_flat[ts + pos + 3]]; c3 = aa2m11[t_aa_flat[ts + pos + 4]]
                c4 = aa2m11[t_aa_flat[ts + pos + 5]]; c5 = aa2m11[t_aa_flat[ts + pos + 6]]
            else:
                c2 = aa2m11[t_aa_flat[ts + pos + 2]]; c3 = aa2m11[t_aa_flat[ts + pos + 3]]
                c4 = aa2m11[t_aa_flat[ts + pos + 4]]; c5 = aa2m11[t_aa_flat[ts + pos + 5]]
            if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
                k = ((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5
                idx = cur[k]; pt[idx] = ti; pp[idx] = pos if pos < 65535 else 65535; cur[k] = idx + 1
    return indptr, pt, pp


@njit(cache=True)
def build_5mer_3di_csr_numba(t_offsets: np.ndarray, seq_flat: np.ndarray, stride: int = 1, spaced: bool = False):
    """Build CSR index over 20^5 = 3,200,000 3Di 5-mers (contiguous 11111 or spaced 110111)."""
    K = 3200000
    Nt = t_offsets.shape[0] - 1
    span = 6 if spaced else 5
    counts = np.zeros(K, dtype=np.int64)
    for ti in range(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            s0 = seq_flat[ts + pos]; s1 = seq_flat[ts + pos + 1]
            if spaced:
                s2 = seq_flat[ts + pos + 3]; s3 = seq_flat[ts + pos + 4]; s4 = seq_flat[ts + pos + 5]
            else:
                s2 = seq_flat[ts + pos + 2]; s3 = seq_flat[ts + pos + 3]; s4 = seq_flat[ts + pos + 4]
            if s0 < 20 and s1 < 20 and s2 < 20 and s3 < 20 and s4 < 20:
                counts[(((s0 * 20 + s1) * 20 + s2) * 20 + s3) * 20 + s4] += 1
    indptr = np.zeros(K + 1, dtype=np.int64)
    for k in range(K): indptr[k + 1] = indptr[k] + counts[k]
    tot = indptr[K]
    pt = np.empty(tot, dtype=np.uint32)
    pp = np.empty(tot, dtype=np.uint16)
    cur = indptr[:-1].copy()
    for ti in range(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            s0 = seq_flat[ts + pos]; s1 = seq_flat[ts + pos + 1]
            if spaced:
                s2 = seq_flat[ts + pos + 3]; s3 = seq_flat[ts + pos + 4]; s4 = seq_flat[ts + pos + 5]
            else:
                s2 = seq_flat[ts + pos + 2]; s3 = seq_flat[ts + pos + 3]; s4 = seq_flat[ts + pos + 4]
            if s0 < 20 and s1 < 20 and s2 < 20 and s3 < 20 and s4 < 20:
                k = (((s0 * 20 + s1) * 20 + s2) * 20 + s3) * 20 + s4
                idx = cur[k]; pt[idx] = ti; pp[idx] = pos if pos < 65535 else 65535; cur[k] = idx + 1
    return indptr, pt, pp


@njit(cache=True)
def _ungapped_diag_dual(
    q_aa, q_3d, q_al, q_bi, q_len, q_pos, t_aa, t_3d, t_bi, has_tb, t_len, t_pos, b62, m3di,
) -> float:
    ble = 0.0; sce = 0.0; blj = 0.0; scj = 0.0
    qi = q_pos; tj = t_pos
    while qi >= 0 and tj >= 0:
        qa = int(q_aa[qi]); ta = int(t_aa[tj])
        if qa >= 20 or ta >= 20:
            se = -2.0; sj = -2.0
        else:
            se = float(b62[qa, ta]); al = float(q_al[qi])
            if al > 0.0:
                bv = (0.5 * (float(q_bi[qi]) + float(t_bi[tj]) * 0.02)) if has_tb else float(q_bi[qi])
                sj = (1.0 - al) * se + al * (float(m3di[int(q_3d[qi]), int(t_3d[tj])]) - bv)
            else:
                sj = se
        sce += se; scj += sj
        if sce > ble: ble = sce
        if scj > blj: blj = scj
        if (ble - sce > 5.5) and (blj - scj > 5.5): break
        qi -= 3; tj -= 1
    bre = 0.0; sce = 0.0; brj = 0.0; scj = 0.0
    qi = q_pos + 3; tj = t_pos + 1
    while qi < q_len and tj < t_len:
        qa = int(q_aa[qi]); ta = int(t_aa[tj])
        if qa >= 20 or ta >= 20:
            se = -2.0; sj = -2.0
        else:
            se = float(b62[qa, ta]); al = float(q_al[qi])
            if al > 0.0:
                bv = (0.5 * (float(q_bi[qi]) + float(t_bi[tj]) * 0.02)) if has_tb else float(q_bi[qi])
                sj = (1.0 - al) * se + al * (float(m3di[int(q_3d[qi]), int(t_3d[tj])]) - bv)
            else:
                sj = se
        sce += se; scj += sj
        if sce > bre: bre = sce
        if scj > brj: brj = scj
        if (bre - sce > 5.5) and (brj - scj > 5.5): break
        qi += 3; tj += 1
    ue = ble + bre; uj = blj + brj
    return ue if ue > uj else uj


@njit(parallel=True, cache=True)
def prefilter_unified_numba(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat,
    b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets: int, top_k_out: int, max_df: int, min_u_score: float,
    use_aa: bool, use_3di: bool,
):
    W = win_q_idx.shape[0]
    cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
    cand_s = np.zeros((W, top_k_out), dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]

    for wi in prange(W):
        qi = win_q_idx[wi]; q_off = win_q_off[wi]; q_len = win_q_len[wi]
        qs = q_offsets[qi] + q_off
        q_aa_w = q_aa_flat[qs : qs + q_len]; q_3d_w = q_3di_flat[qs : qs + q_len]
        q_al_w = q_alpha_flat[qs : qs + q_len]; q_bi_w = q_bias_flat[qs : qs + q_len]

        b1_sc = np.zeros(n_targets, dtype=np.float32)
        b2_sc = np.zeros(n_targets, dtype=np.float32)
        b1_dg = np.zeros(n_targets, dtype=np.int32)
        seen = np.zeros(n_targets, dtype=np.uint8)
        last_dg = np.full(n_targets, -999999, dtype=np.int32)
        touched = np.empty(n_targets, dtype=np.int32)
        n_t = 0

        if use_aa and q_len >= 18:
            for pos in range(q_len - 15):
                c0 = int(aa2m11[q_aa_w[pos]])
                if c0 >= 11: continue
                c1 = int(aa2m11[q_aa_w[pos + 3]])
                if c1 >= 11: continue
                c2 = int(aa2m11[q_aa_w[pos + 6]]); c3 = int(aa2m11[q_aa_w[pos + 9]])
                c4 = int(aa2m11[q_aa_w[pos + 12]]); c5 = int(aa2m11[q_aa_w[pos + 15]])
                q_aa_pos = pos // 3
                if c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
                    k1 = ((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5
                    ls = m6_ind[k1]; le = m6_ind[k1 + 1]; df = le - ls
                    if 0 < df <= max_df:
                        for idx in range(ls, le):
                            tid = int(m6_t[idx]); tpos = int(m6_p[idx]); diag = q_aa_pos - tpos
                            if seen[tid] != 0 and abs(diag - last_dg[tid]) <= 2: continue
                            ts = t_offsets[tid]; te = t_offsets[tid + 1]
                            u = _ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], t_bias_flat[ts:te] if has_tb else t_bias_flat, has_tb, te - ts, tpos, b62, m3di)
                            if seen[tid] == 0:
                                seen[tid] = 1; b1_sc[tid] = u; b1_dg[tid] = diag; last_dg[tid] = diag; touched[n_t] = tid; n_t += 1
                            else:
                                last_dg[tid] = diag; dd1 = abs(diag - b1_dg[tid])
                                if dd1 <= 3:
                                    if u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag
                                elif dd1 <= 60:
                                    if u > b1_sc[tid]: b2_sc[tid] = b1_sc[tid]; b1_sc[tid] = u; b1_dg[tid] = diag
                                    elif u > b2_sc[tid]: b2_sc[tid] = u
                                elif u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag; b2_sc[tid] = 0.0
                if pos + 18 < q_len:
                    c6 = int(aa2m11[q_aa_w[pos + 18]])
                    if c3 < 11 and c4 < 11 and c5 < 11 and c6 < 11:
                        k2 = ((((c0 * 11 + c1) * 11 + c3) * 11 + c4) * 11 + c5) * 11 + c6
                        ls = m6s_ind[k2]; le = m6s_ind[k2 + 1]; df = le - ls
                        if 0 < df <= max_df:
                            for idx in range(ls, le):
                                tid = int(m6s_t[idx]); tpos = int(m6s_p[idx]); diag = q_aa_pos - tpos
                                if seen[tid] != 0 and abs(diag - last_dg[tid]) <= 2: continue
                                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                                u = _ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], t_bias_flat[ts:te] if has_tb else t_bias_flat, has_tb, te - ts, tpos, b62, m3di)
                                if seen[tid] == 0:
                                    seen[tid] = 1; b1_sc[tid] = u; b1_dg[tid] = diag; last_dg[tid] = diag; touched[n_t] = tid; n_t += 1
                                else:
                                    last_dg[tid] = diag; dd1 = abs(diag - b1_dg[tid])
                                    if dd1 <= 3:
                                        if u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag
                                    elif dd1 <= 60:
                                        if u > b1_sc[tid]: b2_sc[tid] = b1_sc[tid]; b1_sc[tid] = u; b1_dg[tid] = diag
                                        elif u > b2_sc[tid]: b2_sc[tid] = u
                                    elif u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag; b2_sc[tid] = 0.0

        if use_3di and q_len >= 15:
            for pos in range(q_len - 12):
                if q_aa_w[pos] >= 20 or q_aa_w[pos + 3] >= 20 or q_aa_w[pos + 6] >= 20 or q_aa_w[pos + 9] >= 20 or q_aa_w[pos + 12] >= 20:
                    continue
                s0 = int(q_3d_w[pos]); s1 = int(q_3d_w[pos + 3]); s2 = int(q_3d_w[pos + 6]); s3 = int(q_3d_w[pos + 9]); s4 = int(q_3d_w[pos + 12])
                q_aa_pos = pos // 3
                k5 = (((s0 * 20 + s1) * 20 + s2) * 20 + s3) * 20 + s4
                ls = d5_ind[k5]; le = d5_ind[k5 + 1]; df = le - ls
                if 0 < df <= max_df:
                    for idx in range(ls, le):
                        tid = int(d5_t[idx]); tpos = int(d5_p[idx]); diag = q_aa_pos - tpos
                        if seen[tid] != 0 and abs(diag - last_dg[tid]) <= 2: continue
                        ts = t_offsets[tid]; te = t_offsets[tid + 1]
                        u = _ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], t_bias_flat[ts:te] if has_tb else t_bias_flat, has_tb, te - ts, tpos, b62, m3di)
                        if seen[tid] == 0:
                            seen[tid] = 1; b1_sc[tid] = u; b1_dg[tid] = diag; last_dg[tid] = diag; touched[n_t] = tid; n_t += 1
                        else:
                            last_dg[tid] = diag; dd1 = abs(diag - b1_dg[tid])
                            if dd1 <= 3:
                                if u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag
                            elif dd1 <= 60:
                                if u > b1_sc[tid]: b2_sc[tid] = b1_sc[tid]; b1_sc[tid] = u; b1_dg[tid] = diag
                                elif u > b2_sc[tid]: b2_sc[tid] = u
                            elif u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag; b2_sc[tid] = 0.0
                if pos + 15 < q_len and q_aa_w[pos + 15] < 20:
                    s5 = int(q_3d_w[pos + 15])
                    k5s = (((s0 * 20 + s1) * 20 + s3) * 20 + s4) * 20 + s5
                    ls = d5s_ind[k5s]; le = d5s_ind[k5s + 1]; df = le - ls
                    if 0 < df <= max_df:
                        for idx in range(ls, le):
                            tid = int(d5s_t[idx]); tpos = int(d5s_p[idx]); diag = q_aa_pos - tpos
                            if seen[tid] != 0 and abs(diag - last_dg[tid]) <= 2: continue
                            ts = t_offsets[tid]; te = t_offsets[tid + 1]
                            u = _ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, t_aa_flat[ts:te], t_3di_flat[ts:te], t_bias_flat[ts:te] if has_tb else t_bias_flat, has_tb, te - ts, tpos, b62, m3di)
                            if seen[tid] == 0:
                                seen[tid] = 1; b1_sc[tid] = u; b1_dg[tid] = diag; last_dg[tid] = diag; touched[n_t] = tid; n_t += 1
                            else:
                                last_dg[tid] = diag; dd1 = abs(diag - b1_dg[tid])
                                if dd1 <= 3:
                                    if u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag
                                elif dd1 <= 60:
                                    if u > b1_sc[tid]: b2_sc[tid] = b1_sc[tid]; b1_sc[tid] = u; b1_dg[tid] = diag
                                    elif u > b2_sc[tid]: b2_sc[tid] = u
                                elif u > b1_sc[tid]: b1_sc[tid] = u; b1_dg[tid] = diag; b2_sc[tid] = 0.0

        nk = 0; mi = 0; mv = 0.0
        for ti_i in range(n_t):
            tid = touched[ti_i]
            b2 = float(b2_sc[tid])
            sc = float(b1_sc[tid]) + 0.65 * (b2 * b2) / (b2 + 2.8)
            if sc < min_u_score: continue
            if nk < top_k_out:
                cand_t[wi, nk] = tid; cand_s[wi, nk] = sc; nk += 1
                if nk == top_k_out:
                    mv = cand_s[wi, 0]; mi = 0
                    for k in range(1, top_k_out):
                        if cand_s[wi, k] < mv: mv = cand_s[wi, k]; mi = k
            elif sc > mv:
                cand_t[wi, mi] = tid; cand_s[wi, mi] = sc; mv = cand_s[wi, 0]; mi = 0
                for k in range(1, top_k_out):
                    if cand_s[wi, k] < mv: mv = cand_s[wi, k]; mi = k
    return cand_t, cand_s


_FAST_PREF_LIB = None
_PREF_SO = Path(__file__).with_name("libparallax_fast.so")
if _PREF_SO.exists():
    try:
        _lib = ctypes.CDLL(str(_PREF_SO))
        if hasattr(_lib, "prefilter_unified_cpp"):
            _lib.prefilter_unified_cpp.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            _lib.prefilter_unified_cpp.restype = None
            _FAST_PREF_LIB = _lib
    except OSError:
        _FAST_PREF_LIB = None


def prefilter_unified_fast(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat,
    b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets: int, top_k_out: int, max_df: int, min_u_score: float,
    use_aa: bool, use_3di: bool,
):
    W = int(win_q_idx.shape[0])
    if _FAST_PREF_LIB is not None and W > 0:
        wq = np.ascontiguousarray(win_q_idx, dtype=np.int32)
        wo = np.ascontiguousarray(win_q_off, dtype=np.int32)
        wl = np.ascontiguousarray(win_q_len, dtype=np.int32)
        qo = np.ascontiguousarray(q_offsets, dtype=np.int64)
        qa = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        q3 = np.ascontiguousarray(q_3di_flat, dtype=np.uint8)
        qal = np.ascontiguousarray(q_alpha_flat, dtype=np.float32)
        qbi = np.ascontiguousarray(q_bias_flat, dtype=np.float32)
        to = np.ascontiguousarray(t_offsets, dtype=np.int64)
        ta = np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        t3 = np.ascontiguousarray(t_3di_flat, dtype=np.uint8)
        tb_c = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if (t_bias_flat is not None and len(t_bias_flat) == len(ta)) else None
        tb_ptr = tb_c.ctypes.data if tb_c is not None else 0
        b2 = np.ascontiguousarray(b62, dtype=np.float32)
        m3 = np.ascontiguousarray(m3di, dtype=np.float32)
        a11 = np.ascontiguousarray(aa2m11, dtype=np.uint8)
        m6i = np.ascontiguousarray(m6_ind, dtype=np.int64); m6t = np.ascontiguousarray(m6_t, dtype=np.uint32); m6p = np.ascontiguousarray(m6_p, dtype=np.uint16)
        m6si = np.ascontiguousarray(m6s_ind, dtype=np.int64); m6st = np.ascontiguousarray(m6s_t, dtype=np.uint32); m6sp = np.ascontiguousarray(m6s_p, dtype=np.uint16)
        d5i = np.ascontiguousarray(d5_ind, dtype=np.int64); d5t = np.ascontiguousarray(d5_t, dtype=np.uint32); d5p = np.ascontiguousarray(d5_p, dtype=np.uint16)
        d5si = np.ascontiguousarray(d5s_ind, dtype=np.int64); d5st = np.ascontiguousarray(d5s_t, dtype=np.uint32); d5sp = np.ascontiguousarray(d5s_p, dtype=np.uint16)
        cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
        cand_s = np.zeros((W, top_k_out), dtype=np.float32)
        _FAST_PREF_LIB.prefilter_unified_cpp(
            W, wq.ctypes.data, wo.ctypes.data, wl.ctypes.data,
            qo.ctypes.data, qa.ctypes.data, q3.ctypes.data, qal.ctypes.data, qbi.ctypes.data,
            to.ctypes.data, ta.ctypes.data, t3.ctypes.data, tb_ptr,
            b2.ctypes.data, m3.ctypes.data, a11.ctypes.data,
            m6i.ctypes.data, m6t.ctypes.data, m6p.ctypes.data,
            m6si.ctypes.data, m6st.ctypes.data, m6sp.ctypes.data,
            d5i.ctypes.data, d5t.ctypes.data, d5p.ctypes.data,
            d5si.ctypes.data, d5st.ctypes.data, d5sp.ctypes.data,
            int(n_targets), int(top_k_out), int(max_df), float(min_u_score),
            1 if use_aa else 0, 1 if use_3di else 0,
            cand_t.ctypes.data, cand_s.ctypes.data,
        )
        return cand_t, cand_s
    tb_arr = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if t_bias_flat is not None else np.empty(0, dtype=np.uint8)
    return prefilter_unified_numba(
        win_q_idx, win_q_off, win_q_len, q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, tb_arr, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    )
