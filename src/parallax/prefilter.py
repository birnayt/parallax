"""PARALLAX v0.7 Unified Dual-Alphabet Prefilter (4 spaced 6-M11 + 2 5-3Di shapes, uniform 1-hit).
Runs the exact same mathematical prefilter across all database sizes on CUDA GPU (HBM3 persistent-CTA
kernel when VRAM permits), C++ OpenMP, or Numba fallback.
"""

from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np
import torch
from numba import njit, prange
from .tables import AA_ALPHABET
from .dp import _CUDA_LIB, _ensure_cuda_tables

M11_GROUPS = ["LVIM", "C", "A", "G", "S", "T", "P", "FYW", "EDNQ", "KR", "H"]
AA2M11 = np.full(22, 11, dtype=np.uint8)
for _gi, _grp in enumerate(M11_GROUPS):
    for _ch in _grp:
        AA2M11[AA_ALPHABET.index(_ch)] = _gi


@njit(cache=True)
def build_m11_6mer_csr(t_offsets: np.ndarray, t_aa_flat: np.ndarray, aa2m11: np.ndarray, stride: int = 1, pattern: int = 0):
    """Build CSR index over 11^6 = 1,771,561 Murphy-11 6-mers.
    pattern: 0='111111' (span 6), 1='1101111' (span 7), 2='1110111' (span 7), 3='11010111' (span 8).
    """
    K = 1771561
    Nt = t_offsets.shape[0] - 1
    if pattern == 0: o2, o3, o4, o5, span = 2, 3, 4, 5, 6
    elif pattern == 1: o2, o3, o4, o5, span = 3, 4, 5, 6, 7
    elif pattern == 2: o2, o3, o4, o5, span = 2, 4, 5, 6, 7
    else: o2, o3, o4, o5, span = 3, 5, 6, 7, 8

    counts = np.zeros(K, dtype=np.int64)
    for ti in range(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < span: continue
        for pos in range(0, L - span + 1, stride):
            c0 = aa2m11[t_aa_flat[ts + pos]]; c1 = aa2m11[t_aa_flat[ts + pos + 1]]
            c2 = aa2m11[t_aa_flat[ts + pos + o2]]; c3 = aa2m11[t_aa_flat[ts + pos + o3]]
            c4 = aa2m11[t_aa_flat[ts + pos + o4]]; c5 = aa2m11[t_aa_flat[ts + pos + o5]]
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
            c2 = aa2m11[t_aa_flat[ts + pos + o2]]; c3 = aa2m11[t_aa_flat[ts + pos + o3]]
            c4 = aa2m11[t_aa_flat[ts + pos + o4]]; c5 = aa2m11[t_aa_flat[ts + pos + o5]]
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


@njit(cache=True)
def _eval_key_numba(t_i: int, pos: int, q_aa_w, q_3d_w, aa2m11) -> int:
    if t_i == 0:
        c0 = int(aa2m11[q_aa_w[pos]]); c1 = int(aa2m11[q_aa_w[pos + 3]]); c2 = int(aa2m11[q_aa_w[pos + 6]])
        c3 = int(aa2m11[q_aa_w[pos + 9]]); c4 = int(aa2m11[q_aa_w[pos + 12]]); c5 = int(aa2m11[q_aa_w[pos + 15]])
        if c0 < 11 and c1 < 11 and c2 < 11 and c3 < 11 and c4 < 11 and c5 < 11:
            return ((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5
    elif t_i == 1:
        c0 = int(aa2m11[q_aa_w[pos]]); c1 = int(aa2m11[q_aa_w[pos + 3]]); c3 = int(aa2m11[q_aa_w[pos + 9]])
        c4 = int(aa2m11[q_aa_w[pos + 12]]); c5 = int(aa2m11[q_aa_w[pos + 15]]); c6 = int(aa2m11[q_aa_w[pos + 18]])
        if c0 < 11 and c1 < 11 and c3 < 11 and c4 < 11 and c5 < 11 and c6 < 11:
            return ((((c0 * 11 + c1) * 11 + c3) * 11 + c4) * 11 + c5) * 11 + c6
    elif t_i == 2:
        c0 = int(aa2m11[q_aa_w[pos]]); c1 = int(aa2m11[q_aa_w[pos + 3]]); c2 = int(aa2m11[q_aa_w[pos + 6]])
        c4 = int(aa2m11[q_aa_w[pos + 12]]); c5 = int(aa2m11[q_aa_w[pos + 15]]); c6 = int(aa2m11[q_aa_w[pos + 18]])
        if c0 < 11 and c1 < 11 and c2 < 11 and c4 < 11 and c5 < 11 and c6 < 11:
            return ((((c0 * 11 + c1) * 11 + c2) * 11 + c4) * 11 + c5) * 11 + c6
    elif t_i == 3:
        c0 = int(aa2m11[q_aa_w[pos]]); c1 = int(aa2m11[q_aa_w[pos + 3]]); c3 = int(aa2m11[q_aa_w[pos + 9]])
        c5 = int(aa2m11[q_aa_w[pos + 15]]); c6 = int(aa2m11[q_aa_w[pos + 18]]); c7 = int(aa2m11[q_aa_w[pos + 21]])
        if c0 < 11 and c1 < 11 and c3 < 11 and c5 < 11 and c6 < 11 and c7 < 11:
            return ((((c0 * 11 + c1) * 11 + c3) * 11 + c5) * 11 + c6) * 11 + c7
    elif t_i == 4:
        if q_aa_w[pos] < 20 and q_aa_w[pos + 3] < 20 and q_aa_w[pos + 6] < 20 and q_aa_w[pos + 9] < 20 and q_aa_w[pos + 12] < 20:
            return ((((int(q_3d_w[pos]) * 20 + int(q_3d_w[pos + 3])) * 20 + int(q_3d_w[pos + 6])) * 20 + int(q_3d_w[pos + 9])) * 20 + int(q_3d_w[pos + 12]))
    else:
        if q_aa_w[pos] < 20 and q_aa_w[pos + 3] < 20 and q_aa_w[pos + 9] < 20 and q_aa_w[pos + 12] < 20 and q_aa_w[pos + 15] < 20:
            return ((((int(q_3d_w[pos]) * 20 + int(q_3d_w[pos + 3])) * 20 + int(q_3d_w[pos + 9])) * 20 + int(q_3d_w[pos + 12])) * 20 + int(q_3d_w[pos + 15]))
    return -1


@njit(cache=True)
def _scan_table_numba(
    pass_id: int, t_i: int, max_pos: int, indp, pt, pp, max_df: int,
    q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len: int,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb: bool, b62, m3di, aa2m11,
    seen, b1_sc, b1_dg, b2_sc, touched, n_t: int,
) -> int:
    for pos in range(max_pos):
        key = _eval_key_numba(t_i, pos, q_aa_w, q_3d_w, aa2m11)
        if key < 0: continue
        ls = indp[key]; le = indp[key + 1]; df = le - ls
        if df <= 0 or df > max_df: continue
        q_aa_pos = pos // 3
        for idx in range(ls, le):
            tid = int(pt[idx]); tpos = int(pp[idx]); diag = q_aa_pos - tpos
            if pass_id == 0:
                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                u = _ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos,
                                        t_aa_flat[ts:te], t_3di_flat[ts:te], t_bias_flat[ts:te] if has_tb else t_bias_flat,
                                        has_tb, te - ts, tpos, b62, m3di)
                if u >= 2.0:
                    if seen[tid] == 0:
                        seen[tid] = 1; b1_sc[tid] = u; b1_dg[tid] = diag; touched[n_t] = tid; n_t += 1
                    elif u > b1_sc[tid] or (u == b1_sc[tid] and diag > b1_dg[tid]):
                        b1_sc[tid] = u; b1_dg[tid] = diag
            else:
                if seen[tid] == 0: continue
                dd = abs(diag - b1_dg[tid])
                if dd <= 3 or dd > 60: continue
                ts = t_offsets[tid]; te = t_offsets[tid + 1]
                u = _ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos,
                                        t_aa_flat[ts:te], t_3di_flat[ts:te], t_bias_flat[ts:te] if has_tb else t_bias_flat,
                                        has_tb, te - ts, tpos, b62, m3di)
                if u >= 2.0 and u > b2_sc[tid]:
                    b2_sc[tid] = u
    return n_t


@njit(parallel=True, cache=True)
def prefilter_unified_numba(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat,
    b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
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

        b1_sc = np.zeros(n_targets, dtype=np.float32); b2_sc = np.zeros(n_targets, dtype=np.float32)
        b1_dg = np.zeros(n_targets, dtype=np.int32); seen = np.zeros(n_targets, dtype=np.uint8)
        touched = np.empty(n_targets, dtype=np.int32); n_t = 0

        for pass_id in range(2):
            if pass_id == 1 and n_t == 0: break
            if use_aa:
                if q_len - 15 > 0:
                    n_t = _scan_table_numba(pass_id, 0, q_len - 15, m6_ind, m6_t, m6_p, max_df, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, aa2m11, seen, b1_sc, b1_dg, b2_sc, touched, n_t)
                if q_len - 18 > 0:
                    n_t = _scan_table_numba(pass_id, 1, q_len - 18, m6s_ind, m6s_t, m6s_p, max_df, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, aa2m11, seen, b1_sc, b1_dg, b2_sc, touched, n_t)
                    n_t = _scan_table_numba(pass_id, 2, q_len - 18, m6a_ind, m6a_t, m6a_p, max_df, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, aa2m11, seen, b1_sc, b1_dg, b2_sc, touched, n_t)
                if q_len - 21 > 0:
                    n_t = _scan_table_numba(pass_id, 3, q_len - 21, m6b_ind, m6b_t, m6b_p, max_df, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, aa2m11, seen, b1_sc, b1_dg, b2_sc, touched, n_t)
            if use_3di:
                if q_len - 12 > 0:
                    n_t = _scan_table_numba(pass_id, 4, q_len - 12, d5_ind, d5_t, d5_p, max_df, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, aa2m11, seen, b1_sc, b1_dg, b2_sc, touched, n_t)
                if q_len - 15 > 0:
                    n_t = _scan_table_numba(pass_id, 5, q_len - 15, d5s_ind, d5s_t, d5s_p, max_df, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, aa2m11, seen, b1_sc, b1_dg, b2_sc, touched, n_t)

        scores_t = np.zeros(n_t, dtype=np.float32)
        for i in range(n_t):
            tid = touched[i]; b2 = float(b2_sc[tid])
            sc = float(b1_sc[tid]) + 0.65 * (b2 * b2) / (b2 + 2.8)
            scores_t[i] = sc if sc >= min_u_score else 0.0
        kl = top_k_out if top_k_out < n_t else n_t
        for k in range(kl):
            best_s = 0.0; best_t = 2147483647; best_i = -1
            for i in range(n_t):
                sc = float(scores_t[i]); tid = int(touched[i])
                if sc > best_s or (sc == best_s and sc > 0.0 and tid < best_t):
                    best_s = sc; best_t = tid; best_i = i
            if best_i < 0: break
            cand_t[wi, k] = best_t; cand_s[wi, k] = best_s; scores_t[best_i] = 0.0
    return cand_t, cand_s

_FAST_PREF_LIB = None
_PREF_SO = Path(__file__).with_name("libparallax_fast.so")
_NATIVE_ABI_VERSION = 7
def _pf_check_abi(lib) -> bool:
    fn = getattr(lib, "parallax_native_abi_version", None)
    if fn is None: return False
    fn.restype = ctypes.c_int32
    return int(fn()) == _NATIVE_ABI_VERSION

if _PREF_SO.exists():
    try:
        _lib = ctypes.CDLL(str(_PREF_SO))
        if _pf_check_abi(_lib) and hasattr(_lib, "prefilter_unified_cpp"):
            _lib.prefilter_unified_cpp.argtypes = (
                [ctypes.c_int32] + [ctypes.c_void_p] * 33
                + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_int32]
                + [ctypes.c_void_p, ctypes.c_void_p]
            )
            _lib.prefilter_unified_cpp.restype = None
            _FAST_PREF_LIB = _lib
    except OSError:
        _FAST_PREF_LIB = None

_HAS_CUDA_PREF = False
if _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_prefilter_unified"):
    _CUDA_LIB.parallax_cuda_prefilter_unified.argtypes = (
        [ctypes.c_int32] + [ctypes.c_void_p] * 31
        + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        + [ctypes.c_void_p] * 5
    )
    _CUDA_LIB.parallax_cuda_prefilter_unified.restype = ctypes.c_int
    _HAS_CUDA_PREF = True


def prefilter_unified_cuda(
    win_q_idx, win_q_off, win_q_len,
    q_gpu: dict, t_gpu: dict, csr_gpu: dict,
    rvq_cb, b62, m3di,
    n_targets: int, top_k_out: int, max_df: int, min_u_score: float,
    use_aa: bool, use_3di: bool,
):
    W = int(win_q_idx.shape[0])
    if W == 0 or n_targets == 0:
        return np.full((W, top_k_out), -1, dtype=np.int32), np.zeros((W, top_k_out), dtype=np.float32)
    _ensure_cuda_tables(rvq_cb, b62, m3di)
    dev = q_gpu["q_aa"].device
    wq_t = torch.from_numpy(np.ascontiguousarray(win_q_idx, dtype=np.int32)).to(dev, non_blocking=True)
    wo_t = torch.from_numpy(np.ascontiguousarray(win_q_off, dtype=np.int32)).to(dev, non_blocking=True)
    wl_t = torch.from_numpy(np.ascontiguousarray(win_q_len, dtype=np.int32)).to(dev, non_blocking=True)
    a11_t = csr_gpu["aa2m11"]

    # Direct-indexed 100% lossless per-CTA scratch (16 B/target/CTA), sized cleanly to available VRAM!
    free_b, _ = torch.cuda.mem_get_info(dev)
    max_ctas_mem = max(1, int(max(1, free_b // 4) // max(1, n_targets * 16)))
    n_ctas = min(W, min(264, max_ctas_mem))
    sc_b1 = torch.zeros((n_ctas, n_targets), dtype=torch.int64, device=dev)
    sc_b2 = torch.zeros((n_ctas, n_targets), dtype=torch.int32, device=dev)
    sc_tch = torch.empty((n_ctas, n_targets), dtype=torch.int32, device=dev)
    out_t = torch.full((W, top_k_out), -1, dtype=torch.int32, device=dev)
    out_s = torch.zeros((W, top_k_out), dtype=torch.float32, device=dev)

    tb_ptr = t_gpu["t_bias"].data_ptr() if t_gpu.get("t_bias") is not None else 0
    err = _CUDA_LIB.parallax_cuda_prefilter_unified(
        W, wq_t.data_ptr(), wo_t.data_ptr(), wl_t.data_ptr(),
        q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
        q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
        t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(), tb_ptr,
        a11_t.data_ptr(),
        csr_gpu["m6_ind"].data_ptr(), csr_gpu["m6_t"].data_ptr(), csr_gpu["m6_p"].data_ptr(),
        csr_gpu["m6s_ind"].data_ptr(), csr_gpu["m6s_t"].data_ptr(), csr_gpu["m6s_p"].data_ptr(),
        csr_gpu["m6a_ind"].data_ptr(), csr_gpu["m6a_t"].data_ptr(), csr_gpu["m6a_p"].data_ptr(),
        csr_gpu["m6b_ind"].data_ptr(), csr_gpu["m6b_t"].data_ptr(), csr_gpu["m6b_p"].data_ptr(),
        csr_gpu["d5_ind"].data_ptr(), csr_gpu["d5_t"].data_ptr(), csr_gpu["d5_p"].data_ptr(),
        csr_gpu["d5s_ind"].data_ptr(), csr_gpu["d5s_t"].data_ptr(), csr_gpu["d5s_p"].data_ptr(),
        int(n_targets), int(top_k_out), int(max_df), float(min_u_score),
        1 if use_aa else 0, 1 if use_3di else 0, int(n_ctas),
        sc_b1.data_ptr(), sc_b2.data_ptr(), sc_tch.data_ptr(),
        out_t.data_ptr(), out_s.data_ptr(),
    )
    if err != 0:
        raise RuntimeError(f"parallax_cuda_prefilter_unified failed with cudaError_t={err}")
    return out_t.cpu().numpy(), out_s.cpu().numpy()


def prefilter_unified_fast(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat,
    b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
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
        m6ai = np.ascontiguousarray(m6a_ind, dtype=np.int64); m6at = np.ascontiguousarray(m6a_t, dtype=np.uint32); m6ap = np.ascontiguousarray(m6a_p, dtype=np.uint16)
        m6bi = np.ascontiguousarray(m6b_ind, dtype=np.int64); m6bt = np.ascontiguousarray(m6b_t, dtype=np.uint32); m6bp = np.ascontiguousarray(m6b_p, dtype=np.uint16)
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
            m6ai.ctypes.data, m6at.ctypes.data, m6ap.ctypes.data,
            m6bi.ctypes.data, m6bt.ctypes.data, m6bp.ctypes.data,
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
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
        d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    )
