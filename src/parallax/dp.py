"""PARALLAX v0.8 Unified 2-Strand Native 3-Phase Frameshift + Stop-Codon-Tolerant Smith-Waterman DP.
Supports bidirectional 3Di compositional bias (query + target, 1 B/res) across:
  1) __half2 packed CUDA warp-shuffle dual-channel kernel (`libparallax_cuda.so`) on NVIDIA GPUs
  2) 32-wide AVX-512 int16 OpenMP dual-channel kernel (`libparallax_fast.{so,dylib}`) with portable OpenMP fallback
  3) Portable Numba parallel CPU fallback
"""

from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np
import torch
from numba import njit, prange


@njit(parallel=True, cache=True)
def compute_3di_comp_bias_cpu(
    q_offsets: np.ndarray, q_aa_flat: np.ndarray, q_3di_flat: np.ndarray, m3di: np.ndarray,
    half_win: int = 20, scale: float = 0.95, q_stride: int = 3,
) -> np.ndarray:
    """Query-side local 3Di compositional bias along each reading frame (q_stride=3 blastx, q_stride=1 blastp)."""
    Ns = q_offsets.shape[0] - 1
    bias = np.zeros(q_3di_flat.shape[0], dtype=np.float32)
    global_bg = -0.60
    step = 1 if q_stride == 1 else 3
    n_ph = 1 if step == 1 else 3
    min_l = 6 if step == 1 else 15
    for si in prange(Ns):
        qs = q_offsets[si]; qe = q_offsets[si + 1]; L = qe - qs
        if L < min_l: continue
        for ph in range(n_ph):
            n_f = L if step == 1 else ((L - ph + 2) // 3)
            if n_f < 6: continue
            for idx in range(n_f):
                pos = qs + ph + step * idx
                if q_aa_flat[pos] >= 20: continue
                s_i = int(q_3di_flat[pos])
                lo = max(0, idx - half_win); hi = min(n_f, idx + half_win + 1)
                acc = 0.0; cnt = 0
                for k in range(lo, hi):
                    if k == idx: continue
                    pk = qs + ph + step * k
                    if q_aa_flat[pk] < 20:
                        acc += m3di[s_i, int(q_3di_flat[pk])]; cnt += 1
                if cnt >= 4:
                    excess = acc / float(cnt) - global_bg
                    if excess > 0.0: bias[pos] = scale * excess
    return bias


@njit(parallel=True, cache=True)
def compute_target_3di_bias_u8(
    t_offsets: np.ndarray, t_aa_flat: np.ndarray, t_3di_flat: np.ndarray, m3di: np.ndarray,
    half_win: int = 20, scale: float = 0.95,
) -> np.ndarray:
    """Target-side local 3Di compositional bias quantized to uint8 (0.02 nats/unit, max 5.10 nats, 1 B/res).
    Paired with query-side bias (`0.5*(q_bias + t_bias)`), suppresses reversed beta-sheet & helix decoy FPs.
    """
    Nt = t_offsets.shape[0] - 1
    out = np.zeros(t_3di_flat.shape[0], dtype=np.uint8)
    global_bg = -0.60
    for ti in prange(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < 6: continue
        for idx in range(L):
            pos = ts + idx
            if t_aa_flat[pos] >= 20: continue
            s_i = int(t_3di_flat[pos]) & 0x1F
            lo = max(0, idx - half_win); hi = min(L, idx + half_win + 1)
            acc = 0.0; cnt = 0
            for k in range(lo, hi):
                if k == idx: continue
                pk = ts + k
                if t_aa_flat[pk] < 20:
                    acc += m3di[s_i, int(t_3di_flat[pk]) & 0x1F]; cnt += 1
            if cnt >= 4:
                excess = acc / float(cnt) - global_bg
                if excess > 0.0:
                    q_val = int(round(scale * excess * 50.0))
                    out[pos] = 255 if q_val > 255 else q_val
    return out


_EMPTY_PROF = np.empty((0, 20), dtype=np.int8)


@njit(fastmath=False, cache=True)
def fsw3_score_pair_numba(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, q_stride=3, q_3di_prof=_EMPTY_PROF,
) -> float:
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    qs_step = 1 if q_stride == 1 else 3
    if Lq < qs_step or Lt < 1: return 0.0
    has_tb = t_bias_u8.shape[0] == Lt
    H = np.zeros((8, Lt + 1), dtype=np.float32)
    I_buf = np.full((8, Lt + 1), -1e9, dtype=np.float32)
    best = 0.0

    taa = np.empty(Lt, dtype=np.uint8); t3d = np.empty(Lt, dtype=np.uint8); tbi = np.zeros(Lt, dtype=np.float32)
    r0 = np.empty(Lt, dtype=np.uint8); r1 = np.empty(Lt, dtype=np.uint8)
    r2 = np.empty(Lt, dtype=np.uint8); r3 = np.empty(Lt, dtype=np.uint8)
    for j in range(Lt):
        tj = (Lt - 1 - j) if reverse_target else j
        taa[j] = t_aa[tj]; t3d[j] = t_3di[tj]
        if has_tb: tbi[j] = float(t_bias_u8[tj]) * 0.02
        rc = int(t_rvq[tj])
        r0[j] = rc & 15; r1[j] = (rc >> 4) & 15; r2[j] = (rc >> 8) & 15; r3[j] = (rc >> 12) & 15

    for i in range(Lq):
        cur = i & 7; im2 = (i - 2) & 7; im3 = (i - qs_step) & 7; im4 = (i - 4) & 7
        has_m2 = (qs_step == 3 and i >= 2); has_m3 = (i >= qs_step); has_m4 = (qs_step == 3 and i >= 4)
        aa = int(q_aa[i]); q3 = int(q_3di[i]) & 0x1F
        al = q_alpha[i]; one_m_al = 1.0 - al; qbi = q_bias[i]
        has_prof = q_3di_prof.shape[0] == Lq
        E = -1e9; H[cur, 0] = 0.0; I_buf[cur, 0] = -1e9
        for j in range(1, Lt + 1):
            jm1 = j - 1
            ta = int(taa[jm1])
            if aa == 20 or ta == 20:
                s_ij = stop_pen
            elif aa >= 20 or ta >= 20:
                s_ij = -0.25
            else:
                s_evo = (
                    b62[ta, aa] + rvq_cb[0, r0[jm1], aa] + rvq_cb[1, r1[jm1], aa]
                    + rvq_cb[2, r2[jm1], aa] + rvq_cb[3, r3[jm1], aa]
                )
                if al > 0.0:
                    t3_s = int(t3d[jm1]) & 0x1F
                    s3_v = (float(q_3di_prof[i, t3_s]) * 0.0625) if has_prof else float(m3di[q3, t3_s])
                    bi = (0.5 * (qbi + tbi[jm1])) if has_tb else qbi
                    s_ij = one_m_al * s_evo + al * (s3_v - bi)
                else:
                    s_ij = s_evo

            prev_m = 0.0
            if has_m3 and H[im3, jm1] > prev_m: prev_m = H[im3, jm1]
            if has_m2 and H[im2, jm1] - fs > prev_m: prev_m = H[im2, jm1] - fs
            if has_m4 and H[im4, jm1] - fs > prev_m: prev_m = H[im4, jm1] - fs
            m_val = prev_m + s_ij
            e_open = H[cur, jm1] - go; e_ext = E - ge
            E = e_open if e_open > e_ext else e_ext
            if has_m3:
                i_open = H[im3, j] - go; i_ext = I_buf[im3, j] - ge
                i_val = i_open if i_open > i_ext else i_ext
            else: i_val = -1e9
            I_buf[cur, j] = i_val
            h_val = 0.0
            if m_val > h_val: h_val = m_val
            if E > h_val: h_val = E
            if i_val > h_val: h_val = i_val
            H[cur, j] = h_val
            if h_val > best: best = h_val
    return best


@njit(parallel=True, fastmath=False, cache=True)
def fsw3_score_batch_numba(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, q_stride=3, q_3di_prof_flat=_EMPTY_PROF,
) -> np.ndarray:
    P = pair_q_idx.shape[0]
    scores = np.empty(P, dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    has_prof = q_3di_prof_flat.shape[0] == q_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    empty_pr = np.empty((0, 20), dtype=np.int8)
    for k in prange(P):
        qi = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[qi] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]
        tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
        pr_s = q_3di_prof_flat[qs:qe] if has_prof else empty_pr
        scores[k] = fsw3_score_pair_numba(
            q_aa_flat[qs:qe], q_3di_flat[qs:qe], q_alpha_flat[qs:qe], q_bias_flat[qs:qe],
            t_aa_flat[ts:te], t_3di_flat[ts:te], t_rvq_flat[ts:te], tb_s,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, reverse_target, q_stride, pr_s,
        )
    return scores


@njit(fastmath=False, cache=True)
def fsw3_traceback_pair_numba(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8, rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride=3, q_3di_prof=_EMPTY_PROF,
):
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    qs_step = 1 if q_stride == 1 else 3
    if Lq < qs_step or Lt < 1: return 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    has_tb = t_bias_u8.shape[0] == Lt
    H = np.zeros((Lq, Lt + 1), dtype=np.float32)
    E_mat = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    I_mat = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    bt = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    r0 = (t_rvq & 0xF).astype(np.uint8); r1 = ((t_rvq >> 4) & 0xF).astype(np.uint8)
    r2 = ((t_rvq >> 8) & 0xF).astype(np.uint8); r3 = ((t_rvq >> 12) & 0xF).astype(np.uint8)
    best = 0.0; bi = 0; bj = 0
    for i in range(Lq):
        aa = int(q_aa[i]); q3 = int(q_3di[i]) & 0x1F
        al = q_alpha[i]; one_m_al = 1.0 - al; qbi = q_bias[i]
        has_prof = q_3di_prof.shape[0] == Lq
        for j in range(1, Lt + 1):
            jm1 = j - 1
            ta = int(t_aa[jm1])
            if aa == 20 or ta == 20:
                s_ij = stop_pen
            elif aa >= 20 or ta >= 20:
                s_ij = -0.25
            else:
                s_evo = (
                    b62[ta, aa] + rvq_cb[0, r0[jm1], aa] + rvq_cb[1, r1[jm1], aa]
                    + rvq_cb[2, r2[jm1], aa] + rvq_cb[3, r3[jm1], aa]
                )
                if al > 0.0:
                    t3_s = int(t_3di[jm1]) & 0x1F
                    s3_v = (float(q_3di_prof[i, t3_s]) * 0.0625) if has_prof else float(m3di[q3, t3_s])
                    bi_v = (0.5 * (qbi + float(t_bias_u8[jm1]) * 0.02)) if has_tb else qbi
                    s_ij = one_m_al * s_evo + al * (s3_v - bi_v)
                else:
                    s_ij = s_evo
            prev_m = 0.0; m_src = 1
            if i >= qs_step and H[i - qs_step, jm1] > prev_m: prev_m = H[i - qs_step, jm1]; m_src = 1
            if qs_step == 3 and i >= 2 and H[i - 2, jm1] - fs > prev_m: prev_m = H[i - 2, jm1] - fs; m_src = 2
            if qs_step == 3 and i >= 4 and H[i - 4, jm1] - fs > prev_m: prev_m = H[i - 4, jm1] - fs; m_src = 3
            m_val = prev_m + s_ij
            e_open = H[i, jm1] - go; e_ext = E_mat[i, jm1] - ge
            if e_ext > e_open: e_val = e_ext; e_ext_bit = 0x08
            else: e_val = e_open; e_ext_bit = 0x00
            E_mat[i, j] = e_val
            i_ext_bit = 0x00
            if i >= qs_step:
                i_open = H[i - qs_step, j] - go; i_ext = I_mat[i - qs_step, j] - ge
                if i_ext > i_open: i_val = i_ext; i_ext_bit = 0x10
                else: i_val = i_open
            else: i_val = -1e9
            I_mat[i, j] = i_val
            h_val = 0.0; code = 0
            if m_val > h_val: h_val = m_val; code = m_src
            if e_val > h_val: h_val = e_val; code = 4
            if i_val > h_val: h_val = i_val; code = 5
            H[i, j] = h_val; bt[i, j] = code | e_ext_bit | i_ext_bit
            if h_val > best: best = h_val; bi = i; bj = j
    if best <= 0.0 or bj == 0: return 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ci, cj = bi, bj
    q_end = bi; t_end = bj - 1; q_start = bi; t_start = bj - 1
    alen = 0; n_ident = 0; n_mismatch = 0; n_gapopen = 0; n_fs = 0; state = 0
    while ci >= 0 and cj >= 1:
        packed = int(bt[ci, cj])
        if state == 0:
            if H[ci, cj] <= 0.0: break
            code = packed & 0x07
            if code == 0: break
            if code <= 3:
                q_start = ci; t_start = cj - 1; alen += 1
                if q_aa[ci] == t_aa[cj - 1] and q_aa[ci] < 20: n_ident += 1
                else: n_mismatch += 1
                if code == 2 or code == 3: n_fs += 1; n_gapopen += 1
                step_i = qs_step if code == 1 else (2 if code == 2 else 4)
                if ci < step_i or cj == 1: break
                ni = ci - step_i; nj = cj - 1
                if H[ni, nj] <= 0.0: break
                ci, cj = ni, nj
            elif code == 4: n_gapopen += 1; state = 4
            else: n_gapopen += 1; state = 5
        elif state == 4:
            q_start = ci; t_start = cj - 1; alen += 1
            keep_e = (packed & 0x08) != 0
            if cj <= 1: break
            cj -= 1; state = 4 if keep_e else 0
        else:
            q_start = ci; t_start = cj - 1; alen += 1
            keep_i = (packed & 0x10) != 0
            if ci < qs_step: break
            ci -= qs_step; state = 5 if keep_i else 0
    return best, q_start, q_end, t_start, t_end, alen, n_ident, n_mismatch, n_gapopen, n_fs


@njit(parallel=True, fastmath=False, cache=True)
def fsw3_traceback_batch_numba(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride=3, q_3di_prof_flat=_EMPTY_PROF,
):
    P = pair_q_idx.shape[0]
    out = np.zeros((P, 9), dtype=np.int32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    has_prof = q_3di_prof_flat.shape[0] == q_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    empty_pr = np.empty((0, 20), dtype=np.int8)
    for k in prange(P):
        qi = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[qi] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]
        tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
        pr_s = q_3di_prof_flat[qs:qe] if has_prof else empty_pr
        _, a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, n_fs = fsw3_traceback_pair_numba(
            q_aa_flat[qs:qe], q_3di_flat[qs:qe], q_alpha_flat[qs:qe], q_bias_flat[qs:qe],
            t_aa_flat[ts:te], t_3di_flat[ts:te], t_rvq_flat[ts:te], tb_s,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride, pr_s,
        )
        out[k, 0] = a_qs; out[k, 1] = a_qe; out[k, 2] = a_ts; out[k, 3] = a_te
        out[k, 4] = alen; out[k, 5] = n_id; out[k, 6] = n_mm; out[k, 7] = n_go; out[k, 8] = n_fs
    return out


from ._native_loader import NATIVE_ABI_VERSION as _NATIVE_ABI_VERSION, check_native_abi as _check_abi, load_native_cpu_lib as _load_cpu_lib

_DUAL_LIB = None
_HAS_CPP_TB = False
_HAS_CPP_FP32 = False
_cand = _load_cpu_lib()
if _cand is not None:
    try:
        _DUAL_LIB = _cand
        _DUAL_LIB.fsw3_dual_int16_avx512.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _DUAL_LIB.fsw3_dual_fp32_scalar_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _DUAL_LIB.fsw3_v2_traceback_batch_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _HAS_CPP_TB = True
        _HAS_CPP_FP32 = True
    except (OSError, AttributeError):
        _DUAL_LIB = None; _HAS_CPP_TB = False; _HAS_CPP_FP32 = False

_CUDA_LIB = None
_CUDA_TABLES_KEY = {}
_CUDA_SO = Path(__file__).with_name("libparallax_cuda.so")
if _CUDA_SO.exists() and torch.cuda.is_available():
    try:
        _cand_cu = ctypes.CDLL(str(_CUDA_SO))
        if not _check_abi(_cand_cu):
            raise OSError("Stale libparallax_cuda.so ABI (re-run `parallax build-native --cuda-arch auto`)")
        _CUDA_LIB = _cand_cu
        _CUDA_LIB.parallax_cuda_upload_tables.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _CUDA_LIB.parallax_cuda_upload_tables.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_device_l2_sm"):
            _CUDA_LIB.parallax_cuda_device_l2_sm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            _CUDA_LIB.parallax_cuda_device_l2_sm.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_pack_target_u32"):
            _CUDA_LIB.parallax_cuda_pack_target_u32.argtypes = [
                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            _CUDA_LIB.parallax_cuda_pack_target_u32.restype = ctypes.c_int
        _CUDA_LIB.parallax_cuda_fsw3_dual.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _CUDA_LIB.parallax_cuda_fsw3_dual.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
            _CUDA_LIB.parallax_cuda_fsw3_traceback.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ]
            _CUDA_LIB.parallax_cuda_fsw3_traceback.restype = ctypes.c_int
    except (OSError, AttributeError):
        _CUDA_LIB = None


def _rescore_fp32_subset(
    sat_idx, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride,
    q_3di_prof_flat=None,
    go_j: float | None = None, ge_j: float | None = None, fs_j: float | None = None,
):
    pq_s = np.ascontiguousarray(pair_q_idx[sat_idx], dtype=np.int32)
    pt_s = np.ascontiguousarray(pair_t_idx[sat_idx], dtype=np.int32)
    po_s = np.ascontiguousarray(pair_q_off[sat_idx], dtype=np.int32)
    pl_s = np.ascontiguousarray(pair_q_len[sat_idx], dtype=np.int32)
    P_s = len(pq_s)
    g_oj = float(go if go_j is None else go_j)
    g_ej = float(ge if ge_j is None else ge_j)
    f_sj = float(fs if fs_j is None else fs_j)
    if _DUAL_LIB is not None and _HAS_CPP_FP32:
        cb_c = np.ascontiguousarray(rvq_cb, dtype=np.float32)
        b62_c = np.ascontiguousarray(b62, dtype=np.float32)
        m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
        out_e = np.empty(P_s, dtype=np.float32)
        out_j = np.empty(P_s, dtype=np.float32) if compute_jnt else np.empty(1, dtype=np.float32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        pr_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if q_3di_prof_flat is not None else None
        pr_ptr = pr_c.ctypes.data if pr_c is not None else 0
        _DUAL_LIB.fsw3_dual_fp32_scalar_cpp(
            int(P_s), pq_s.ctypes.data, pt_s.ctypes.data, po_s.ctypes.data, pl_s.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data,
            t_rvq_flat.ctypes.data, tb_ptr,
            cb_c.ctypes.data, b62_c.ctypes.data, m3d_c.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen),
            g_oj, g_ej, f_sj,
            1 if reverse_target else 0, 1 if compute_jnt else 0, int(q_stride),
            pr_ptr, out_e.ctypes.data, out_j.ctypes.data,
        )
        return out_e, (out_j if compute_jnt else np.zeros(P_s, dtype=np.float32))
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    pr_arr = q_3di_prof_flat if q_3di_prof_flat is not None else _EMPTY_PROF
    z = np.zeros_like(q_alpha_flat)
    se = fsw3_score_batch_numba(
        pq_s, pt_s, po_s, pl_s, q_offsets, q_aa_flat, q_3di_flat, z, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, reverse_target, int(q_stride), _EMPTY_PROF,
    )
    sj = (
        fsw3_score_batch_numba(
            pq_s, pt_s, po_s, pl_s, q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
            g_oj, g_ej, f_sj, stop_pen, reverse_target, int(q_stride), pr_arr,
        )
        if compute_jnt else np.zeros(P_s, dtype=np.float32)
    )
    return se, sj


def fsw3_dual_score_batch_cpu(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride: int = 3,
    q_3di_prof_flat=None,
    go_j: float | None = None, ge_j: float | None = None, fs_j: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    g_oj = float(go if go_j is None else go_j)
    g_ej = float(ge if ge_j is None else ge_j)
    f_sj = float(fs if fs_j is None else fs_j)

    if q_stride == 1:
        return _rescore_fp32_subset(
            np.arange(P, dtype=np.int64), pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
            q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
            go, ge, fs, stop_pen, reverse_target, compute_jnt, 1, q_3di_prof_flat, g_oj, g_ej, f_sj,
        )

    if _DUAL_LIB is not None:
        rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
        b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
        m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        out_e = np.empty(P, dtype=np.float32)
        out_j = np.empty(P, dtype=np.float32) if compute_jnt else np.empty(1, dtype=np.float32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        pr_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if q_3di_prof_flat is not None else None
        pr_ptr = pr_c.ctypes.data if pr_c is not None else 0
        _DUAL_LIB.fsw3_dual_int16_avx512(
            int(P), pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data,
            t_rvq_flat.ctypes.data, tb_ptr,
            rvq_T.ctypes.data, b62_T.ctypes.data, m3d_c.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen),
            g_oj, g_ej, f_sj,
            1 if reverse_target else 0, 1 if compute_jnt else 0, pr_ptr,
            out_e.ctypes.data, out_j.ctypes.data,
        )
        out_j_fin = out_j if compute_jnt else np.zeros(P, dtype=np.float32)
        sat = np.nonzero((out_e >= 900.0) | (out_j_fin >= 900.0))[0]
        if len(sat) > 0:
            se_s, sj_s = _rescore_fp32_subset(
                sat, pq, pt, po, pl,
                q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
                t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
                go, ge, fs, stop_pen, reverse_target, compute_jnt, 3, pr_c, g_oj, g_ej, f_sj,
            )
            out_e[sat] = se_s
            if compute_jnt:
                out_j_fin[sat] = sj_s
        return out_e, out_j_fin

    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    pr_arr = q_3di_prof_flat if q_3di_prof_flat is not None else _EMPTY_PROF
    z = np.zeros_like(q_alpha_flat)
    se = fsw3_score_batch_numba(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, z, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, reverse_target, 3, _EMPTY_PROF,
    )
    sj = (
        fsw3_score_batch_numba(
            pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
            q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
            g_oj, g_ej, f_sj, stop_pen, reverse_target, 3, pr_arr,
        )
        if compute_jnt else np.zeros(P, dtype=np.float32)
    )
    return se, sj


def _ensure_cuda_tables(rvq_cb: np.ndarray, b62: np.ndarray, m3di: np.ndarray, device=None):
    global _CUDA_TABLES_KEY
    dev_idx = torch.cuda.current_device() if device is None else torch.device(device).index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    key = (rvq_cb.ctypes.data, float(rvq_cb.sum()), float(rvq_cb.flat[0]), b62.ctypes.data, m3di.ctypes.data)
    if _CUDA_TABLES_KEY.get(dev_idx) == key:
        return
    rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
    b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
    m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
    rc = _CUDA_LIB.parallax_cuda_upload_tables(rvq_T.ctypes.data, b62_T.ctypes.data, m3d_c.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"CUDA constant-table upload failed with error {rc}")
    _CUDA_TABLES_KEY[dev_idx] = key


_CUDA_DEV_PROPS = {}


def _get_cuda_l2_sm(dev_idx: int) -> tuple[int, int]:
    v = _CUDA_DEV_PROPS.get(dev_idx)
    if v is not None:
        return v
    l2 = ctypes.c_int32(0)
    sm = ctypes.c_int32(0)
    if _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_device_l2_sm"):
        _CUDA_LIB.parallax_cuda_device_l2_sm(ctypes.byref(l2), ctypes.byref(sm))
    res = (max(4 * 1024 * 1024, int(l2.value)), max(1, int(sm.value)))
    _CUDA_DEV_PROPS[dev_idx] = res
    return res


def _get_cuda_cursor(dev_idx: int, dev) -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, device=dev)


def fsw3_dual_score_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, compute_jnt,
    q_stride: int = 3, cpu_arrays: dict | None = None,
    t_offsets_cpu: np.ndarray | None = None,
    go_j: float | None = None, ge_j: float | None = None, fs_j: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    g_oj = float(go if go_j is None else go_j)
    g_ej = float(ge if ge_j is None else ge_j)
    f_sj = float(fs if fs_j is None else fs_j)
    dev = q_gpu["q_aa"].device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)
    _, sm_count = _get_cuda_l2_sm(dev_idx)
    cursor = _get_cuda_cursor(dev_idx, dev)

    pq_np = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
    pt_np = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
    po_np = np.ascontiguousarray(pair_q_off, dtype=np.int32)
    pl_np = np.ascontiguousarray(pair_q_len, dtype=np.int32)

    if t_offsets_cpu is None and cpu_arrays is not None:
        t_offsets_cpu = cpu_arrays.get("t_offsets")
    if t_offsets_cpu is None:
        t_offsets_cpu = t_gpu["t_offsets"].cpu().numpy()
    lt_np = (t_offsets_cpu[pt_np + 1] - t_offsets_cpu[pt_np]).astype(np.int64)
    cells = pl_np.astype(np.int64) * lt_np

    tb_ptr = t_gpu["t_bias"].data_ptr() if (t_gpu["t_bias"] is not None and t_gpu["t_bias"].numel() > 0) else 0
    qp_t = q_gpu.get("q_3di_prof")
    qp_ptr = qp_t.data_ptr() if (qp_t is not None and qp_t.numel() > 0) else 0

    out_e = np.empty(P, dtype=np.float32)
    out_j = np.empty(P, dtype=np.float32) if compute_jnt else np.zeros(P, dtype=np.float32)

    if not (go >= ge and g_oj >= g_ej):
        raise ValueError(f"CUDA affine gap scan requires go >= ge (got evo=({go},{ge}), joint=({g_oj},{g_ej}))")
    # Dispatch long targets (>4096 AA) to 1024-thread cooperative CTA kernel
    cta_mask = lt_np > 4096
    for use_cta in (False, True):
        idx_sub = np.nonzero(cta_mask)[0] if use_cta else np.nonzero(~cta_mask)[0]
        Ps = len(idx_sub)
        if Ps == 0:
            continue
        order = idx_sub[np.argsort(-cells[idx_sub], kind="mergesort")]
        pq_s = torch.from_numpy(pq_np[order]).to(dev, non_blocking=True)
        pt_s = torch.from_numpy(pt_np[order]).to(dev, non_blocking=True)
        po_s = torch.from_numpy(po_np[order]).to(dev, non_blocking=True)
        pl_s = torch.from_numpy(pl_np[order]).to(dev, non_blocking=True)
        max_lq = max(16, int(pl_np[order].max()) + 4)
        if use_cta:
            n_blocks = min(sm_count * 2, Ps)
            bnd_buf = torch.empty((n_blocks, max_lq * 2, 2), dtype=torch.float32, device=dev)
        else:
            n_blocks = min(sm_count * 8, max(32, (Ps + 7) // 8))
            bnd_buf = torch.empty((n_blocks * 8, max_lq, 2), dtype=torch.int32, device=dev)
        oe_g = torch.empty(Ps, dtype=torch.float32, device=dev)
        oj_g = torch.empty(Ps, dtype=torch.float32, device=dev) if compute_jnt else torch.empty(1, dtype=torch.float32, device=dev)
        rc = _CUDA_LIB.parallax_cuda_fsw3_dual(
            int(Ps), pq_s.data_ptr(), pt_s.data_ptr(), po_s.data_ptr(), pl_s.data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
            t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
            t_gpu["t_rvq"].data_ptr(), tb_ptr,
            bnd_buf.data_ptr(), int(max_lq), int(n_blocks), cursor.data_ptr(), 1 if use_cta else 0,
            float(go), float(ge), float(fs), float(stop_pen),
            g_oj, g_ej, f_sj,
            1 if reverse_target else 0, 1 if compute_jnt else 0, int(q_stride),
            qp_ptr, oe_g.data_ptr(), oj_g.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA fsw3_dual kernel launch failed with error {rc}")
        torch.cuda.synchronize(dev)
        out_e[order] = oe_g.cpu().numpy()
        if compute_jnt:
            out_j[order] = oj_g.cpu().numpy()

    if cpu_arrays is not None:
        sat = np.nonzero((out_e >= 480.0) | (out_j >= 480.0) | ~np.isfinite(out_e) | ~np.isfinite(out_j))[0]
        if len(sat) > 0:
            se_s, sj_s = _rescore_fp32_subset(
                sat, pq_np, pt_np, po_np, pl_np,
                cpu_arrays["q_offsets"], cpu_arrays["q_aa"], cpu_arrays["q_3di"],
                cpu_arrays["q_alpha"], cpu_arrays["q_bias"],
                cpu_arrays["t_offsets"], cpu_arrays["t_aa"], cpu_arrays["t_3di"],
                cpu_arrays["t_rvq"], cpu_arrays["t_bias"], rvq_cb, b62, m3di,
                go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride,
                cpu_arrays.get("q_3di_prof"), g_oj, g_ej, f_sj,
            )
            out_e[sat] = se_s
            if compute_jnt:
                out_j[sat] = sj_s
    return out_e, out_j

def fsw3_traceback_batch_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, q_stride: int = 3, q_3di_prof_flat=None,
) -> np.ndarray:
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros((0, 9), dtype=np.int32)
    if _DUAL_LIB is not None and _HAS_CPP_TB:
        rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
        b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
        m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        out_tb = np.zeros((P, 9), dtype=np.int32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        pr_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if q_3di_prof_flat is not None else None
        pr_ptr = pr_c.ctypes.data if pr_c is not None else 0
        _DUAL_LIB.fsw3_v2_traceback_batch_cpp(
            int(P), pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data,
            t_rvq_flat.ctypes.data, tb_ptr,
            rvq_T.ctypes.data, b62_T.ctypes.data, m3d_c.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen), int(q_stride),
            pr_ptr, out_tb.ctypes.data,
        )
        return out_tb
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    pr_arr = q_3di_prof_flat if q_3di_prof_flat is not None else _EMPTY_PROF
    return fsw3_traceback_batch_numba(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, int(q_stride), pr_arr,
    )


def fsw3_traceback_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, t_offsets_cpu: np.ndarray, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, use_jnt: bool, q_stride: int = 3,
) -> np.ndarray:
    import math
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros((0, 9), dtype=np.int32)
    dev = q_gpu["q_aa"].device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)
    _, sm_count = _get_cuda_l2_sm(dev_idx)
    cursor = _get_cuda_cursor(dev_idx, dev)

    pq_np = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
    pt_np = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
    po_np = np.ascontiguousarray(pair_q_off, dtype=np.int32)
    pl_np = np.ascontiguousarray(pair_q_len, dtype=np.int32)
    lt_np = (t_offsets_cpu[pt_np + 1] - t_offsets_cpu[pt_np]).astype(np.int64)
    cells = pl_np.astype(np.int64) * lt_np

    out_tb = np.zeros((P, 9), dtype=np.int32)
    tb_ptr = t_gpu["t_bias"].data_ptr() if (t_gpu["t_bias"] is not None and t_gpu["t_bias"].numel() > 0) else 0
    qp_t = q_gpu.get("q_3di_prof")
    qp_ptr = qp_t.data_ptr() if (qp_t is not None and qp_t.numel() > 0) else 0
    free_b, _ = torch.cuda.mem_get_info(dev_idx)
    budget_b = max(64 * 1024 * 1024, min(free_b // 4, 8 * 1024 ** 3))

    if not (go >= ge):
        raise ValueError(f"CUDA affine gap scan requires go >= ge (got ({go},{ge}))")
    cta_mask = lt_np > 4096
    for use_cta in (False, True):
        idx_sub = np.nonzero(cta_mask)[0] if use_cta else np.nonzero(~cta_mask)[0]
        Ps = len(idx_sub)
        if Ps == 0:
            continue
        order = idx_sub[np.argsort(-cells[idx_sub], kind="mergesort")]
        s_pq = pq_np[order]; s_pt = pt_np[order]; s_po = po_np[order]; s_pl = pl_np[order]
        max_lq = max(16, int(s_pl.max()) + 4)
        max_lt = max(1, int(lt_np[order].max()))

        if use_cta:
            s_chk_strips = 32
            max_ckpts = max(1, (max_lt - 1) // 1024)
            per_blk_b = max_lq * (max_ckpts * 8 + 1024)
            n_blocks = max(1, min(sm_count * 2, Ps, budget_b // max(1, per_blk_b)))
            bnd_buf = torch.empty(1, dtype=torch.float32, device=dev)
            ckpt_buf = torch.empty((n_blocks, max_ckpts, max_lq, 2), dtype=torch.float32, device=dev)
            bt_buf = torch.empty((n_blocks, max_lq, 1024), dtype=torch.uint8, device=dev)
        else:
            # Memory-optimal O(sqrt(Lt)) Griewank checkpoint stride (single pass when max_lt <= s_chk)
            s_chk_strips = max(8, int(math.ceil(math.sqrt(max_lt * 8.0) / 32.0)))
            s_chk = s_chk_strips * 32
            max_ckpts = max(1, (max_lt - 1) // s_chk)
            per_warp_b = max_lq * (8 + max_ckpts * 8 + s_chk)
            max_blocks = max(1, budget_b // max(1, per_warp_b * 8))
            n_blocks = max(1, min(sm_count * 4, max_blocks, (Ps + 7) // 8))
            nw = n_blocks * 8
            bnd_buf = torch.empty((nw, max_lq, 2), dtype=torch.float32, device=dev)
            ckpt_buf = torch.empty((nw, max_ckpts, max_lq, 2), dtype=torch.float32, device=dev)
            bt_buf = torch.empty((nw, s_chk_strips, max_lq, 32), dtype=torch.uint8, device=dev)

        pq_g = torch.from_numpy(s_pq).to(dev, non_blocking=True)
        pt_g = torch.from_numpy(s_pt).to(dev, non_blocking=True)
        po_g = torch.from_numpy(s_po).to(dev, non_blocking=True)
        pl_g = torch.from_numpy(s_pl).to(dev, non_blocking=True)
        out_g = torch.empty((Ps, 9), dtype=torch.int32, device=dev)
        rc = _CUDA_LIB.parallax_cuda_fsw3_traceback(
            int(Ps), pq_g.data_ptr(), pt_g.data_ptr(), po_g.data_ptr(), pl_g.data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
            t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
            t_gpu["t_rvq"].data_ptr(), tb_ptr,
            bnd_buf.data_ptr(), ckpt_buf.data_ptr(), bt_buf.data_ptr(),
            int(max_lq), int(s_chk_strips), int(max_ckpts), int(n_blocks),
            cursor.data_ptr(), 1 if use_cta else 0,
            float(go), float(ge), float(fs), float(stop_pen),
            1 if use_jnt else 0, int(q_stride), qp_ptr, out_g.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA traceback kernel launch failed with error {rc}")
        torch.cuda.synchronize(dev)
        out_tb[order] = out_g.cpu().numpy()
    return out_tb
