"""PARALLAX v0.7 Unified 2-Strand Native 3-Phase Frameshift + Stop-Codon-Tolerant Smith-Waterman DP.
Supports bidirectional 3Di compositional bias (query + target, 1 B/res) across:
  1) __half2 packed CUDA warp-shuffle dual-channel kernel (`libparallax_cuda.so`) on NVIDIA GPUs
  2) 32-wide AVX-512 int16 OpenMP dual-channel kernel (`libparallax_fast.so`) with portable OpenMP fallback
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
    half_win: int = 20, scale: float = 0.95,
) -> np.ndarray:
    """Query-side local 3Di compositional bias along each reading frame (stride-3 codons)."""
    Ns = q_offsets.shape[0] - 1
    bias = np.zeros(q_3di_flat.shape[0], dtype=np.float32)
    global_bg = -0.60
    for si in prange(Ns):
        qs = q_offsets[si]; qe = q_offsets[si + 1]; L = qe - qs
        if L < 15: continue
        for ph in range(3):
            n_f = (L - ph + 2) // 3
            if n_f < 6: continue
            for idx in range(n_f):
                pos = qs + ph + 3 * idx
                if q_aa_flat[pos] >= 20: continue
                s_i = int(q_3di_flat[pos])
                lo = max(0, idx - half_win); hi = min(n_f, idx + half_win + 1)
                acc = 0.0; cnt = 0
                for k in range(lo, hi):
                    if k == idx: continue
                    pk = qs + ph + 3 * k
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
            s_i = int(t_3di_flat[pos])
            lo = max(0, idx - half_win); hi = min(L, idx + half_win + 1)
            acc = 0.0; cnt = 0
            for k in range(lo, hi):
                if k == idx: continue
                pk = ts + k
                if t_aa_flat[pk] < 20:
                    acc += m3di[s_i, int(t_3di_flat[pk])]; cnt += 1
            if cnt >= 4:
                excess = acc / float(cnt) - global_bg
                if excess > 0.0:
                    q_val = int(round(scale * excess * 50.0))
                    out[pos] = 255 if q_val > 255 else q_val
    return out


@njit(fastmath=False, cache=True)
def fsw3_score_pair_numba(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target,
) -> float:
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    if Lq < 3 or Lt < 1: return 0.0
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
        cur = i & 7; im2 = (i - 2) & 7; im3 = (i - 3) & 7; im4 = (i - 4) & 7
        has_m2 = i >= 2; has_m3 = i >= 3; has_m4 = i >= 4
        aa = int(q_aa[i]); q3 = int(q_3di[i])
        al = q_alpha[i]; one_m_al = 1.0 - al; qbi = q_bias[i]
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
                    bi = (0.5 * (qbi + tbi[jm1])) if has_tb else qbi
                    s_ij = one_m_al * s_evo + al * (m3di[q3, int(t3d[jm1])] - bi)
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
    go, ge, fs, stop_pen, reverse_target,
) -> np.ndarray:
    P = pair_q_idx.shape[0]
    scores = np.empty(P, dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    for k in prange(P):
        qi = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[qi] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]
        tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
        scores[k] = fsw3_score_pair_numba(
            q_aa_flat[qs:qe], q_3di_flat[qs:qe], q_alpha_flat[qs:qe], q_bias_flat[qs:qe],
            t_aa_flat[ts:te], t_3di_flat[ts:te], t_rvq_flat[ts:te], tb_s,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, reverse_target,
        )
    return scores


@njit(fastmath=False, cache=True)
def fsw3_traceback_pair_numba(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8, rvq_cb, b62, m3di, go, ge, fs, stop_pen,
):
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    if Lq < 3 or Lt < 1: return 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    has_tb = t_bias_u8.shape[0] == Lt
    H = np.zeros((Lq, Lt + 1), dtype=np.float32)
    E_mat = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    I_mat = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    bt = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    r0 = (t_rvq & 0xF).astype(np.uint8); r1 = ((t_rvq >> 4) & 0xF).astype(np.uint8)
    r2 = ((t_rvq >> 8) & 0xF).astype(np.uint8); r3 = ((t_rvq >> 12) & 0xF).astype(np.uint8)
    best = 0.0; bi = 0; bj = 0
    for i in range(Lq):
        aa = int(q_aa[i]); q3 = int(q_3di[i])
        al = q_alpha[i]; one_m_al = 1.0 - al; qbi = q_bias[i]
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
                    bi_v = (0.5 * (qbi + float(t_bias_u8[jm1]) * 0.02)) if has_tb else qbi
                    s_ij = one_m_al * s_evo + al * (m3di[q3, int(t_3di[jm1])] - bi_v)
                else:
                    s_ij = s_evo
            prev_m = 0.0; m_src = 1
            if i >= 3 and H[i - 3, jm1] > prev_m: prev_m = H[i - 3, jm1]; m_src = 1
            if i >= 2 and H[i - 2, jm1] - fs > prev_m: prev_m = H[i - 2, jm1] - fs; m_src = 2
            if i >= 4 and H[i - 4, jm1] - fs > prev_m: prev_m = H[i - 4, jm1] - fs; m_src = 3
            m_val = prev_m + s_ij
            e_open = H[i, jm1] - go; e_ext = E_mat[i, jm1] - ge
            if e_ext > e_open: e_val = e_ext; e_ext_bit = 0x08
            else: e_val = e_open; e_ext_bit = 0x00
            E_mat[i, j] = e_val
            i_ext_bit = 0x00
            if i >= 3:
                i_open = H[i - 3, j] - go; i_ext = I_mat[i - 3, j] - ge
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
                step_i = 3 if code == 1 else (2 if code == 2 else 4)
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
            if ci < 3: break
            ci -= 3; state = 5 if keep_i else 0
    return best, q_start, q_end, t_start, t_end, alen, n_ident, n_mismatch, n_gapopen, n_fs


@njit(parallel=True, fastmath=False, cache=True)
def fsw3_traceback_batch_numba(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di, go, ge, fs, stop_pen,
):
    P = pair_q_idx.shape[0]
    out = np.zeros((P, 9), dtype=np.int32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    for k in prange(P):
        qi = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[qi] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]
        tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
        _, a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, n_fs = fsw3_traceback_pair_numba(
            q_aa_flat[qs:qe], q_3di_flat[qs:qe], q_alpha_flat[qs:qe], q_bias_flat[qs:qe],
            t_aa_flat[ts:te], t_3di_flat[ts:te], t_rvq_flat[ts:te], tb_s,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen,
        )
        out[k, 0] = a_qs; out[k, 1] = a_qe; out[k, 2] = a_ts; out[k, 3] = a_te
        out[k, 4] = alen; out[k, 5] = n_id; out[k, 6] = n_mm; out[k, 7] = n_go; out[k, 8] = n_fs
    return out


_DUAL_LIB = None
_HAS_CPP_TB = False
_FAST_SO = Path(__file__).with_name("libparallax_fast.so")
_NATIVE_ABI_VERSION = 7
def _check_abi(lib) -> bool:
    fn = getattr(lib, "parallax_native_abi_version", None)
    if fn is None: return False
    fn.restype = ctypes.c_int32
    return int(fn()) == _NATIVE_ABI_VERSION

if _FAST_SO.exists():
    try:
        _cand = ctypes.CDLL(str(_FAST_SO))
        if not _check_abi(_cand):
            raise OSError("Stale libparallax_fast.so ABI (re-run `parallax build-native`)")
        _DUAL_LIB = _cand
        _DUAL_LIB.fsw3_dual_int16_avx512.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _DUAL_LIB.fsw3_v2_traceback_batch_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p,
        ]
        _HAS_CPP_TB = True
    except (OSError, AttributeError):
        _DUAL_LIB = None; _HAS_CPP_TB = False

_CUDA_LIB = None
_CUDA_TABLES_KEY = None
_CUDA_SO = Path(__file__).with_name("libparallax_cuda.so")
if _CUDA_SO.exists() and torch.cuda.is_available():
    try:
        _cand_cu = ctypes.CDLL(str(_CUDA_SO))
        if not _check_abi(_cand_cu):
            raise OSError("Stale libparallax_cuda.so ABI (re-run `parallax build-native --cuda-arch auto`)")
        _CUDA_LIB = _cand_cu
        _CUDA_LIB.parallax_cuda_upload_tables.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _CUDA_LIB.parallax_cuda_upload_tables.restype = ctypes.c_int
        _CUDA_LIB.parallax_cuda_fsw3_dual.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _CUDA_LIB.parallax_cuda_fsw3_dual.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
            _CUDA_LIB.parallax_cuda_fsw3_traceback.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_int32, ctypes.c_void_p,
            ]
            _CUDA_LIB.parallax_cuda_fsw3_traceback.restype = ctypes.c_int
    except OSError:
        _CUDA_LIB = None


def fsw3_dual_score_batch_cpu(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target: bool, compute_jnt: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    if _DUAL_LIB is not None:
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        rvq_T = np.ascontiguousarray(rvq_cb.transpose(2, 0, 1).reshape(20, 64), dtype=np.float32)
        b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
        t_bias_c = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if (t_bias_flat is not None and len(t_bias_flat) == len(t_aa_flat)) else None
        tb_ptr = t_bias_c.ctypes.data if t_bias_c is not None else 0
        out_e = np.empty(P, dtype=np.float32)
        out_j = np.empty(P, dtype=np.float32) if compute_jnt else np.zeros(1, dtype=np.float32)
        _DUAL_LIB.fsw3_dual_int16_avx512(
            P, pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data, q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data, t_rvq_flat.ctypes.data, tb_ptr,
            rvq_T.ctypes.data, b62_T.ctypes.data, m3di.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen),
            1 if reverse_target else 0, 1 if compute_jnt else 0, out_e.ctypes.data, out_j.ctypes.data,
        )
        return out_e, (out_j if compute_jnt else np.zeros(P, dtype=np.float32))
    tb_arr = t_bias_flat if t_bias_flat is not None else np.empty(0, dtype=np.uint8)
    z = np.zeros_like(q_alpha_flat)
    se = fsw3_score_batch_numba(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, z, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, reverse_target,
    )
    sj = (
        fsw3_score_batch_numba(
            pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
            q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
            go, ge, fs, stop_pen, reverse_target,
        )
        if compute_jnt else np.zeros(P, dtype=np.float32)
    )
    return se, sj



def _ensure_cuda_tables(rvq_cb: np.ndarray, b62: np.ndarray, m3di: np.ndarray):
    global _CUDA_TABLES_KEY
    rvq_T = np.ascontiguousarray(rvq_cb.transpose(2, 0, 1).reshape(20, 64), dtype=np.float32)
    b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
    m3di_c = np.ascontiguousarray(m3di, dtype=np.float32)
    key = (rvq_T.tobytes(), b62_T.tobytes(), m3di_c.tobytes())
    if _CUDA_TABLES_KEY != key:
        err = _CUDA_LIB.parallax_cuda_upload_tables(rvq_T.ctypes.data, b62_T.ctypes.data, m3di_c.ctypes.data)
        if err != 0:
            raise RuntimeError(f"parallax_cuda_upload_tables failed with cudaError_t={err}")
        _CUDA_TABLES_KEY = key


def fsw3_dual_score_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, rvq_cb: np.ndarray, b62: np.ndarray, m3di: np.ndarray,
    go: float, ge: float, fs: float, stop_pen: float, reverse_target: bool, compute_jnt: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    global _CUDA_TABLES_KEY
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    if go < ge:
        raise ValueError(f"CUDA warp_solve_E requires go >= ge, got go={go}, ge={ge}")
    _ensure_cuda_tables(rvq_cb, b62, m3di)

    dev = "cuda"
    g_pq = torch.from_numpy(np.ascontiguousarray(pair_q_idx, dtype=np.int32)).to(dev)
    g_pt = torch.from_numpy(np.ascontiguousarray(pair_t_idx, dtype=np.int32)).to(dev)
    g_po = torch.from_numpy(np.ascontiguousarray(pair_q_off, dtype=np.int32)).to(dev)
    g_pl = torch.from_numpy(np.ascontiguousarray(pair_q_len, dtype=np.int32)).to(dev)
    t_lens = t_gpu["t_offsets"][g_pt + 1] - t_gpu["t_offsets"][g_pt]
    order = torch.argsort(t_lens.to(torch.int64) * 100000 + g_pl.to(torch.int64))
    g_pq_s = g_pq[order].contiguous(); g_pt_s = g_pt[order].contiguous()
    g_po_s = g_po[order].contiguous(); g_pl_s = g_pl[order].contiguous()

    # Packed __half2 uses half the registers -> launch up to 792 blocks (6,336 simultaneous warps on GPU!)
    n_blocks = min(792, max(32, (P + 7) // 8))
    max_lq_stride = int(g_pl.max().item()) + 4
    # 2 __half2s per (warp, row) = 4 float16 = 8 bytes (half of v0.1!)
    g_bnd = torch.empty((n_blocks * 8, max_lq_stride, 4), dtype=torch.float16, device=dev)
    g_oe = torch.empty(P, dtype=torch.float32, device=dev)
    g_oj = torch.empty(P, dtype=torch.float32, device=dev) if compute_jnt else torch.empty(1, dtype=torch.float32, device=dev)
    tb_ptr = t_gpu["t_bias"].data_ptr() if ("t_bias" in t_gpu and t_gpu["t_bias"] is not None) else 0

    err = _CUDA_LIB.parallax_cuda_fsw3_dual(
        P, g_pq_s.data_ptr(), g_pt_s.data_ptr(), g_po_s.data_ptr(), g_pl_s.data_ptr(),
        q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
        q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
        t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(), t_gpu["t_rvq"].data_ptr(), tb_ptr,
        g_bnd.data_ptr(), max_lq_stride, n_blocks,
        float(go), float(ge), float(fs), float(stop_pen),
        1 if reverse_target else 0, 1 if compute_jnt else 0, g_oe.data_ptr(), g_oj.data_ptr(),
    )
    if err != 0:
        raise RuntimeError(f"parallax_cuda_fsw3_dual failed with cudaError_t={err}")
    torch.cuda.synchronize()
    out_e = torch.empty(P, dtype=torch.float32, device=dev); out_e[order] = g_oe
    if compute_jnt:
        out_j = torch.empty(P, dtype=torch.float32, device=dev); out_j[order] = g_oj
        return out_e.cpu().numpy(), out_j.cpu().numpy()
    return out_e.cpu().numpy(), np.zeros(P, dtype=np.float32)


def fsw3_traceback_batch_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di, go, ge, fs, stop_pen,
) -> np.ndarray:
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.zeros((0, 9), dtype=np.int32)
    if _HAS_CPP_TB:
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        rvq_T = np.ascontiguousarray(rvq_cb.transpose(2, 0, 1).reshape(20, 64), dtype=np.float32)
        b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
        t_bias_c = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if (t_bias_flat is not None and len(t_bias_flat) == len(t_aa_flat)) else None
        tb_ptr = t_bias_c.ctypes.data if t_bias_c is not None else 0
        out = np.zeros((P, 9), dtype=np.int32)
        _DUAL_LIB.fsw3_v2_traceback_batch_cpp(
            P, pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data, q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data, t_rvq_flat.ctypes.data, tb_ptr,
            rvq_T.ctypes.data, b62_T.ctypes.data, m3di.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen), out.ctypes.data,
        )
        return out
    tb_arr = t_bias_flat if t_bias_flat is not None else np.empty(0, dtype=np.uint8)
    return fsw3_traceback_batch_numba(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di, go, ge, fs, stop_pen,
    )


def fsw3_traceback_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, t_offsets_cpu: np.ndarray,
    rvq_cb, b62, m3di, go, ge, fs, stop_pen, use_jnt: bool,
    cpu_fallback_args: tuple | None = None,
) -> np.ndarray:
    """Exact float32 CUDA warp-shuffle 3-state Gotoh traceback (matches CPU to float32 tie-breaking) (chunked <= 384 MB HBM)."""
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty((0, 9), dtype=np.int32)
    if _CUDA_LIB is None or not hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
        assert cpu_fallback_args is not None
        return fsw3_traceback_batch_fast(pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, *cpu_fallback_args)
    if go < ge:
        raise ValueError(f"CUDA warp prefix-max requires go >= ge, got go={go}, ge={ge}")

    _ensure_cuda_tables(rvq_cb, b62, m3di)
    out_all = np.zeros((P, 9), dtype=np.int32)
    t_lens = (t_offsets_cpu[pair_t_idx + 1] - t_offsets_cpu[pair_t_idx]).astype(np.int64)
    cell_sizes = pair_q_len.astype(np.int64) * t_lens

    MAX_CHUNK_BYTES = 384 * 1024 * 1024
    huge_ids = np.nonzero(cell_sizes > MAX_CHUNK_BYTES)[0]
    gpu_ids = np.nonzero(cell_sizes <= MAX_CHUNK_BYTES)[0]

    if len(gpu_ids) > 0:
        gpu_ids = gpu_ids[np.argsort(t_lens[gpu_ids])]
        chunks = []
        cur_start = 0; cur_bytes = 0
        for idx_i in range(len(gpu_ids)):
            sz = int(cell_sizes[gpu_ids[idx_i]])
            if idx_i > cur_start and (cur_bytes + sz > MAX_CHUNK_BYTES or (idx_i - cur_start) >= 16384):
                chunks.append(gpu_ids[cur_start:idx_i])
                cur_start = idx_i; cur_bytes = sz
            else:
                cur_bytes += sz
        if cur_start < len(gpu_ids):
            chunks.append(gpu_ids[cur_start:])

        tb_ptr = t_gpu["t_bias"].data_ptr() if t_gpu.get("t_bias") is not None else 0
        for ch in chunks:
            Pc = len(ch)
            szs = cell_sizes[ch]
            bt_off = np.zeros(Pc, dtype=np.int64)
            if Pc > 1: bt_off[1:] = np.cumsum(szs[:-1])
            tot_bt = max(1, int(bt_off[-1] + szs[-1]))

            pq_t = torch.from_numpy(np.ascontiguousarray(pair_q_idx[ch], dtype=np.int32)).to("cuda", non_blocking=True)
            pt_t = torch.from_numpy(np.ascontiguousarray(pair_t_idx[ch], dtype=np.int32)).to("cuda", non_blocking=True)
            po_t = torch.from_numpy(np.ascontiguousarray(pair_q_off[ch], dtype=np.int32)).to("cuda", non_blocking=True)
            pl_t = torch.from_numpy(np.ascontiguousarray(pair_q_len[ch], dtype=np.int32)).to("cuda", non_blocking=True)
            bo_t = torch.from_numpy(bt_off).to("cuda", non_blocking=True)

            max_lq = max(16, int(pair_q_len[ch].max()))
            n_blocks = min(1024, max(1, (Pc + 7) // 8))
            bnd_buf = torch.empty((n_blocks * 8, max_lq, 2), dtype=torch.float32, device="cuda")
            bt_buf = torch.empty(tot_bt, dtype=torch.uint8, device="cuda")
            out_t = torch.empty((Pc, 9), dtype=torch.int32, device="cuda")

            err = _CUDA_LIB.parallax_cuda_fsw3_traceback(
                Pc, pq_t.data_ptr(), pt_t.data_ptr(), po_t.data_ptr(), pl_t.data_ptr(),
                bo_t.data_ptr(),
                q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
                q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
                t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                t_gpu["t_rvq"].data_ptr(), tb_ptr,
                bnd_buf.data_ptr(), max_lq, n_blocks, bt_buf.data_ptr(),
                float(go), float(ge), float(fs), float(stop_pen),
                1 if use_jnt else 0, out_t.data_ptr(),
            )
            if err != 0:
                raise RuntimeError(f"CUDA traceback kernel launch failed with cudaError_t={err}")
            out_all[ch] = out_t.cpu().numpy()

    if len(huge_ids) > 0:
        if cpu_fallback_args is None:
            raise ValueError(f"{len(huge_ids)} pair(s) exceed 384 MB CUDA traceback buffer and cpu_fallback_args is None")
        out_all[huge_ids] = fsw3_traceback_batch_fast(
            pair_q_idx[huge_ids], pair_t_idx[huge_ids], pair_q_off[huge_ids], pair_q_len[huge_ids], *cpu_fallback_args
        )
    return out_all
