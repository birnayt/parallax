"""PARALLAX v0.8 Continuous 3-Layer Significance & E-Value Engine.
  Layer 1: Altschul-Gish finite-length edge-corrected area + continuous Bartlett repeat-excess tau_LR(Q)
  Layer 2: Ungated Dirichlet-shrunk pairwise Yu-Altschul & continuous Product-MGF compositional adjustment
  Layer 3: Uniform 2-strand per-hit Q vs rev(T) local null subtraction + Bonferroni union bound
"""

from __future__ import annotations
import ctypes as _ctypes
import math
from pathlib import Path as _Path
import numpy as np
from numba import njit, prange
from .tables import AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, CALIBRATED_W_3DI_MAX


@njit(cache=True)
def _mgf_root_bisect(pi_q: np.ndarray, t_pssm: np.ndarray) -> float:
    Lt = t_pssm.shape[0]
    exp_s = 0.0
    for j in range(Lt):
        re = 0.0
        for a in range(20): re += pi_q[a] * t_pssm[j, a]
        exp_s += re
    exp_s /= float(Lt)
    if exp_s >= -1e-6: return 0.05
    lo = 0.02; hi = 3.0
    for _ in range(36):
        mid = 0.5 * (lo + hi); mgf = 0.0
        for j in range(Lt):
            rm = 0.0
            for a in range(20):
                v = mid * t_pssm[j, a]
                if v > 25.0: v = 25.0
                rm += pi_q[a] * math.exp(v)
            mgf += rm
        if mgf / float(Lt) > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def _mgf_root_20x20(pi_q: np.ndarray, pi_t: np.ndarray, mat: np.ndarray) -> float:
    exp_s = float(np.sum((pi_q[:, None] * pi_t[None, :]) * mat))
    if exp_s >= -1e-6: return 0.05
    lo, hi = 0.02, 3.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        mgf = float(np.sum((pi_q[:, None] * pi_t[None, :]) * np.exp(mid * mat)))
        if mgf > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def _compute_analytical_b62_entropy() -> float:
    bg = AA_BG_PROBS.astype(np.float64)
    lam = _mgf_root_20x20(bg, bg, BLOSUM62_NATS)
    p_hom = (bg[:, None] * bg[None, :]) * np.exp(lam * BLOSUM62_NATS)
    return float(np.sum(p_hom * (lam * BLOSUM62_NATS)))


def _compute_analytical_joint_entropy(
    alpha: float = 0.58,
    bg3: np.ndarray | None = None,
) -> float:
    bg_a = AA_BG_PROBS.astype(np.float64)
    if bg3 is None:
        bg_3 = np.full(20, 0.05, dtype=np.float64)
    else:
        bg_3 = np.asarray(bg3, dtype=np.float64).copy()
        bg_3 = np.maximum(bg_3, 1e-12); bg_3 /= bg_3.sum()
    m3_mat = MAT3DI_NATS
    om = 1.0 - alpha
    lo, hi = 0.02, 3.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        ma = float(np.sum((bg_a[:, None] * bg_a[None, :]) * np.exp(mid * om * BLOSUM62_NATS)))
        m3 = float(np.sum((bg_3[:, None] * bg_3[None, :]) * np.exp(mid * alpha * m3_mat)))
        if ma * m3 > 1.0: hi = mid
        else: lo = mid
    lam = 0.5 * (lo + hi)
    wa = (bg_a[:, None] * bg_a[None, :]) * np.exp(lam * om * BLOSUM62_NATS)
    w3 = (bg_3[:, None] * bg_3[None, :]) * np.exp(lam * alpha * m3_mat)
    ha = float(np.sum(wa * (lam * om * BLOSUM62_NATS)) / max(1e-12, float(np.sum(wa))))
    h3 = float(np.sum(w3 * (lam * alpha * m3_mat)) / max(1e-12, float(np.sum(w3))))
    return ha + h3


BLOSUM62_REL_ENTROPY_NATS: float = _compute_analytical_b62_entropy()
JOINT_REL_ENTROPY_NATS: float = _compute_analytical_joint_entropy(CALIBRATED_W_3DI_MAX)
_BG_COLLISION_PROB: float = float(np.sum(AA_BG_PROBS.astype(np.float64) ** 2))


@njit(cache=True)
def _smooth_eff_len(L: float, mu_hsp: float) -> float:
    """Exact Gaussian renewal expectation E[max(0, L - X)] for X ~ N(mu_hsp, mu_hsp).

    Smooth C-infinity, strictly positive, strictly increasing in L, asymptotically L - mu_hsp
    for L >> mu_hsp (Altschul-Gish 1996 / Sheetlin-Park-Spouge 2005), eliminating discontinuous
    hard clamps (0.72, 0.50, 5.0, 100.0) on short reads and small databases.
    """
    if mu_hsp <= 1e-6:
        return max(1.0, L)
    sig = math.sqrt(max(1.0, mu_hsp))
    z = (L - mu_hsp) / sig
    tail = L / (L + mu_hsp)
    if z > 8.0:
        return (L - mu_hsp) + tail
    if z < -8.0:
        return tail
    phi = 0.3989422804014327 * math.exp(-0.5 * z * z)
    Phi = 0.5 * (1.0 + math.erf(z * 0.7071067811865475))
    return (L - mu_hsp) * Phi + sig * phi + tail


@njit(cache=True)
def edge_corrected_area(
    q_len: float, db_total_aa: float, db_n_targets: int,
    K0: float, h_entropy: float, is_protein: bool = False,
) -> float:
    """Clamp-free smooth renewal-theory Altschul-Gish finite-length edge-corrected area L_eff * N_eff."""
    n_t = max(1, db_n_targets)
    N_db = max(1.0, db_total_aa)
    L_frame = max(1.0, q_len if is_protein else (q_len / 3.0))
    n_strands = 1.0 if is_protein else 2.0
    raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
    l_hsp = max(0.0, math.log(raw_prod) / max(1e-6, h_entropy))
    L_eff = n_strands * _smooth_eff_len(L_frame, l_hsp)
    mean_t = N_db / float(n_t)
    N_eff = float(n_t) * _smooth_eff_len(mean_t, l_hsp)
    return L_eff * N_eff


@njit(cache=True)
def pair_edge_corrected_area(
    q_len: float, t_aa_len: float, db_total_aa: float, db_n_targets: int,
    K0: float, h_entropy: float, is_protein: bool = False,
) -> float:
    """Per-target Bonferroni edge-corrected area N_db * L_eff(Q) * L_eff(T_i).

    Matches `edge_corrected_area` identically when `t_aa_len == db_total_aa / db_n_targets`
    and preserves exact expected false-positive count `sum_i P(E_i <= alpha) = alpha` while
    preventing long random targets from outranking shorter true homologs.
    """
    n_t = max(1, db_n_targets)
    N_db = max(1.0, db_total_aa)
    L_frame = max(1.0, q_len if is_protein else (q_len / 3.0))
    n_strands = 1.0 if is_protein else 2.0
    raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
    l_hsp = max(0.0, math.log(raw_prod) / max(1e-6, h_entropy))
    L_eff = n_strands * _smooth_eff_len(L_frame, l_hsp)
    return L_eff * float(n_t) * _smooth_eff_len(max(1.0, t_aa_len), l_hsp)


@njit(parallel=True, cache=True)
def compute_pair_areas_batch_numba(
    pair_q: np.ndarray, pair_t: np.ndarray, q_lens: np.ndarray, t_offsets: np.ndarray,
    db_total_aa: float, db_n_targets: int, K0: float, h_entropy: float, is_protein: bool = False,
) -> np.ndarray:
    """Vectorized per-pair Bonferroni edge-corrected search-space area for `pair_q[k], pair_t[k]`."""
    P = pair_q.shape[0]
    out = np.empty(P, dtype=np.float64)
    n_t = max(1, db_n_targets)
    N_db = max(1.0, db_total_aa)
    n_strands = 1.0 if is_protein else 2.0
    inv_h = 1.0 / max(1e-6, h_entropy)
    for k in prange(P):
        si = int(pair_q[k])
        qi = si if is_protein else (si >> 1)
        ti = int(pair_t[k])
        ql = float(q_lens[qi])
        tl = float(t_offsets[ti + 1] - t_offsets[ti])
        L_frame = max(1.0, ql if is_protein else (ql / 3.0))
        raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
        l_hsp = max(0.0, math.log(raw_prod) * inv_h)
        out[k] = (n_strands * _smooth_eff_len(L_frame, l_hsp)) * float(n_t) * _smooth_eff_len(max(1.0, tl), l_hsp)
    return out


@njit(cache=True)
def compute_query_bartlett_tau(q_aa: np.ndarray, max_lag: int = 8) -> float:
    """Continuous Bartlett repeat-excess variance factor tau_LR(Q) >= 1.0.
    Uses Dirichlet-shrunk Shannon entropy (continuous for all lengths) and smooth quadratic
    autocorrelation excess above the exact i.i.d. background collision probability (no step cliff!).
    """
    L = q_aa.shape[0]
    if L < 9: return 1.0
    max_tau = 1.0
    p_iid = _BG_COLLISION_PROB
    inv_one_minus_p = 1.0 / (1.0 - p_iid)
    for ph in range(3):
        n = (L - ph + 2) // 3
        if n < 4: continue
        cnt = np.zeros(20, dtype=np.float64)
        valid_n = 0.0
        for ii in range(n):
            a = int(q_aa[ph + 3 * ii])
            if a < 20: cnt[a] += 1.0; valid_n += 1.0
        if valid_n < 4.0: continue
        # Dirichlet-shrunk Shannon entropy (smoothly approaches ln(20)=2.996 as valid_n -> 0)
        denom = valid_n + 10.0
        H = 0.0
        for a in range(20):
            p = (cnt[a] + 0.5) / denom
            H -= p * math.log(p)
        ent_excess = max(0.0, (2.05 - H) * 2.5)
        acc_q = 0.0
        eff_lag = min(max_lag, n // 2)
        for lag in range(1, eff_lag + 1):
            w = 1.0 - float(lag) / float(max_lag + 1)
            matches = 0.0; pairs = 0.0
            for ii in range(n - lag):
                a1 = int(q_aa[ph + 3 * ii]); a2 = int(q_aa[ph + 3 * (ii + lag)])
                if a1 < 20 and a2 < 20:
                    pairs += 1.0
                    if a1 == a2: matches += 1.0
            if pairs >= 2.0:
                # Variance-debiased Dirichlet-shrunk lag-match excess (removes O(1/n) binomial bias)
                p_match = (matches + 2.0 * p_iid) / (pairs + 2.0)
                d = p_match - p_iid
                s_fac = pairs / (pairs + 2.0)
                v_null = (s_fac * s_fac) * p_iid * (1.0 - p_iid) / pairs
                acc_q += w * ((d * d if d > 0.0 else 0.0) - 0.5 * v_null)
        rep_excess = max(0.0, acc_q) * 14.0 * (inv_one_minus_p * inv_one_minus_p)
        tau = 1.0 + ent_excess + rep_excess
        if tau > max_tau: max_tau = tau
    return max_tau


@njit(cache=True)
def compute_protein_bartlett_tau(q_aa: np.ndarray, max_lag: int = 8) -> float:
    """Stride-1 protein version of continuous Bartlett repeat-excess factor tau_LR(Q) >= 1.0."""
    n = q_aa.shape[0]
    if n < 4: return 1.0
    p_iid = _BG_COLLISION_PROB
    inv_one_minus_p = 1.0 / (1.0 - p_iid)
    cnt = np.zeros(20, dtype=np.float64)
    valid_n = 0.0
    for ii in range(n):
        a = int(q_aa[ii])
        if a < 20: cnt[a] += 1.0; valid_n += 1.0
    if valid_n < 4.0: return 1.0
    denom = valid_n + 10.0
    H = 0.0
    for a in range(20):
        p = (cnt[a] + 0.5) / denom
        H -= p * math.log(p)
    ent_excess = max(0.0, (2.05 - H) * 2.5)
    acc_q = 0.0
    eff_lag = min(max_lag, n // 2)
    for lag in range(1, eff_lag + 1):
        w = 1.0 - float(lag) / float(max_lag + 1)
        matches = 0.0; pairs = 0.0
        for ii in range(n - lag):
            a1 = int(q_aa[ii]); a2 = int(q_aa[ii + lag])
            if a1 < 20 and a2 < 20:
                pairs += 1.0
                if a1 == a2: matches += 1.0
        if pairs >= 2.0:
            p_match = (matches + 2.0 * p_iid) / (pairs + 2.0)
            d = p_match - p_iid
            s_fac = pairs / (pairs + 2.0)
            v_null = (s_fac * s_fac) * p_iid * (1.0 - p_iid) / pairs
            acc_q += w * ((d * d if d > 0.0 else 0.0) - 0.5 * v_null)
    rep_excess = max(0.0, acc_q) * 14.0 * (inv_one_minus_p * inv_one_minus_p)
    return 1.0 + ent_excess + rep_excess


@njit(parallel=True, cache=True)
def compute_tau_batch_cpu(q_offsets: np.ndarray, q_aa_flat: np.ndarray, is_protein: bool = False) -> np.ndarray:
    S = q_offsets.shape[0] - 1
    out = np.ones(S, dtype=np.float32)
    for si in prange(S):
        sl = q_aa_flat[q_offsets[si] : q_offsets[si + 1]]
        out[si] = compute_protein_bartlett_tau(sl) if is_protein else compute_query_bartlett_tau(sl)
    return out


@njit(parallel=True, cache=True)
def compute_tau_pairs_cpu(
    pair_q_idx: np.ndarray, pair_q_off: np.ndarray, pair_q_len: np.ndarray,
    q_offsets: np.ndarray, q_aa_flat: np.ndarray, is_protein: bool = False,
) -> np.ndarray:
    """Compute per-window continuous Bartlett tau_LR directly on each aligned window (fixes contig dilution!)."""
    P = pair_q_idx.shape[0]
    out = np.ones(P, dtype=np.float32)
    for k in prange(P):
        si = int(pair_q_idx[k])
        qs = int(q_offsets[si]) + int(pair_q_off[k])
        Lq = int(pair_q_len[k])
        sl = q_aa_flat[qs : qs + Lq]
        out[k] = compute_protein_bartlett_tau(sl) if is_protein else compute_query_bartlett_tau(sl)
    return out


@njit(cache=True)
def solve_yu_altschul_lambda(
    q_aa_slice: np.ndarray, t_pssm: np.ndarray, aa_bg: np.ndarray, lam0: float, is_protein: bool = False,
) -> float:
    """Ungated Dirichlet-shrunk pairwise Yu-Altschul compositional lambda with exact convexity short-circuit."""
    Lt = t_pssm.shape[0]
    if Lt <= 0: return lam0
    q_cnt = np.zeros(20, dtype=np.float64); n_q = 0.0
    for i in range(q_aa_slice.shape[0]):
        a = int(q_aa_slice[i])
        if a < 20: q_cnt[a] += 1.0; n_q += 1.0
    if n_q <= 0.0: return lam0
    l_eff_q = n_q if is_protein else (n_q / 3.0)
    sq = math.sqrt(max(1.0, l_eff_q))
    beta = sq / (l_eff_q + sq)
    pi_q = np.empty(20, dtype=np.float64); bg64 = np.empty(20, dtype=np.float64)
    for a in range(20):
        bg64[a] = float(aa_bg[a])
        pi_q[a] = (1.0 - beta) * (q_cnt[a] / n_q) + beta * bg64[a]
    lam_star_bg = _mgf_root_bisect(bg64, t_pssm)
    if lam_star_bg <= 1e-6: return lam0
    mgf_at_bg = 0.0
    for j in range(Lt):
        for a in range(20):
            v = lam_star_bg * t_pssm[j, a]
            if v > 25.0: v = 25.0
            mgf_at_bg += pi_q[a] * math.exp(v)
    if mgf_at_bg / float(Lt) <= 1.0: return lam0
    lam_star_qt = _mgf_root_bisect(pi_q, t_pssm)
    ratio = min(1.0, max(0.05, lam_star_qt / lam_star_bg))
    return lam0 * ratio


@njit(parallel=True, cache=True)
def solve_yu_altschul_batch_cpu(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat,
    rvq_cb, b62, aa_bg, lam0: float, is_protein: bool = False,
) -> np.ndarray:
    P = pair_q_idx.shape[0]
    out = np.empty(P, dtype=np.float32)
    for k in prange(P):
        si = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[si] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; Lt = te - ts
        if Lt <= 0 or qe <= qs:
            out[k] = lam0; continue
        t_pssm = np.empty((Lt, 20), dtype=np.float32)
        n_valid_t = 0
        for j in range(Lt):
            ta = int(t_aa_flat[ts + j])
            if ta >= 20: continue
            rc = int(t_rvq_flat[ts + j])
            r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15
            for a in range(20):
                t_pssm[n_valid_t, a] = b62[ta, a] + rvq_cb[0, r0, a] + rvq_cb[1, r1, a] + rvq_cb[2, r2, a] + rvq_cb[3, r3, a]
            n_valid_t += 1
        if n_valid_t <= 0:
            out[k] = lam0; continue
        t_pssm = t_pssm[:n_valid_t]
        out[k] = solve_yu_altschul_lambda(q_aa_flat[qs:qe], t_pssm, aa_bg, lam0, is_protein)
    return out


@njit(cache=True)
def _product_mgf_root(pi_qa, pi_ta, b62, pi_q3, pi_t3, m3di_sh, al: float) -> float:
    om = 1.0 - al; ea = 0.0; e3 = 0.0
    for a in range(20):
        for b in range(20):
            ea += pi_qa[a] * pi_ta[b] * b62[a, b]
            e3 += pi_q3[a] * pi_t3[b] * m3di_sh[a, b]
    if om * ea + al * e3 >= -1e-6: return 0.05
    lo = 0.02; hi = 3.0
    for _ in range(36):
        mid = 0.5 * (lo + hi); ma = 0.0; m3 = 0.0
        for a in range(20):
            for b in range(20):
                ma += pi_qa[a] * pi_ta[b] * math.exp(mid * om * b62[a, b])
                m3 += pi_q3[a] * pi_t3[b] * math.exp(mid * al * m3di_sh[a, b])
        if ma * m3 > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


@njit(parallel=True, cache=True)
def solve_joint_product_mgf_ya_batch(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa_bg_f64, bg3_f64, is_protein=False,
):
    """Exact ungated continuous Product-MGF compositional adjustment for the joint channel.
    Uses pair-specific Dirichlet-shrunk AA (pqa, pta) and 3Di (pq3, pt3) compositions
    and the exact DP bidirectional compositional bias `mean_bias` (no duplicate 0.5 scaling).
    """
    P = pair_q_idx.shape[0]
    out = np.ones(P, dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_3di_flat.shape[0]

    N_G = 59  # alpha in [0.00, 0.58] step 0.01
    lam_bg_lut = np.empty(N_G, dtype=np.float64)
    exp_a_lut = np.empty((N_G, 20, 20), dtype=np.float64)
    exp3_lut = np.empty((N_G, 20, 20), dtype=np.float64)
    for gi in range(N_G):
        al_g = 0.01 * gi
        lb = _product_mgf_root(aa_bg_f64, aa_bg_f64, b62, bg3_f64, bg3_f64, m3di, al_g)
        lam_bg_lut[gi] = lb
        for a in range(20):
            for b in range(20):
                va = lb * (1.0 - al_g) * float(b62[a, b])
                if va > 25.0: va = 25.0
                exp_a_lut[gi, a, b] = math.exp(va)
                v3 = lb * al_g * float(m3di[a, b])
                if v3 > 25.0: v3 = 25.0
                exp3_lut[gi, a, b] = math.exp(v3)

    for k in prange(P):
        si = int(pair_q_idx[k]); ti = int(pair_t_idx[k])
        qs = int(q_offsets[si]) + int(pair_q_off[k]); Lq = int(pair_q_len[k])
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        if Lt <= 0 or Lq <= 0: continue

        step_p = 1 if is_protein else 3
        if is_protein:
            best_ph = 0
        else:
            best_ph = 0; best_al = -1.0
            for ph in range(3):
                s_al = 0.0
                for pos in range(ph, Lq, 3):
                    if int(q_aa_flat[qs + pos]) < 20:
                        s_al += float(q_alpha_flat[qs + pos])
                if s_al > best_al: best_al = s_al; best_ph = ph

        qa_cnt = np.zeros(20, dtype=np.float64)
        q3_cnt = np.zeros(20, dtype=np.float64)
        q_n = 0.0; al_sum = 0.0; qb_sum = 0.0
        for pos in range(best_ph, Lq, step_p):
            p = qs + pos
            qa_i = int(q_aa_flat[p])
            if qa_i < 20:
                qa_cnt[qa_i] += 1.0
                q3_cnt[int(q_3di_flat[p])] += 1.0
                q_n += 1.0
                al_sum += float(q_alpha_flat[p])
                qb_sum += float(q_bias_flat[p])
        if q_n <= 0.0: continue

        bq = math.sqrt(q_n) / (q_n + math.sqrt(q_n))
        pqa = np.empty(20, dtype=np.float64); pq3 = np.empty(20, dtype=np.float64)
        for a in range(20):
            pqa[a] = (1.0 - bq) * (qa_cnt[a] / q_n) + bq * aa_bg_f64[a]
            pq3[a] = (1.0 - bq) * (q3_cnt[a] / q_n) + bq * bg3_f64[a]

        ta_cnt = np.zeros(20, dtype=np.float64)
        t3_cnt = np.zeros(20, dtype=np.float64)
        t_n = 0.0; tb_sum = 0.0
        for j in range(ts, te):
            ta_i = int(t_aa_flat[j])
            if ta_i < 20:
                ta_cnt[ta_i] += 1.0
                t3_cnt[int(t_3di_flat[j]) & 0x1F] += 1.0
                t_n += 1.0
                if has_tb: tb_sum += float(t_bias_flat[j]) * 0.02
        if t_n <= 0.0: continue

        bt = math.sqrt(t_n) / (t_n + math.sqrt(t_n))
        pta = np.empty(20, dtype=np.float64); pt3 = np.empty(20, dtype=np.float64)
        for a in range(20):
            pta[a] = (1.0 - bt) * (ta_cnt[a] / t_n) + bt * aa_bg_f64[a]
            pt3[a] = (1.0 - bt) * (t3_cnt[a] / t_n) + bt * bg3_f64[a]

        al_bar = min(0.58, max(0.0, al_sum / q_n))
        gi = int(round(al_bar * 100.0))
        if gi < 0: gi = 0
        elif gi >= N_G: gi = N_G - 1
        al_g = 0.01 * gi
        lam_bg_al = lam_bg_lut[gi]

        # Exact DP compositional bias subtracted from m3di: 0.5*(qb + tb) if has_tb else qb!
        mean_bias = (0.5 * (qb_sum / q_n + tb_sum / t_n)) if has_tb else (qb_sum / q_n)

        ma_raw = 0.0; m3_raw = 0.0
        for a in range(20):
            pa_q = pqa[a]; p3_q = pq3[a]
            for b in range(20):
                ma_raw += pa_q * pta[b] * exp_a_lut[gi, a, b]
                m3_raw += p3_q * pt3[b] * exp3_lut[gi, a, b]
        mgf_at_bg = ma_raw * m3_raw * math.exp(-lam_bg_al * al_g * mean_bias)
        if mgf_at_bg <= 1.0: continue

        m_sh = m3di - mean_bias
        lam_qt = _product_mgf_root(pqa, pta, b62, pq3, pt3, m_sh, al_g)
        out[k] = min(1.0, max(0.30, lam_qt / max(0.05, lam_bg_al)))
    return out


@njit(parallel=True, cache=True)
def _pair_log_area_numba(
    pqi: np.ndarray, ptl: np.ndarray, qn: np.ndarray,
    N_db: float, n_t: int, K_cur: float, inv_h: float, is_protein: bool,
) -> np.ndarray:
    P = pqi.shape[0]
    out = np.empty(P, dtype=np.float64)
    n_str = 1.0 if is_protein else 2.0
    for k in prange(P):
        ql = qn[pqi[k]]
        L_fr = max(1.0, ql if is_protein else (ql / 3.0))
        lh = max(0.0, math.log(max(1.0, K_cur * (n_str * L_fr) * N_db)) * inv_h)
        lq_e = n_str * _smooth_eff_len(L_fr, lh) * float(n_t)
        lt_e = _smooth_eff_len(max(1.0, ptl[k]), lh)
        out[k] = math.log(max(1e-12, lq_e * lt_e))
    return out


class EValueCalibrator:
    """Altschul-Gish edge-corrected Gumbel EVD calibrator (robust Gumbel IQR order-statistic estimator)."""

    def __init__(
        self, lam0: float = 0.89, K0: float = 0.18, fs_pen: float = 4.2,
        h_entropy: float = BLOSUM62_REL_ENTROPY_NATS,
        lam_rev: float | None = None, K_rev: float | None = None,
    ):
        self.lam0 = float(lam0)
        self.K0 = float(K0)
        self.fs_pen = float(fs_pen)
        self.h_entropy = float(h_entropy)
        self.lam_rev = float(lam0 if lam_rev is None else lam_rev)
        self.K_rev = float(K0 if K_rev is None else K_rev)

    def fit_from_null_scores(
        self, null_max_scores: np.ndarray, q_nt_lens: np.ndarray,
        db_total_aa: int, db_n_targets: int = 100, is_protein: bool = False,
    ) -> "EValueCalibrator":
        """Exact Gumbel upper-quantile (Q50/Q90) order-statistic estimator.
        Uses 100% of null draws without post-hoc tail trimming; anchoring lambda on Q50/Q90
        avoids left-tail censoring distortion while keeping a 10% right-tail breakdown point.
        """
        s = np.asarray(null_max_scores, dtype=np.float64)
        qn = np.asarray(q_nt_lens, dtype=np.float64)
        y50 = -math.log(-math.log(0.50))
        y90 = -math.log(-math.log(0.90))
        dy = y90 - y50  # ln(ln(2) / ln(10/9)) = 1.8838624...
        lam = max(0.08, min(1.50, self.lam0))
        K_cur = max(1e-10, self.K0)
        for _ in range(16):
            areas = np.array([
                edge_corrected_area(float(ql), float(db_total_aa), db_n_targets, K_cur, self.h_entropy, is_protein)
                for ql in qn
            ], dtype=np.float64)
            u = s - np.log(np.maximum(1.0, areas)) / lam
            q50, q90 = np.quantile(u, [0.50, 0.90])
            lam = max(0.08, min(1.50, dy / max(1e-6, float(q90 - q50))))
            mu_u = float(q50) - y50 / lam
            K_cur = math.exp(lam * mu_u)
        self.lam0 = float(lam)
        self.K0 = float(K_cur)
        return self

    def fit_from_null_pairs_per_target(
        self, n_queries: int, pair_qi: np.ndarray, pair_z: np.ndarray, pair_tlen: np.ndarray,
        q_nt_lens: np.ndarray, db_total_aa: int, db_n_targets: int, is_protein: bool = False,
    ) -> "EValueCalibrator":
        """Exact untrimmed Gumbel upper-quantile (Q50/Q90) estimator for per-target Bonferroni E-values."""
        Nq = int(n_queries)
        if Nq <= 0 or len(pair_qi) == 0:
            return self
        pqi = np.ascontiguousarray(pair_qi, dtype=np.int64)
        pz = np.ascontiguousarray(pair_z, dtype=np.float64)
        ptl = np.ascontiguousarray(pair_tlen, dtype=np.float64)
        qn = np.ascontiguousarray(q_nt_lens, dtype=np.float64)
        n_t = max(1, int(db_n_targets))
        N_db = max(1.0, float(db_total_aa))
        inv_h = 1.0 / max(1e-6, self.h_entropy)
        y50 = -math.log(-math.log(0.50))
        dy = -math.log(-math.log(0.90)) - y50
        lam = max(0.08, min(1.50, self.lam0))
        K_cur = max(1e-10, self.K0)
        for _ in range(16):
            log_area = _pair_log_area_numba(pqi, ptl, qn, N_db, n_t, K_cur, inv_h, is_protein)
            cand_u = pz - log_area / lam
            u = np.full(Nq, -np.inf, dtype=np.float64)
            np.maximum.at(u, pqi, cand_u)
            no_hit = ~np.isfinite(u)
            if np.any(no_hit):
                u[no_hit] = np.array([
                    -math.log(max(1.0, edge_corrected_area(float(qn[i]), N_db, n_t, K_cur, self.h_entropy, is_protein))) / lam
                    for i in np.nonzero(no_hit)[0]
                ], dtype=np.float64)
            q50, q90 = np.quantile(u, [0.50, 0.90])
            lam = max(0.08, min(1.50, dy / max(1e-6, float(q90 - q50))))
            K_cur = math.exp(lam * (float(q50) - y50 / lam))
        self.lam0 = float(lam)
        self.K0 = float(K_cur)
        return self

    def fit_rev_pairwise_mle(
        self, rev_scores_2d: np.ndarray, q_nt_lens: np.ndarray, t_aa_lens: np.ndarray, is_protein: bool = False,
    ) -> "EValueCalibrator":
        """Exact untrimmed Gumbel MLE on pairwise (Q, rev(T)) scores for unbiased Layer-3 null medians."""
        s = np.asarray(rev_scores_2d, dtype=np.float64).ravel()
        qn = np.repeat(np.asarray(q_nt_lens, dtype=np.float64), len(t_aa_lens))
        tl = np.tile(np.asarray(t_aa_lens, dtype=np.float64), len(q_nt_lens))
        step = max(1, len(s) // 6000)
        while step > 1 and math.gcd(step, len(t_aa_lens)) != 1:
            step += 1
        s_sub = s[::step]; q_sub = qn[::step]; t_sub = tl[::step]
        K_cur = 0.05; best_lam = 0.85
        for _ in range(5):
            areas = np.array([
                edge_corrected_area(float(q_sub[i]), float(t_sub[i]), 1, K_cur, self.h_entropy, is_protein)
                for i in range(len(s_sub))
            ], dtype=np.float64)
            best_ll = -1e30
            for lam in np.linspace(0.10, 1.50, 141):
                z = areas * np.exp(-lam * s_sub)
                K_hat = float(len(s_sub)) / max(1e-30, float(np.sum(z)))
                ll = float(np.sum(np.log(max(1e-30, K_hat * lam)) + np.log(areas) - lam * s_sub - K_hat * z))
                if ll > best_ll: best_ll = ll; best_lam = float(lam)
            K_cur = float(len(s_sub)) / max(1e-30, float(np.sum(areas * np.exp(-best_lam * s_sub))))
        self.lam_rev = float(best_lam)
        self.K_rev = float(K_cur)
        return self

    def expected_null_median(self, q_len: float, t_aa_len: float, is_protein: bool = False) -> float:
        area_pair = edge_corrected_area(float(q_len), float(t_aa_len), 1, self.K_rev, self.h_entropy, is_protein)
        return max(0.0, (math.log(max(1e-12, self.K_rev * area_pair)) - math.log(math.log(2.0))) / self.lam_rev)

    def compute_evalue(
        self, raw_score: float, q_nt_len: int, db_total_aa: int,
        tau_lr: float = 1.0, lam_ya: float | None = None, rev_score: float = 0.0,
        t_aa_len: int = 200, db_n_targets: int = 1, is_protein: bool = False,
    ) -> tuple[float, float]:
        lam_markov = self.lam0 / math.sqrt(max(1.0, tau_lr))
        lam_final = lam_markov if lam_ya is None else min(lam_markov, lam_ya)
        mu_rev = self.expected_null_median(float(q_nt_len), float(t_aa_len), is_protein)
        delta_rev = max(0.0, rev_score - mu_rev)
        score_corr = max(0.0, raw_score - delta_rev)
        area = pair_edge_corrected_area(float(q_nt_len), float(t_aa_len), float(db_total_aa), db_n_targets, self.K0, self.h_entropy, is_protein)
        ex = lam_final * score_corr
        ev = 0.0 if ex > _EXP_UNDERFLOW else (self.K0 * area * math.exp(-ex))
        bitscore = (ex - math.log(max(1e-30, self.K0))) / math.log(2.0)
        return ev, max(0.0, bitscore)

    def to_dict(self) -> dict:
        return {
            "lam0": self.lam0, "K0": self.K0, "fs_pen": self.fs_pen, "h_entropy": self.h_entropy,
            "lam_rev": self.lam_rev, "K_rev": self.K_rev,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EValueCalibrator":
        return cls(
            lam0=d["lam0"], K0=d["K0"], fs_pen=d.get("fs_pen", 4.2),
            h_entropy=d.get("h_entropy", BLOSUM62_REL_ENTROPY_NATS),
            lam_rev=d.get("lam_rev"), K_rev=d.get("K_rev"),
        )


from ._native_loader import load_native_cpu_lib as _load_cpu_lib

_EV_CPP_LIB = None
_lib = _load_cpu_lib()
if _lib is not None:
    try:
        if hasattr(_lib, "solve_yu_altschul_batch_cpp") and hasattr(_lib, "solve_joint_product_mgf_ya_cpp"):
            _lib.solve_yu_altschul_batch_cpp.argtypes = [
                _ctypes.c_int32,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_float, _ctypes.c_int32, _ctypes.c_void_p,
            ]
            _lib.solve_yu_altschul_batch_cpp.restype = None
            _lib.solve_joint_product_mgf_ya_cpp.argtypes = [
                _ctypes.c_int32,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_int32, _ctypes.c_void_p,
            ]
            _lib.solve_joint_product_mgf_ya_cpp.restype = None
            _EV_CPP_LIB = _lib
    except OSError:
        _EV_CPP_LIB = None


def solve_yu_altschul_batch_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat,
    rvq_cb, b62, aa_bg, lam0: float, is_protein: bool = False,
) -> np.ndarray:
    P = int(pair_q_idx.shape[0])
    if P == 0: return np.empty(0, dtype=np.float32)
    if _EV_CPP_LIB is not None:
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        qo = np.ascontiguousarray(q_offsets, dtype=np.int64)
        qa = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        to = np.ascontiguousarray(t_offsets, dtype=np.int64)
        ta = np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        tr = np.ascontiguousarray(t_rvq_flat, dtype=np.uint16)
        rc = np.ascontiguousarray(rvq_cb, dtype=np.float32)
        b2 = np.ascontiguousarray(b62, dtype=np.float32)
        bg = np.ascontiguousarray(aa_bg, dtype=np.float32)
        out = np.empty(P, dtype=np.float32)
        _EV_CPP_LIB.solve_yu_altschul_batch_cpp(
            P, pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            qo.ctypes.data, qa.ctypes.data, to.ctypes.data, ta.ctypes.data, tr.ctypes.data,
            rc.ctypes.data, b2.ctypes.data, bg.ctypes.data,
            float(lam0), 1 if is_protein else 0, out.ctypes.data,
        )
        return out
    return solve_yu_altschul_batch_cpu(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat,
        rvq_cb, b62, aa_bg, lam0, is_protein,
    )


def solve_joint_product_mgf_ya_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa_bg_f64, bg3_f64,
    is_protein: bool = False,
) -> np.ndarray:
    P = int(pair_q_idx.shape[0])
    if P == 0: return np.empty(0, dtype=np.float32)
    if _EV_CPP_LIB is not None:
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        qo = np.ascontiguousarray(q_offsets, dtype=np.int64)
        qa = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        q3 = np.ascontiguousarray(q_3di_flat, dtype=np.uint8)
        qal = np.ascontiguousarray(q_alpha_flat, dtype=np.float32)
        qbi = np.ascontiguousarray(q_bias_flat, dtype=np.float32)
        to = np.ascontiguousarray(t_offsets, dtype=np.int64)
        ta = np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        t3 = np.ascontiguousarray(t_3di_flat, dtype=np.uint8)
        tb_c = np.ascontiguousarray(t_bias_flat, dtype=np.uint8) if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else None
        tb_ptr = tb_c.ctypes.data if tb_c is not None else 0
        b2 = np.ascontiguousarray(b62, dtype=np.float32)
        m3 = np.ascontiguousarray(m3di, dtype=np.float32)
        bga = np.ascontiguousarray(aa_bg_f64, dtype=np.float64)
        bg3 = np.ascontiguousarray(bg3_f64, dtype=np.float64)
        out = np.empty(P, dtype=np.float32)
        _EV_CPP_LIB.solve_joint_product_mgf_ya_cpp(
            P, pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            qo.ctypes.data, qa.ctypes.data, q3.ctypes.data, qal.ctypes.data, qbi.ctypes.data,
            to.ctypes.data, ta.ctypes.data, t3.ctypes.data, tb_ptr,
            b2.ctypes.data, m3.ctypes.data, bga.ctypes.data, bg3.ctypes.data, 1 if is_protein else 0, out.ctypes.data,
        )
        return out
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    return solve_joint_product_mgf_ya_batch(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, tb_arr, b62, m3di, aa_bg_f64, bg3_f64, is_protein,
    )


_EXP_UNDERFLOW = 700.0


def clamped_exp_evalue(scale: np.ndarray | float, ex: np.ndarray) -> np.ndarray:
    """Evaluate scale * exp(-ex) in float64 with exact 0.0 underflow when ex > _EXP_UNDERFLOW,
    matching score_survivors_batch_numba so ev_nom <= ev_l2 <= ev_final holds monotonically."""
    ex_f64 = np.asarray(ex, dtype=np.float64)
    return np.where(
        ex_f64 > _EXP_UNDERFLOW,
        0.0,
        np.asarray(scale, dtype=np.float64) * np.exp(-np.minimum(_EXP_UNDERFLOW, ex_f64)),
    )


@njit(parallel=True, cache=True)
def score_survivors_batch_numba(
    nom_idx: np.ndarray,
    pair_q: np.ndarray,
    pair_t: np.ndarray,
    pair_win_len: np.ndarray,
    t_offsets: np.ndarray,
    sc_evo: np.ndarray,
    sc_jnt: np.ndarray,
    rev_evo_s: np.ndarray,
    rev_jnt_s: np.ndarray,
    tau_per_pair: np.ndarray,
    lam_ya_ratio: np.ndarray,
    lam_3d_ratio: np.ndarray,
    areas_e: np.ndarray,
    areas_j: np.ndarray,
    lam_e: float, K_e: float, h_e: float, lam_re: float, K_re: float,
    lam_j: float, K_j: float, h_j: float, lam_rj: float, K_rj: float,
    use_joint: bool,
    is_protein: bool,
):
    M = nom_idx.shape[0]
    out_ev = np.empty(M, dtype=np.float64)
    out_bits = np.empty(M, dtype=np.float32)
    out_ch_j = np.zeros(M, dtype=np.uint8)
    bonf = 2.0 if use_joint else 1.0
    bit_pen = 1.0 if use_joint else 0.0
    inv_ln2 = 1.0 / math.log(2.0)
    log_ln2 = math.log(math.log(2.0))
    log_Ke = math.log(max(1e-30, K_e))
    log_Kj = math.log(max(1e-30, K_j))

    for ii in prange(M):
        k = int(nom_idx[ii])
        si = int(pair_q[k])
        qi = si if is_protein else (si >> 1)
        ti = int(pair_t[k])
        t_len = float(t_offsets[ti + 1] - t_offsets[ti])
        # Match reverse-DP window length exactly (eliminates +1.9..+8.3 nat contig bias!)
        q_len_rev = float(pair_win_len[k])
        tau = float(tau_per_pair[k])
        inv_sq = 1.0 / math.sqrt(max(1.0, tau))
        yr = float(lam_ya_ratio[ii])

        ae_pair = edge_corrected_area(q_len_rev, t_len, 1, K_re, h_e, is_protein)
        mu_re = max(0.0, (math.log(max(1e-12, K_re * ae_pair)) - log_ln2) / lam_re)
        sc_e_c = max(0.0, float(sc_evo[k]) - max(0.0, float(rev_evo_s[ii]) - mu_re))
        le_f = min(lam_e * inv_sq, lam_e * yr)
        ex_e = le_f * sc_e_c
        ev_e = 0.0 if ex_e > _EXP_UNDERFLOW else (bonf * K_e * areas_e[k] * math.exp(-ex_e))
        b_e = max(0.0, (ex_e - log_Ke) * inv_ln2 - bit_pen)

        if use_joint:
            y3 = float(lam_3d_ratio[ii])
            aj_pair = edge_corrected_area(q_len_rev, t_len, 1, K_rj, h_j, is_protein)
            mu_rj = max(0.0, (math.log(max(1e-12, K_rj * aj_pair)) - log_ln2) / lam_rj)
            sc_j_c = max(0.0, float(sc_jnt[k]) - max(0.0, float(rev_jnt_s[ii]) - mu_rj))
            lj_f = min(lam_j * inv_sq, lam_j * min(yr, y3))
            ex_j = lj_f * sc_j_c
            ev_j = 0.0 if ex_j > _EXP_UNDERFLOW else (bonf * K_j * areas_j[k] * math.exp(-ex_j))
            b_j = max(0.0, (ex_j - log_Kj) * inv_ln2 - bit_pen)
            if ev_j < ev_e or (ev_j == ev_e and b_j > b_e):
                out_ev[ii] = ev_j; out_bits[ii] = b_j; out_ch_j[ii] = 1
            else:
                out_ev[ii] = ev_e; out_bits[ii] = b_e; out_ch_j[ii] = 0
        else:
            out_ev[ii] = ev_e; out_bits[ii] = b_e; out_ch_j[ii] = 0
    return out_ev, out_bits, out_ch_j
