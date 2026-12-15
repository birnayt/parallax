"""PARALLAX 3-Layer Zero-Inflation E-Value Calibration Engine.
  Layer 1: Calibrated ALP/Island Gumbel surface + repeat-excess Markov lag-k Bartlett variance inflation tau_LR(Q).
  Layer 2: KL-gated Pairwise Dirichlet-shrunk Yu-Altschul composition ratio via globally convergent bisection.
  Layer 3: Per-hit Q vs rev(T) local null excess subtraction Delta_rev.
"""

from __future__ import annotations
import math
import numpy as np
from numba import njit, prange


@njit(cache=True)
def compute_query_bartlett_tau(q_aa: np.ndarray, max_lag: int = 8) -> float:
    """Analytical O(L_nt) repeat-excess Markov lag-k Bartlett variance inflation tau_LR(Q) >= 1.0."""
    Lq = q_aa.shape[0]
    if Lq < 24:
        return 1.0
    max_tau = 1.0
    for phase in range(3):
        m = (Lq - phase) // 3
        if m < 8: continue
        cnt = np.zeros(20, dtype=np.int32)
        valid_n = 0
        for idx in range(m):
            a = int(q_aa[phase + 3 * idx])
            if a < 20: cnt[a] += 1; valid_n += 1
        if valid_n < 8: continue
        H = 0.0
        inv_n = 1.0 / float(valid_n)
        for a in range(20):
            if cnt[a] > 0:
                p = cnt[a] * inv_n
                H -= p * math.log(p)
        ent_excess = max(0.0, (2.05 - H) * 2.5) if valid_n >= 20 else 0.0

        rep_excess = 0.0
        for k in range(1, min(max_lag + 1, m // 2)):
            matches = 0; c_tot = m - k
            for idx in range(c_tot):
                a1 = int(q_aa[phase + 3 * idx]); a2 = int(q_aa[phase + 3 * (idx + k)])
                if a1 < 20 and a1 == a2: matches += 1
            p_match = matches / float(c_tot)
            if p_match > 0.22:
                w = 1.0 - float(k) / float(max_lag + 1)
                rep_excess += 2.0 * w * (p_match - 0.16) * 5.0
        tau = 1.0 + ent_excess + rep_excess
        if tau > max_tau: max_tau = tau
    return max_tau


@njit(parallel=True, cache=True)
def compute_tau_batch_cpu(q_offsets: np.ndarray, q_aa_flat: np.ndarray) -> np.ndarray:
    Ns = q_offsets.shape[0] - 1
    out = np.ones(Ns, dtype=np.float32)
    for si in prange(Ns):
        qs = q_offsets[si]; qe = q_offsets[si + 1]
        if qe - qs >= 24:
            out[si] = compute_query_bartlett_tau(q_aa_flat[qs:qe])
    return out


@njit(cache=True)
def _mgf_root_bisect(pi_q: np.ndarray, t_pssm_20: np.ndarray) -> float:
    Lt = t_pssm_20.shape[0]
    if Lt < 4: return 1.0
    exp_s = 0.0; max_s = -1e9
    for j in range(Lt):
        for a in range(20):
            s = float(t_pssm_20[j, a])
            exp_s += pi_q[a] * s
            if pi_q[a] > 1e-6 and s > max_s: max_s = s
    exp_s /= float(Lt)
    if exp_s >= -0.02 or max_s <= 0.05: return 0.0

    lo = 0.0; hi = 0.25
    for _ in range(12):
        val = 0.0
        for j in range(Lt):
            for a in range(20):
                x = hi * float(t_pssm_20[j, a])
                if x > 40.0: x = 40.0
                val += pi_q[a] * math.exp(x)
        val /= float(Lt)
        if val > 1.0: break
        lo = hi; hi *= 2.0
        if hi > 16.0: return 16.0

    for _ in range(22):
        mid = 0.5 * (lo + hi)
        val = 0.0
        for j in range(Lt):
            for a in range(20):
                x = mid * float(t_pssm_20[j, a])
                if x > 40.0: x = 40.0
                val += pi_q[a] * math.exp(x)
        val /= float(Lt)
        if val > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def solve_yu_altschul_lambda(q_aa_win: np.ndarray, t_pssm_20: np.ndarray, aa_bg: np.ndarray, lambda_nom: float) -> float:
    q_cnt = np.zeros(20, dtype=np.float64)
    n_q = 0.0
    for i in range(q_aa_win.shape[0]):
        a = int(q_aa_win[i])
        if a < 20: q_cnt[a] += 1.0; n_q += 1.0
    if n_q < 12.0: return lambda_nom

    l_eff_q = max(12.0, n_q / 3.0)
    alpha_q = math.sqrt(l_eff_q)
    pi_q = np.empty(20, dtype=np.float64)
    pi_bg = np.empty(20, dtype=np.float64)
    kl_bg = 0.0
    for a in range(20):
        pi_bg[a] = float(aa_bg[a])
        pi_q[a] = (q_cnt[a] / n_q * l_eff_q + alpha_q * pi_bg[a]) / (l_eff_q + alpha_q)
        if pi_q[a] > 1e-8 and pi_bg[a] > 1e-8:
            kl_bg += pi_q[a] * math.log(pi_q[a] / pi_bg[a])
    if kl_bg < 0.18:
        return lambda_nom

    lam_qt = _mgf_root_bisect(pi_q, t_pssm_20)
    if lam_qt <= 1e-4: return 0.05 * lambda_nom
    lam_bgt = _mgf_root_bisect(pi_bg, t_pssm_20)
    if lam_bgt <= 1e-4: return lambda_nom
    ratio = lam_qt / lam_bgt
    return lambda_nom if ratio >= 1.0 else max(0.05 * lambda_nom, lambda_nom * ratio)


@njit(parallel=True, cache=True)
def solve_yu_altschul_batch_cpu(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat, rvq_cb, b62, aa_bg, lam0: float,
) -> np.ndarray:
    P = pair_q_idx.shape[0]
    out = np.empty(P, dtype=np.float32)
    for k in prange(P):
        si = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[si] + pair_q_off[k]; qe = qs + pair_q_len[k]
        # Fast O(Lq) compositional-bias KL pre-check BEFORE allocating/decoding target PSSM (30x faster on normal queries!)
        q_cnt = np.zeros(20, dtype=np.float64); q_n = 0.0
        for ii in range(qs, qe):
            a = int(q_aa_flat[ii])
            if a < 20: q_cnt[a] += 1.0; q_n += 1.0
        if q_n < 12.0:
            out[k] = lam0
            continue
        l_eff = max(12.0, q_n / 3.0)
        beta = math.sqrt(l_eff) / (l_eff + math.sqrt(l_eff))
        kl_bg = 0.0
        for a in range(20):
            pa = (1.0 - beta) * (q_cnt[a] / q_n) + beta * float(aa_bg[a])
            if pa > 1e-12:
                kl_bg += pa * math.log(pa / max(1e-6, float(aa_bg[a])))
        if kl_bg < 0.18:
            out[k] = lam0
            continue
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; Lt = te - ts
        t_pssm = np.empty((Lt, 20), dtype=np.float32)
        for j in range(Lt):
            ta = int(t_aa_flat[ts + j])
            if ta >= 20: ta = 0
            rc = int(t_rvq_flat[ts + j])
            r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15
            for a in range(20):
                t_pssm[j, a] = b62[ta, a] + rvq_cb[0, r0, a] + rvq_cb[1, r1, a] + rvq_cb[2, r2, a] + rvq_cb[3, r3, a]
        out[k] = solve_yu_altschul_lambda(q_aa_flat[qs:qe], t_pssm, aa_bg, lam0)
    return out


class EValueCalibrator:
    def __init__(self, lam0: float = 0.77, K0: float = 0.009, edge_len: float = 18.0, fs_pen: float = 4.2):
        self.lam0 = float(lam0)
        self.K0 = float(K0)
        self.edge_len = float(edge_len)
        self.fs_pen = float(fs_pen)

    def fit_from_null_scores(self, max_scores: np.ndarray, q_aa_lens: np.ndarray, db_total_aa: int, fs_pen: float):
        self.fs_pen = float(fs_pen)
        s = np.asarray(max_scores, dtype=np.float64)
        l = np.asarray(q_aa_lens, dtype=np.float64)
        valid = s > 0.0
        s = s[valid]; l = l[valid]
        area = np.maximum(10.0, l) * float(db_total_aa)

        best_lam = 0.5; best_ll = -1e18
        for lam in np.linspace(0.10, 2.5, 241):
            exps = area * np.exp(-lam * s)
            K = len(s) / max(1e-30, float(np.sum(exps)))
            ll = float(np.sum(np.log(max(1e-30, K) * area * lam) - lam * s - K * exps))
            if ll > best_ll: best_ll = ll; best_lam = float(lam)
        for lam in np.linspace(max(0.08, best_lam - 0.05), best_lam + 0.05, 201):
            exps = area * np.exp(-lam * s)
            K = len(s) / max(1e-30, float(np.sum(exps)))
            ll = float(np.sum(np.log(max(1e-30, K) * area * lam) - lam * s - K * exps))
            if ll > best_ll: best_ll = ll; best_lam = float(lam)

        self.lam0 = best_lam
        exps = area * np.exp(-self.lam0 * s)
        self.K0 = float(len(s) / max(1e-30, float(np.sum(exps))))
        return self

    def expected_null_median(self, q_aa_len: float, t_aa_len: float) -> float:
        area = max(10.0, float(q_aa_len)) * max(10.0, float(t_aa_len))
        return max(0.0, (math.log(max(1e-12, self.K0 * area)) - math.log(math.log(2.0))) / self.lam0)

    def compute_evalue(
        self, raw_score: float, q_nt_len: int, db_total_aa: int,
        tau_lr: float = 1.0, lam_ya: float | None = None, rev_score: float = 0.0, t_aa_len: int = 200,
    ) -> tuple[float, float]:
        q_aa_2strand = max(10.0, (2.0 * float(q_nt_len)) / 3.0)
        lam_markov = self.lam0 / math.sqrt(max(1.0, tau_lr))
        lam_final = lam_markov if lam_ya is None else min(lam_markov, lam_ya)
        mu_rev = self.expected_null_median(q_aa_2strand, float(t_aa_len))
        delta_rev = max(0.0, float(rev_score) - mu_rev)
        s_corr = max(0.0, float(raw_score) - delta_rev)

        area = q_aa_2strand * float(max(1, db_total_aa))
        exponent = lam_final * s_corr
        evalue = 0.0 if exponent > 700.0 else self.K0 * area * math.exp(-exponent)
        bitscore = max(0.0, (lam_final * s_corr - math.log(max(1e-30, self.K0))) / math.log(2.0))
        return evalue, bitscore

    def to_dict(self) -> dict:
        return {"lam0": self.lam0, "K0": self.K0, "edge_len": self.edge_len, "fs_pen": self.fs_pen}

    @classmethod
    def from_dict(cls, d: dict) -> "EValueCalibrator":
        return cls(**d)
