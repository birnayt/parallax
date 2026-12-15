"""PARALLAX v0.3 Unified Public Engine: `index()`, `search()`, `calibrate_alp()`.
Supports FASTA/FASTQ (plain and .gz) inputs and standard 12-column BLAST tabular outfmt-6 output.
"""

from __future__ import annotations
import gzip
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from .tables import AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, CODON64_TO_AA, STOP_IDX, dna_to_2strand_codons, protein_to_aa_idx
from .esm3di import FastESM3DiRunner
from .quantize import RVQ4x16
from .prefilter import (
    AA2M11, TOP3_3DI, TOP3_3DI_W,
    build_4mer_csr_numba, build_5mer_3di_csr_numba, build_m11_5mer_csr, build_m11_6mer_csr,
    prefilter_dual_fast, prefilter_large_fast,
)
from .dp import (
    compute_3di_comp_bias_cpu,
    compute_target_3di_bias_u8,
    fsw3_dual_score_batch_cpu,
    fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast,
    fsw3_traceback_batch_cuda,
    _CUDA_LIB,
)
from .evalue import (
    EValueCalibrator,
    BLOSUM62_REL_ENTROPY_NATS,
    JOINT_REL_ENTROPY_NATS,
    edge_corrected_area,
    compute_tau_batch_cpu,
    solve_yu_altschul_batch_fast,
    solve_joint_product_mgf_ya_fast,
    score_survivors_batch_numba,
)

DEFAULT_MODEL_URL = "https://github.com/openevidence/parallax/releases/download/v0.3.0/parallax_esm35m_v0.3.0.tar.gz"
DEFAULT_MODEL_SHA256 = "52621ca92a05ec930a60c1005ba8033574c2c2c272751099892baf2b61e19ec1"

def _compute_m11_eff_alphabet() -> float:
    """Exact Shannon effective alphabet size exp(H_M11) derived directly from AA_BG_PROBS and AA2M11 (~8.93)."""
    p_m11 = np.zeros(11, dtype=np.float64)
    for a in range(20):
        g = int(AA2M11[a])
        if g < 11: p_m11[g] += float(AA_BG_PROBS[a])
    p_m11 /= max(1e-12, float(p_m11.sum()))
    return float(np.exp(-np.sum(p_m11 * np.log(np.maximum(p_m11, 1e-12)))))


# Exact Murphy-11 Shannon effective alphabet (~8.93); switch from 5-mer to 6-mer when expected random 5-mer
# posting-list length N_AA / (stride * exp(H_M11)^5) exceeds 90 entries (~5.1M residues at stride 1).
_M11_EFF_ALPHABET: float = _compute_m11_eff_alphabet()
_TARGET_MAX_MEAN_POSTINGS: float = 90.0


def select_seed_regime(total_aa: int, seed_stride: int = 1) -> tuple[bool, int]:
    """Derive k-mer specificity (5-M11/4-3Di vs 6-M11/5-3Di) and stride from expected random 5-mer posting length."""
    expected_5mer_df = float(max(1, total_aa)) / (float(max(1, seed_stride)) * (_M11_EFF_ALPHABET ** 5))
    if expected_5mer_df > _TARGET_MAX_MEAN_POSTINGS:
        return True, max(2, seed_stride)
    return False, max(1, seed_stride)


def default_model_dir() -> Path:
    env = os.environ.get("PARALLAX_MODEL_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "parallax" / "models" / "parallax_esm35m_v03"


def ensure_model_weights(model_dir: Path) -> Path:
    if (model_dir / "esm3di.pt").exists() and (model_dir / "config.json").exists():
        return model_dir
    import hashlib
    import tarfile
    import urllib.request

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    tgz = model_dir.parent / "parallax_esm35m_v0.3.0.tar.gz.part"
    print(f"Downloading PARALLAX v0.3.0 model weights to {model_dir} ...", flush=True)
    urllib.request.urlretrieve(DEFAULT_MODEL_URL, tgz)
    if DEFAULT_MODEL_SHA256:
        h = hashlib.sha256()
        with open(tgz, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        if digest != DEFAULT_MODEL_SHA256:
            tgz.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for downloaded weights: expected {DEFAULT_MODEL_SHA256}, got {digest}")
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(model_dir.parent, filter="data")
    tgz.unlink(missing_ok=True)
    return model_dir


def read_sequences(path: str | Path) -> list[tuple[str, str]]:
    p = Path(path)
    op = gzip.open if str(p).endswith(".gz") else open
    recs = []
    with op(p, "rt") as f:
        first = ""
        for line in f:
            line = line.strip()
            if line:
                first = line
                break
        if not first:
            return recs
        if first.startswith(">"):
            hdr = first[1:].split()[0]
            buf = []
            for line in f:
                s = line.strip()
                if not s: continue
                if s.startswith(">"):
                    recs.append((hdr, "".join(buf)))
                    hdr = s[1:].split()[0]; buf = []
                else:
                    buf.append(s)
            recs.append((hdr, "".join(buf)))
        elif first.startswith("@"):
            hdr = first[1:].split()[0]
            seq = next(f, "").strip()
            next(f, None); next(f, None)
            recs.append((hdr, seq))
            while True:
                h = f.readline()
                if not h: break
                h = h.strip()
                if not h: continue
                seq = f.readline().strip()
                f.readline(); f.readline()
                recs.append((h[1:].split()[0], seq))
    return recs


@njit(cache=True)
def _frame_coding_stats(frame_aa: np.ndarray, win: int = 45, max_stops: int = 2) -> tuple[bool, int, int]:
    """Return (has_coding_span, max_uninterrupted_orf, n_stops) for EVE-safe coding-frame selection."""
    L = frame_aa.shape[0]
    n_stops = 0; cur_run = 0; best_run = 0
    for i in range(L):
        if frame_aa[i] == STOP_IDX:
            n_stops += 1
            if cur_run > best_run: best_run = cur_run
            cur_run = 0
        else:
            cur_run += 1
    if cur_run > best_run: best_run = cur_run
    if L < win:
        return True, best_run, n_stops
    stops = 0
    for i in range(win):
        if frame_aa[i] == STOP_IDX: stops += 1
    if stops <= max_stops:
        return True, best_run, n_stops
    for i in range(win, L):
        if frame_aa[i] == STOP_IDX: stops += 1
        if frame_aa[i - win] == STOP_IDX: stops -= 1
        if stops <= max_stops:
            return True, best_run, n_stops
    return False, best_run, n_stops


class ParallaxModels:
    def __init__(self, model_dir: str | Path | None = None, device: str = "auto", cache_dir: str | None = None):
        self.model_dir = Path(model_dir) if model_dir is not None else ensure_model_weights(default_model_dir())
        self.runner = FastESM3DiRunner(self.model_dir, device=device, cache_dir=cache_dir)
        self.device = self.runner.device

        cb_path = self.model_dir / "codebooks.npz"
        if not cb_path.exists():
            cb_path = self.model_dir / "rvq_codebook.npz"
        cb = np.load(cb_path)
        self.rvq_cb = cb["rvq_cb"].astype(np.float32)
        self.aa_bg = cb["aa_bg"].astype(np.float32) if "aa_bg" in cb else AA_BG_PROBS.copy()
        if "b62_probs" in cb:
            self.b62_probs = cb["b62_probs"].astype(np.float32)
        else:
            logits = BLOSUM62_NATS + np.log(self.aa_bg)[None, :]
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            self.b62_probs = (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
        self.rvq = RVQ4x16(self.rvq_cb)

        cal_path = self.model_dir / "alp_dual.json"
        if cal_path.exists():
            d = json.loads(cal_path.read_text())
            self.cal_evo = EValueCalibrator.from_dict(d["evo"])
            self.cal_joint = EValueCalibrator.from_dict(d["joint"])
        else:
            self.cal_evo = EValueCalibrator(lam0=0.89, K0=0.18, fs_pen=4.2)
            self.cal_joint = EValueCalibrator(lam0=0.52, K0=0.00001, fs_pen=4.2, h_entropy=JOINT_REL_ENTROPY_NATS)


class ParallaxIndex:
    """5 B/res hot target DP store (AA + 3Di + RVQ-4x16 + t_bias) + data-driven Dual-Alphabet CSR index."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.n_targets = int(self.meta["n_targets"])
        self.total_aa = int(self.meta["total_aa"])
        self.large_mode = bool(self.meta.get("large_mode", False))
        self.names = (self.path / "names.txt").read_text().splitlines()

        self.t_offsets = np.load(self.path / "t_offsets.npy")
        self.t_aa = np.load(self.path / "t_aa.npy")
        self.t_3di = np.load(self.path / "t_3di.npy")
        self.t_rvq = np.load(self.path / "t_rvq.npy")
        tb_p = self.path / "t_bias.npy"
        self.t_bias = np.load(tb_p) if tb_p.exists() else np.empty(0, dtype=np.uint8)

        # Empirical 3Di background distribution directly from the indexed database!
        bg3 = np.bincount(self.t_3di, minlength=20).astype(np.float64) if len(self.t_3di) > 0 else np.ones(20, dtype=np.float64)
        bg3 = np.maximum(bg3, 1.0); bg3 /= bg3.sum()
        self.bg3_f64 = bg3

        if self.large_mode:
            self.m6_ind = np.load(self.path / "m6_ind.npy")
            self.m6_t = np.load(self.path / "m6_t.npy")
            self.m6_p = np.load(self.path / "m6_p.npy")
            self.m6s_ind = np.load(self.path / "m6s_ind.npy")
            self.m6s_t = np.load(self.path / "m6s_t.npy")
            self.m6s_p = np.load(self.path / "m6s_p.npy")
            self.d5_ind = np.load(self.path / "d5_ind.npy")
            self.d5_t = np.load(self.path / "d5_t.npy")
            self.d5_p = np.load(self.path / "d5_p.npy")
            nnz = max(1, int(np.count_nonzero(np.diff(self.m6_ind))))
            self.mean_aa_df = float(len(self.m6_t)) / float(nnz)
        else:
            self.m11_ind = np.load(self.path / "m11_ind.npy")
            self.m11_t = np.load(self.path / "m11_t.npy")
            self.m11_p = np.load(self.path / "m11_p.npy")
            self.m11s_ind = np.load(self.path / "m11s_ind.npy")
            self.m11s_t = np.load(self.path / "m11s_t.npy")
            self.m11s_p = np.load(self.path / "m11s_p.npy")
            self.d4_ind = np.load(self.path / "d4_ind.npy")
            self.d4_t = np.load(self.path / "d4_t.npy")
            self.d4_p = np.load(self.path / "d4_p.npy")
            self.d5s_ind = np.load(self.path / "d5s_ind.npy")
            self.d5s_t = np.load(self.path / "d5s_t.npy")
            self.d5s_p = np.load(self.path / "d5s_p.npy")
            nnz = max(1, int(np.count_nonzero(np.diff(self.m11_ind))))
            self.mean_aa_df = float(len(self.m11_t)) / float(nnz)

        self.t_emb_c = np.load(self.path / "t_emb_c.npy")
        self.t_emb_mean = np.load(self.path / "t_emb_mean.npy")
        self._emb_gpu = None
        self._dp_gpu = None

    def get_emb_gpu(self, device: str = "cuda"):
        if self._emb_gpu is None:
            self._emb_gpu = torch.from_numpy(self.t_emb_c).to(device=device, dtype=torch.bfloat16)
        return self._emb_gpu

    def get_dp_gpu(self, device: str = "cuda"):
        if self._dp_gpu is None:
            self._dp_gpu = {
                "t_offsets": torch.from_numpy(self.t_offsets).to(device),
                "t_aa": torch.from_numpy(self.t_aa).to(device),
                "t_3di": torch.from_numpy(self.t_3di).to(device),
                "t_rvq": torch.from_numpy(self.t_rvq).to(device),
                "t_bias": torch.from_numpy(self.t_bias).to(device) if len(self.t_bias) == len(self.t_aa) else None,
            }
        return self._dp_gpu


def index(
    fasta_path: str | Path,
    out_dir: str | Path,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    seed_stride: int = 1,
) -> ParallaxIndex:
    """Build a PARALLAX v0.3 protein database index from a FASTA file."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    recs = read_sequences(fasta_path)
    Nt = len(recs)
    names = [h for h, _ in recs]
    aa_list = [protein_to_aa_idx(s) for _, s in recs]
    lens = np.array([len(a) for a in aa_list], dtype=np.int32)
    t_offsets = np.zeros(Nt + 1, dtype=np.int64)
    t_offsets[1:] = np.cumsum(lens)
    total_aa = int(t_offsets[-1])
    t_aa = np.concatenate(aa_list) if Nt > 0 else np.empty(0, dtype=np.uint8)

    large_mode, eff_stride = select_seed_regime(total_aa, seed_stride)
    need_pooled = not large_mode
    s3di_list, _, _, pssm_list, pooled = models.runner.encode_aa_list(aa_list, need_pssm=True, need_pooled=need_pooled)
    t_3di = np.concatenate(s3di_list) if Nt > 0 else np.empty(0, dtype=np.uint8)
    t_bias = compute_target_3di_bias_u8(t_offsets, t_aa, t_3di, MAT3DI_NATS, scale=0.95)

    if need_pooled and Nt > 0:
        t_emb_mean = pooled.mean(axis=0, keepdims=True).astype(np.float32)
        t_emb_c = pooled - t_emb_mean
        t_emb_c /= np.maximum(np.linalg.norm(t_emb_c, axis=-1, keepdims=True), 1e-6)
        t_emb_c_f16 = t_emb_c.astype(np.float16)
    else:
        t_emb_mean = np.zeros((1, models.runner.hidden_size), dtype=np.float32)
        t_emb_c_f16 = np.zeros((0, models.runner.hidden_size), dtype=np.float16)

    t_rvq = np.empty(total_aa, dtype=np.uint16)
    dev = models.device
    aa_bg_log_t = torch.from_numpy(np.log(models.aa_bg)).to(dev)
    b62_probs_t = torch.from_numpy(models.b62_probs).to(dev)
    b62_nats_t = torch.from_numpy(BLOSUM62_NATS).to(dev)

    with torch.no_grad():
        c_aa, c_ps, c_sp, c_n = [], [], [], 0
        def _flush():
            nonlocal c_aa, c_ps, c_sp, c_n
            if not c_sp: return
            aa_c = torch.from_numpy(np.concatenate(c_aa).astype(np.int64)).to(dev).clamp(max=19)
            ps_c = torch.from_numpy(np.concatenate(c_ps, axis=0)).to(dev)
            p_evo = F.softmax(ps_c + aa_bg_log_t, dim=-1)
            p_post = 0.5 * b62_probs_t[aa_c] + 0.5 * p_evo
            delta_m = (torch.log(p_post.clamp_min(1e-5)) - aa_bg_log_t) - b62_nats_t[aa_c]
            codes = models.rvq.encode_gpu(delta_m).cpu().numpy()
            pos = 0
            for ts, te in c_sp:
                L = te - ts; t_rvq[ts:te] = codes[pos:pos + L]; pos += L
            c_aa, c_ps, c_sp, c_n = [], [], [], 0

        for ti in range(Nt):
            L = int(lens[ti])
            if L == 0: continue
            c_aa.append(aa_list[ti]); c_ps.append(pssm_list[ti]); c_sp.append((int(t_offsets[ti]), int(t_offsets[ti + 1])))
            c_n += L
            if c_n >= 400000: _flush()
        _flush()

    (out_p / "names.txt").write_text("\n".join(names) + ("\n" if names else ""))
    np.save(out_p / "t_offsets.npy", t_offsets)
    np.save(out_p / "t_aa.npy", t_aa)
    np.save(out_p / "t_3di.npy", t_3di)
    np.save(out_p / "t_rvq.npy", t_rvq)
    np.save(out_p / "t_bias.npy", t_bias)
    np.save(out_p / "t_emb_c.npy", t_emb_c_f16)
    np.save(out_p / "t_emb_mean.npy", t_emb_mean)

    if large_mode:
        m6_ind, m6_t, m6_p = build_m11_6mer_csr(t_offsets, t_aa, AA2M11, stride=eff_stride, spaced=False)
        m6s_ind, m6s_t, m6s_p = build_m11_6mer_csr(t_offsets, t_aa, AA2M11, stride=eff_stride, spaced=True)
        d5_ind, d5_t, d5_p = build_5mer_3di_csr_numba(t_offsets, t_3di, stride=eff_stride)
        np.save(out_p / "m6_ind.npy", m6_ind); np.save(out_p / "m6_t.npy", m6_t); np.save(out_p / "m6_p.npy", m6_p)
        np.save(out_p / "m6s_ind.npy", m6s_ind); np.save(out_p / "m6s_t.npy", m6s_t); np.save(out_p / "m6s_p.npy", m6s_p)
        np.save(out_p / "d5_ind.npy", d5_ind); np.save(out_p / "d5_t.npy", d5_t); np.save(out_p / "d5_p.npy", d5_p)
        n_seed_a, n_seed_3 = int(len(m6_t)), int(len(d5_t))
    else:
        m11_ind, m11_t, m11_p = build_m11_5mer_csr(t_offsets, t_aa, AA2M11, stride=eff_stride, spaced=False)
        m11s_ind, m11s_t, m11s_p = build_m11_5mer_csr(t_offsets, t_aa, AA2M11, stride=eff_stride, spaced=True)
        d4_ind, d4_t, d4_p = build_4mer_csr_numba(t_offsets, t_3di, stride=eff_stride, spaced_11011=False)
        d5s_ind, d5s_t, d5s_p = build_4mer_csr_numba(t_offsets, t_3di, stride=eff_stride, spaced_11011=True)
        np.save(out_p / "m11_ind.npy", m11_ind); np.save(out_p / "m11_t.npy", m11_t); np.save(out_p / "m11_p.npy", m11_p)
        np.save(out_p / "m11s_ind.npy", m11s_ind); np.save(out_p / "m11s_t.npy", m11s_t); np.save(out_p / "m11s_p.npy", m11s_p)
        np.save(out_p / "d4_ind.npy", d4_ind); np.save(out_p / "d4_t.npy", d4_t); np.save(out_p / "d4_p.npy", d4_p)
        np.save(out_p / "d5s_ind.npy", d5s_ind); np.save(out_p / "d5s_t.npy", d5s_t); np.save(out_p / "d5s_p.npy", d5s_p)
        n_seed_a, n_seed_3 = int(len(m11_t)), int(len(d4_t))

    dt = time.perf_counter() - t0
    meta = {
        "n_targets": Nt, "total_aa": total_aa, "build_s": round(dt, 3), "seed_stride": eff_stride,
        "format_version": 3, "large_mode": large_mode, "n_aa_seeds": n_seed_a, "n_3di_seeds": n_seed_3,
    }
    (out_p / "meta.json").write_text(json.dumps(meta, indent=2))
    return ParallaxIndex(out_p)


def _encode_queries(recs: list[tuple[str, str]], models: ParallaxModels, need_3di: bool = True, need_pooled: bool = True):
    Nq = len(recs)
    strand_aa = []
    q_nt_lens = np.empty(Nq, dtype=np.int32)
    for qi, (_, dna) in enumerate(recs):
        q_nt_lens[qi] = len(dna)
        _, fa, _, ra = dna_to_2strand_codons(dna)
        strand_aa.append(fa); strand_aa.append(ra)

    Ns = 2 * Nq
    s_lens = np.array([len(x) for x in strand_aa], dtype=np.int32)
    s_offsets = np.zeros(Ns + 1, dtype=np.int64)
    s_offsets[1:] = np.cumsum(s_lens)
    total_q = int(s_offsets[-1])

    q_aa_flat = np.concatenate(strand_aa) if total_q > 0 else np.empty(0, dtype=np.uint8)
    q_3di_flat = np.zeros(total_q, dtype=np.uint8)
    q_conf_flat = np.zeros(total_q, dtype=np.float32)

    frame_pooled = np.zeros((Ns, 3, models.runner.hidden_size), dtype=np.float32) if need_pooled else None
    frame_valid = np.zeros((Ns, 3), dtype=bool) if need_pooled else None

    if need_3di and total_q > 0:
        frame_aas, frame_meta = [], []
        for qi in range(Nq):
            # Gather all 6 reading frames for query qi and apply EVE-safe stop-aware coding-frame selection!
            q_frames = []
            has_clean_orf = False
            for s_off in (0, 1):
                si = 2 * qi + s_off
                aa_s = strand_aa[si]
                if len(aa_s) < 9: continue
                for ph in range(3):
                    fa = aa_s[ph::3]
                    if len(fa) < 3: continue
                    ok_span, best_run, n_stops = _frame_coding_stats(fa, 45, 2)
                    if ok_span:
                        if n_stops == 0 or best_run >= 40:
                            has_clean_orf = True
                        q_frames.append((si, ph, fa, best_run, n_stops))
            for si, ph, fa, best_run, n_stops in q_frames:
                # Independent per-frame coding span gate only (never drops a stop-containing or frameshifted coding
                # frame based on an unrelated frame being stop-free by chance!)
                frame_aas.append(fa); frame_meta.append((si, ph))
        if frame_aas:
            f_t1, _, f_cf, _, f_pool = models.runner.encode_aa_list(frame_aas, need_pssm=False, need_pooled=need_pooled)
            for fi, (si, ph) in enumerate(frame_meta):
                qs = int(s_offsets[si]); qe = int(s_offsets[si + 1])
                q_3di_flat[qs + ph : qe : 3] = f_t1[fi]
                q_conf_flat[qs + ph : qe : 3] = f_cf[fi]
                if need_pooled and f_pool is not None:
                    frame_pooled[si, ph] = f_pool[fi]
                    frame_valid[si, ph] = True

    win_q_idx, win_q_off, win_q_len = [], [], []
    for si in range(Ns):
        L = int(s_lens[si])
        if L < 9: continue
        if L <= 1250:
            win_q_idx.append(si); win_q_off.append(0); win_q_len.append(L)
        else:
            w_size, w_step = 1050, 525
            for off in range(0, L - 60, w_step):
                wl = min(w_size, L - off)
                win_q_idx.append(si); win_q_off.append(off); win_q_len.append(wl)
                if off + wl >= L: break

    return {
        "q_nt_lens": q_nt_lens, "s_lens": s_lens, "s_offsets": s_offsets,
        "q_aa_flat": q_aa_flat, "q_3di_flat": q_3di_flat, "q_conf_flat": q_conf_flat,
        "frame_pooled": frame_pooled, "frame_valid": frame_valid,
        "win_q_idx": np.array(win_q_idx, dtype=np.int32),
        "win_q_off": np.array(win_q_off, dtype=np.int32),
        "win_q_len": np.array(win_q_len, dtype=np.int32),
    }


def calibrate_alp(
    models: ParallaxModels,
    idx: ParallaxIndex,
    protein_fasta: str | Path,
    w_3di_max: float = 0.58,
    go: float = 3.8,
    ge: float = 0.55,
    fs_pen: float = 4.2,
    stop_pen: float = -1.8,
) -> tuple[EValueCalibrator, EValueCalibrator]:
    """Exact self-consistent multi-length Altschul-Gish edge-corrected dual-channel ALP calibration.
    Samples 600 non-repetitive real proteins across realistic short/medium/domain lengths (150, 300, 660 bp)
    against 100 targets, trimming the top 1.5% coincidental fold/repeat tail.
    """
    rng = np.random.default_rng(42424)
    aa2cods = [[] for _ in range(20)]
    bases = "ACGT"
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2cods[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])

    val_prots = read_sequences(protein_fasta)[:600]
    cal_recs = []
    for i, (_, pseq) in enumerate(val_prots):
        L_cap = [50, 100, 220][i % 3]
        p = pseq[:L_cap]
        dna = "".join(aa2cods[AA_ALPHABET.index(ch)][int(rng.integers(0, len(aa2cods[AA_ALPHABET.index(ch)])))] for ch in p if ch in AA_ALPHABET)
        cal_recs.append((f"cal_{i}", dna))

    qdata = _encode_queries(cal_recs, models, need_3di=True, need_pooled=False)
    q_alpha_joint = (w_3di_max * qdata["q_conf_flat"]).astype(np.float32)
    q_bias = compute_3di_comp_bias_cpu(qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], MAT3DI_NATS, scale=0.95)
    tau_s = compute_tau_batch_cpu(qdata["s_offsets"], qdata["q_aa_flat"])
    Nq = len(cal_recs)
    clean_q = np.array([max(tau_s[2 * i], tau_s[2 * i + 1]) <= 1.05 for i in range(Nq)], dtype=bool)

    K_samp = min(100, max(1, idx.n_targets))
    pq, pt, poff, plen = [], [], [], []
    for qi in range(Nq):
        ts = rng.integers(0, idx.n_targets, size=K_samp, dtype=np.int32)
        for st in (2 * qi, 2 * qi + 1):
            L = int(qdata["s_lens"][st])
            if L < 9: continue
            for ti in ts:
                pq.append(st); pt.append(int(ti)); poff.append(0); plen.append(L)
    pq = np.array(pq, np.int32); pt = np.array(pt, np.int32)
    poff = np.array(poff, np.int32); plen = np.array(plen, np.int32)

    if models.device == "cuda" and _CUDA_LIB is not None:
        t_gpu = idx.get_dp_gpu("cuda")
        q_gpu = {
            "s_offsets": torch.from_numpy(qdata["s_offsets"]).to("cuda"),
            "q_aa": torch.from_numpy(qdata["q_aa_flat"]).to("cuda"),
            "q_3di": torch.from_numpy(qdata["q_3di_flat"]).to("cuda"),
            "q_alpha": torch.from_numpy(q_alpha_joint).to("cuda"),
            "q_bias": torch.from_numpy(q_bias).to("cuda"),
        }
        sc_e_rev, sc_j_rev = fsw3_dual_score_batch_cuda(
            pq, pt, poff, plen, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            go, ge, fs_pen, stop_pen, True, True,
        )
        _, sc_j_fwd = fsw3_dual_score_batch_cuda(
            pq, pt, poff, plen, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            go, ge, fs_pen, stop_pen, False, True,
        )
    else:
        sc_e_rev, sc_j_rev = fsw3_dual_score_batch_cpu(
            pq, pt, poff, plen, qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            go, ge, fs_pen, stop_pen, True, True,
        )
        _, sc_j_fwd = fsw3_dual_score_batch_cpu(
            pq, pt, poff, plen, qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            go, ge, fs_pen, stop_pen, False, True,
        )

    mean_tlen = float(np.mean(idx.t_offsets[1:] - idx.t_offsets[:-1]))
    eff_db_aa = int(round(K_samp * mean_tlen))
    q_nt_lens = qdata["q_nt_lens"].astype(np.float64)

    # 1. Evolutionary channel: exact Altschul-Gish edge-corrected MLE on reversed targets
    max_evo = np.zeros(Nq, dtype=np.float64)
    for k in range(len(sc_e_rev)):
        qi = int(pq[k]) >> 1
        if sc_e_rev[k] > max_evo[qi]: max_evo[qi] = float(sc_e_rev[k])
    m_e = clean_q & (max_evo <= float(np.percentile(max_evo[clean_q], 98.5)))
    cal_evo = EValueCalibrator().fit_from_null_scores(max_evo[m_e], q_nt_lens[m_e], eff_db_aa, K_samp, fs_pen)

    # 2. Joint channel: exact fixed-point 2-strand post-Layer-3 edge-corrected MLE on forward unrelated proteins
    qt_rev_j = {}
    for k in range(len(pq)):
        key = (int(pq[k]) >> 1, int(pt[k]))
        if sc_j_rev[k] > qt_rev_j.get(key, 0.0): qt_rev_j[key] = float(sc_j_rev[k])
    # Joint channel uses exact analytical H_JOINT_NATS and calibrates on full-context domain queries (>= 270 nt)
    # where structural 3Di activates cleanly, preventing 150-bp length-mix over-estimation of lam_j!
    dom_q = clean_q & (q_nt_lens >= 270.0)
    if np.sum(dom_q) < 40: dom_q = clean_q
    cal_jnt = EValueCalibrator(lam0=0.52, K0=0.001, fs_pen=fs_pen, h_entropy=JOINT_REL_ENTROPY_NATS)
    for _ in range(3):
        max_jnt = np.zeros(Nq, dtype=np.float64)
        for k in range(len(pq)):
            qi = int(pq[k]) >> 1; ti = int(pt[k])
            t_len = float(idx.t_offsets[ti + 1] - idx.t_offsets[ti])
            mu_rj = cal_jnt.expected_null_median(float(q_nt_lens[qi]), t_len, False)
            sj_c = max(0.0, float(sc_j_fwd[k]) - max(0.0, qt_rev_j[(qi, ti)] - mu_rj))
            if sj_c > max_jnt[qi]: max_jnt[qi] = sj_c
        m_j = dom_q & (max_jnt <= float(np.percentile(max_jnt[dom_q], 98.5)))
        cal_jnt = EValueCalibrator(h_entropy=JOINT_REL_ENTROPY_NATS).fit_from_null_scores(
            max_jnt[m_j], q_nt_lens[m_j], eff_db_aa, K_samp, fs_pen
        )

    return cal_evo, cal_jnt


def search(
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
    fs: float = 4.2,
    stop_pen: float = -1.8,
    use_joint_channel: bool = True,
    return_stats: bool = False,
):
    """Search nucleotide FASTA/FASTQ queries against a PARALLAX v0.3 index -> BLAST outfmt-6."""
    t_all = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)
    idx = db if isinstance(db, ParallaxIndex) else ParallaxIndex(db)
    recs = read_sequences(query_fasta)
    Nq = len(recs)
    if Nq == 0:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {}) if return_stats else []

    q_lens_arr = np.array([len(s) for _, s in recs], dtype=np.int32)
    q_eligible_dense = (q_lens_arr >= 220) & (q_lens_arr <= 1250)
    do_dense = bool(np.any(q_eligible_dense) and (not idx.large_mode) and (idx.t_emb_c.shape[0] == idx.n_targets) and use_joint_channel)

    t0 = time.perf_counter()
    qdata = _encode_queries(recs, models, need_3di=use_joint_channel, need_pooled=do_dense)
    q_alpha_joint = (w_3di_max * qdata["q_conf_flat"]).astype(np.float32)
    q_alpha_zero = np.zeros_like(q_alpha_joint)
    q_bias = compute_3di_comp_bias_cpu(qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], MAT3DI_NATS, scale=0.95)
    t_enc = time.perf_counter() - t0

    win_q_idx = qdata["win_q_idx"]; win_q_off = qdata["win_q_off"]; win_q_len = qdata["win_q_len"]
    W = len(win_q_idx)
    q_win_cnt = np.bincount(win_q_idx >> 1, minlength=Nq)

    # Data-driven candidate depth and posting-list frequency gates derived from database entropy & mean_df
    domain_k = 112 if idx.large_mode else int(min(180, max(96, round(11.5 * math.log2(max(16, idx.n_targets))))))
    long_k = 16
    if idx.large_mode:
        two_hit_df = min(140, max(96, int(round(3.5 * idx.mean_aa_df))))
        max_df = max(4000, int(round(200.0 * idx.mean_aa_df)))
    else:
        two_hit_df = max(120, min(320, int(round(6.0 * idx.mean_aa_df))))
        max_df = max(350, min(1400, int(round(50.0 * idx.mean_aa_df))))

    is_long_win = np.array([(q_win_cnt[int(si) >> 1] >= 8) or (q_lens_arr[int(si) >> 1] >= 1500) for si in win_q_idx], dtype=bool)
    cand_t = np.full((W, domain_k), -1, dtype=np.int32)
    cand_s = np.zeros((W, domain_k), dtype=np.float32)

    t0 = time.perf_counter()
    for is_l, k_lim, u_lim in ((False, domain_k, 4.2), (True, long_k, 5.5)):
        sel = np.nonzero(is_long_win == is_l)[0]
        if len(sel) == 0: continue
        if idx.large_mode:
            ct_sub, cs_sub = prefilter_large_fast(
                win_q_idx[sel], win_q_off[sel], win_q_len[sel],
                qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias, qdata["q_conf_flat"],
                idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
                idx.m6_ind, idx.m6_t, idx.m6_p, idx.m6s_ind, idx.m6s_t, idx.m6s_p, idx.d5_ind, idx.d5_t, idx.d5_p,
                idx.n_targets, k_lim, max_df, two_hit_df, u_lim, True, use_joint_channel,
            )
        else:
            ct_sub, cs_sub = prefilter_dual_fast(
                win_q_idx[sel], win_q_off[sel], win_q_len[sel],
                qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias, qdata["q_conf_flat"],
                idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS,
                AA2M11, TOP3_3DI, TOP3_3DI_W,
                idx.m11_ind, idx.m11_t, idx.m11_p, idx.m11s_ind, idx.m11s_t, idx.m11s_p,
                idx.d4_ind, idx.d4_t, idx.d4_p, idx.d5s_ind, idx.d5s_t, idx.d5s_p,
                idx.n_targets, k_lim, max_df, two_hit_df, u_lim, True, use_joint_channel,
            )
        cand_t[sel, :k_lim] = ct_sub
        cand_s[sel, :k_lim] = cs_sub

    strand_to_win = {}
    for wi in range(W):
        strand_to_win.setdefault(int(win_q_idx[wi]), []).append(wi)
    for qi in range(Nq):
        if q_lens_arr[qi] > 1250: continue
        wf = strand_to_win.get(2 * qi, []); wr = strand_to_win.get(2 * qi + 1, [])
        if len(wf) == 1 and len(wr) == 1:
            wif, wir = wf[0], wr[0]
            uf = float(cand_s[wif].max()); ur = float(cand_s[wir].max())
            weak_w = wir if (uf > 16.0 and ur < 0.45 * uf) else (wif if (ur > 16.0 and uf < 0.45 * ur) else -1)
            if weak_w >= 0 and domain_k > 24:
                ord_w = np.argsort(-cand_s[weak_w])
                cand_t[weak_w, ord_w[24:]] = -1

    valid = cand_t >= 0
    w_ids, _ = np.nonzero(valid)
    pq_list = [win_q_idx[w_ids]]; pt_list = [cand_t[valid]]
    po_list = [win_q_off[w_ids]]; pl_list = [win_q_len[w_ids]]

    if do_dense and qdata["frame_pooled"] is not None:
        Ns = 2 * Nq
        fp = qdata["frame_pooled"].reshape(Ns * 3, -1)
        fp_c = fp - idx.t_emb_mean
        fp_c /= np.maximum(np.linalg.norm(fp_c, axis=-1, keepdims=True), 1e-6)
        k_gemm = min(65, idx.n_targets)
        if models.device == "cuda":
            t_emb_g = idx.get_emb_gpu("cuda")
            q_emb_g = torch.from_numpy(fp_c).to("cuda", dtype=torch.bfloat16)
            top_list = [torch.topk(q_emb_g[s0:s0 + 1024] @ t_emb_g.T, k=k_gemm, dim=1)[1].cpu().numpy() for s0 in range(0, Ns * 3, 1024)]
            top_g = np.concatenate(top_list, axis=0).reshape(Ns, 3, -1)
        else:
            sims = fp_c @ idx.t_emb_c.astype(np.float32).T
            top_g = np.argpartition(-sims, k_gemm - 1, axis=1)[:, :k_gemm].reshape(Ns, 3, -1)

        fv = qdata["frame_valid"]
        g_q, g_t, g_o, g_l = [], [], [], []
        for si in range(Ns):
            if not q_eligible_dense[si >> 1]: continue
            L = int(qdata["s_lens"][si])
            if L < 9 or L > 1250: continue
            qs_s = int(qdata["s_offsets"][si]); qe_s = int(qdata["s_offsets"][si + 1])
            best_ph = -1; best_cf = -1.0
            for ph in range(3):
                if fv[si, ph]:
                    cf_m = float(qdata["q_conf_flat"][qs_s + ph : qe_s : 3].mean())
                    if cf_m > best_cf: best_cf = cf_m; best_ph = ph
            if best_ph < 0: continue
            arr_t = np.unique(top_g[si, best_ph].astype(np.int32))
            if len(arr_t) > 0:
                g_q.append(np.full(len(arr_t), si, dtype=np.int32)); g_t.append(arr_t)
                g_o.append(np.zeros(len(arr_t), dtype=np.int32)); g_l.append(np.full(len(arr_t), L, dtype=np.int32))
        if g_q:
            pq_list.append(np.concatenate(g_q)); pt_list.append(np.concatenate(g_t))
            po_list.append(np.concatenate(g_o)); pl_list.append(np.concatenate(g_l))

    pair_q = np.concatenate(pq_list); pair_t = np.concatenate(pt_list)
    pair_off = np.concatenate(po_list); pair_len = np.concatenate(pl_list)
    if len(pq_list) > 1 and len(pair_q) > 0:
        keys_d = (pair_q.astype(np.int64) << 40) | (pair_off.astype(np.int64) << 24) | pair_t.astype(np.int64)
        _, ui = np.unique(keys_d, return_index=True)
        pair_q = pair_q[ui]; pair_t = pair_t[ui]; pair_off = pair_off[ui]; pair_len = pair_len[ui]
    t_pref = time.perf_counter() - t0

    if len(pair_q) == 0:
        if out_tsv: Path(out_tsv).write_text("")
        return ([], {"t_total_s": round(time.perf_counter() - t_all, 3), "n_hits_out": 0}) if return_stats else []

    t0 = time.perf_counter()
    use_cuda_dp = (models.device == "cuda" and _CUDA_LIB is not None)
    q_gpu = None
    if use_cuda_dp:
        t_gpu = idx.get_dp_gpu("cuda")
        q_gpu = {
            "s_offsets": torch.from_numpy(qdata["s_offsets"]).to("cuda"),
            "q_aa": torch.from_numpy(qdata["q_aa_flat"]).to("cuda"),
            "q_3di": torch.from_numpy(qdata["q_3di_flat"]).to("cuda"),
            "q_alpha": torch.from_numpy(q_alpha_joint).to("cuda"),
            "q_bias": torch.from_numpy(q_bias).to("cuda"),
        }
        sc_evo, sc_jnt = fsw3_dual_score_batch_cuda(
            pair_q, pair_t, pair_off, pair_len, q_gpu, t_gpu,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, False, use_joint_channel,
        )
    else:
        sc_evo, sc_jnt = fsw3_dual_score_batch_cpu(
            pair_q, pair_t, pair_off, pair_len,
            qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, False, use_joint_channel,
        )
    t_dp = time.perf_counter() - t0

    t0 = time.perf_counter()
    cal_evo, cal_joint = models.cal_evo, models.cal_joint
    tau_per_strand = compute_tau_batch_cpu(qdata["s_offsets"], qdata["q_aa_flat"])

    # Exact Altschul-Gish edge-corrected nominal E-values per query
    areas_e = np.array([
        edge_corrected_area(float(qdata["q_nt_lens"][qi]), float(idx.total_aa), idx.n_targets, cal_evo.K0, cal_evo.h_entropy, False)
        for qi in range(Nq)
    ], dtype=np.float64)
    areas_j = np.array([
        edge_corrected_area(float(qdata["q_nt_lens"][qi]), float(idx.total_aa), idx.n_targets, cal_joint.K0, cal_joint.h_entropy, False)
        for qi in range(Nq)
    ], dtype=np.float64)
    q_idx_p = pair_q >> 1
    inv_sqrt_tau = 1.0 / np.sqrt(np.maximum(1.0, tau_per_strand[pair_q].astype(np.float64)))
    bonf = 2.0 if use_joint_channel else 1.0
    ev_nom_evo = bonf * cal_evo.K0 * areas_e[q_idx_p] * np.exp(-np.minimum(700.0, (cal_evo.lam0 * inv_sqrt_tau) * sc_evo.astype(np.float64)))
    if use_joint_channel:
        ev_nom_jnt = bonf * cal_joint.K0 * areas_j[q_idx_p] * np.exp(-np.minimum(700.0, (cal_joint.lam0 * inv_sqrt_tau) * sc_jnt.astype(np.float64)))
        ev_nom_min = np.minimum(ev_nom_evo, ev_nom_jnt)
    else:
        ev_nom_min = ev_nom_evo

    nom_cut = max(evalue, min(15.0, 1.25 * evalue))
    raw_nom_idx = np.nonzero(ev_nom_min <= nom_cut)[0].astype(np.int32)

    # Strictly per-query survivor cap honoring max_target_seqs (100% independent of batch composition)
    per_q_nom = [[] for _ in range(Nq)]
    for k in raw_nom_idx:
        per_q_nom[int(pair_q[k]) >> 1].append(int(k))
    kept = []
    for qi in range(Nq):
        lst = per_q_nom[qi]
        if len(lst) > max_target_seqs:
            lst.sort(key=lambda idx_k: float(ev_nom_min[idx_k]))
            lst = lst[:max_target_seqs]
        kept.extend(lst)
    nom_idx = np.array(kept, dtype=np.int32)

    rev_evo_qt: dict[tuple[int, int], float] = {}
    rev_jnt_qt: dict[tuple[int, int], float] = {}
    lam_ya_ratio = np.ones(len(nom_idx), dtype=np.float32)
    lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)

    if len(nom_idx) > 0:
        # Fast targeted 2-strand Layer-3 Q vs rev(T): always check hit's strand, plus opposite strand
        # for every significant nominal hit (ev_nom <= 0.1) to eliminate antisense-shadow decoys at minimal cost!
        rev_pairs_set = set()
        for k in nom_idx:
            si_k = int(pair_q[k]); ti_k = int(pair_t[k]); off_k = int(pair_off[k]); ln_k = int(pair_len[k])
            rev_pairs_set.add((si_k, ti_k, off_k, ln_k))
            if ev_nom_min[k] <= 0.1:
                opp = si_k ^ 1
                sL = int(qdata["s_lens"][opp])
                if sL >= 9:
                    o2 = max(0, sL - off_k - ln_k)
                    l2 = min(ln_k, sL - o2)
                    rev_pairs_set.add((opp, ti_k, o2, l2))
        rpq, rpt, rpo, rpl = [], [], [], []
        for st, ti, o2, l2 in rev_pairs_set:
            rpq.append(st); rpt.append(ti); rpo.append(o2); rpl.append(l2)
        if rpq:
            rpq_a = np.array(rpq, np.int32); rpt_a = np.array(rpt, np.int32)
            rpo_a = np.array(rpo, np.int32); rpl_a = np.array(rpl, np.int32)
            if use_cuda_dp:
                r_ev, r_jn = fsw3_dual_score_batch_cuda(
                    rpq_a, rpt_a, rpo_a, rpl_a, q_gpu, t_gpu,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, True, use_joint_channel,
                )
            else:
                r_ev, r_jn = fsw3_dual_score_batch_cpu(
                    rpq_a, rpt_a, rpo_a, rpl_a,
                    qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
                    idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, True, use_joint_channel,
                )
            for rk in range(len(rpq_a)):
                key = (int(rpq_a[rk]) >> 1, int(rpt_a[rk]))
                if r_ev[rk] > rev_evo_qt.get(key, 0.0): rev_evo_qt[key] = float(r_ev[rk])
                if use_joint_channel and r_jn[rk] > rev_jnt_qt.get(key, 0.0): rev_jnt_qt[key] = float(r_jn[rk])

        lam_ya_ratio = solve_yu_altschul_batch_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
            qdata["s_offsets"], qdata["q_aa_flat"], idx.t_offsets, idx.t_aa, idx.t_rvq,
            models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, False,
        )
        if use_joint_channel:
            lam_3d_ratio = solve_joint_product_mgf_ya_fast(
                pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
                qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
                idx.t_offsets, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS,
                models.aa_bg.astype(np.float64), idx.bg3_f64,
            )

    per_q_best = [{} for _ in range(Nq)]
    if len(nom_idx) > 0:
        rev_e_arr = np.fromiter((rev_evo_qt.get((int(pair_q[k]) >> 1, int(pair_t[k])), 0.0) for k in nom_idx), dtype=np.float32, count=len(nom_idx))
        rev_j_arr = np.fromiter((rev_jnt_qt.get((int(pair_q[k]) >> 1, int(pair_t[k])), 0.0) for k in nom_idx), dtype=np.float32, count=len(nom_idx)) if use_joint_channel else np.zeros(len(nom_idx), dtype=np.float32)
        ev_arr, bits_arr, chj_arr = score_survivors_batch_numba(
            nom_idx, pair_q, pair_t, pair_len, qdata["q_nt_lens"], idx.t_offsets,
            sc_evo, sc_jnt, rev_e_arr, rev_j_arr, tau_per_strand, lam_ya_ratio, lam_3d_ratio,
            areas_e, areas_j,
            cal_evo.lam0, cal_evo.K0, cal_evo.h_entropy,
            cal_joint.lam0, cal_joint.K0, cal_joint.h_entropy,
            idx.n_targets, use_joint_channel, False,
        )
        pass_i = np.nonzero(ev_arr <= evalue)[0]
        for ii in pass_i:
            k = int(nom_idx[ii]); qi = int(pair_q[k]) >> 1; ti = int(pair_t[k])
            ev = float(ev_arr[ii]); bits = float(bits_arr[ii]); ch_j = bool(chj_arr[ii])
            prev = per_q_best[qi].get(ti)
            if prev is None or (ev < prev[0]) or (ev == prev[0] and bits > prev[1]):
                per_q_best[qi][ti] = (ev, bits, k, ch_j)

    fin_meta = []
    for qi in range(Nq):
        items = sorted(per_q_best[qi].items(), key=lambda kv: (kv[1][0], -kv[1][1]))[:max_target_seqs]
        for ti, (ev, bits, k, ch_j) in items:
            fin_meta.append((qi, ti, ev, bits, k, ch_j))

    out_lines = []
    if fin_meta:
        evo_rows = [i for i, x in enumerate(fin_meta) if not x[5]]
        jnt_rows = [i for i, x in enumerate(fin_meta) if x[5]]
        tb_all = np.zeros((len(fin_meta), 9), dtype=np.int32)
        if evo_rows:
            fk = np.array([fin_meta[i][4] for i in evo_rows], dtype=np.int32)
            fb_e = (qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_zero, q_bias,
                    idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen)
            if use_cuda_dp and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                tb_e = fsw3_traceback_batch_cuda(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], q_gpu, t_gpu, idx.t_offsets, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, False, fb_e)
            else:
                tb_e = fsw3_traceback_batch_fast(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], *fb_e)
            for li, oi in enumerate(evo_rows): tb_all[oi] = tb_e[li]
        if jnt_rows:
            fk = np.array([fin_meta[i][4] for i in jnt_rows], dtype=np.int32)
            fb_j = (qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
                    idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen)
            if use_cuda_dp and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                tb_j = fsw3_traceback_batch_cuda(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], q_gpu, t_gpu, idx.t_offsets, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, True, fb_j)
            else:
                tb_j = fsw3_traceback_batch_fast(pair_q[fk], pair_t[fk], pair_off[fk], pair_len[fk], *fb_j)
            for li, oi in enumerate(jnt_rows): tb_all[oi] = tb_j[li]

        for ri, (qi, ti, ev, bits, k, _) in enumerate(fin_meta):
            a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, _ = tb_all[ri]
            if alen <= 0: continue
            si = int(pair_q[k]); is_rev = (si & 1) == 1
            q_off = int(pair_off[k]); q_nt_len = int(qdata["q_nt_lens"][qi])
            pident = 100.0 * float(n_id) / float(alen)
            qstart = (q_off + int(a_qs) + 1) if not is_rev else (q_nt_len - (q_off + int(a_qs)))
            qend = (q_off + int(a_qe) + 3) if not is_rev else (q_nt_len - (q_off + int(a_qe) + 2))
            out_lines.append(
                f"{recs[qi][0]}\t{idx.names[ti]}\t{pident:.1f}\t{int(alen)}\t{int(n_mm)}\t{int(n_go)}\t"
                f"{qstart}\t{qend}\t{int(a_ts)+1}\t{int(a_te)+1}\t{ev:.3e}\t{bits:.1f}"
            )

    if out_tsv is not None:
        Path(out_tsv).write_text("\n".join(out_lines) + ("\n" if out_lines else ""))

    t_eval = time.perf_counter() - t0
    stats = {
        "n_queries": Nq, "n_windows": W, "n_dp_pairs": int(len(pair_q)),
        "n_nom_survivors": int(len(nom_idx)), "n_hits_out": len(out_lines),
        "t_encode_s": round(t_enc, 3), "t_prefilter_s": round(t_pref, 3),
        "t_dp_s": round(t_dp, 3), "t_evalue_tb_s": round(t_eval, 3),
        "t_total_s": round(time.perf_counter() - t_all, 3),
    }
    return (out_lines, stats) if return_stats else out_lines
