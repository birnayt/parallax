"""PARALLAX v0.5 Unified Public Engine: `index()`, `search()`, `calibrate_alp()`.
One continuous, zero-tuning-knob pipeline across all database sizes and query lengths:
  - Unified 6-M11 + 5-3Di uniform 1-hit sparse prefilter + always-on dense embedding retrieval
  - Uniform window tiling (w_size=1050, w_step=525) with identical budgets across all lengths
  - Native 2-strand codon-stride-1 frameshift DP (CUDA / AVX-512 / AVX2 / OpenMP / Numba)
  - Robust Gumbel-IQR EVD calibration (no post-hoc tail trimming) + continuous ungated 3-layer E-values
"""

from __future__ import annotations
import gzip
import hashlib
import json
import math
import os
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from .tables import (
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, CODON64_TO_AA,
    dna_to_2strand_codons, protein_to_aa_idx,
)
from .quantize import RVQ4x16
from .esm3di import FastESM3DiRunner
from .prefilter import (
    AA2M11,
    build_m11_6mer_csr,
    build_5mer_3di_csr_numba,
    prefilter_unified_fast,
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
    BLOSUM62_REL_ENTROPY_NATS,
    JOINT_REL_ENTROPY_NATS,
    EValueCalibrator,
    edge_corrected_area,
    compute_tau_batch_cpu,
    solve_yu_altschul_batch_fast,
    solve_joint_product_mgf_ya_fast,
    score_survivors_batch_numba,
)

# Verified GitHub Releases pretrained model archive (MIT-licensed, v0.5.0 Gumbel-IQR calibration)
DEFAULT_MODEL_NAME = "parallax_esm35m_v05"
DEFAULT_MODEL_URL = (
    "https://github.com/openevidence/parallax/releases/download/v0.5.0/"
    "parallax_esm35m_v0.5.0.tar.gz"
)
DEFAULT_MODEL_SHA256 = "a78fc272a36e696f393a70c40e4373366858549e84e0132a780d5a0128f1de6a"

# Fixed algorithmic constants (audited openly in README.md)
WINDOW_SIZE_NT = 1050
WINDOW_STEP_NT = 525
SPARSE_TOP_K = 128
DENSE_TOP_K = 48
MAX_POSTING_DF = 4096
MIN_UNGAPPED_SCORE = 4.2


def _default_cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "parallax"


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env_dir = os.environ.get("PARALLAX_MODEL_DIR")
    if env_dir:
        return Path(env_dir)

    cache_root = _default_cache_root()
    target = cache_root / DEFAULT_MODEL_NAME
    if (target / "esm3di.pt").exists() and (target / "codebooks.npz").exists():
        return target

    cache_root.mkdir(parents=True, exist_ok=True)
    archive = cache_root / f"{DEFAULT_MODEL_NAME}.tar.gz"
    tmp_archive = cache_root / f"{DEFAULT_MODEL_NAME}.tar.gz.part"
    print(f"[parallax] Downloading pretrained weights to {target} ...")
    try:
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, tmp_archive)
    except Exception as exc:
        if tmp_archive.exists(): tmp_archive.unlink()
        raise RuntimeError(
            f"Failed to download PARALLAX weights from {DEFAULT_MODEL_URL}: {exc}\n"
            "For offline environments, set PARALLAX_MODEL_DIR or pass --model-dir."
        ) from exc

    h = hashlib.sha256()
    with open(tmp_archive, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if DEFAULT_MODEL_SHA256 and digest != DEFAULT_MODEL_SHA256:
        tmp_archive.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {DEFAULT_MODEL_URL}: expected {DEFAULT_MODEL_SHA256}, got {digest}.")
    tmp_archive.replace(archive)

    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            p = Path(member.name)
            if p.is_absolute() or ".." in p.parts:
                raise RuntimeError(f"Unsafe path in weights archive: {member.name}")
        tf.extractall(cache_root)
    archive.unlink(missing_ok=True)

    if not (target / "esm3di.pt").exists():
        for cand in cache_root.iterdir():
            if cand.is_dir() and (cand / "esm3di.pt").exists():
                return cand
        raise RuntimeError(f"Extracted archive did not contain esm3di.pt under {cache_root}")
    return target


def _open_text(path: str | Path):
    p = str(path)
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p, "r")


def read_sequences(path: str | Path) -> list[tuple[str, str]]:
    recs = []
    with _open_text(path) as f:
        first = ""
        for line in f:
            s = line.strip()
            if s: first = s; break
        if not first: return recs
        if first.startswith("@"):
            name = first[1:].split()[0]
            seq = f.readline().strip()
            f.readline(); f.readline()
            recs.append((name, seq))
            while True:
                h = f.readline()
                if not h: break
                h = h.strip()
                if not h: continue
                name = h[1:].split()[0]
                seq = f.readline().strip()
                f.readline(); f.readline()
                recs.append((name, seq))
        else:
            name = first[1:].split()[0]
            buf = []
            for line in f:
                s = line.strip()
                if not s: continue
                if s.startswith(">"):
                    recs.append((name, "".join(buf)))
                    name = s[1:].split()[0]; buf = []
                else:
                    buf.append(s)
            recs.append((name, "".join(buf)))
    return recs


class ParallaxModels:
    def __init__(self, model_dir: str | Path | None = None, device: str = "auto", cache_dir: str | None = None):
        self.model_dir = resolve_model_dir(model_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.runner = FastESM3DiRunner(self.model_dir, device=self.device, cache_dir=cache_dir)
        cb = np.load(self.model_dir / "codebooks.npz")
        self.rvq_cb = np.ascontiguousarray(cb["rvq_cb"].astype(np.float32))
        self.aa_bg = np.ascontiguousarray((cb["aa_bg"] if "aa_bg" in cb else AA_BG_PROBS).astype(np.float32))
        if "b62_probs" in cb:
            self.b62_probs = np.ascontiguousarray(cb["b62_probs"].astype(np.float32))
        else:
            logits = BLOSUM62_NATS + np.log(self.aa_bg)[None, :]
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            self.b62_probs = np.ascontiguousarray((p / p.sum(axis=1, keepdims=True)).astype(np.float32))
        self.rvq = RVQ4x16(self.rvq_cb)
        alp_path = self.model_dir / "alp_dual.json"
        if alp_path.exists():
            ad = json.loads(alp_path.read_text())
            self.cal_evo = EValueCalibrator.from_dict(ad["evo"])
            self.cal_joint = EValueCalibrator.from_dict(ad["joint"])
        else:
            self.cal_evo = EValueCalibrator(lam0=0.89, K0=0.18, fs_pen=4.2, h_entropy=BLOSUM62_REL_ENTROPY_NATS)
            self.cal_joint = EValueCalibrator(lam0=0.52, K0=0.0001, fs_pen=4.2, h_entropy=JOINT_REL_ENTROPY_NATS)


class ParallaxIndex:
    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.meta = json.loads((self.index_dir / "meta.json").read_text())
        self.names: list[str] = json.loads((self.index_dir / "names.json").read_text())
        self.n_targets = int(self.meta["n_targets"])
        self.total_aa = int(self.meta["total_aa"])
        self.t_offsets = np.load(self.index_dir / "t_offsets.npy")
        self.t_aa = np.load(self.index_dir / "t_aa.npy")
        self.t_3di = np.load(self.index_dir / "t_3di.npy")
        self.t_rvq = np.load(self.index_dir / "t_rvq.npy")
        tb_p = self.index_dir / "t_bias.npy"
        self.t_bias = np.load(tb_p) if tb_p.exists() else np.empty(0, dtype=np.uint8)

        # Target empirical 3Di background for continuous Product-MGF calibration
        c3 = np.bincount(self.t_3di[self.t_3di < 20], minlength=20).astype(np.float64)
        self.bg3_f64 = (c3 + 1.0) / float(np.sum(c3) + 20.0)

        # Always-on centered pooled target embeddings for dense fold retrieval across ALL DB sizes
        self.t_emb_mean = np.load(self.index_dir / "t_emb_mean.npy")
        self.t_emb_c = np.load(self.index_dir / "t_emb_c.npy")

        # Unified 6-M11 (111111 + 1101111) + 5-3Di (11111 + 110111) CSR seed tables
        self.m6_ind = np.load(self.index_dir / "m6_ind.npy")
        self.m6_t = np.load(self.index_dir / "m6_t.npy")
        self.m6_p = np.load(self.index_dir / "m6_p.npy")
        self.m6s_ind = np.load(self.index_dir / "m6s_ind.npy")
        self.m6s_t = np.load(self.index_dir / "m6s_t.npy")
        self.m6s_p = np.load(self.index_dir / "m6s_p.npy")
        self.d5_ind = np.load(self.index_dir / "d5_ind.npy")
        self.d5_t = np.load(self.index_dir / "d5_t.npy")
        self.d5_p = np.load(self.index_dir / "d5_p.npy")
        self.d5s_ind = np.load(self.index_dir / "d5s_ind.npy")
        self.d5s_t = np.load(self.index_dir / "d5s_t.npy")
        self.d5s_p = np.load(self.index_dir / "d5s_p.npy")

        self._gpu_dp = None
        self._gpu_emb = None

    def get_dp_gpu(self, device: str = "cuda"):
        if self._gpu_dp is None:
            self._gpu_dp = {
                "t_offsets": torch.from_numpy(self.t_offsets).to(device),
                "t_aa": torch.from_numpy(self.t_aa).to(device),
                "t_3di": torch.from_numpy(self.t_3di).to(device),
                "t_rvq": torch.from_numpy(self.t_rvq).to(device),
                "t_bias": torch.from_numpy(self.t_bias).to(device) if len(self.t_bias) == len(self.t_aa) else None,
            }
        return self._gpu_dp

    def get_emb_gpu(self, device: str = "cuda"):
        if self._gpu_emb is None:
            self._gpu_emb = torch.from_numpy(self.t_emb_c.astype(np.float32)).to(device=device, dtype=torch.bfloat16)
        return self._gpu_emb


def index(
    target_fasta: str | Path,
    out_dir: str | Path,
    models: ParallaxModels | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    chunk_size: int = 8192,
    seed_stride: int = 1,
) -> ParallaxIndex:
    """Build one unified PARALLAX protein database index (identical architecture & default seed_stride=1 for all DB sizes)."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = read_sequences(target_fasta)
    Nt = len(recs)
    names = [h for h, _ in recs]
    lens = np.array([len(s) for _, s in recs], dtype=np.int64)
    t_offsets = np.zeros(Nt + 1, dtype=np.int64)
    t_offsets[1:] = np.cumsum(lens)
    total_aa = int(t_offsets[-1])

    t_aa = np.empty(total_aa, dtype=np.uint8)
    t_3di = np.empty(total_aa, dtype=np.uint8)
    t_rvq = np.empty(total_aa, dtype=np.uint16)
    t_emb_raw = np.empty((Nt, models.runner.hidden_size), dtype=np.float32)

    dev = models.device
    aa_bg_log_t = torch.from_numpy(np.log(models.aa_bg)).to(dev)
    b62_probs_t = torch.from_numpy(models.b62_probs).to(dev)
    b62_nats_t = torch.from_numpy(BLOSUM62_NATS).to(dev)

    with torch.no_grad():
        for st in range(0, Nt, chunk_size):
            en = min(Nt, st + chunk_size)
            aa_list = [protein_to_aa_idx(recs[i][1]) for i in range(st, en)]
            s3_1, _, _, ps_list, pooled = models.runner.encode_aa_list(aa_list, need_pssm=True, need_pooled=True)
            c_aa, c_ps, c_sp = [], [], []
            for j, i in enumerate(range(st, en)):
                a = aa_list[j]
                off0, off1 = int(t_offsets[i]), int(t_offsets[i + 1])
                t_aa[off0:off1] = a
                t_3di[off0:off1] = s3_1[j]
                if len(a) > 0:
                    c_aa.append(a); c_ps.append(ps_list[j]); c_sp.append((off0, off1))
            if c_sp:
                aa_c = torch.from_numpy(np.concatenate(c_aa).astype(np.int64)).to(dev).clamp(max=19)
                ps_c = torch.from_numpy(np.concatenate(c_ps, axis=0)).to(dev)
                p_evo = F.softmax(ps_c + aa_bg_log_t, dim=-1)
                p_post = 0.5 * b62_probs_t[aa_c] + 0.5 * p_evo
                delta_m = (torch.log(p_post.clamp_min(1e-5)) - aa_bg_log_t) - b62_nats_t[aa_c]
                codes = models.rvq.encode_gpu(delta_m).cpu().numpy()
                pos = 0
                for ts0, te0 in c_sp:
                    L = te0 - ts0; t_rvq[ts0:te0] = codes[pos : pos + L]; pos += L
            t_emb_raw[st:en] = pooled

    t_bias = compute_target_3di_bias_u8(t_offsets, t_aa, t_3di, MAT3DI_NATS, scale=0.95)
    emb_mean = t_emb_raw.mean(axis=0).astype(np.float32)
    emb_c = t_emb_raw - emb_mean[None, :]
    emb_c /= np.maximum(np.linalg.norm(emb_c, axis=-1, keepdims=True), 1e-6)
    t_emb_c = emb_c.astype(np.float16)

    eff_stride = max(1, int(seed_stride))
    m6_ind, m6_t, m6_p = build_m11_6mer_csr(t_offsets, t_aa, AA2M11, stride=eff_stride, spaced=False)
    m6s_ind, m6s_t, m6s_p = build_m11_6mer_csr(t_offsets, t_aa, AA2M11, stride=eff_stride, spaced=True)
    d5_ind, d5_t, d5_p = build_5mer_3di_csr_numba(t_offsets, t_3di, stride=eff_stride, spaced=False)
    d5s_ind, d5s_t, d5s_p = build_5mer_3di_csr_numba(t_offsets, t_3di, stride=eff_stride, spaced=True)

    np.save(out_dir / "t_offsets.npy", t_offsets)
    np.save(out_dir / "t_aa.npy", t_aa)
    np.save(out_dir / "t_3di.npy", t_3di)
    np.save(out_dir / "t_rvq.npy", t_rvq)
    np.save(out_dir / "t_bias.npy", t_bias)
    np.save(out_dir / "t_emb_mean.npy", emb_mean)
    np.save(out_dir / "t_emb_c.npy", t_emb_c)
    np.save(out_dir / "m6_ind.npy", m6_ind); np.save(out_dir / "m6_t.npy", m6_t); np.save(out_dir / "m6_p.npy", m6_p)
    np.save(out_dir / "m6s_ind.npy", m6s_ind); np.save(out_dir / "m6s_t.npy", m6s_t); np.save(out_dir / "m6s_p.npy", m6s_p)
    np.save(out_dir / "d5_ind.npy", d5_ind); np.save(out_dir / "d5_t.npy", d5_t); np.save(out_dir / "d5_p.npy", d5_p)
    np.save(out_dir / "d5s_ind.npy", d5s_ind); np.save(out_dir / "d5s_t.npy", d5s_t); np.save(out_dir / "d5s_p.npy", d5s_p)

    meta = {
        "format_version": 5,
        "n_targets": Nt, "total_aa": total_aa, "seed_stride": eff_stride,
        "build_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "names.json").write_text(json.dumps(names))
    return ParallaxIndex(out_dir)


def _encode_queries(
    recs: list[tuple[str, str]],
    models: ParallaxModels,
    need_3di: bool = True,
    need_pooled: bool = True,
    w_size: int = WINDOW_SIZE_NT,
    w_step: int = WINDOW_STEP_NT,
):
    """Uniformly translate and encode ALL 6 reading frames across uniform sliding windows (zero length cliffs)."""
    Nq = len(recs)
    q_nt_lens = np.zeros(Nq, dtype=np.int32)
    s_aa_list = []
    for qi, (_, dna) in enumerate(recs):
        q_nt_lens[qi] = len(dna)
        _, fa, _, ra = dna_to_2strand_codons(dna)
        s_aa_list.append(fa); s_aa_list.append(ra)

    S = 2 * Nq
    s_lens = np.array([len(a) for a in s_aa_list], dtype=np.int64)
    s_offsets = np.zeros(S + 1, dtype=np.int64); s_offsets[1:] = np.cumsum(s_lens)
    tot_s = int(s_offsets[-1])
    q_aa_flat = np.empty(tot_s, dtype=np.uint8)
    for si, a in enumerate(s_aa_list):
        if len(a) > 0: q_aa_flat[s_offsets[si] : s_offsets[si + 1]] = a

    # Uniform window tiling for ALL query lengths (no 1250/1500 regime switches!)
    win_q_idx, win_q_off, win_q_len = [], [], []
    for si in range(S):
        L = int(s_lens[si])
        if L < 9: continue
        if L <= w_size:
            win_q_idx.append(si); win_q_off.append(0); win_q_len.append(L)
        else:
            for off in range(0, L, w_step):
                wl = min(w_size, L - off)
                if wl >= 9:
                    win_q_idx.append(si); win_q_off.append(off); win_q_len.append(wl)
                if off + wl >= L: break

    W = len(win_q_idx)
    q_3di_flat = np.zeros(tot_s, dtype=np.uint8)
    q_conf_flat = np.zeros(tot_s, dtype=np.float32)
    win_pooled = np.zeros((W, 3, models.runner.hidden_size), dtype=np.float32) if need_pooled else None
    win_valid = np.zeros((W, 3), dtype=bool) if need_pooled else None

    if need_3di:
        # Encode ALL 3 reading frames of every strand uniformly (zero stop-count heuristic!)
        frame_aas, frame_meta = [], []
        for si in range(S):
            a = s_aa_list[si]
            if len(a) < 9: continue
            for ph in range(3):
                fa = a[ph::3]
                if len(fa) >= 3:
                    frame_aas.append(fa); frame_meta.append((si, ph))
        if frame_aas:
            s3_1, _, cf_l, _, _ = models.runner.encode_aa_list(frame_aas, need_pssm=False, need_pooled=False)
            for idx_f, (si, ph) in enumerate(frame_meta):
                off0 = int(s_offsets[si]) + ph; n_f = len(s3_1[idx_f])
                q_3di_flat[off0 : off0 + 3 * n_f : 3] = s3_1[idx_f]
                q_conf_flat[off0 : off0 + 3 * n_f : 3] = cf_l[idx_f]

        # Per-window pooled embeddings for uniform dense retrieval across ALL query lengths!
        if need_pooled and W > 0:
            w_aas, w_meta = [], []
            for wi in range(W):
                si = win_q_idx[wi]; off = win_q_off[wi]; wl = win_q_len[wi]
                sub = s_aa_list[si][off : off + wl]
                for ph in range(3):
                    fa = sub[ph::3]
                    if len(fa) >= 3:
                        w_aas.append(fa); w_meta.append((wi, ph))
            if w_aas:
                _, _, _, _, pl_w = models.runner.encode_aa_list(w_aas, need_pssm=False, need_pooled=True)
                for idx_f, (wi, ph) in enumerate(w_meta):
                    win_pooled[wi, ph] = pl_w[idx_f]; win_valid[wi, ph] = True

    return {
        "q_nt_lens": q_nt_lens, "s_lens": s_lens, "s_offsets": s_offsets,
        "q_aa_flat": q_aa_flat, "q_3di_flat": q_3di_flat, "q_conf_flat": q_conf_flat,
        "win_pooled": win_pooled, "win_valid": win_valid,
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
    """Robust Gumbel Interquartile Range (Q25/Q50/Q75) dual-channel EVD calibration.
    Takes the first 600 forward proteins from `protein_fasta` (truncated to <= 220 AA, keeping
    sequences >= 50 AA / 150 nt), scores them against 100 random forward database targets (with
    Layer-3 reversed-target subtraction), and fits Gumbel IQR parameters without post-hoc tail trimming.
    """
    rng = np.random.default_rng(4242)
    aa2cods = [[] for _ in range(20)]
    bases = "ACGT"
    for c64 in range(64):
        aa = int(CODON64_TO_AA[c64])
        if aa < 20:
            aa2cods[aa].append(bases[(c64 >> 4) & 3] + bases[(c64 >> 2) & 3] + bases[c64 & 3])

    val_prots = read_sequences(protein_fasta)[:600]
    syn_recs = []
    for i, (_, pseq) in enumerate(val_prots):
        # Forward real proteins (truncated to 220 AA, >= 50 AA) preserving N->C 3Di chirality
        # for robust Gumbel IQR forward-vs-forward calibration (no post-hoc tail trimming)
        ps = pseq[:220]
        dna = "".join(
            aa2cods[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2cods[AA_ALPHABET.index(ch)])))]
            for ch in ps if ch in AA_ALPHABET
        )
        if len(dna) >= 150:
            syn_recs.append((f"null_{i}", dna))

    qdata = _encode_queries(syn_recs, models, need_3di=True, need_pooled=False)
    Nq = len(syn_recs)
    q_alpha = (w_3di_max * qdata["q_conf_flat"]).astype(np.float32)
    q_bias = compute_3di_comp_bias_cpu(qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], MAT3DI_NATS, scale=0.95)

    K_samp = min(100, idx.n_targets)
    t_sub = rng.choice(idx.n_targets, size=K_samp, replace=False).astype(np.int32)
    db_sub_aa = int(np.sum(idx.t_offsets[t_sub + 1] - idx.t_offsets[t_sub]))

    pq = np.repeat(np.arange(2 * Nq, dtype=np.int32), K_samp)
    pt = np.tile(t_sub, 2 * Nq)
    po = np.zeros(len(pq), dtype=np.int32)
    pl = qdata["s_lens"][pq].astype(np.int32)

    if str(models.device).startswith("cuda") and _CUDA_LIB is not None:
        t_gpu = idx.get_dp_gpu(models.device)
        q_gpu = {
            "s_offsets": torch.from_numpy(qdata["s_offsets"]).to(models.device),
            "q_aa": torch.from_numpy(qdata["q_aa_flat"]).to(models.device),
            "q_3di": torch.from_numpy(qdata["q_3di_flat"]).to(models.device),
            "q_alpha": torch.from_numpy(q_alpha).to(models.device),
            "q_bias": torch.from_numpy(q_bias).to(models.device),
        }
        se, sj = fsw3_dual_score_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_pen, stop_pen, False, True)
        re, rj = fsw3_dual_score_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_pen, stop_pen, True, True)
    else:
        se, sj = fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_pen, stop_pen, False, True,
        )
        re, rj = fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha, q_bias,
            idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs_pen, stop_pen, True, True,
        )

    q_nt_lens = qdata["q_nt_lens"].astype(np.float64)
    t_lens_sub = (idx.t_offsets[t_sub + 1] - idx.t_offsets[t_sub]).astype(np.float64)
    se_2d = np.maximum(se.reshape(Nq, 2, K_samp)[:, 0], se.reshape(Nq, 2, K_samp)[:, 1])
    re_2d = np.maximum(re.reshape(Nq, 2, K_samp)[:, 0], re.reshape(Nq, 2, K_samp)[:, 1])
    sj_2d = np.maximum(sj.reshape(Nq, 2, K_samp)[:, 0], sj.reshape(Nq, 2, K_samp)[:, 1])
    rj_2d = np.maximum(rj.reshape(Nq, 2, K_samp)[:, 0], rj.reshape(Nq, 2, K_samp)[:, 1])

    # Robust forward-vs-forward post-Layer-3 Gumbel IQR fixed point (no post-hoc tail trimming)
    cal_evo = EValueCalibrator(lam0=0.85, K0=0.10, fs_pen=fs_pen, h_entropy=BLOSUM62_REL_ENTROPY_NATS)
    cal_evo.fit_from_null_scores(se_2d.max(axis=1), q_nt_lens, db_sub_aa, K_samp, False)
    for _ in range(3):
        mu_e = np.array([[cal_evo.expected_null_median(q_nt_lens[i], t_lens_sub[j], False) for j in range(K_samp)] for i in range(Nq)], dtype=np.float64)
        cal_evo.fit_from_null_scores(np.maximum(0.0, se_2d - np.maximum(0.0, re_2d - mu_e)).max(axis=1), q_nt_lens, db_sub_aa, K_samp, False)

    cal_jnt = EValueCalibrator(lam0=0.50, K0=0.001, fs_pen=fs_pen, h_entropy=JOINT_REL_ENTROPY_NATS)
    cal_jnt.fit_from_null_scores(sj_2d.max(axis=1), q_nt_lens, db_sub_aa, K_samp, False)
    for _ in range(3):
        mu_j = np.array([[cal_jnt.expected_null_median(q_nt_lens[i], t_lens_sub[j], False) for j in range(K_samp)] for i in range(Nq)], dtype=np.float64)
        cal_jnt.fit_from_null_scores(np.maximum(0.0, sj_2d - np.maximum(0.0, rj_2d - mu_j)).max(axis=1), q_nt_lens, db_sub_aa, K_samp, False)

    models.cal_evo = cal_evo
    models.cal_joint = cal_jnt
    return cal_evo, cal_jnt


def search(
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
    fs: float = 4.2,
    stop_pen: float = -1.8,
    return_stats: bool = False,
):
    """Unified translated DNA/RNA -> protein (`blastx`) search (zero DB-size or length cliffs)."""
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

    # 1. Encode ALL query windows (3Di + pooled embeddings ALWAYS ON for every DB size & query length!)
    t0 = time.perf_counter()
    do_dense = bool(use_joint_channel and (idx.t_emb_c.shape[0] == idx.n_targets))
    qdata = _encode_queries(recs, models, need_3di=use_joint_channel, need_pooled=do_dense)
    q_alpha_joint = (w_3di_max * qdata["q_conf_flat"]).astype(np.float32) if use_joint_channel else np.zeros(len(qdata["q_aa_flat"]), dtype=np.float32)
    q_alpha_zero = np.zeros(len(qdata["q_aa_flat"]), dtype=np.float32)
    q_bias = compute_3di_comp_bias_cpu(qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], MAT3DI_NATS, scale=0.95) if use_joint_channel else np.zeros(len(qdata["q_aa_flat"]), dtype=np.float32)
    t_encode = time.perf_counter() - t0

    # 2. Unified sparse 1-hit prefilter + always-on dense pooled-embedding retrieval!
    t0 = time.perf_counter()
    win_q_idx = qdata["win_q_idx"]
    win_q_off = qdata["win_q_off"]
    win_q_len = qdata["win_q_len"]
    W = len(win_q_idx)

    cand_t, _ = prefilter_unified_fast(
        win_q_idx, win_q_off, win_q_len,
        qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
        idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_bias,
        BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        idx.m6_ind, idx.m6_t, idx.m6_p, idx.m6s_ind, idx.m6s_t, idx.m6s_p,
        idx.d5_ind, idx.d5_t, idx.d5_p, idx.d5s_ind, idx.d5s_t, idx.d5s_p,
        idx.n_targets, SPARSE_TOP_K, MAX_POSTING_DF, MIN_UNGAPPED_SCORE, True, use_joint_channel,
    )

    valid_m = cand_t >= 0
    w_ids, _ = np.nonzero(valid_m)
    pair_q = win_q_idx[w_ids].astype(np.int32)
    pair_t = cand_t[valid_m].astype(np.int32)
    pair_off = win_q_off[w_ids].astype(np.int32)
    pair_len = win_q_len[w_ids].astype(np.int32)

    # Always-on chunked dense pooled-embedding retrieval (identical across all DB sizes & query lengths!)
    if do_dense and W > 0:
        d_k = min(DENSE_TOP_K, idx.n_targets)
        wp = qdata["win_pooled"]
        wv = qdata["win_valid"]
        use_gpu_gemm = str(models.device).startswith("cuda")
        t_emb_m = idx.get_emb_gpu(models.device) if use_gpu_gemm else torch.from_numpy(idx.t_emb_c.astype(np.float32))
        q_mean = idx.t_emb_mean.reshape(1, -1)
        d_pq, d_pt, d_po, d_pl = [], [], [], []
        chunk_w = 256 if use_gpu_gemm else 64
        with torch.no_grad():
            for wst in range(0, W, chunk_w):
                wen = min(W, wst + chunk_w)
                cw = wen - wst
                qc = wp[wst:wen].reshape(cw * 3, -1) - q_mean
                qc /= np.maximum(np.linalg.norm(qc, axis=-1, keepdims=True), 1e-6)
                qt = torch.from_numpy(qc).to(device=models.device if use_gpu_gemm else "cpu", dtype=t_emb_m.dtype)
                sim = torch.mm(qt, t_emb_m.T).view(cw, 3, idx.n_targets)
                vm = torch.from_numpy(wv[wst:wen]).to(sim.device).unsqueeze(-1)
                sim = sim.masked_fill(~vm, -1e4).max(dim=1).values
                top_idx = torch.topk(sim, k=d_k, dim=1).indices.cpu().numpy()
                w_range = np.arange(wst, wen, dtype=np.int32)
                d_pq.append(np.repeat(win_q_idx[w_range], d_k))
                d_pt.append(top_idx.reshape(-1).astype(np.int32))
                d_po.append(np.repeat(win_q_off[w_range], d_k))
                d_pl.append(np.repeat(win_q_len[w_range], d_k))
        if d_pq:
            pair_q = np.concatenate([pair_q, np.concatenate(d_pq)])
            pair_t = np.concatenate([pair_t, np.concatenate(d_pt)])
            pair_off = np.concatenate([pair_off, np.concatenate(d_po)])
            pair_len = np.concatenate([pair_len, np.concatenate(d_pl)])

    # Deduplicate (strand_idx, win_off, target_idx) cleanly
    if len(pair_q) > 0:
        order = np.lexsort((pair_t, pair_off, pair_q))
        pq_s, po_s, pt_s, pl_s = pair_q[order], pair_off[order], pair_t[order], pair_len[order]
        keep = np.empty(len(pq_s), dtype=bool)
        keep[0] = True
        keep[1:] = (pq_s[1:] != pq_s[:-1]) | (po_s[1:] != po_s[:-1]) | (pt_s[1:] != pt_s[:-1])
        pair_q, pair_t, pair_off, pair_len = pq_s[keep], pt_s[keep], po_s[keep], pl_s[keep]
    t_prefilter = time.perf_counter() - t0

    # 3. Native 3-Phase Frameshift DP
    t0 = time.perf_counter()
    use_cuda_dp = (str(models.device).startswith("cuda") and _CUDA_LIB is not None and len(pair_q) > 0)
    if use_cuda_dp:
        t_gpu = idx.get_dp_gpu(models.device)
        q_gpu = {
            "s_offsets": torch.from_numpy(qdata["s_offsets"]).to(models.device),
            "q_aa": torch.from_numpy(qdata["q_aa_flat"]).to(models.device),
            "q_3di": torch.from_numpy(qdata["q_3di_flat"]).to(models.device),
            "q_alpha": torch.from_numpy(q_alpha_joint).to(models.device),
            "q_bias": torch.from_numpy(q_bias).to(models.device),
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

    # 4. Exact branch-and-bound nominal filter (E_final >= E_nom ALWAYS) + continuous 3-layer E-values!
    t0 = time.perf_counter()
    tau_per_strand = compute_tau_batch_cpu(qdata["s_offsets"], qdata["q_aa_flat"])
    cal_evo, cal_joint = models.cal_evo, models.cal_joint
    bonf = 2.0 if use_joint_channel else 1.0

    areas_e = np.array([
        edge_corrected_area(float(qdata["q_nt_lens"][qi]), float(idx.total_aa), idx.n_targets, cal_evo.K0, cal_evo.h_entropy, False)
        for qi in range(Nq)
    ], dtype=np.float64)
    areas_j = np.array([
        edge_corrected_area(float(qdata["q_nt_lens"][qi]), float(idx.total_aa), idx.n_targets, cal_joint.K0, cal_joint.h_entropy, False)
        for qi in range(Nq)
    ], dtype=np.float64)

    if len(pair_q) > 0:
        qi_p = pair_q >> 1
        inv_sqrt_tau = 1.0 / np.sqrt(np.maximum(1.0, tau_per_strand[pair_q].astype(np.float64)))
        ev_nom_e = bonf * cal_evo.K0 * areas_e[qi_p] * np.exp(-np.minimum(700.0, (cal_evo.lam0 * inv_sqrt_tau) * sc_evo.astype(np.float64)))
        if use_joint_channel:
            ev_nom_j = bonf * cal_joint.K0 * areas_j[qi_p] * np.exp(-np.minimum(700.0, (cal_joint.lam0 * inv_sqrt_tau) * sc_jnt.astype(np.float64)))
            ev_nom_min = np.minimum(ev_nom_e, ev_nom_j)
        else:
            ev_nom_min = ev_nom_e
        # Exact mathematical pruning: Layer 2 & Layer 3 only increase E-values, so E_nom > evalue => E_final > evalue!
        nom_idx = np.nonzero(ev_nom_min <= evalue)[0].astype(np.int32)
    else:
        nom_idx = np.empty(0, dtype=np.int32)

    rev_evo_qt: dict[tuple[int, int], float] = {}
    rev_jnt_qt: dict[tuple[int, int], float] = {}
    if len(nom_idx) > 0:
        # Uniform 2-strand reflected-window Layer-3 Q vs rev(T) on ALL nominal survivors (zero E<=0.1 cliff!)
        rev_pairs_set = set()
        for k in nom_idx:
            si_k = int(pair_q[k]); ti_k = int(pair_t[k]); off_k = int(pair_off[k]); ln_k = int(pair_len[k])
            rev_pairs_set.add((si_k, ti_k, off_k, ln_k))
            opp = si_k ^ 1; sL = int(qdata["s_lens"][opp])
            if sL >= 9:
                o2 = max(0, sL - off_k - ln_k)
                l2 = min(ln_k, sL - o2)
                rev_pairs_set.add((opp, ti_k, o2, l2))
        r_pq = np.array([x[0] for x in rev_pairs_set], dtype=np.int32)
        r_pt = np.array([x[1] for x in rev_pairs_set], dtype=np.int32)
        r_po = np.array([x[2] for x in rev_pairs_set], dtype=np.int32)
        r_pl = np.array([x[3] for x in rev_pairs_set], dtype=np.int32)

        if use_cuda_dp:
            r_ev, r_jn = fsw3_dual_score_batch_cuda(
                r_pq, r_pt, r_po, r_pl, q_gpu, t_gpu,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, True, use_joint_channel,
            )
        else:
            r_ev, r_jn = fsw3_dual_score_batch_cpu(
                r_pq, r_pt, r_po, r_pl,
                qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
                idx.t_offsets, idx.t_aa, idx.t_3di, idx.t_rvq, idx.t_bias,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, stop_pen, True, use_joint_channel,
            )
        for rk in range(len(r_pq)):
            key = (int(r_pq[rk]) >> 1, int(r_pt[rk]))
            if float(r_ev[rk]) > rev_evo_qt.get(key, 0.0): rev_evo_qt[key] = float(r_ev[rk])
            if use_joint_channel and float(r_jn[rk]) > rev_jnt_qt.get(key, 0.0): rev_jnt_qt[key] = float(r_jn[rk])

        lam_ya_ratio = solve_yu_altschul_batch_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
            qdata["s_offsets"], qdata["q_aa_flat"], idx.t_offsets, idx.t_aa, idx.t_rvq,
            models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, False,
        )
        lam_3d_ratio = solve_joint_product_mgf_ya_fast(
            pair_q[nom_idx], pair_t[nom_idx], pair_off[nom_idx], pair_len[nom_idx],
            qdata["s_offsets"], qdata["q_aa_flat"], qdata["q_3di_flat"], q_alpha_joint, q_bias,
            idx.t_offsets, idx.t_3di, idx.t_bias, BLOSUM62_NATS, MAT3DI_NATS,
            models.aa_bg.astype(np.float64), idx.bg3_f64,
        ) if use_joint_channel else np.ones(len(nom_idx), dtype=np.float32)
    else:
        lam_ya_ratio = np.empty(0, dtype=np.float32)
        lam_3d_ratio = np.empty(0, dtype=np.float32)

    per_q_best = [{} for _ in range(Nq)]
    if len(nom_idx) > 0:
        rev_e_arr = np.fromiter((rev_evo_qt.get((int(pair_q[k]) >> 1, int(pair_t[k])), 0.0) for k in nom_idx), dtype=np.float32, count=len(nom_idx))
        rev_j_arr = np.fromiter((rev_jnt_qt.get((int(pair_q[k]) >> 1, int(pair_t[k])), 0.0) for k in nom_idx), dtype=np.float32, count=len(nom_idx)) if use_joint_channel else np.zeros(len(nom_idx), dtype=np.float32)
        ev_arr, bits_arr, chj_arr = score_survivors_batch_numba(
            nom_idx, pair_q, pair_t, qdata["q_nt_lens"], idx.t_offsets,
            sc_evo, sc_jnt, rev_e_arr, rev_j_arr, tau_per_strand, lam_ya_ratio, lam_3d_ratio,
            areas_e, areas_j,
            cal_evo.lam0, cal_evo.K0, cal_evo.h_entropy,
            cal_joint.lam0, cal_joint.K0, cal_joint.h_entropy,
            use_joint_channel, False,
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

        for idx_r, (qi, ti, ev, bits, k, ch_j) in enumerate(fin_meta):
            a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, _ = [int(v) for v in tb_all[idx_r]]
            if alen <= 0: continue
            si = int(pair_q[k]); strand = si & 1; off = int(pair_off[k]); q_nt = int(qdata["q_nt_lens"][qi])
            if strand == 0:
                qstart = off + a_qs + 1; qend = off + a_qe + 3
            else:
                qstart = q_nt - (off + a_qs); qend = q_nt - (off + a_qe + 2)
            pident = 100.0 * n_id / float(alen)
            out_lines.append(
                f"{q_names[qi]}\t{idx.names[ti]}\t{pident:.1f}\t{alen}\t{n_mm}\t{n_go}\t"
                f"{qstart}\t{qend}\t{a_ts + 1}\t{a_te + 1}\t{ev:.3e}\t{bits:.1f}\n"
            )
    t_evalue_tb = time.perf_counter() - t0
    if out_tsv is not None:
        Path(out_tsv).write_text("".join(out_lines))
    stats = {
        "n_queries": Nq, "n_windows": W, "n_dp_pairs": int(len(pair_q)),
        "n_nom_survivors": int(len(nom_idx)), "n_hits_out": len(out_lines),
        "t_encode_s": round(t_encode, 3), "t_prefilter_s": round(t_prefilter, 3),
        "t_dp_s": round(t_dp, 3), "t_evalue_tb_s": round(t_evalue_tb, 3),
        "t_total_s": round(time.perf_counter() - t_total0, 3),
    }
    return (out_lines, stats) if return_stats else out_lines
