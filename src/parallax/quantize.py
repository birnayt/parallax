"""RVQ-4x16 PSSM residual quantization (2 B/res) and PQ-60 dense embedding compression (60 B/target)."""

from __future__ import annotations
import numpy as np
import torch


def fit_rvq_4x16(residuals: np.ndarray, n_iters: int = 25, seed: int = 42, device: str = "cuda") -> np.ndarray:
    """Fit 4-stage x 16-centroid Residual Vector Quantizer on (N, 20) float32 residuals."""
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    N = residuals.shape[0]
    rng = np.random.default_rng(seed)
    if N > 400_000:
        sub = residuals[rng.choice(N, 400_000, replace=False)]
    else:
        sub = residuals
    x = torch.from_numpy(np.ascontiguousarray(sub, dtype=np.float32)).to(dev)
    cb = np.zeros((4, 16, 20), dtype=np.float32)
    rem = x.clone()
    for st in range(4):
        idx = torch.from_numpy(rng.choice(rem.shape[0], 16, replace=(rem.shape[0] < 16))).to(dev)
        c = rem[idx].clone()
        for _ in range(n_iters):
            d2 = torch.cdist(rem, c, p=2.0)
            a = d2.argmin(dim=1)
            for k in range(16):
                m = a == k
                if m.any():
                    c[k] = rem[m].mean(dim=0)
        cb[st] = c.cpu().numpy()
        d2 = torch.cdist(rem, c, p=2.0)
        rem = rem - c[d2.argmin(dim=1)]
    return cb


@torch.no_grad()
def encode_rvq_4x16(residuals: np.ndarray, codebooks: np.ndarray, device: str = "cuda", batch: int = 131_072) -> np.ndarray:
    """Pack 4 x 4-bit RVQ codes into a single uint16 per residue (2 B/res)."""
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    cb_t = torch.from_numpy(np.ascontiguousarray(codebooks, dtype=np.float32)).to(dev)
    N = residuals.shape[0]
    out = np.empty(N, dtype=np.uint16)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        rem = torch.from_numpy(np.ascontiguousarray(residuals[s:e], dtype=np.float32)).to(dev)
        packed = torch.zeros(e - s, dtype=torch.int32, device=dev)
        for st in range(4):
            c = cb_t[st]
            a = torch.cdist(rem, c, p=2.0).argmin(dim=1)
            packed |= (a.to(torch.int32) << (4 * st))
            rem = rem - c[a]
        out[s:e] = packed.cpu().numpy().astype(np.uint16)
    return out


# -----------------------------------------------------------------------------
# PQ-60 Dense Embedding Product Quantizer (480-d -> 60 x uint8 = 60 B/target, 16x smaller than fp16!)
# -----------------------------------------------------------------------------
PQ_M = 60
PQ_K = 256


@torch.no_grad()
def fit_pq60(emb_c: np.ndarray, n_iters: int = 15, seed: int = 42, device: str = "cuda") -> np.ndarray:
    """Fit 60-subspace x 256-centroid Product Quantizer on centered L2-normalized (N, D) float32 embeddings.

    Returns float32 centroids of shape (60, 256, D // 60). For N <= 256, stores exact vectors in
    slots 0..N-1 for zero quantization error on small databases.
    """
    N, D = emb_c.shape
    if D % PQ_M != 0:
        raise ValueError(f"Embedding dimension {D} must be divisible by PQ_M={PQ_M}")
    ds = D // PQ_M
    if N == 0:
        return np.zeros((PQ_M, PQ_K, ds), dtype=np.float32)
    if N <= PQ_K:
        cb = np.zeros((PQ_M, PQ_K, ds), dtype=np.float32)
        sub = emb_c.astype(np.float32, copy=False).reshape(N, PQ_M, ds).transpose(1, 0, 2)
        cb[:, :N, :] = sub
        return cb

    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    rng = np.random.default_rng(seed)
    n_fit = min(N, 120_000)
    idx_sub = rng.choice(N, n_fit, replace=False) if N > n_fit else np.arange(N)
    x = torch.from_numpy(np.ascontiguousarray(emb_c[idx_sub], dtype=np.float32)).to(dev).reshape(n_fit, PQ_M, ds)
    x_m = x.permute(1, 0, 2).contiguous()  # (M, n_fit, ds)

    init_idx = torch.from_numpy(rng.choice(n_fit, PQ_K, replace=False)).to(dev)
    c = x_m[:, init_idx, :].clone()  # (M, K, ds)
    for _ in range(n_iters):
        # Process subspaces in chunks of 12 to keep VRAM < 1.2 GB
        for m0 in range(0, PQ_M, 12):
            m1 = min(PQ_M, m0 + 12)
            xm = x_m[m0:m1]        # (mc, n_fit, ds)
            cm = c[m0:m1]          # (mc, K, ds)
            # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
            c_n2 = (cm * cm).sum(dim=2, keepdim=True).transpose(1, 2)  # (mc, 1, K)
            assign = (c_n2 - 2.0 * torch.bmm(xm, cm.transpose(1, 2))).argmin(dim=2)  # (mc, n_fit)
            # Scatter-add centroid updates
            mc = m1 - m0
            new_c = torch.zeros_like(cm)
            cnt = torch.zeros((mc, PQ_K, 1), dtype=torch.float32, device=dev)
            idx_exp = assign.unsqueeze(2).expand(-1, -1, ds)
            new_c.scatter_add_(1, idx_exp, xm)
            cnt.scatter_add_(1, assign.unsqueeze(2), torch.ones((mc, n_fit, 1), dtype=torch.float32, device=dev))
            nonempty = cnt.squeeze(2) > 0
            new_c[nonempty] /= cnt[nonempty]
            cm[nonempty] = new_c[nonempty]
            c[m0:m1] = cm
    return c.cpu().numpy()


@torch.no_grad()
def encode_pq60(emb_c: np.ndarray, centroids: np.ndarray, device: str = "cuda", batch: int = 32_768) -> np.ndarray:
    """Encode (N, D) centered float32 embeddings into (N, 60) uint8 PQ codes (60 B/target)."""
    N, D = emb_c.shape
    ds = D // PQ_M
    if N == 0:
        return np.empty((0, PQ_M), dtype=np.uint8)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    c = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)).to(dev)  # (M, K, ds)
    c_n2 = (c * c).sum(dim=2).unsqueeze(1)  # (M, 1, K)
    out = np.empty((N, PQ_M), dtype=np.uint8)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        xb = torch.from_numpy(np.ascontiguousarray(emb_c[s:e], dtype=np.float32)).to(dev).reshape(e - s, PQ_M, ds)
        xb_m = xb.permute(1, 0, 2).contiguous()  # (M, B, ds)
        d_sub = c_n2 - 2.0 * torch.bmm(xb_m, c.transpose(1, 2))  # (M, B, K)
        out[s:e] = d_sub.argmin(dim=2).transpose(0, 1).to(torch.uint8).cpu().numpy()
    return out


@torch.no_grad()
def pq60_topk_cosine(
    q_emb: np.ndarray,
    t_codes_u8: np.ndarray,
    centroids: np.ndarray,
    top_k: int,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Memory-bounded asymmetric PQ-60 inner-product top-K retrieval across (Q, D) queries and (N, 60) targets.

    Uses VRAM/RAM-bounded chunking over BOTH queries and targets so even 65M+ targets never OOM.
    Returns (top_idx[Q, K] int32, top_sim[Q, K] float32).
    """
    Q, D = q_emb.shape
    N = t_codes_u8.shape[0]
    K = min(int(top_k), N)
    if Q == 0 or K <= 0:
        return np.empty((Q, 0), dtype=np.int32), np.empty((Q, 0), dtype=np.float32)

    ds = D // PQ_M
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")
    c_t = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)).to(dev)  # (M, 256, ds)

    # Dynamically cap (q_chunk * t_chunk * 4 B) <= 128 MB on GPU or 64 MB on CPU (ZERO W5 OOM!)
    t_chunk = min(N, 262_144 if use_gpu else 65_536)
    q_chunk = max(1, min(Q, (32_000_000 if use_gpu else 16_000_000) // max(1, t_chunk)))

    out_idx = np.empty((Q, K), dtype=np.int32)
    out_val = np.empty((Q, K), dtype=np.float32)

    for qs in range(0, Q, q_chunk):
        qe = min(Q, qs + q_chunk)
        bq = qe - qs
        qb = torch.from_numpy(np.ascontiguousarray(q_emb[qs:qe], dtype=np.float32)).to(dev).reshape(bq, PQ_M, ds)
        # Precompute asymmetric LUT: lut[q, m, k] = dot(qb[q, m], c[m, k]) -> shape (bq, M, 256)
        lut = torch.einsum("qmd,mkd->qmk", qb, c_t).contiguous()
        # Flatten (m, k) -> 0..M*256-1 so gather is one coalesced index op!
        lut_flat = lut.reshape(bq, PQ_M * PQ_K)  # (bq, 15360)
        m_off = (torch.arange(PQ_M, device=dev, dtype=torch.int64) * PQ_K).unsqueeze(0)  # (1, M)

        best_val = None
        best_idx = None
        for ts in range(0, N, t_chunk):
            te = min(N, ts + t_chunk)
            bt = te - ts
            # Codes chunk -> (bt, M) int64 indices into lut_flat
            tc = torch.from_numpy(np.array(t_codes_u8[ts:te], dtype=np.uint8, copy=True)).to(dev, non_blocking=True)
            t_idx_flat = tc.to(torch.int64) + m_off  # (bt, M)
            # Compute scores[bq, bt] by summing across M in groups of 15 to bound intermediate tensor bounded chunk memory (~1.9 GB max intermediate gather on GPU)
            scores = torch.zeros((bq, bt), dtype=torch.float32, device=dev)
            for m0 in range(0, PQ_M, 15):
                m1 = min(PQ_M, m0 + 15)
                idx_sl = t_idx_flat[:, m0:m1].reshape(-1)  # (bt*mc,)
                scores += lut_flat[:, idx_sl].reshape(bq, bt, m1 - m0).sum(dim=2)
            k_loc = min(K, bt)
            lv, li = torch.topk(scores, k=k_loc, dim=1)
            li = li + ts
            if best_val is None:
                best_val, best_idx = lv, li
            else:
                mv = torch.cat([best_val, lv], dim=1)
                mi = torch.cat([best_idx, li], dim=1)
                best_val, sel = torch.topk(mv, k=K, dim=1)
                best_idx = torch.gather(mi, 1, sel)
        out_val[qs:qe] = best_val.cpu().numpy()
        out_idx[qs:qe] = best_idx.cpu().numpy().astype(np.int32)
    return out_idx, out_val


@torch.no_grad()
def pq60_topk_windows_cosine(
    win_emb_c: np.ndarray,
    win_valid: np.ndarray,
    t_codes_u8: np.ndarray,
    centroids: np.ndarray,
    top_k: int,
    device: str = "cuda",
) -> np.ndarray:
    """Memory-bounded asymmetric PQ-60 top-K per DNA window, taking max over 3 reading frames first!

    win_emb_c: (W, 3, D) centered & L2-normalized float32 embeddings.
    win_valid: (W, 3) bool mask of non-empty frames.
    Returns top_idx of shape (W, K) int32.
    """
    W, _, D = win_emb_c.shape
    N = t_codes_u8.shape[0]
    K = min(int(top_k), N)
    if W == 0 or K <= 0:
        return np.empty((W, 0), dtype=np.int32)

    ds = D // PQ_M
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")
    c_t = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)).to(dev)

    t_chunk = min(N, 262_144 if use_gpu else 65_536)
    w_chunk = max(1, min(W, (10_000_000 if use_gpu else 4_000_000) // max(1, t_chunk)))
    out_idx = np.empty((W, K), dtype=np.int32)
    m_off = (torch.arange(PQ_M, device=dev, dtype=torch.int64) * PQ_K).unsqueeze(0)

    for ws in range(0, W, w_chunk):
        we = min(W, ws + w_chunk)
        cw = we - ws
        qb = torch.from_numpy(np.ascontiguousarray(win_emb_c[ws:we].reshape(cw * 3, PQ_M, ds), dtype=np.float32)).to(dev)
        lut_flat = torch.einsum("qmd,mkd->qmk", qb, c_t).contiguous().reshape(cw * 3, PQ_M * PQ_K)
        vm = torch.from_numpy(np.ascontiguousarray(win_valid[ws:we], dtype=bool)).to(dev).unsqueeze(-1)

        best_val = None; best_idx = None
        for ts in range(0, N, t_chunk):
            te = min(N, ts + t_chunk); bt = te - ts
            tc = torch.from_numpy(np.array(t_codes_u8[ts:te], dtype=np.uint8, copy=True)).to(dev, non_blocking=True)
            t_idx_flat = tc.to(torch.int64) + m_off
            scores = torch.zeros((cw * 3, bt), dtype=torch.float32, device=dev)
            for m0 in range(0, PQ_M, 15):
                m1 = min(PQ_M, m0 + 15)
                idx_sl = t_idx_flat[:, m0:m1].reshape(-1)
                scores += lut_flat[:, idx_sl].reshape(cw * 3, bt, m1 - m0).sum(dim=2)
            # Take max across the 3 reading frames inside each window BEFORE top-K!
            w_sc = scores.view(cw, 3, bt).masked_fill(~vm, -1e4).max(dim=1).values
            kl = min(K, bt)
            lv, li = torch.topk(w_sc, k=kl, dim=1)
            li = li + ts
            if best_val is None:
                best_val, best_idx = lv, li
            else:
                mv = torch.cat([best_val, lv], dim=1); mi = torch.cat([best_idx, li], dim=1)
                best_val, sel = torch.topk(mv, k=K, dim=1)
                best_idx = torch.gather(mi, 1, sel)
        out_idx[ws:we] = best_idx.cpu().numpy().astype(np.int32)
    return out_idx
