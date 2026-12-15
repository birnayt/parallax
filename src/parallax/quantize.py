"""4-stage x 16-centroid Additive Residual Vector Quantizer (RVQ-4x16) for smooth evolutionary PSSM residuals."""

from __future__ import annotations
import numpy as np
import torch


def _kmeans_fit(X: np.ndarray, k: int = 16, iters: int = 25, seed: int = 42) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    sub = X[rng.choice(N, size=min(N, 400000), replace=False)]
    xt = torch.from_numpy(sub.astype(np.float32)).to(device)
    centroids = torch.empty((k, xt.shape[1]), dtype=torch.float32, device=device)
    centroids[0] = xt[int(rng.integers(0, xt.shape[0]))]
    d2 = ((xt - centroids[0]) ** 2).sum(dim=1)
    for c in range(1, k):
        probs = (d2 / d2.sum().clamp_min(1e-12)).cpu().numpy()
        centroids[c] = xt[int(rng.choice(xt.shape[0], p=probs))]
        d2 = torch.minimum(d2, ((xt - centroids[c]) ** 2).sum(dim=1))

    for _ in range(iters):
        assigns = [torch.cdist(xt[s:s + 65536], centroids).argmin(dim=1) for s in range(0, xt.shape[0], 65536)]
        a = torch.cat(assigns)
        for c in range(k):
            m = a == c
            if m.any():
                centroids[c] = xt[m].mean(dim=0)
    return centroids.cpu().numpy().astype(np.float32)


class RVQ4x16:
    """2 bytes/residue packed 4x4-bit residual vector quantizer (1,280-float L1-resident global codebook)."""
    def __init__(self, codebooks: np.ndarray | None = None):
        self.codebooks = codebooks

    def fit(self, X: np.ndarray, seed: int = 42) -> "RVQ4x16":
        D = X.shape[1]
        cbs = np.zeros((4, 16, D), dtype=np.float32)
        res = X.astype(np.float32).copy()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for st in range(4):
            cb = _kmeans_fit(res, k=16, iters=25, seed=seed + st)
            cbs[st] = cb
            cb_t = torch.from_numpy(cb).to(device)
            for s in range(0, res.shape[0], 131072):
                xb = torch.from_numpy(res[s:s + 131072]).to(device)
                idx = torch.cdist(xb, cb_t).argmin(dim=1)
                res[s:s + 131072] -= cb[idx.cpu().numpy()]
        self.codebooks = cbs
        return self

    def encode_gpu(self, X: torch.Tensor) -> torch.Tensor:
        device = X.device
        res = X.float().clone()
        codes = torch.zeros(X.shape[0], dtype=torch.int32, device=device)
        for st in range(4):
            cb = torch.from_numpy(self.codebooks[st]).to(device)
            c2 = (cb * cb).sum(dim=1)
            idx_out = torch.empty(X.shape[0], dtype=torch.int32, device=device)
            for s in range(0, X.shape[0], 131072):
                xb = res[s:s + 131072]
                dist = c2.unsqueeze(0) - 2.0 * (xb @ cb.T)
                idx = dist.argmin(dim=1).to(torch.int32)
                idx_out[s:s + 131072] = idx
                res[s:s + 131072] -= cb[idx]
            codes |= (idx_out << (4 * st))
        return codes.to(torch.uint16)

    def encode(self, X: np.ndarray) -> np.ndarray:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.encode_gpu(torch.from_numpy(X.astype(np.float32)).to(device)).cpu().numpy()

    def decode(self, codes: np.ndarray) -> np.ndarray:
        c = codes.astype(np.int32)
        out = np.zeros((c.shape[0], self.codebooks.shape[2]), dtype=np.float32)
        for st in range(4):
            out += self.codebooks[st][(c >> (4 * st)) & 0xF]
        return out
