"""Distilled lightweight ESM2 (8M / 35M) structural-evolutionary encoder (3Di + PSSM + pooled fold vectors)."""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

LN20 = math.log(20.0)


def default_cache_dir() -> str | None:
    return os.environ.get("PARALLAX_HF_CACHE", None)


class ParallaxESM3Di(nn.Module):
    def __init__(self, repo_name: str, cache_dir: str | None = None):
        super().__init__()
        self.repo_name = repo_name
        self.backbone = AutoModel.from_pretrained(repo_name, cache_dir=cache_dir, add_pooling_layer=False)
        d = self.backbone.config.hidden_size
        self.hidden_size = d
        self.head_3di = nn.Sequential(
            nn.Conv1d(d, 64, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(64, 20, kernel_size=7, padding=3),
        )
        self.head_pssm = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 20),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h_res = h[:, 1:-1, :]
        l3 = self.head_3di(h_res.transpose(1, 2)).transpose(1, 2)
        pssm = self.head_pssm(h_res)
        return pssm, l3, h_res


class FastESM3DiRunner:
    """Zero-tokenizer-overhead batched runner on CUDA GPU or multi-core CPU."""
    def __init__(self, model_dir: str | Path, device: str = "auto", cache_dir: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.cfg = cfg
        self.aa_map = np.array(cfg["aa_map"], dtype=np.int64)
        self.cls_id = int(cfg["cls_id"])
        self.eos_id = int(cfg["eos_id"])
        self.pad_id = int(cfg["pad_id"])
        self.mask_id = int(cfg["mask_id"])

        self.model = ParallaxESM3Di(cfg["repo_name"], cache_dir=cache_dir or default_cache_dir())
        self.hidden_size = self.model.hidden_size
        sd = torch.load(self.model_dir / "esm3di.pt", map_location="cpu", weights_only=True)
        # Deterministic RoPE inv_freq buffers moved from per-layer (transformers 4.x) to shared (transformers 5.x).
        # Drop non-learned inv_freq buffer keys so the model uses its native constant buffers cleanly across 4.x and 5.x.
        sd_clean = {k: v for k, v in sd.items() if not k.endswith("rotary_embeddings.inv_freq")}
        missing, unexpected = self.model.load_state_dict(sd_clean, strict=False)
        bad_missing = [k for k in missing if not k.endswith("rotary_embeddings.inv_freq")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch loading esm3di.pt: missing={bad_missing}, unexpected={unexpected}")
        self.model.to(self.device).eval()

    @torch.no_grad()
    def encode_aa_list(
        self,
        aa_arrays: list[np.ndarray],
        need_pssm: bool = False,
        need_pooled: bool = True,
        max_win: int = 384,
        win_overlap: int = 48,
    ):
        N = len(aa_arrays)
        D = self.hidden_size
        s3di_top1 = [np.zeros(len(a), dtype=np.uint8) for a in aa_arrays]
        s3di_top2 = [np.zeros(len(a), dtype=np.uint8) for a in aa_arrays]
        conf_list = [np.zeros(len(a), dtype=np.float32) for a in aa_arrays]
        pssm_list = [np.zeros((len(a), 20), dtype=np.float32) for a in aa_arrays] if need_pssm else None
        pooled_sum = np.zeros((N, D), dtype=np.float32) if need_pooled else None
        pooled_cnt = np.zeros(N, dtype=np.float32) if need_pooled else None

        chunks = []
        step = max_win - win_overlap
        for idx, arr in enumerate(aa_arrays):
            L = len(arr)
            if L == 0: continue
            if L <= max_win:
                chunks.append((idx, 0, L, 0, L))
            else:
                pos = 0
                while pos < L:
                    end = min(L, pos + max_win)
                    kl = 0 if pos == 0 else (win_overlap // 2)
                    kr = (end - pos) if end == L else (end - pos - win_overlap // 2)
                    chunks.append((idx, pos, end, kl, kr))
                    if end == L: break
                    pos += step

        if not chunks:
            return s3di_top1, s3di_top2, conf_list, pssm_list, (pooled_sum if need_pooled else None)

        order = sorted(range(len(chunks)), key=lambda i: chunks[i][2] - chunks[i][1])
        max_tok = 48000 if self.device == "cuda" else 12000
        batches, cur, ml = [], [], 0
        for ci in order:
            l = (chunks[ci][2] - chunks[ci][1]) + 2
            if cur and (max(ml, l) * (len(cur) + 1) > max_tok or len(cur) >= 256):
                batches.append(cur); cur = [ci]; ml = l
            else:
                cur.append(ci); ml = max(ml, l)
        if cur: batches.append(cur)

        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else torch.no_grad()

        for b_cis in batches:
            B = len(b_cis)
            Lmax = max(chunks[ci][2] - chunks[ci][1] for ci in b_cis)
            ids_b = torch.full((B, Lmax + 2), self.pad_id, dtype=torch.long)
            am_b = torch.zeros((B, Lmax + 2), dtype=torch.long)
            valid_aa_b = torch.zeros((B, Lmax), dtype=torch.float32) if need_pooled else None
            for bi, ci in enumerate(b_cis):
                idx, st, en, kl, kr = chunks[ci]
                L = en - st
                sub = aa_arrays[idx][st:en]
                ids_b[bi, 0] = self.cls_id
                ids_b[bi, 1:1 + L] = torch.from_numpy(self.aa_map[np.minimum(sub, 21)])
                ids_b[bi, 1 + L] = self.eos_id
                am_b[bi, :L + 2] = 1
                if need_pooled:
                    m_sub = (sub < 20).astype(np.float32)
                    m_sub[:kl] = 0.0; m_sub[kr:] = 0.0
                    valid_aa_b[bi, :L] = torch.from_numpy(m_sub)

            ids_b = ids_b.to(self.device, non_blocking=True)
            am_b = am_b.to(self.device, non_blocking=True)
            with amp_ctx:
                ps_b, l3_b, h_b = self.model(ids_b, am_b)

            lp3 = F.log_softmax(l3_b.float(), dim=-1)
            p3 = lp3.exp()
            ent = -(p3 * lp3).sum(dim=-1)
            cf = torch.clamp(1.0 - ent / LN20, 0.0, 1.0)
            _, top2_idx = torch.topk(p3, k=2, dim=-1)

            t1_np = top2_idx[:, :, 0].to(torch.uint8).cpu().numpy()
            t2_np = top2_idx[:, :, 1].to(torch.uint8).cpu().numpy()
            cf_np = cf.cpu().numpy()
            ps_np = ps_b.float().cpu().numpy() if need_pssm else None
            if need_pooled:
                vm = valid_aa_b.to(self.device, non_blocking=True)
                p_sum_b = (h_b.float() * vm.unsqueeze(-1)).sum(dim=1).cpu().numpy()
                p_cnt_b = vm.sum(dim=1).cpu().numpy()

            for bi, ci in enumerate(b_cis):
                idx, st, en, kl, kr = chunks[ci]
                dst_s, dst_e = st + kl, st + kr
                s3di_top1[idx][dst_s:dst_e] = t1_np[bi, kl:kr]
                s3di_top2[idx][dst_s:dst_e] = t2_np[bi, kl:kr]
                conf_list[idx][dst_s:dst_e] = cf_np[bi, kl:kr]
                if need_pssm:
                    pssm_list[idx][dst_s:dst_e] = ps_np[bi, kl:kr]
                if need_pooled:
                    pooled_sum[idx] += p_sum_b[bi]
                    pooled_cnt[idx] += p_cnt_b[bi]

        pooled_out = None
        if need_pooled:
            pooled_out = pooled_sum / np.maximum(pooled_cnt[:, None], 1.0)
            nrm = np.linalg.norm(pooled_out, axis=-1, keepdims=True)
            pooled_out = (pooled_out / np.maximum(nrm, 1e-6)).astype(np.float32)
        return s3di_top1, s3di_top2, conf_list, pssm_list, pooled_out
