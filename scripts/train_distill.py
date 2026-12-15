#!/usr/bin/env python3
"""Reproducible offline zero-leakage distillation script for PARALLAX ESM2-3Di+PSSM encoders.
Distills fold-level 3Di probability distributions and multi-pass evolutionary PSSMs onto
lightweight pretrained ESM2 backbones (esm2_t6_8M_UR50D or esm2_t12_35M_UR50D).
"""

from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from parallax.esm3di import ParallaxESM3Di
from parallax.tables import AA_ALPHABET


def build_esm_aa_map(repo_name: str, cache_dir: str | None = None):
    tok = AutoTokenizer.from_pretrained(repo_name, cache_dir=cache_dir)
    aa_map = np.zeros(22, dtype=np.int64)
    for i, a in enumerate(AA_ALPHABET):
        aa_map[i] = tok.convert_tokens_to_ids(a)
    aa_map[20] = tok.mask_token_id
    aa_map[21] = tok.convert_tokens_to_ids("X")
    return aa_map, int(tok.cls_token_id), int(tok.eos_token_id), int(tok.pad_token_id), int(tok.mask_token_id)


def train(distill_dir: Path, out_dir: Path, repo_name: str = "facebook/esm2_t12_35M_UR50D", epochs: int = 5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((distill_dir / "meta.json").read_text())
    offsets = np.load(distill_dir / "offsets.npy")
    aa_flat = np.load(distill_dir / "aa_flat.npy")
    pssm_i8 = np.load(distill_dir / "esm_pssm_int8.npy")
    lp3_i8 = np.load(distill_dir / "logp_3di_int8.npy")
    aa_bg = np.load(distill_dir / "aa_bg_probs.npy")
    aa_bg_log_t = torch.tensor(np.log(aa_bg), dtype=torch.float32, device=device)

    aa_map, cls_id, eos_id, pad_id, mask_id = build_esm_aa_map(repo_name)
    model = ParallaxESM3Di(repo_name).to(device)
    rng = random.Random(42)

    def make_batches(ids, max_tok=24000, shuffle=True):
        order = sorted(ids, key=lambda i: int(offsets[i + 1] - offsets[i]) + (rng.randint(-15, 15) if shuffle else 0))
        batches, cur, ml = [], [], 0
        for i in order:
            l = int(offsets[i + 1] - offsets[i]) + 2
            if cur and (max(ml, l) * (len(cur) + 1) > max_tok or len(cur) >= 128):
                batches.append(cur); cur = [i]; ml = l
            else:
                cur.append(i); ml = max(ml, l)
        if cur: batches.append(cur)
        if shuffle: rng.shuffle(batches)
        return batches

    train_ids = list(range(meta["n_train"]))
    val_ids = list(range(meta["n_train"], meta["n_train"] + meta["n_val"]))

    def pack_batch(b_ids, augment=False):
        B = len(b_ids)
        slices = []
        for idx in b_ids:
            s, e = int(offsets[idx]), int(offsets[idx + 1]); L = e - s
            if augment and L > 50 and rng.random() < 0.25:
                cl = rng.randint(35, min(L, 120)); st = rng.randint(0, L - cl)
                slices.append((s + st, s + st + cl, rng.random() < 0.30))
            else:
                slices.append((s, e, augment and rng.random() < 0.15))
        Lmax = max(e - s for s, e, _ in slices)
        ids_t = torch.full((B, Lmax + 2), pad_id, dtype=torch.long)
        am_t = torch.zeros((B, Lmax + 2), dtype=torch.long)
        rmask = torch.zeros((B, Lmax), dtype=torch.bool)
        pssm_t = torch.zeros((B, Lmax, 20), dtype=torch.float32)
        lp3_t = torch.zeros((B, Lmax, 20), dtype=torch.float32)
        for b, (s, e, add_stop) in enumerate(slices):
            L = e - s
            toks = aa_map[aa_flat[s:e]].copy()
            if add_stop and L > 20:
                for _ in range(rng.randint(1, 2)):
                    toks[rng.randint(5, L - 6)] = mask_id
            ids_t[b, 0] = cls_id; ids_t[b, 1:1 + L] = torch.from_numpy(toks); ids_t[b, 1 + L] = eos_id
            am_t[b, :L + 2] = 1; rmask[b, :L] = True
            pssm_t[b, :L] = torch.from_numpy(pssm_i8[s:e].astype(np.float32) * 0.1)
            lp3_t[b, :L] = torch.from_numpy(lp3_i8[s:e].astype(np.float32) * 0.1)
        return ids_t.to(device), am_t.to(device), rmask.to(device), pssm_t.to(device), lp3_t.to(device)

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 2e-4},
        {"params": list(model.head_3di.parameters()) + list(model.head_pssm.parameters()), "lr": 2e-3},
    ], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(make_batches(train_ids, shuffle=False)), eta_min=1e-5)

    for ep in range(1, epochs + 1):
        model.train()
        for b_ids in make_batches(train_ids, shuffle=True):
            ids_t, am_t, rmask, pssm_t, lp3_t = pack_batch(b_ids, augment=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                ps_p, l3_p, _ = model(ids_t, am_t)
                p3_tgt = lp3_t[rmask].exp(); p3_tgt = p3_tgt / p3_tgt.sum(-1, keepdim=True).clamp_min(1e-8)
                l_3di = 1.5 * F.kl_div(F.log_softmax(l3_p[rmask].float(), dim=-1), p3_tgt, reduction="batchmean") + 0.5 * F.cross_entropy(l3_p[rmask].float(), lp3_t[rmask].argmax(-1))
                p_evo_tgt = F.softmax(pssm_t[rmask] + aa_bg_log_t, dim=-1)
                l_ps = 0.6 * F.smooth_l1_loss(ps_p[rmask].float(), pssm_t[rmask], beta=0.5) + 0.6 * F.kl_div(F.log_softmax(ps_p[rmask].float() + aa_bg_log_t, dim=-1), p_evo_tgt, reduction="batchmean")
                loss = l_3di + l_ps
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

    torch.save(model.state_dict(), out_dir / "esm3di.pt")
    (out_dir / "config.json").write_text(json.dumps({
        "repo_name": repo_name, "aa_map": aa_map.tolist(),
        "cls_id": cls_id, "eos_id": eos_id, "pad_id": pad_id, "mask_id": mask_id,
    }, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repo", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    train(args.distill_dir, args.out_dir, args.repo, args.epochs)
