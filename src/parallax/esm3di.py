"""Lightweight distilled ESM2-35M backbone with structural 3Di and evolutionary PSSM heads.
Uses direct integer token indexing (zero tokenizer overhead), supports both transformers 4.x and 5.x,
pools contextual embeddings on-device (O(1) host memory per sequence), and accelerates CPU-only
encoding via length-balanced multi-worker thread sharding with deterministic FP32 parity.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, EsmConfig
from .tables import EXP_MAT3DI_NATS, PROF_3DI_SCALE

LN20 = math.log(20.0)

_DEFAULT_ESM2_35M_CFG = {
    "vocab_size": 33,
    "hidden_size": 480,
    "num_hidden_layers": 12,
    "num_attention_heads": 20,
    "intermediate_size": 1920,
    "position_embedding_type": "rotary",
    "pad_token_id": 1,
    "mask_token_id": 32,
    "token_dropout": True,
    "layer_norm_eps": 1e-05,
}


class ParallaxESM3Di(nn.Module):
    def __init__(
        self,
        repo_name: str,
        cache_dir: str | None = None,
        esm_config_dict: dict | None = None,
        from_pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.repo_name = repo_name
        if from_pretrained_backbone:
            self.backbone = AutoModel.from_pretrained(repo_name, cache_dir=cache_dir, add_pooling_layer=False)
        else:
            if esm_config_dict is not None:
                bcfg = EsmConfig(**esm_config_dict)
            elif "esm2_t12_35M" in repo_name:
                bcfg = EsmConfig(**_DEFAULT_ESM2_35M_CFG)
            else:
                bcfg = AutoConfig.from_pretrained(repo_name, cache_dir=cache_dir)
            self.backbone = AutoModel.from_config(bcfg, add_pooling_layer=False)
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

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, need_pssm: bool = True):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h_res = h[:, 1:-1, :]
        # Right-padded layout is [<cls>, L residues, <eos>, <pad>...]; shifting attention_mask
        # by 2 gives 1 on the L real residues and 0 on <eos>/<pad> so Conv1d zero-pads C-termini.
        x = h_res.transpose(1, 2)
        if attention_mask is not None:
            res_mask = attention_mask[:, 2:].to(device=h_res.device, dtype=h_res.dtype).unsqueeze(1)
            x = x * res_mask
            n_layers = len(self.head_3di)
            for idx, mod in enumerate(self.head_3di):
                x = mod(x)
                if idx + 1 < n_layers:
                    x = x * res_mask
        else:
            x = self.head_3di(x)
        l3 = x.transpose(1, 2)
        pssm = self.head_pssm(h_res) if need_pssm else None
        return pssm, l3, h_res


class FastESM3DiRunner:
    def __init__(self, model_dir: str | Path, device: str = "auto", cache_dir: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self._is_cuda = str(self.device).startswith("cuda")
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.cfg = cfg
        self.aa_map = np.array(cfg["aa_map"], dtype=np.int64)
        self.cls_id = int(cfg["cls_id"])
        self.eos_id = int(cfg["eos_id"])
        self.pad_id = int(cfg["pad_id"])
        self.mask_id = int(cfg["mask_id"])

        hf_cache = cache_dir or os.environ.get("PARALLAX_HF_CACHE")
        esm_cfg_p = self.model_dir / "esm_config.json"
        esm_cfg_d = json.loads(esm_cfg_p.read_text()) if esm_cfg_p.exists() else cfg.get("esm_config")
        self.model = ParallaxESM3Di(cfg["repo_name"], cache_dir=hf_cache, esm_config_dict=esm_cfg_d, from_pretrained_backbone=False)
        sd = torch.load(self.model_dir / "esm3di.pt", map_location="cpu", weights_only=True)
        sd_clean = {k: v for k, v in sd.items() if not k.endswith("rotary_embeddings.inv_freq")}
        missing, unexpected = self.model.load_state_dict(sd_clean, strict=False)
        bad_missing = [k for k in missing if not k.endswith("rotary_embeddings.inv_freq")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch loading esm3di.pt: missing={bad_missing}, unexpected={unexpected}")
        self.model.to(self.device).eval()
        self.hidden_size = self.model.hidden_size

    @torch.no_grad()
    def _run_window_batches(self, batches, need_pssm: bool, need_pooled: bool, max_win: int, win_overlap: int, sub_spans=None, exp_m3di_t=None, need_top2_conf: bool = True):
        """Run a list of length-bucketed batches; pools hidden states ON-DEVICE to avoid copying L*d tensors."""
        results = []
        dev_type = "cuda" if self._is_cuda else "cpu"
        for b in batches:
            B = len(b)
            Lmax = max(len(x[3]) for x in b)
            ids_t = torch.full((B, Lmax + 2), self.pad_id, dtype=torch.long)
            am_t = torch.zeros((B, Lmax + 2), dtype=torch.long)
            pool_mask = torch.zeros((B, Lmax), dtype=torch.float32) if need_pooled else None
            for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                L = len(sub)
                ids_t[bi, 0] = self.cls_id
                ids_t[bi, 1 : 1 + L] = torch.from_numpy(self.aa_map[np.minimum(sub, 21)])
                ids_t[bi, 1 + L] = self.eos_id
                am_t[bi, : L + 2] = 1
                if need_pooled:
                    l_cut = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                    r_cut = L if (L_full <= max_win or en == L_full) else (L - win_overlap // 2)
                    ok = (sub[l_cut:r_cut] < 20).astype(np.float32)
                    if ok.sum() > 0:
                        pool_mask[bi, l_cut:r_cut] = torch.from_numpy(ok)
                    else:
                        pool_mask[bi, l_cut:r_cut] = 1.0
            ids_t = ids_t.to(self.device, non_blocking=True)
            am_t = am_t.to(self.device, non_blocking=True)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=self._is_cuda):
                ps_b, l3_b, h_b = self.model(ids_t, am_t, need_pssm=need_pssm)
            l3_f = l3_b.float()
            if need_top2_conf:
                p3 = F.softmax(l3_f, dim=-1)
                ent = -(p3 * torch.log(p3.clamp_min(1e-9))).sum(dim=-1)
                cf = (1.0 - ent / LN20).clamp(0.0, 1.0)
                top2_idx = torch.topk(l3_f, k=2, dim=-1).indices
                t1_np = top2_idx[:, :, 0].cpu().numpy().astype(np.uint8)
                t2_np = top2_idx[:, :, 1].cpu().numpy().astype(np.uint8)
                cf_np = cf.cpu().numpy().astype(np.float32)
            else:
                p3 = F.softmax(l3_f, dim=-1) if exp_m3di_t is not None else None
                t1_np = torch.topk(l3_f, k=2, dim=-1).indices[:, :, 0].to(torch.uint8).cpu().numpy()
                t2_np = None
                cf_np = None
            prof_np = (
                torch.round(torch.log((p3 @ exp_m3di_t).clamp_min(1e-6)) * PROF_3DI_SCALE)
                .clamp(-127.0, 127.0)
                .to(torch.int8)
                .cpu()
                .numpy()
                if exp_m3di_t is not None else None
            )
            ps_np = ps_b.float().cpu().numpy().astype(np.float32) if need_pssm else None
            if need_pooled:
                pm_d = pool_mask.to(self.device, non_blocking=True)
                p_sum_np = (h_b.float() * pm_d.unsqueeze(-1)).sum(dim=1).cpu().numpy().astype(np.float32)
                p_cnt_np = pm_d.sum(dim=1).cpu().numpy().astype(np.float32)
            else:
                p_sum_np = None; p_cnt_np = None
            sub_out = None
            if sub_spans is not None:
                sub_out = []
                h_f = h_b.float()
                for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                    L = en - st
                    l_cut = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                    r_cut = L if (L_full <= max_win or en == L_full) else (L - win_overlap // 2)
                    g0, g1 = st + l_cut, st + r_cut
                    for out_slot, sp_s, sp_e in sub_spans[seq_i]:
                        ov0 = max(g0, sp_s); ov1 = min(g1, sp_e)
                        if ov1 > ov0:
                            s0, s1 = ov0 - st, ov1 - st
                            ok = (sub[s0:s1] < 20).astype(np.float32)
                            ok_sum = float(ok.sum())
                            if ok_sum > 0.0:
                                m_t = torch.from_numpy(ok).to(self.device).unsqueeze(-1)
                                vec = (h_f[bi, s0:s1] * m_t).sum(dim=0).cpu().numpy().astype(np.float32)
                                sub_out.append((out_slot, ok_sum, vec))
                            else:
                                vec = h_f[bi, s0:s1].sum(dim=0).cpu().numpy().astype(np.float32)
                                sub_out.append((out_slot, float(s1 - s0), vec))
            for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                L = en - st
                results.append((
                    seq_i, st, en, L_full,
                    t1_np[bi, :L], (t2_np[bi, :L] if t2_np is not None else None), (cf_np[bi, :L] if cf_np is not None else None),
                    ps_np[bi, :L] if need_pssm else None,
                    p_sum_np[bi] if need_pooled else None,
                    float(p_cnt_np[bi]) if need_pooled else 0.0,
                    sub_out if bi == 0 else None,
                    prof_np[bi, :L] if prof_np is not None else None,
                ))
        return results

    @torch.no_grad()
    def encode_aa_list(
        self,
        aa_arrays: list[np.ndarray],
        need_pssm: bool = False,
        need_pooled: bool = False,
        max_win: int = 384,
        win_overlap: int = 48,
        sub_spans: list[list[tuple[int, int, int]]] | None = None,
        n_sub_out: int = 0,
        need_3di_prof: bool = False,
        need_top2_conf: bool = True,
    ):
        N = len(aa_arrays)
        s3di_top1 = [np.zeros(len(a), dtype=np.uint8) for a in aa_arrays]
        s3di_top2 = [np.zeros(len(a), dtype=np.uint8) for a in aa_arrays] if need_top2_conf else []
        conf = [np.zeros(len(a), dtype=np.float32) for a in aa_arrays] if need_top2_conf else []
        pssm_list = [np.zeros((len(a), 20), dtype=np.float32) for a in aa_arrays] if need_pssm else None
        want_prof = bool(need_3di_prof)
        prof_list = [np.zeros((len(a), 20), dtype=np.int8) for a in aa_arrays] if want_prof else None
        exp_m3di_t = (
            torch.from_numpy(EXP_MAT3DI_NATS).to(self.device)
            if want_prof else None
        )
        pooled_sum = np.zeros((N, self.hidden_size), dtype=np.float32) if need_pooled else None
        pooled_cnt = np.zeros(N, dtype=np.float32) if need_pooled else None

        windows = []
        stride = max_win - win_overlap
        for idx, arr in enumerate(aa_arrays):
            L = len(arr)
            if L == 0: continue
            if L <= max_win:
                windows.append((idx, 0, L, arr, L))
            else:
                for st in range(0, L, stride):
                    en = min(L, st + max_win)
                    windows.append((idx, st, en, arr[st:en], L))
                    if en == L: break
        if not windows:
            p_empty = np.zeros((N, self.hidden_size), dtype=np.float32) if need_pooled else None
            if sub_spans is not None and n_sub_out > 0:
                ret_p = (p_empty, np.zeros((n_sub_out, self.hidden_size), dtype=np.float32), np.zeros(n_sub_out, dtype=bool))
            else:
                ret_p = p_empty
            if want_prof:
                return s3di_top1, s3di_top2, conf, pssm_list, ret_p, prof_list
            return s3di_top1, s3di_top2, conf, pssm_list, ret_p

        windows.sort(key=lambda x: len(x[3]))
        max_tok = 48000 if self._is_cuda else 4096
        max_bs = 256 if self._is_cuda else 16
        batches, cur, max_l = [], [], 0
        for w in windows:
            l = len(w[3]) + 2
            if cur and (max(max_l, l) * (len(cur) + 1) > max_tok or len(cur) >= max_bs):
                batches.append(cur); cur = [w]; max_l = l
            else:
                cur.append(w); max_l = max(max_l, l)
        if cur: batches.append(cur)

        n_cpus = os.cpu_count() or 1
        if (not self._is_cuda) and len(batches) >= 4 and n_cpus >= 4:
            n_workers = min(len(batches), min(16, max(2, n_cpus // 2)))
            per_w_threads = max(1, n_cpus // n_workers)
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(per_w_threads)
            shards = [batches[w::n_workers] for w in range(n_workers)]
            try:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    all_res = [
                        item
                        for sub_r in ex.map(lambda sh: self._run_window_batches(sh, need_pssm, need_pooled, max_win, win_overlap, sub_spans, exp_m3di_t, need_top2_conf=need_top2_conf), shards)
                        for item in sub_r
                    ]
            finally:
                torch.set_num_threads(prev_threads)
        else:
            all_res = self._run_window_batches(batches, need_pssm, need_pooled, max_win, win_overlap, sub_spans, exp_m3di_t, need_top2_conf=need_top2_conf)

        # Sort by (seq_i, st) before accumulating pooled_sum so multi-window float accumulation is 100% deterministic!
        if (need_pooled or sub_spans is not None) and len(all_res) > 1:
            all_res.sort(key=lambda x: (x[0], x[1]))

        sub_sum = np.zeros((n_sub_out, self.hidden_size), dtype=np.float32) if (sub_spans is not None and n_sub_out > 0) else None
        sub_cnt = np.zeros(n_sub_out, dtype=np.float32) if (sub_spans is not None and n_sub_out > 0) else None
        for seq_i, st, en, L_full, t1, t2, cf, ps, p_sum, p_cnt, s_out, prf in all_res:
            L = en - st
            if L_full <= max_win:
                s3di_top1[seq_i][:] = t1
                if need_top2_conf:
                    s3di_top2[seq_i][:] = t2; conf[seq_i][:] = cf
                if need_pssm: pssm_list[seq_i][:] = ps
                if want_prof and prf is not None: prof_list[seq_i][:] = prf
            else:
                l_cut = 0 if st == 0 else (win_overlap // 2)
                r_cut = L if en == L_full else (L - win_overlap // 2)
                s3di_top1[seq_i][st + l_cut : st + r_cut] = t1[l_cut:r_cut]
                if need_top2_conf:
                    s3di_top2[seq_i][st + l_cut : st + r_cut] = t2[l_cut:r_cut]
                    conf[seq_i][st + l_cut : st + r_cut] = cf[l_cut:r_cut]
                if need_pssm: pssm_list[seq_i][st + l_cut : st + r_cut] = ps[l_cut:r_cut]
                if want_prof and prf is not None: prof_list[seq_i][st + l_cut : st + r_cut] = prf[l_cut:r_cut]
            if need_pooled and p_sum is not None:
                pooled_sum[seq_i] += p_sum; pooled_cnt[seq_i] += p_cnt
            if s_out is not None and sub_sum is not None:
                for out_slot, cnt_v, vec_v in s_out:
                    sub_sum[out_slot] += vec_v; sub_cnt[out_slot] += cnt_v

        pooled_out = None
        if need_pooled:
            pooled_out = pooled_sum / np.maximum(pooled_cnt[:, None], 1.0)
            pooled_out /= np.maximum(np.linalg.norm(pooled_out, axis=-1, keepdims=True), 1e-6)
        if sub_spans is not None and n_sub_out > 0:
            sub_pooled = sub_sum / np.maximum(sub_cnt[:, None], 1.0)
            sub_pooled /= np.maximum(np.linalg.norm(sub_pooled, axis=-1, keepdims=True), 1e-6)
            ret_p = (pooled_out, sub_pooled, sub_cnt > 0.0)
        else:
            ret_p = pooled_out
        if want_prof:
            return s3di_top1, s3di_top2, conf, pssm_list, ret_p, prof_list
        return s3di_top1, s3di_top2, conf, pssm_list, ret_p
