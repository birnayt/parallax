#!/usr/bin/env python3
"""Build `codebooks.npz` (RVQ-4x16 Bayes-posterior evolutionary PSSM residual codebook)
and `alp_dual.json` (dual-channel ALP Gumbel calibration) for a trained PARALLAX model directory.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from parallax.engine import ParallaxModels, index, calibrate_alp, read_sequences
from parallax.esm3di import FastESM3DiRunner
from parallax.quantize import RVQ4x16
from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS, protein_to_aa_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--protein-fasta", type=Path, required=True, help="Reference proteins for RVQ fit & ALP calibration")
    ap.add_argument("--work-dir", type=Path, default=Path("./cal_work"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    runner = FastESM3DiRunner(args.model_dir, device=args.device)
    recs = read_sequences(args.protein_fasta)[:5000]
    aa_list = [protein_to_aa_idx(s) for _, s in recs]
    _, _, _, pssm_list, _ = runner.encode_aa_list(aa_list, need_pssm=True, need_pooled=False)

    aa_bg = AA_BG_PROBS.copy()
    aa_bg_log = np.log(aa_bg).astype(np.float32)
    b62_logits = BLOSUM62_NATS + aa_bg_log[None, :]
    b62_probs = np.exp(b62_logits - b62_logits.max(axis=1, keepdims=True))
    b62_probs /= b62_probs.sum(axis=1, keepdims=True)

    res_samples = []
    for aa_arr, ps_arr in zip(aa_list, pssm_list):
        m = aa_arr < 20
        if not np.any(m): continue
        ta = aa_arr[m]; ps = ps_arr[m]
        p_evo = np.exp(ps + aa_bg_log[None, :] - np.max(ps + aa_bg_log[None, :], axis=-1, keepdims=True))
        p_evo /= p_evo.sum(axis=-1, keepdims=True)
        p_post = 0.5 * b62_probs[ta] + 0.5 * p_evo
        delta_m = (np.log(np.maximum(p_post, 1e-5)) - aa_bg_log[None, :]) - BLOSUM62_NATS[ta]
        res_samples.append(delta_m[::2])

    X_res = np.concatenate(res_samples, axis=0)
    rvq = RVQ4x16().fit(X_res, seed=42)
    np.savez(
        args.model_dir / "codebooks.npz",
        rvq_cb=rvq.codebooks.astype(np.float32),
        aa_bg=aa_bg.astype(np.float32),
        b62_probs=b62_probs.astype(np.float32),
    )

    models = ParallaxModels(args.model_dir, device=args.device)
    idx = index(args.protein_fasta, args.work_dir / "cal_idx", models=models)
    cal_evo, cal_jnt = calibrate_alp(models, idx, args.protein_fasta)
    (args.model_dir / "alp_dual.json").write_text(json.dumps({"evo": cal_evo.to_dict(), "joint": cal_jnt.to_dict()}, indent=2))
    print(f"Saved codebooks.npz & alp_dual.json to {args.model_dir}: evo={cal_evo.to_dict()}, joint={cal_jnt.to_dict()}")


if __name__ == "__main__":
    main()
