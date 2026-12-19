"""Regression tests for exact E=0.0 monotonicity across nominal, Layer-2, and Layer-3 scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import EsmConfig

import parallax
from parallax.engine import ParallaxModels, SCORING_VERSION
from parallax.esm3di import ParallaxESM3Di
from parallax.evalue import score_survivors_batch_numba
from parallax.tables import AA_ALPHABET, CODON64_TO_AA


def _make_offline_models(tmp_path: Path, seed: int = 23) -> ParallaxModels:
    torch.manual_seed(seed)
    mdir = tmp_path / "offline_model"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = EsmConfig(
        vocab_size=33,
        hidden_size=60,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=120,
        max_position_embeddings=1024,
        position_embedding_type="rotary",
        pad_token_id=1,
        mask_token_id=32,
        token_dropout=False,
    )
    cfg.save_pretrained(mdir)
    m = ParallaxESM3Di(str(mdir), from_pretrained_backbone=False)
    torch.save(m.state_dict(), mdir / "esm3di.pt")
    (mdir / "config.json").write_text(json.dumps({
        "repo_name": "tiny",
        "aa_map": list(range(4, 26)),
        "cls_id": 0,
        "eos_id": 2,
        "pad_id": 1,
        "mask_id": 32,
    }))
    (mdir / "esm_config.json").write_text(cfg.to_json_string())
    np.savez(mdir / "codebooks.npz", rvq_cb=np.zeros((4, 16, 20), dtype=np.float32))
    dummy_cal = {"lam0": 1.25, "K0": 3e-5, "fs_pen": 4.2, "h_entropy": 0.30, "lam_rev": 1.04, "K_rev": 0.04}
    (mdir / "alp_dual.json").write_text(json.dumps({
        "scoring_version": SCORING_VERSION,
        "evo": dummy_cal,
        "joint": dummy_cal,
        "evo_blastp": dummy_cal,
        "joint_blastp": dummy_cal,
    }))
    return ParallaxModels(mdir, device="cpu", quiet=True)


def _back_translate(prot: str, rng: np.random.Generator) -> str:
    bases = "ACGT"
    aa2c = [[] for _ in range(20)]
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2c[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    return "".join(aa2c[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2c[AA_ALPHABET.index(ch)])))] for ch in prot)


def test_clamped_exp_evalue_matches_score_survivors_monotonicity():
    """clamped_exp_evalue must evaluate in float64 matching score_survivors_batch_numba across
    both (104, 700] (avoiding float32 exp underflow) and ex > 700 (exact 0.0), preserving
    ev_nom <= ev_l2 <= ev_final even at huge database areas."""
    from parallax.evalue import _EXP_UNDERFLOW, clamped_exp_evalue
    assert _EXP_UNDERFLOW == 700.0
    # Pass float32 exponents (matching sc_evo * inv_sq_tau in nominal path) to verify float64 parity
    ex = np.array([0.0, 10.0, 200.0, 699.9, 700.0, 700.001, 1500.0], dtype=np.float32)
    scale = np.full(len(ex), 1e18, dtype=np.float64)
    got = clamped_exp_evalue(scale, ex)

    # Exact float64 agreement with math.exp for ex <= 700 (including ex=200 where float32 exp underflows!)
    ex_f64 = ex.astype(np.float64)
    expected_le = scale[:5] * np.exp(-ex_f64[:5])
    assert np.array_equal(got[:5], expected_le)
    assert got[2] > 0.0  # ex=200 must not prematurely underflow to 0.0
    # Exact 0.0 for ex > 700 (matching score_survivors_batch_numba)
    assert got[5] == 0.0 and got[6] == 0.0

    # Cross-check against score_survivors_batch_numba
    lam0, K0 = 0.5, 0.05
    areas = np.array([1e18], dtype=np.float64)
    sc = np.array([2000.0], dtype=np.float32)  # ex = 1000 > 700
    ev_final, _, _ = score_survivors_batch_numba(
        np.array([0], np.int64), np.array([0], np.int32), np.array([0], np.int32),
        np.array([650], np.int32), np.array([0, 650], np.int64),
        sc, sc, np.array([0.0], np.float32), np.array([0.0], np.float32),
        np.array([1.0], np.float64), np.array([1.0], np.float32), np.array([1.0], np.float32),
        areas, areas, lam0, K0, 0.3, 1.0, 0.04, lam0, K0, 0.3, 1.0, 0.04, True, True,
    )
    ev_nom = clamped_exp_evalue(2.0 * K0 * areas, lam0 * sc.astype(np.float64))
    assert ev_final[0] == 0.0
    assert ev_nom[0] == 0.0 and ev_nom[0] <= ev_final[0]


def test_evalue_zero_preserves_exact_zero_hits_blastp_and_blastx(tmp_path):
    """A strong self-match reporting E=0.0 at evalue=10.0 must not be dropped at evalue=0.0."""
    models = _make_offline_models(tmp_path)
    rng = np.random.default_rng(77)
    aa = np.array(list(AA_ALPHABET[:20]))
    long_prot = "".join(rng.choice(aa, size=800))
    win_dna = _back_translate(long_prot[:350], rng)  # 1050 nt = 1 full blastx window (ex > 700 -> E=0.0)

    t_faa = tmp_path / "t.faa"
    t_faa.write_text(f">long_p\n{long_prot}\n")
    qp_faa = tmp_path / "qp.faa"
    qp_faa.write_text(f">q_long\n{long_prot}\n")
    qx_fna = tmp_path / "qx.fna"
    qx_fna.write_text(f">q_win\n{win_dna}\n")

    idx = parallax.index(t_faa, tmp_path / "idx", models=models, quiet=True)

    # blastp: E=0.0 at evalue=10.0 MUST survive evalue=0.0
    hits_p10 = parallax.blastp(qp_faa, idx, models=models, evalue=10.0, quiet=True)
    assert len(hits_p10) == 1 and float(hits_p10[0].split("\t")[10]) == 0.0
    hits_p0 = parallax.blastp(qp_faa, idx, models=models, evalue=0.0, quiet=True)
    assert hits_p0 == hits_p10, f"blastp dropped E=0.0 hit at evalue=0.0: got {hits_p0}"

    # blastx: single 1050-nt window with E=0.0 at evalue=10.0 MUST survive evalue=0.0 identically
    hits_x10 = parallax.search(qx_fna, idx, models=models, evalue=10.0, quiet=True)
    assert len(hits_x10) == 1 and float(hits_x10[0].split("\t")[10]) == 0.0
    hits_x0 = parallax.search(qx_fna, idx, models=models, evalue=0.0, quiet=True)
    assert hits_x0 == hits_x10, f"blastx dropped E=0.0 hit at evalue=0.0: got {hits_x0}"
