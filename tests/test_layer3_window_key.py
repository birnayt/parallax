"""Regression tests for Layer-3 reverse-target canonical window key (including window length)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import EsmConfig

import parallax
from parallax.engine import ParallaxModels, SCORING_VERSION
from parallax.esm3di import ParallaxESM3Di
from parallax.tables import AA_ALPHABET, CODON64_TO_AA


def _make_offline_models(tmp_path: Path, seed: int = 31) -> ParallaxModels:
    torch.manual_seed(seed)
    mdir = tmp_path / "offline_model"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = EsmConfig(
        vocab_size=33,
        hidden_size=60,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=120,
        max_position_embeddings=512,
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
    dummy_cal = {"lam0": 0.43, "K0": 3e-5, "fs_pen": 4.2, "h_entropy": 0.30, "lam_rev": 1.04, "K_rev": 0.04}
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


def _revcomp(dna: str) -> str:
    return dna.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def test_layer3_trailing_reverse_window_does_not_collide_with_longer_forward_window(tmp_path):
    """On a 1,200-nt contig (s_len=1198), forward W0 (po=0, pl=1050) and trailing reverse W1
    (po=525, pl=673, opp_po=0) share canon_win_off=0 despite different lengths.
    A reversed copy of target T placed strictly outside W1 (at forward [700..1050]) must NOT
    leak into W1's Layer-3 reverse-target null score or degrade the real reverse-strand hit in W1."""
    models = _make_offline_models(tmp_path)
    rng = np.random.default_rng(404)
    aa = np.array(list(AA_ALPHABET[:20]))
    target_prot = "".join(rng.choice(aa, size=180))
    t_faa = tmp_path / "target.faa"
    t_faa.write_text(f">tgt\n{target_prot}\n")
    idx = parallax.index(t_faa, tmp_path / "idx", models=models, quiet=True)

    # First 540 nt: true match to target_prot on REVERSE strand (lives inside reverse W1: fwd [0..673])
    # Next 150 nt [540..690]: random spacer
    # Next 180 nt [690..870]: forward match to target_prot[:60] so forward W0 (0..1050) also survives Layer-2
    # Next 180 nt [870..1050]: either random (control) OR reversed target_prot[::-1][:60] (adversarial rev-null inside W0 only)
    # Final 150 nt [1050..1200]: random tail (total = 1200 nt)
    rev_true_gene = _revcomp(_back_translate(target_prot, rng))  # 540 nt
    spacer_mid = "".join(rng.choice(list("ACGT"), size=150))
    fwd_partial = _back_translate(target_prot[:60], rng)  # 180 nt
    rev_target_frag = _back_translate(target_prot[::-1][:60], rng)  # 180 nt (matches rev(T) in W0 only!)
    ctrl_frag = "".join(rng.choice(list("ACGT"), size=180))
    tail = "".join(rng.choice(list("ACGT"), size=150))

    contig_ctrl = rev_true_gene + spacer_mid + fwd_partial + ctrl_frag + tail
    contig_adv = rev_true_gene + spacer_mid + fwd_partial + rev_target_frag + tail
    assert len(contig_ctrl) == 1200 and len(contig_adv) == 1200

    q_ctrl = tmp_path / "q_ctrl.fna"
    q_ctrl.write_text(f">q\n{contig_ctrl}\n")
    q_adv = tmp_path / "q_adv.fna"
    q_adv.write_text(f">q\n{contig_adv}\n")

    # Compare the reverse-strand hit covering [1..540] (qstart > qend)
    hits_ctrl = parallax.search(q_ctrl, idx, models=models, evalue=10.0, max_hsps=4, quiet=True)
    hits_adv = parallax.search(q_adv, idx, models=models, evalue=10.0, max_hsps=4, quiet=True)

    rev_ctrl = [c.split("\t") for c in hits_ctrl if int(c.split("\t")[6]) > int(c.split("\t")[7])]
    rev_adv = [c.split("\t") for c in hits_adv if int(c.split("\t")[6]) > int(c.split("\t")[7])]
    assert len(rev_ctrl) >= 1 and len(rev_adv) >= 1
    bits_ctrl = float(rev_ctrl[0][11])
    bits_adv = float(rev_adv[0][11])
    # Without window length in the Layer-3 key, forward W0's ~180-nt rev(T) match collapses
    # onto reverse W1 (pl=673) and drops bits_adv by >40 bits.
    assert abs(bits_adv - bits_ctrl) < 1e-3, (
        f"Trailing reverse window bitscore leaked from longer forward W0: ctrl={bits_ctrl}, adv={bits_adv}"
    )


def test_layer3_same_window_opposite_strand_null_still_pooled(tmp_path):
    """Symmetric opposite check: a decoy reversed protein inside a single window is STILL
    caught by Layer-3 across both strands of that exact window."""
    models = _make_offline_models(tmp_path)
    rng = np.random.default_rng(505)
    aa = np.array(list(AA_ALPHABET[:20]))
    target_prot = "".join(rng.choice(aa, size=180))
    t_faa = tmp_path / "target2.faa"
    t_faa.write_text(f">tgt\n{target_prot}\n")
    idx = parallax.index(t_faa, tmp_path / "idx2", models=models, quiet=True)

    # Pure reversed protein on reverse strand (540 nt) + 660 nt random = 1200 nt
    decoy_contig = _revcomp(_back_translate(target_prot[::-1], rng)) + "".join(rng.choice(list("ACGT"), size=660))
    q_dec = tmp_path / "q_dec.fna"
    q_dec.write_text(f">dec\n{decoy_contig}\n")
    hits = parallax.search(q_dec, idx, models=models, evalue=1e-3, quiet=True)
    assert hits == [], f"Decoy reversed protein unexpectedly passed E<=1e-3: {hits}"
