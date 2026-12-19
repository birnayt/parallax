"""Regression tests for tblastn 2-strand subject count in edge_corrected_area."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import EsmConfig

import parallax
from parallax.engine import ParallaxModels, SCORING_VERSION
from parallax.esm3di import ParallaxESM3Di
from parallax.evalue import BLOSUM62_REL_ENTROPY_NATS, edge_corrected_area, pair_edge_corrected_area
from parallax.tables import AA_ALPHABET, CODON64_TO_AA


def _make_offline_models(tmp_path: Path, seed: int = 53) -> ParallaxModels:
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
    dummy_cal = {"lam0": 0.43, "K0": 0.04, "fs_pen": 4.2, "h_entropy": float(BLOSUM62_REL_ENTROPY_NATS), "lam_rev": 1.04, "K_rev": 0.04}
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


def test_edge_corrected_area_tblastn_blastx_exact_symmetry():
    """For N proteins of length L_aa and N DNA reads of length L_nt, the 2-strand translated
    subject database has 2*N strands of mean length L_nt/3, so tblastn and blastx effective
    search-space areas must be identical."""
    K0 = 0.04
    h = float(BLOSUM62_REL_ENTROPY_NATS)
    for n_seqs, l_aa, l_nt in [(1000, 150, 150), (500, 300, 600), (200, 400, 3000)]:
        a_bx = edge_corrected_area(float(l_nt), float(n_seqs * l_aa), n_seqs, K0, h, False)
        a_tn = edge_corrected_area(float(l_aa), float(n_seqs * l_nt) * (2.0 / 3.0), 2 * n_seqs, K0, h, True)
        assert math.isclose(a_tn, a_bx, rel_tol=1e-12), f"Asymmetric area: tblastn={a_tn} vs blastx={a_bx}"
        pa_bx = pair_edge_corrected_area(float(l_nt), float(l_aa), float(n_seqs * l_aa), n_seqs, K0, h, False)
        pa_tn = pair_edge_corrected_area(float(l_aa), float(l_nt) / 3.0, float(n_seqs * l_nt) * (2.0 / 3.0), 2 * n_seqs, K0, h, True)
        assert math.isclose(pa_tn, pa_bx, rel_tol=1e-12), f"Asymmetric pair area: tblastn={pa_tn} vs blastx={pa_bx}"


def test_tblastn_matches_blastx_evalue_on_balanced_short_reads(tmp_path):
    """On a balanced dataset of N equal-length proteins vs N equal-length 150-bp DNA reads,
    tblastn and blastx must produce identical E-values for the same hit (previously inflated >2x)."""
    models = _make_offline_models(tmp_path)
    rng = np.random.default_rng(909)
    aa = np.array(list(AA_ALPHABET[:20]))
    n_seqs = 200
    l_aa = 150
    l_nt = 150  # 50 AA per strand -> strong finite-length edge effect

    prots = [(f"p{i}", "".join(rng.choice(aa, size=l_aa))) for i in range(n_seqs)]
    # Plant a 50-AA exact coding read from p0[20:70] plus 199 random 150-bp reads
    reads = [("r0", _back_translate(prots[0][1][20:70], rng))]
    for i in range(1, n_seqs):
        reads.append((f"r{i}", "".join(rng.choice(list("ACGT"), size=l_nt))))

    p_faa = tmp_path / "prots.faa"
    p_faa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in prots))
    r_fna = tmp_path / "reads.fna"
    r_fna.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in reads))

    p_idx = parallax.index(p_faa, tmp_path / "p_idx", models=models, quiet=True)
    bx_lines = parallax.search(r_fna, p_idx, models=models, evalue=10.0, quiet=True)
    tn_lines = parallax.tblastn(p_faa, r_fna, models=models, query_db=p_idx, evalue=10.0, quiet=True)

    bx_hit = [ln.split("\t") for ln in bx_lines if ln.startswith("r0\tp0\t")]
    tn_hit = [ln.split("\t") for ln in tn_lines if ln.startswith("p0\tr0\t")]
    assert len(bx_hit) == 1 and len(tn_hit) == 1
    ev_bx = float(bx_hit[0][10])
    ev_tn = float(tn_hit[0][10])
    assert ev_bx > 0.0
    ratio = ev_tn / ev_bx
    assert math.isclose(ratio, 1.0, rel_tol=1e-2), (
        f"tblastn/blastx E-value asymmetry on balanced 150-bp set: ev_tn={ev_tn:.3e}, ev_bx={ev_bx:.3e}, ratio={ratio:.4f}"
    )
