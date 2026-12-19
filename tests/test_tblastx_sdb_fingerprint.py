"""Regression tests for tblastx subject_db cache fingerprinting."""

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


def _make_offline_models(tmp_path: Path, seed: int = 41) -> ParallaxModels:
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


def test_tblastx_subject_db_invalidates_when_subject_content_changes(tmp_path):
    """Reusing subject_db with a different subject FASTA that has the same header and
    frame count must rebuild the index instead of returning phantom hits from the stale cache."""
    models = _make_offline_models(tmp_path)
    rng = np.random.default_rng(808)
    aa = np.array(list(AA_ALPHABET[:20]))
    prot_a = "".join(rng.choice(aa, size=120))
    prot_b = "".join(rng.choice(aa, size=120))
    dna_a = _back_translate(prot_a, rng)
    dna_b = _back_translate(prot_b, rng)

    q_fna = tmp_path / "query.fna"
    q_fna.write_text(f">q1\n{dna_a}\n")
    s_fna = tmp_path / "subject.fna"
    s_fna.write_text(f">chr1\n{dna_a}\n")
    sdb = tmp_path / "sdb_cache"

    # Run 1: populates subject_db with dna_a -> strong match
    hits_a = parallax.tblastx(q_fna, s_fna, models=models, evalue=1e-3, subject_db=sdb, quiet=True)
    assert len(hits_a) >= 1

    # Verify cache metadata includes fingerprint and model_sha256, and reuse works when unchanged
    meta = json.loads((sdb / "tblastx_meta.json").read_text())
    assert meta.get("model_sha256") == models.model_sha256
    assert isinstance(meta.get("fingerprint"), str) and len(meta["fingerprint"]) > 0
    hits_a_reused = parallax.tblastx(q_fna, s_fna, models=models, evalue=1e-3, subject_db=sdb, quiet=True)
    assert hits_a_reused == hits_a

    # Run 2: overwrite subject.fna with unrelated dna_b (same >chr1 header, same length, same 6 frames!)
    s_fna.write_text(f">chr1\n{dna_b}\n")
    hits_b_cached = parallax.tblastx(q_fna, s_fna, models=models, evalue=1e-3, subject_db=sdb, quiet=True)
    hits_b_fresh = parallax.tblastx(q_fna, s_fna, models=models, evalue=1e-3, subject_db=None, quiet=True)
    assert hits_b_fresh == []
    assert hits_b_cached == [], f"Stale tblastx subject_db cache leaked phantom hits: {hits_b_cached}"

    # Run 3: legacy, non-dict JSON, and corrupt non-UTF8 metadata all trigger safe atomic rebuild
    for bad_payload in (
        json.dumps({"genetic_code": 1, "n_frames": 6}).encode("utf-8"),
        b"[1, 2, 3]",
        b"\xff\xfeinvalid-utf8",
    ):
        (sdb / "tblastx_meta.json").write_bytes(bad_payload)
        s_fna.write_text(f">chr1\n{dna_a}\n")
        hits_rebuilt = parallax.tblastx(q_fna, s_fna, models=models, evalue=1e-3, subject_db=sdb, quiet=True)
        assert len(hits_rebuilt) >= 1
        assert "fingerprint" in json.loads((sdb / "tblastx_meta.json").read_text())
