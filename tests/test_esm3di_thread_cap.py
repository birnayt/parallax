"""Regression tests for honoring OMP_NUM_THREADS in FastESM3DiRunner CPU sharding."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import EsmConfig

import parallax.esm3di as esm3di_mod
from parallax.esm3di import FastESM3DiRunner, ParallaxESM3Di


def _make_offline_runner(tmp_path: Path) -> FastESM3DiRunner:
    torch.manual_seed(61)
    mdir = tmp_path / "offline_model"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = EsmConfig(
        vocab_size=33,
        hidden_size=60,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=120,
        max_position_embeddings=256,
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
    return FastESM3DiRunner(mdir, device="cpu")


def test_esm3di_runner_caps_cpu_sharding_by_omp_num_threads(tmp_path):
    """FastESM3DiRunner.encode_aa_list must respect OMP_NUM_THREADS when sizing its CPU
    ThreadPoolExecutor while preserving default multi-worker sharding when unset."""
    runner = _make_offline_runner(tmp_path)
    aa_list = [np.full(20, i % 20, dtype=np.uint8) for i in range(64)]  # 4 batches on CPU

    spawned_workers: list[int] = []
    real_tpe = esm3di_mod.ThreadPoolExecutor

    def spy_tpe(*args, **kwargs):
        mw = kwargs.get("max_workers", args[0] if args else None)
        spawned_workers.append(int(mw))
        return real_tpe(*args, **kwargs)

    # 1. OMP_NUM_THREADS=1 on a simulated 16-core host -> no thread-pool sharding
    with patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}, clear=False), \
         patch.object(os, "cpu_count", return_value=16), \
         patch.object(esm3di_mod, "ThreadPoolExecutor", side_effect=spy_tpe):
        runner.encode_aa_list(aa_list)
    assert spawned_workers == [], f"Expected no sharding under OMP_NUM_THREADS=1, got {spawned_workers}"

    # 2. OMP_NUM_THREADS=4 on a simulated 16-core host -> capped to 2 workers (not 4)
    spawned_workers.clear()
    with patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}, clear=False), \
         patch.object(os, "cpu_count", return_value=16), \
         patch.object(esm3di_mod, "ThreadPoolExecutor", side_effect=spy_tpe):
        runner.encode_aa_list(aa_list)
    assert spawned_workers == [2], f"Expected n_workers=2 under OMP_NUM_THREADS=4, got {spawned_workers}"

    # 3. Unset OMP_NUM_THREADS on a simulated 16-core host -> full default sharding (4 batches -> 4 workers)
    spawned_workers.clear()
    clean_env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    with patch.dict(os.environ, clean_env, clear=True), \
         patch.object(os, "cpu_count", return_value=16), \
         patch.object(esm3di_mod, "ThreadPoolExecutor", side_effect=spy_tpe):
        runner.encode_aa_list(aa_list)
    assert spawned_workers == [4], f"Expected default 4 workers when OMP_NUM_THREADS unset, got {spawned_workers}"
