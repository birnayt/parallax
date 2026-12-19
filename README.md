# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.10.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.10.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers) three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It writes standard 12-column BLAST tabular (`outfmt 6`) or extended output from a single unified configuration.

PARALLAX pairs block-sharded memory-mapped indexing (5 B/res hot store, zero persistent seed tables) with transient parallel C++ seeding and Bayesian soft-3Di structural alignment.

It adds native frameshift and stop-codon dynamic programming with cross-window chaining, 18 NCBI genetic codes, dedicated `blastx` and stride-1 `blastp` E-value calibration, and continuous compositional adjustment.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX v0.1.0 — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## Benchmarks at a Glance

![PARALLAX v0.10.0 Master Benchmarks](figures/fig_master_benchmarks_v010.png)

PARALLAX v0.10.0 ran on 1× NVIDIA H100 80GB GPU + 32 CPU threads (AMD EPYC Zen 3, AVX2) using its single unified default.

**DIAMOND 2.2.9**, **MMseqs2 15-6f452**, and **NCBI BLAST+ 2.17.0** ran on 32 CPU threads; **Foldseek-ProstT5** (`blastp` only) ran on 1× H100 GPU and 32 CPU threads. Every value comes from the [benchmark results JSON](benchmarks/scorecard.json).

| Benchmark | DIAMOND `--ultra` (32 CPU threads) | DIAMOND `--ultra -F 15` (32 CPU threads) | MMseqs2 `-s 7.5` (32 CPU threads) | NCBI `blastx` (32 CPU threads) | **PARALLAX v0.10.0** (1× H100 GPU + 32 CPU threads) |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.736 / 0.517 / 0.0424** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (1.54 s) | — | **0.761 / 0.543 / 0.0511 (1.82 s, 548.5 q/s)** *(Foldseek-ProstT5: 0.856 / 0.672 / 0.091, 30/3 decoys, ~11 s on 1× H100 GPU; 458 s on 32 CPU threads)* |
| **Short Reads 150 bp Top-1 SF (Dev / Blind-1)** | 0.569 / 0.577 | 0.575 / 0.580 | 0.549 / 0.597 | 0.581 / 0.620 | **0.646 / 0.695** (F1@1e-3 **0.626 / 0.658** at **100.0% precision**) |
| **Long Frameshifts 2% indel (Dev / Blind-1): Non-Self SF · Cov** | 0.385 / 0.420 · 0.657 / 0.651 | 0.593 / 0.602 · 0.994 / 0.993 | 0.398 / 0.408 · 0.881 / 0.875 | 0.430 / 0.455 · 0.833 / 0.846 | **0.660 / 0.662** · **0.997 / 0.997** (**0.00% FP**) |
| **Viral Fossils (Dev / Blind-2 Chr III): AUPRC · FP/Mb · Cov** | 0.943 / 0.760 · 0.00 · 0.591 / 0.550 | 1.000 / 0.880 · 0.00 · 0.968 / 0.818 | 0.844 / 0.799 · 0.00 · 0.601 / 0.599 | 0.973 / 0.880 · 0.00 · 0.622 / 0.607 | **1.0000 / 0.9555 · 0.000 · 0.985 / 0.861** |
| **5,000-Query Adversarial Null (E ≤ 1e-1 / 1e-3 / 1e-5)** | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | 1.46% / 0.00% / 0.00% *(nom. 9.52%)* |
| **571k Swiss-Prot (570,865 targets, 10,000q) Speed · Index Disk** | 203.6 q/s · — | 124.0 q/s · — | 232.9 q/s · — | 21.4 q/s *(500q)* · — | **222.6 q/s (3.0× v0.9.0) · 1.085 GB** |
| **Real Genes: Blind-3 *S. pombe* / Blind-4 Viral (Disc@1e-5 · Qcov)** | 0.608 · 0.727 / 0.802 · 0.825 | 0.630 · 0.762 / 0.806 · 0.835 | 0.600 · 0.750 / 0.806 · 0.828 | — / — | 0.613 · **0.776** / 0.802 · **0.843** (#1 coverage on both) |

---

## What's New in v0.10.0

- **3.0× Faster End-to-End on Swiss-Prot:** Throughput rises from 73.8 to 222.6 q/s (135.5 → 44.9 s on 1× H100 GPU + 32 CPU threads). Gains span E-value + CUDA traceback (60.6 → 6.8 s, 8.9×), prefilter (40.0 → 15.2 s, 2.6×), and DP (21.8 → 9.2 s, 2.4×), with identical kernel parity vs C++ up to 35,213-AA titin (0/48 traceback diffs).
- **Homolog-Free E-Value Calibration:** Fits evolutionary parameters on reversed queries and joint parameters on a disjoint, freshly encoded reversed-target split using untrimmed Gumbel Q50/Q90 statistics and debiased Bartlett autocorrelation. Reversed Swiss-Prot E ≤ 0.1 ratios move from 0.02–0.11× to 0.51× / 0.55× / 0.58× (150 / 500 / 1,000 bp) and 0.68× (`blastp`).
- **Pinsker-Scaled Hard-3Di Prefilter:** Weights hard-argmax prefilter residues by 0.58 × sqrt(q_conf) while keeping constant 0.58 in Bayesian soft-3Di DP, recovering frameshifted candidates evicted in v0.9.0 with negligible overhead.
- **Dual-Channel Gaps & Per-Target Area:** Pairs joint penalties 2.4 / 0.35 / 2.4 with evolutionary 3.8 / 0.55 / 3.8 and per-target Bonferroni edge-corrected search areas (also used in `tblastn`/`tblastx`). Dev 0.5% / 2.0% / 5.0% indel non-self SF reaches 0.752 / 0.660 / 0.442, and Blind-1 2.0% reaches 0.662 (all 0.00% FP).
- **Stronger Intact-Protein Retrieval:** Enables the existing PQ-60 dense prefilter by default in `blastp` (keeping `blastx` sparse-only). Blind-1 `blastp` SF rises from 0.485 to 0.543 (+5.8 pp; Fold +74%) in 1.82 s on 1× H100 GPU with 2/0 decoys.
- **Zero-Rebuild Indexes & Bundled Calibration:** Existing v0.8.0/v0.9.0 `.pxdb` indexes and `esm3di.pt` weights load unchanged. Native ABI and `scoring_version` advance to 10; `alp_dual_v10.json` is bundled and auto-staged into the default cache with no re-download.

---

## Installation & Quick Start

Precompiled binary wheels on PyPI ship a portable multi-core C++ shared library (`libparallax_fast.so` on Linux x86_64/aarch64 via OpenMP; `libparallax_fast.dylib` on macOS arm64/x86_64 via C++17 `std::thread` with zero `libomp` conflict against PyTorch).

```bash
pip install parallax-align

# Optional: compile host AVX2/AVX-512 and CUDA sm_80/sm_90 kernels for maximum speed
parallax build-native --cuda-arch auto
```

Pretrained MIT-licensed weights (~125 MB, including bundled `esm_config.json` and dual `blastx`/`blastp` `alp_dual.json`) download once with SHA-256 verification and load **100% offline**.

When using the default cache (`model_dir=None`), PARALLAX auto-stages the bundled v0.10.0 `alp_dual_v10.json` without re-downloading the weights. For explicit custom `--model-dir` folders holding a v0.9.0 `alp_dual.json`, run `parallax.calibrate_alp(..., save_to_model_dir=True)`.

### Command-Line Interface

```bash
# 1. Build a block-sharded mmap protein database (.pxdb, 5 B/res + 60 B/target PQ-60)
parallax makedb -i targets.faa -d targets.pxdb [--block-aa 250000000] [--resume] [--threads 16]

# 2. Translated DNA/RNA -> protein search (blastx; supports FASTA/FASTQ/.gz/'-' stdin/stdout)
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz \
    [--genetic-code 1] [--max-hsps 1] [--outfmt "qseqid sseqid pident length evalue bitscore qcovhsp frames"]

# 3. Protein -> protein remote homology search (native stride-1 blastp)
parallax blastp -d targets.pxdb -q query_proteins.faa -o hits_blastp.tsv

# 4. Protein -> DNA/RNA search (tblastn; multi-copy HSP retention + optional --query-db)
parallax tblastn -q query_proteins.faa -s contigs.fna -o hits_tblastn.tsv [--genetic-code 1]

# 5. Symmetric DNA/RNA -> DNA/RNA search (tblastx; bidirectional frameshifts + optional --subject-db)
parallax tblastx -q query_contigs.fna -s subject_contigs.fna -o hits_tblastx.tsv [--genetic-code 1]
```

### Python API

```python
import parallax

# Index protein targets once (block-sharded mmap v2)
idx = parallax.index("targets.faa", "targets.pxdb")

# Search returns all hit lines by default (pass return_hits=False for O(1)-RAM streaming runs)
hits = parallax.search("reads.fna", idx, out_tsv="hits.tsv", genetic_code=1)
hits_p = parallax.blastp("proteins.faa", idx, out_tsv="hits_p.tsv")
hits_tn = parallax.tblastn("proteins.faa", "contigs.fna", out_tsv="hits_tn.tsv")
hits_tx = parallax.tblastx("queries.fna", "subjects.fna", out_tsv="hits_tx.tsv")
```

---

## Method Overview

1. **Single-Pass Structural–Evolutionary Encoding (`esm3di.py`):** A distilled 35M-parameter ESM-2 backbone (MIT weights, offline `EsmConfig`) predicts per-residue 20-state 3Di posteriors, Bayesian-marginalized 3Di log-odds profiles (`int8`, 1/16 nat), and evolutionary PSSM residuals (`0.5 * p_BLOSUM62 + 0.5 * p_ESM`) quantized into 2 B/res RVQ-4×16 codes. Unused PSSM heads are skipped during search.
2. **Block-Sharded `mmap` v2 Index (`engine.py`, `quantize.py`):** Each block (default 250M AA) stores 5 B/res hot DP arrays (`t_aa`, `t_3di`, `t_rvq`, `t_bias`) plus optional 60 B/target PQ-60 embeddings, with zero persistent CSR storage on disk.
3. **Transient DB-Scaled Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** Builds 4 spaced M11 + 2 3Di CSR tables transiently in parallel C++ with `uint32` positions under `n_aa / |Sigma|^w <= 256`. Hard-3Di prefiltering weights query residues by 0.58 × sqrt(q_conf) and runs the same 2-pass order-independent accumulator on GPU CUDA (packed `uint32` targets, L2-resident multi-CTA batching), C++, and Numba.
4. **Native Frameshift DP & Chaining (`dp.py`, `engine.py`):** Runs dual-channel Gotoh Smith-Waterman in `q_stride = 3` (`blastx`) or `q_stride = 1` (`blastp`) with constant 0.58 structural weight, Bayesian soft-3Di profiles, and separate `(go, ge, fs)` for evolutionary 3.8 / 0.55 / 3.8 and joint 2.4 / 0.35 / 2.4 channels. Saturated pairs rescore in exact `float32`; collinear hits chain via batched Griewank-checkpointed traceback.
5. **Continuous 3-Layer Statistical Calibration (`evalue.py`):** Combines smooth per-target Bonferroni edge correction `N_db * L_eff(Q) * L_eff(T_i)`, variance-debiased per-window Bartlett autocorrelation `tau_LR`, ungated Yu–Altschul and top-1-3Di Product-MGF compositional adjustment, and reflected-window reverse-target null subtraction in a monotone two-stage cascade.

<details>
<summary>Fixed Algorithmic Constants Audit</summary>

PARALLAX requires zero dataset-specific tuning knobs, while retaining the following fixed dimensionless constants:

| Component | Constant(s) | Value | Justification |
|---|---|---|---|
| **Evolutionary Scoring** | `go`, `ge`, `fs`, `stop_pen`, `blastp fs/stop` | 3.8, 0.55, 3.8, -1.8, 500 / -500 | Standard log-odds penalties; `fs` matches `go` for frameshift robustness |
| **Joint Scoring** | `go_j`, `ge_j`, `fs_j`, `w_3di_max` | 2.4, 0.35, 2.4, 0.58 | Lower joint penalties matching soft-3Di's ~0.63× smaller dynamic range vs evolutionary channel (empirically selected on Dev) |
| **Prefilter Weight** | `q_alpha_pref` | 0.58 × sqrt(q_conf) | Pinsker scaling of `q_conf = 1 - H(p3)/ln 20` for hard-argmax prefilter only |
| **Soft-3Di Profile** | `PROF_3DI_SCALE` | 16.0 (1/16 nat) | Exact power-of-2 `int8` scale covering [-7.94, +7.94] nats with zero clipping |
| **3Di Comp-Bias** | `scale`, `half_win`, `global_bg` | 0.95, 20, -0.60 | Local query/target 3Di background subtraction along each reading frame |
| **Windowing** | `WINDOW_SIZE_NT`, `WINDOW_STEP_NT` | 1050 nt, 525 nt | Uniform tiling matching the transformer context window |
| **Block Indexing** | `DEFAULT_BLOCK_AA_LIMIT`, `PQ_M`, `PQ_K` | 250M AA, 60, 256 | Bounds block hot DP store to ~1.25 GB; PQ-60 is on by default in `blastp` only |
| **Seed Load Law** | `_TARGET_SEED_BUCKET_LOAD`, `max_df` | 256, clip(n_aa // 40000, 4096, 2M) | Uniform `n_aa / |Sigma|^w <= 256` rule across M11 and 3Di; dead buckets skipped in Pass 0 |
| **Prefilter** | `SPARSE_TOP_K`, `DENSE_TOP_K`, `min_u`, `xdrop`, `b1_min`, `b2_blend`, `ext_thr` | 128, 48, 4.2, 5.5, 2.8, 0.65·b2²/(b2+2.8), min(evalue, 1e-3) | Order-independent 2-pass sparse retrieval with one-shot extension; frame-aware `diag_nt` in `blastx` |
| **Chaining & Modes** | `max_span_nt`, `max_q_gap_nt`, `min_t_gap_aa`, `max_diag_diff_aa`, `overlap`, `tblast*` | 15000, 360, -60, 120, 0.50, 1.1 / 1.2 / 5000 | Collinear multi-window chaining, non-overlapping multi-HSP dedup, and `tblastn`/`tblastx` bounds |
| **FP32 Rescore** | GPU `fp16` / CPU `int16` thresholds | 480.0 / 900.0 nats | Automatic exact `float32` rescoring before half-precision quantization or `int16` saturation |
| **Calibration** | `H_B62`, `pseudocounts`, `ya_floor`, `lam_floor`, `lam_rev_floor`, `jnt_floor`, `tau_weights` | 0.3863, 10.0, 0.05, 0.08, 0.10, 0.30, 2.05 / 2.5 / 14.0 | Analytical entropy (`H_joint` from empirical `bg3`); untrimmed Q50/Q90 Gumbel fit; calibration caps 64 / 400 / 600 / 2,000 / 512 / 1,000 |
| **GPU Runtime** | `s_win`, CTA-1024 threshold, `max_fin`, VRAM margins (DP / CSR) | clamp(L2 // (6×N×12), 1, 64), Lt > 4,096, 65,536, +2 GiB / +3 GiB | Hardware occupancy, finalist-overflow, and OOM guards; C++ MGF exp-factor crossover at nv = 84 |

</details>

---

## Benchmarks

Every number below is read directly from the [benchmark results JSON](benchmarks/scorecard.json). Hardware tags are stated per column: PARALLAX v0.10.0 ran on 1× NVIDIA H100 80GB GPU + 32 CPU threads (AMD EPYC Zen 3, AVX2); DIAMOND, MMseqs2, and NCBI BLAST+ ran on 32 CPU threads; Foldseek-ProstT5 is reported for both 1× H100 GPU and 32 CPU threads.

### 1. Remote Homology Sensitivity (SCOPe40 Dev & Blind-1 Held-Out Folds)

| Benchmark | Metric | DIAMOND `--ultra` (32 CPU threads) | DIAMOND `--ultra -F 15` (32 CPU threads) | MMseqs2 `-s 7.5` (32 CPU threads) | NCBI `blastx` (32 CPU threads) | Foldseek-ProstT5 (1× H100 GPU / 32 CPU threads) | **PARALLAX v0.10.0** (1× H100 GPU + 32 CPU threads) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t incl. decoys) | Fam / SF / Fold / Twi | 0.404 / 0.195 / 0.0003 / 0.128 | 0.420 / 0.205 / 0.0003 / 0.133 | 0.365 / 0.179 / 0.0007 / 0.118 | 0.387 / 0.193 / 0.0005 / 0.126 | — | **0.664 / 0.430 / 0.0298 / 0.286** (164.9 q/s) |
| **Dev SCOPe40 Decoys** | Queries @ 1e-3 / 1e-5 / 1e-10 | 3 / 0 / 0 | 7 / 1 / 0 | 2 / 0 / 0 | 3 / 0 / 0 | — | **1 / 0 / 0** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold (Decoys @ 1e-3/1e-5) | 0.407 / 0.204 / 0.0003 (—) | 0.432 / 0.220 / 0.0006 (7 / —) | 0.365 / 0.176 / 0.0005 (—) | 0.408 / 0.202 / 0.0006 (—) | — | **0.736 / 0.517 / 0.0424** (1 / 0) |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold (Time · Decoys) | 0.405 / 0.201 / 0.0003 (3.49 s · 2/1) | — | 0.381 / 0.182 / 0.0006 (1.54 s · 0/0) | — | 0.856 / 0.672 / 0.091 (~11 s GPU [8.6 s encode]; 458 s CPU · 30/3) | **0.761 / 0.543 / 0.0511 (1.82 s · 2/0)** |

*v0.9.0 Dev SCOPe40 ablations (see JSON for full record):* Evolutionary-only 0.368 / 0.180 (1 decoy); default sparse CSR + soft-3Di 0.633 / 0.401 (1 decoy); without Layer-3 reverse-target null 0.636 / 0.404 (28 decoys).

### 2. Short Reads, Long Noisy Frameshifts, Viral Fossils & Null Calibration

| Benchmark | Metric | DIAMOND `--ultra` (32 CPU threads) | DIAMOND `--ultra -F 15` (32 CPU threads) | MMseqs2 `-s 7.5` (32 CPU threads) | NCBI `blastx` (32 CPU threads) | **PARALLAX v0.10.0** (1× H100 GPU + 32 CPU threads) |
|---|---|---:|---:|---:|---:|---:|
| **Dev 150 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.569 / 0.589 (99.8%) | 0.575 / 0.595 (99.8%) | 0.549 / 0.581 (99.7%) | 0.581 / 0.573 (99.8%) | **0.646 / 0.626 (100.0%)** |
| **Dev 300 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.768 / 0.829 (99.9%) | 0.790 / 0.838 (99.9%) | 0.752 / 0.809 (99.9%) | 0.762 / 0.817 (99.7%) | **0.837 / 0.843 (99.9%)** |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.577 / 0.639 (99.8%) | 0.580 / 0.650 (99.8%) | 0.597 / 0.629 (99.8%) | 0.620 / 0.652 (99.8%) | **0.695 / 0.658 (100.0%)** |
| **Dev Long 0.5% indel** | Non-Self SF · Cov · FP | 0.633 · 0.737 · 0.00% | 0.725 · 0.998 · 0.00% | 0.592 · 0.823 · 0.00% | 0.653 · 0.792 · 0.00% | **0.752 · 0.999 · 0.00%** |
| **Dev Long 2.0% indel** | Non-Self SF · Cov · FP | 0.385 · 0.657 · 0.33% | 0.593 · 0.994 · 0.33% | 0.398 · 0.881 · 0.00% | 0.430 · 0.833 · 0.00% | **0.660 · 0.997 · 0.00%** |
| **Dev Long 5.0% indel** | Non-Self SF · Cov · FP | 0.108 · 0.547 · 0.00% | 0.352 · 0.985 · 0.00% | 0.147 · 0.909 · 0.00% | 0.170 · 0.868 · 0.00% | **0.442 · 0.991 · 0.00%** |
| **Blind-1 Long 2.0% indel** | Non-Self SF · Cov · FP | 0.420 · 0.651 · 0.00% | 0.602 · 0.993 · 0.00% | 0.408 · 0.875 · 0.00% | 0.455 · 0.846 · 0.00% | **0.662 · 0.997 · 0.00%** |
| **Dev Viral Fossils (EVEs)** | AUPRC · Rec@1e-5 · FP/Mb · Cov | 0.9434 · 0.733 · 0.00 · 0.591 | 0.9998 · 0.987 · 0.00 · 0.968 | 0.8438 · 0.680 · 0.00 · 0.601 | 0.9729 · 0.827 · 0.00 · 0.622 | **1.0000 · 1.000 · 0.000 · 0.985** |
| **Blind-2 Chr III EVEs** | AUPRC · Rec@1e-5 · FP/Mb · Cov | 0.7600 · 0.720 · 0.00 · 0.550 | 0.8800 · 0.840 · 0.00 · 0.818 | 0.7987 · 0.720 · 0.00 · 0.599 | 0.8800 · 0.760 · 0.00 · 0.607 | **0.9555 · 0.880 · 0.000 · 0.861** |
| **5,000q Adversarial Null** | FP @ 1e-1 / 1e-3 / 1e-5 | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | 1.46% / 0.00% / 0.00% |

### 3. Proteome-Scale (570,865-Protein Swiss-Prot) & Real Biological Queries

Timings below compare **PARALLAX v0.10.0** on 1× NVIDIA H100 80GB GPU + 32 CPU threads (AMD EPYC Zen 3, AVX2) against CPU incumbents on 32 CPU threads.

| Tool (Hardware) | Index Disk | Index Build | 10,000q Throughput | Blind-3 *S. pombe* (1,000 genes) Disc@1e-5 · Qcov · Time | Blind-4 Viral (500 genomes) Disc@1e-5 · Qcov · Time |
|---|---:|---:|---:|---:|---:|
| **DIAMOND `--fast`** (32 CPU threads) | — | — | 6,473 q/s | — | — |
| **DIAMOND `--ultra`** (32 CPU threads) | — | — | 203.6 q/s | 0.608 · 0.727 · 31.1 s | 0.802 · 0.825 · 25.8 s |
| **DIAMOND `--ultra -F 15`** (32 CPU threads) | — | — | 124.0 q/s | 0.630 · 0.762 · 71.0 s | 0.806 · 0.835 · 55.1 s |
| **MMseqs2 `-s 7.5`** (32 CPU threads) | — | — | 232.9 q/s | 0.600 · 0.750 · 15.3 s | 0.806 · 0.828 · 10.5 s |
| **NCBI `blastx`** (32 CPU threads) | — | — | 21.4 q/s *(500q)* | — | — |
| **PARALLAX v0.10.0** (1× H100 GPU + 32 CPU threads) | **1.085 GB** | 362.7 s *(resumable)* | **222.6 q/s** (44.9 s; CSR 8.6 s / 6.77 GB) | 0.613 · **0.776** · 18.4 s | 0.802 · **0.843** · **9.6 s** |

---

## Known Limitations & Honest Tradeoffs

- **Intact-Protein Ceiling vs Foldseek-ProstT5:** On a 200-query Dev SCOPe40 protein oracle (6,985 targets), running PARALLAX v0.10.0's exact scoring and MIT `MAT3DI_NATS` on ProstT5 reaches 0.872 / 0.674 / 0.109 (Fam / SF / Fold). The remaining gap from 0.543 to 0.672 SF reflects the frozen 35M-parameter ESM-2 encoder (52.0% top-1 3Di agreement with ProstT5, traded for 9.9× faster GPU encoding: 1,765 vs 178 seq/s).
- **Calibration Across Null Types & Tail Counts:** Under the 2× two-channel Bonferroni union bound, 4 of 11 tested null sets fall inside 0.5–2.0× nominal at E ≤ 0.1 (reversed Swiss-Prot: 0.51–0.58× for DNA, 0.68× for `blastp`), and all 11 stay conservative. Shuffled Swiss-Prot (0.40–0.48×), random DNA (0.18–0.38×), and the 5,000-query mixed null (0.15×) stay stricter due to stop-codon penalties, GC skew, and low-complexity suppression.
- **Extreme E ≤ 1e-3 Tail & Decoys:** At E ≤ 1e-3, reversed Swiss-Prot 1,000 bp produces 2/1,000 hits vs SCOPe40 (2.0× nominal) and 2/500 vs 571k Swiss-Prot (0/500 on 150 and 500 bp; 2/1,500 pooled = 1.33×, Poisson p = 0.090 for 2/500; larger-N tail runs are planned). Blind-1 decoys at E ≤ 1e-3 / 1e-5 moved from 0/0 to 1/0 (`blastx`) and 0/0 to 2/0 (`blastp`); Blind-2 EVE AUPRC shifted slightly from 0.9576 to 0.9555 (0.000 FP/Mb, recall unchanged at 0.880).
- **Unthresholded Short-Read Wrong-Hit Rate & Small-DB Speed:** Because calibrated E-values return more borderline E = 1–10 hits on unmatched reads, the unthresholded top-1 wrong-hit rate rose (Dev 150 bp 0.227 → 0.349, Dev 300 bp 0.074 → 0.158, Blind-1 150 bp 0.202 → 0.294), and small-DB Blind-1 150 bp slowed from 707 to 504 q/s (3.2× more emitted hits). At fixed E ≤ 1e-3, 150 bp precision stays 100.0% (0 FP), and Blind-1 `blastp` runs at 1.82 s (vs 1.69 s in v0.9.0) with PQ-60 on by default.
- **Extreme Single-Domain Globin Divergence:** Against full 571k Swiss-Prot (`blastp`), *Paramecium caudatum* truncated hemoglobin (`P15160`) does not recover sperm whale myoglobin (`P02185`) in the top 500 hits (E ≤ 10), reflecting the 35M encoder limit on ultra-divergent 117-AA domains.
- **GPU Indexing, Repetitive 3Di, & Pretraining Overlap:** Building 65M+ UniRef50 indexes requires a GPU, and 5,169 repetitive 3Di 5-mers exceeding `max_df` on Swiss-Prot are skipped during CSR allocation to save 3.11 GB RAM. Cross-window chaining retains the best single-window bitscore/E-value as a conservative bound. Both ESM-2 35M and ProstT5 were pretrained on UniRef50; PARALLAX's 3Di/RVQ heads were distilled excluding all SCOPe40 Dev/Blind and viral-fossil targets.

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.10.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
