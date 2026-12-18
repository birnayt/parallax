# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.9.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.9.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers) three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It writes standard 12-column BLAST tabular (`outfmt 6`) or extended output from a single unified configuration.

PARALLAX combines block-sharded memory-mapped indexing (5 B/res hot DP store, zero persistent CSR tables), transient parallel C++ per-block seeding, Bayesian posterior-marginalized structural alphabet (`3Di`) alignment,
native frameshift and stop-codon dynamic programming with batched cross-window chaining, 18 NCBI genetic codes, dedicated `blastx` and stride-1 `blastp` two-distribution E-value calibration, and continuous ungated compositional adjustment.

https://github.com/user-attachments/assets/7190f98a-79b9-4858-a4a3-3414acacf766

*PARALLAX v0.1.0 — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## Benchmarks at a Glance

![PARALLAX v0.9.0 Master Benchmarks](figures/fig_master_benchmarks_v09.png)

All benchmarks ran on identical hardware (1× NVIDIA H100 80GB + 32-core CPU) against **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, **NCBI BLAST+ 2.17.0**, and **Foldseek-ProstT5** (`blastp` protein-only baseline) using PARALLAX v0.9.0's single unified default. Every value is read from the [benchmark results JSON](benchmarks/scorecard.json) ([full tables ↓](#benchmarks)).

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.9.0** |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.704 / 0.479 / 0.0286** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (1.54 s) | — | **0.712 / 0.485 / 0.0294 (1.88 s, 531.4 q/s)** *(Foldseek-ProstT5: 0.856 / 0.672 / 0.091, 30/3 decoys, ~11 s on H100 GPU (8.6 s ProstT5 encode + 2.4 s search); 458 s total / 455 s with ProstT5 on 32-core CPU)* |
| **Short Reads 150 bp Top-1 SF (Dev / Blind-1)** | 0.569 / 0.577 | 0.575 / 0.580 | 0.549 / 0.597 | 0.581 / 0.620 | **0.611 / 0.686** (F1@1e-3 0.561 / 0.605 at **100% precision**) |
| **Long Frameshifts 2% indel (Dev / Blind-1): Non-Self SF · Cov** | 0.385 / 0.420 · 0.657 / 0.651 | 0.593 / 0.602 · 0.994 / 0.993 | 0.398 / 0.408 · 0.881 / 0.875 | 0.430 / 0.455 · 0.833 / 0.846 | 0.582 / **0.612** · **0.996 / 0.997** (**0.00% FP**) |
| **Viral Fossils (Dev / Blind-2 Chr III): AUPRC · FP/Mb · Cov** | 0.943 / 0.760 · 0.00 · 0.591 / 0.550 | 1.000 / 0.880 · 0.00 · 0.968 / 0.818 | 0.844 / 0.799 · 0.00 · 0.601 / 0.599 | 0.973 / 0.880 · 0.00 · 0.622 / 0.607 | **1.0000 / 0.9578 · 0.000 · 0.971 / 0.861** |
| **5,000-Query Adversarial Null (E ≤ 1e-1 / 1e-3 / 1e-5)** | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | **0.14% / 0.00% / 0.00%** |
| **571k Swiss-Prot (570,865 targets, 10,000q) Speed · Index Disk** | 203.6 q/s · — | 124.0 q/s · — | 232.9 q/s · — | 21.4 q/s *(500q)* · — | **70.0 q/s (3.3× NCBI) · 1.085 GB** |
| **Real Genes: Blind-3 *S. pombe* / Blind-4 Viral (Disc@1e-5 · Qcov)** | 0.608 · 0.727 / 0.802 · 0.825 | 0.630 · 0.762 / 0.806 · 0.835 | 0.600 · 0.750 / 0.806 · 0.828 | — / — | 0.608 · **0.777** / 0.800 · **0.844** (#1 coverage on both) |

---

## What's New in v0.9.0

- **Bayesian Soft-3Di Scoring:** Replaces hard top-1 3Di lookup with `log(sum_a p3(i, a) * exp(M3Di[a, b]))`, quantized to `int8` at 1/16 nat (zero clipping) and broadcast in CUDA via warp shuffle.
- **Constant Structural Weight (0.58):** Drops the per-residue entropy factor `(1 - H / ln 20)` so all residues share one Karlin–Altschul scale. Held-out SCOPe40 SF rises +3.24 pp on `blastx` (0.446 → 0.479, 2.38× fold) and +3.56 pp on `blastp` (0.450 → 0.485, 2.23× fold); Dev decoys drop 10× (10 → 1).
- **Calibration & Viral Fossils:** Uses empirical `bg3` for joint entropy, groups Layer-3 reverse-DP strictly by `(qi, ti, canon_win_off)`, and routes `blastp` Product-MGF through C++. Dev EVE hits 1.0000 AUPRC and Blind-2 Chr III reaches 0.9578 AUPRC (0.000 FP/Mb on both).
- **Monotone E-Value Cascade:** Runs Layer-2 compositional adjustment before Layer-3 reverse-target DP, pruning pairs whose Layer-2 lower bound already exceeds the E-value cutoff with identical output.
- **Leaner CSR & Faster Swiss-Prot:** Skips buckets above `max_df` during CSR build, cutting 571k Swiss-Prot transient CSR RAM 31.5% (9.88 → 6.77 GB). Disabling flat PQ-60 by default (`use_dense_prefilter=False`) lifts Swiss-Prot throughput to 70.0 q/s (1.30×) and cuts DP pairs 26.6% (25.0% on Dev).
- **Frame-Aware Diagonal & Block Streaming:** Uses nucleotide diagonals (`pos - 3 * tpos`) in Pass 1 for `blastx`, and iterates `for block: for chunk:` with block-local chaining on multi-block × multi-chunk runs (1 CSR build per block, zero leaked caches).
- **Zero-Rebuild Indexes & Calibration Guard:** Existing v0.8.0 `.pxdb` indexes load without rebuilding. Native ABI and `alp_dual.json` `scoring_version` advance to 9 so stale v0.8.0 calibrations are rejected cleanly.

---

## Installation & Quick Start

Precompiled binary wheels on PyPI ship a portable multi-core C++ shared library (`libparallax_fast.so` on Linux x86_64/aarch64 via OpenMP; `libparallax_fast.dylib` on macOS arm64/x86_64 via C++17 `std::thread` with zero `libomp` conflict against PyTorch).

```bash
pip install parallax-align

# Optional: compile host AVX2/AVX-512 and CUDA sm_80/sm_90 kernels for maximum speed
parallax build-native --cuda-arch auto
```

Pretrained MIT-licensed weights (~125 MB, including bundled `esm_config.json` and dual `blastx`/`blastp` `alp_dual.json` calibration) auto-download once with SHA-256 verification on first use and load **100% offline** with zero HuggingFace weight downloads. For air-gapped clusters, set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m_v09` (or pass `--model-dir`).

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

1. **Single-Pass Structural–Evolutionary Encoding (`esm3di.py`):** A distilled 35M-parameter ESM-2 backbone (MIT weights, offline `EsmConfig`) predicts per-residue 20-state 3Di posteriors, Bayesian-marginalized 3Di log-odds profiles (`int8`, 1/16 nat), and evolutionary PSSM residuals (`0.5 * p_BLOSUM62 + 0.5 * p_ESM`) quantized into 2 B/res RVQ-4×16 codes.
2. **Block-Sharded `mmap` v2 Index (`engine.py`, `quantize.py`):** Each block (default 250M AA) stores 5 B/res hot DP arrays (`t_aa`, `t_3di`, `t_rvq`, `t_bias`) plus optional 60 B/target PQ-60 embeddings, with zero persistent CSR storage on disk.
3. **Transient DB-Scaled Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** Builds 4 spaced M11 + 2 3Di CSR tables transiently in parallel C++ with `uint32` positions and one uniform load rule `n_aa / |Sigma|^w <= 256`, skipping keys above `max_df` during allocation.
  GPU CUDA, C++ OpenMP/`std::thread`, and Numba run the same 2-pass order-independent accumulator with frame-aware nucleotide diagonals (`pos - 3 * tpos`) for `blastx`.
4. **Native Frameshift DP & Chaining (`dp.py`, `engine.py`):** Runs dual-channel Gotoh Smith-Waterman in `q_stride = 3` (`blastx`) or native `q_stride = 1` (`blastp`, 3× fewer cells) using constant structural weight 0.58 and Bayesian soft-3Di profiles. Saturated pairs (≥ 480 nats GPU `fp16`, ≥ 900 nats CPU `int16`) rescore in exact `float32`; collinear hits across windows chain via batched traceback.
5. **Continuous 3-Layer Statistical Calibration (`evalue.py`):** Combines smooth Gaussian renewal edge correction (zero hard length clamps), per-window Bartlett autocorrelation `tau_LR`, ungated Yu–Altschul and top-1-3Di Product-MGF compositional adjustment, and per-window `(qi, ti, canon_win_off)` reverse-target null adjustment in a monotone two-stage cascade.

<details>
<summary>Fixed Algorithmic Constants Audit</summary>

PARALLAX requires zero dataset-specific tuning knobs, while retaining the following fixed dimensionless constants:

| Component | Constant(s) | Value | Justification |
|---|---|---|---|
| **Scoring** | `go`, `ge`, `fs`, `stop_pen`, `w_3di_max`, `blastp fs/stop` | 3.8, 0.55, 4.2, -1.8, 0.58, 500 / -500 | Standard log-odds penalties; `alp_dual.json` calibrated for these exact values |
| **Soft-3Di Profile** | `PROF_3DI_SCALE` | 16.0 (1/16 nat) | Exact power-of-2 `int8` scale covering [-7.94, +7.94] nats with zero clipping |
| **3Di Comp-Bias** | `scale`, `half_win`, `global_bg` | 0.95, 20, -0.60 | Local query/target 3Di background subtraction along each reading frame |
| **Windowing** | `WINDOW_SIZE_NT`, `WINDOW_STEP_NT` | 1050 nt, 525 nt | Uniform tiling matching the transformer context window |
| **Block Indexing** | `DEFAULT_BLOCK_AA_LIMIT`, `PQ_M`, `PQ_K` | 250M AA, 60, 256 | Bounds block hot DP store to ~1.25 GB; PQ-60 is optional (`use_dense_prefilter=True`) |
| **Seed Load Law** | `_TARGET_SEED_BUCKET_LOAD`, `max_df` | 256, clip(n_aa // 40000, 4096, 2M) | Uniform `n_aa / |Sigma|^w <= 256` rule across M11 and 3Di; dead buckets skipped in Pass 0 |
| **Prefilter** | `SPARSE_TOP_K`, `DENSE_TOP_K`, `min_u`, `xdrop`, `b1_min`, `b2_blend`, `ext_thr` | 128, 48, 4.2, 5.5, 2.8, 0.65·b2²/(b2+2.8), min(evalue, 1e-3) | Order-independent 2-pass sparse retrieval with one-shot extension; frame-aware `diag_nt` in `blastx` |
| **Chaining & Modes** | `max_span_nt`, `max_q_gap_nt`, `min_t_gap_aa`, `max_diag_diff_aa`, `overlap`, `tblast*` | 15000, 360, -60, 120, 0.50, 1.1 / 1.2 / 5000 | Collinear multi-window chaining, non-overlapping multi-HSP dedup, and `tblastn`/`tblastx` bounds |
| **FP32 Rescore** | GPU `fp16` / CPU `int16` thresholds | 480.0 / 900.0 nats | Automatic exact `float32` rescoring before half-precision quantization or `int16` saturation |
| **Calibration** | `H_B62`, `pseudocounts`, `ya_floor`, `jnt_floor`, `tau_weights` | 0.3863, 10.0, 0.05, 0.30, 2.05 / 2.5 / 14.0 | Analytical entropy (`H_joint` derived from empirical `bg3`); continuous shrinkage & MGF guards |
| **GPU Runtime** | `n_ctas` cap, VRAM margins (DP / CSR), seed tile | ≤ 264, +2 GiB / +3 GiB, 1024 | Hardware occupancy and OOM guards; transparent fallback to identical C++ backend |

</details>

---

## Benchmarks

Every number below is read directly from the [benchmark results JSON](benchmarks/scorecard.json) (1× NVIDIA H100 80GB + 32-core CPU against real installed incumbents).

### 1. Remote Homology Sensitivity (SCOPe40 Dev & Blind-1 Held-Out Folds)

| Benchmark | Metric | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | Foldseek-ProstT5 | **PARALLAX v0.9.0** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t incl. decoys) | Fam / SF / Fold / Twi | 0.404 / 0.195 / 0.0003 / 0.128 | 0.420 / 0.205 / 0.0003 / 0.133 | 0.365 / 0.179 / 0.0007 / 0.118 | 0.387 / 0.193 / 0.0005 / 0.126 | — | **0.633 / 0.401 / 0.0214 / 0.266** (123.8 q/s) |
| **Dev SCOPe40 Decoys** | Queries @ 1e-3 / 1e-5 / 1e-10 | 3 / 0 / 0 | 7 / 1 / 0 | 2 / 0 / 0 | 3 / 0 / 0 | — | **1 / 0 / 0** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold (Decoys) | 0.407 / 0.204 / 0.0003 (—) | 0.432 / 0.220 / 0.0006 (7 / —) | 0.365 / 0.176 / 0.0005 (—) | 0.408 / 0.202 / 0.0006 (—) | — | **0.704 / 0.479 / 0.0286** (0 / 0) |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold (Time · Decoys) | 0.405 / 0.201 / 0.0003 (3.49 s · 2/1) | — | 0.381 / 0.182 / 0.0006 (1.54 s · 0/0) | — | 0.856 / 0.672 / 0.091 (~11 s on H100 GPU (8.6 s encode); 458 s / 455 s on 32-core CPU · 30/3) | **0.712 / 0.485 / 0.0294 (1.88 s · 0/0)** |

*Same-version v0.9.0 Dev SCOPe40 ablations:* Evolutionary-only 0.368 / 0.180 (1 decoy); default sparse CSR + soft-3Di **0.633 / 0.401** (1 decoy); optional `+` PQ-60 dense prefilter 0.636 / 0.404 (1 decoy); without Layer-3 reverse-target null 0.636 / 0.404 (28 decoys — 28× more); without Layer-2 compositional adjustment 0.634 / 0.402 (1 decoy).

### 2. Short Reads, Long Noisy Frameshifts, Viral Fossils & Null Calibration

| Benchmark | Metric | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.9.0** |
|---|---|---:|---:|---:|---:|---:|
| **Dev 150 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.569 / 0.589 (99.8%) | 0.575 / 0.595 (99.8%) | 0.549 / 0.581 (99.7%) | 0.581 / 0.573 (99.8%) | **0.611** / 0.561 (**100.0%**) |
| **Dev 300 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.768 / 0.829 (99.9%) | 0.790 / 0.838 (99.9%) | 0.752 / 0.809 (99.9%) | 0.762 / 0.817 (99.7%) | **0.826** / 0.825 (**99.9%**) |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.577 / 0.639 (99.8%) | 0.580 / 0.650 (99.8%) | 0.597 / 0.629 (99.8%) | 0.620 / 0.652 (99.8%) | **0.686** / 0.605 (**100.0%**) |
| **Dev Long 0.5% indel** | Non-Self SF · Cov · FP | 0.633 · 0.737 · 0.00% | 0.725 · 0.998 · 0.00% | 0.592 · 0.823 · 0.00% | 0.653 · 0.792 · 0.00% | 0.708 · **0.999 · 0.00%** |
| **Dev Long 2.0% indel** | Non-Self SF · Cov · FP | 0.385 · 0.657 · 0.33% | 0.593 · 0.994 · 0.33% | 0.398 · 0.881 · 0.00% | 0.430 · 0.833 · 0.00% | 0.582 · **0.996 · 0.00%** |
| **Dev Long 5.0% indel** | Non-Self SF · Cov · FP | 0.108 · 0.547 · 0.00% | 0.352 · 0.985 · 0.00% | 0.147 · 0.909 · 0.00% | 0.170 · 0.868 · 0.00% | 0.325 · **0.990 · 0.00%** |
| **Blind-1 Long 2.0% indel** | Non-Self SF · Cov · FP | 0.420 · 0.651 · 0.00% | 0.602 · 0.993 · 0.00% | 0.408 · 0.875 · 0.00% | 0.455 · 0.846 · 0.00% | **0.612 · 0.997 · 0.00%** |
| **Dev Viral Fossils (EVEs)** | AUPRC · Rec@1e-5 · FP/Mb · Cov | 0.9434 · 0.733 · 0.00 · 0.591 | 0.9998 · 0.987 · 0.00 · 0.968 | 0.8438 · 0.680 · 0.00 · 0.601 | 0.9729 · 0.827 · 0.00 · 0.622 | **1.0000 · 0.987 · 0.000 · 0.971** |
| **Blind-2 Chr III EVEs** | AUPRC · Rec@1e-5 · FP/Mb · Cov | 0.7600 · 0.720 · 0.00 · 0.550 | 0.8800 · 0.840 · 0.00 · 0.818 | 0.7987 · 0.720 · 0.00 · 0.599 | 0.8800 · 0.760 · 0.00 · 0.607 | **0.9578 · 0.880 · 0.000 · 0.861** |
| **5,000q Adversarial Null** | FP @ 1e-1 / 1e-3 / 1e-5 | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | **0.14% / 0.00% / 0.00%** |

### 3. Proteome-Scale (570,865-Protein Swiss-Prot) & Real Biological Queries

| Tool | Index Disk | Index Build | 10,000q Throughput | Blind-3 *S. pombe* (1,000 genes) Disc@1e-5 · Qcov · Time | Blind-4 Viral (500 genomes) Disc@1e-5 · Qcov · Time |
|---|---:|---:|---:|---:|---:|
| **DIAMOND `--fast`** | — | — | 6,473 q/s | — | — |
| **DIAMOND `--ultra`** | — | — | 203.6 q/s | 0.608 · 0.727 · 31.1 s | 0.802 · 0.825 · 25.8 s |
| **DIAMOND `--ultra -F 15`** | — | — | 124.0 q/s | 0.630 · 0.762 · 71.0 s | 0.806 · 0.835 · 55.1 s |
| **MMseqs2 `-s 7.5`** | — | — | 232.9 q/s | 0.600 · 0.750 · 15.3 s | 0.806 · 0.828 · 10.5 s |
| **NCBI `blastx`** | — | — | 21.4 q/s *(500q)* | — | — |
| **PARALLAX v0.9.0** | **1.085 GB** | 362.7 s *(resumable)* | **70.0 q/s** (143.0 s; CSR 11.8 s / 6.77 GB) | 0.608 · **0.777** · 78.4 s | 0.800 · **0.844** · 51.8 s |

---

## Known Limitations & Honest Tradeoffs

- **Short Reads & Heavy Frameshifts:** Constant weight 0.58 boosts remote homologs and drops 0.5% indel FP to 0.00%, but lowers Dev 150 bp Top-1 SF (0.657 → 0.611) and Dev 2%/5% indel non-self SF (0.635 → 0.582, 0.380 → 0.325) vs v0.8.0.
- **Throughput vs Pure Sequence Aligners:** On 571k Swiss-Prot, PARALLAX v0.9.0 runs at 70.0 q/s (3.3× faster than NCBI `blastx`, slower than DIAMOND `--ultra -F 15` at 124.0 q/s and MMseqs2 at 232.9 q/s) because every query is encoded through ESM-2 35M. Building 65M+ UniRef50 indexes requires a GPU.
- **Repetitive 3Di 5-mers:** Under `n_aa / |Sigma|^w <= 256`, highly repetitive helix/sheet 3Di 5-mers exceed `max_df` at proteome scale (5,169 on Swiss-Prot) and are skipped during CSR allocation to save 3.11 GB RAM; M11 spaced seeds carry recall on those regions.
- **Chained HSP Bitscores:** Cross-window chaining reports full-length merged coordinates and identity via exact traceback while keeping the best single-window bitscore/E-value as a conservative lower bound.
- **Pretraining Overlap:** Both PARALLAX's ESM-2 35M backbone and Foldseek's ProstT5 were pretrained on UniRef50 (which overlaps SCOPe40 sequence space), whereas PARALLAX's 3Di/RVQ heads were distilled excluding all SCOPe40 Dev/Blind and viral-fossil targets.

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.9.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
