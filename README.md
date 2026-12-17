# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.8.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.8.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers), three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It combines block-sharded memory-mapped v2 indexing (`5 B/res` hot DP store + `60 B/target` PQ-60 embeddings, zero persistent CSR tables), transient parallel C++ per-block seeding with one uniform seed-key load rule `w(N)`, streaming chunked FASTA/FASTQ/gzip/`stdin` I/O, native frameshift and stop-codon dynamic programming with batched cross-window collinear chaining, exact `float32` rescoring of saturated alignments, 18 NCBI genetic codes, dedicated `blastx` and stride-1 `blastp` two-distribution E-value calibration, and continuous ungated compositional adjustment—writing standard 12-column BLAST tabular (`outfmt 6`) or extended output.

https://github.com/user-attachments/assets/7190f98a-79b9-4858-a4a3-3414acacf766

*PARALLAX v0.1.0 — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## What's New in `v0.8.0` (Production-Scale & Canonicalization Release)

- **Block-Sharded `mmap` v2 Index (`8.3×` Smaller Disk, Content-Fingerprinted `--resume`):** Drops persistent `36 B/res` uncompressed CSR tables in favor of `5 B/res` hot DP storage + `60 B/target` PQ-60 dense embeddings (`1.085 GB` on 570,865-target Swiss-Prot vs `9.04 GB` in `v0.7.1`; opt-in `--resume` hashes sequence names and residue bytes, `--block-aa`, and model SHA-256; backward-compatible with `v1` `.pxdb` indexes).
- **Streaming O(1)-RAM Queries & Transient DB-Scaled Seeding:** Chunked streaming FASTA/FASTQ (including wrapped multi-line FASTQ), `.gz`, and `stdin`/`stdout` (`-`) I/O holds constant peak RSS across `10×` read-count scaling (`10k -> 100k` reads: `+0.000 GB` RSS growth). Transient parallel C++ per-block CSR builder uses `uint32` target positions (eliminating `65,535`-AA truncation) and one uniform load rule (`n_aa / |Sigma|^w <= 256`) for both alphabets (`18.86 s` build on 571k Swiss-Prot).
- **Batched Cross-Window Collinear Chaining (`blastx`):** Chains collinear surviving hits across adjacent `1,050`-nt windows with batched GPU/C++ traceback, lifting the `350`-AA alignment length and coverage ceiling (`800`-AA test gene chained to `800 AA / 100.0%` coverage; Blind-3 *S. pombe* mean query coverage **`0.672 -> 0.779`**, Blind-4 viral genomes **`0.725 -> 0.843`** — beating DIAMOND `--ultra`, DIAMOND `-F 15`, and MMseqs2!).
- **Native Stride-1 `blastp` + Dedicated Protein EVD Calibration:** Native stride-1 protein DP/TB/prefilter (`3×` fewer DP cells) with dedicated `(lam0, K0, lam_rev, K_rev)` protein-mode calibration runs Blind-1 `blastp` in **`1.57 s` (`638.7 q/s`)** — **`2.23×` faster than DIAMOND `--ultra`** (`3.49 s`) and level with MMseqs2 (`1.54 s`), at `Fam 0.694 / SF 0.450 / Fold 0.0132` and `0/0` decoys.
- **Exact `float32` Rescore & Production CLI:** Rare saturated alignments (`>= 480` nats on GPU `fp16` or `>= 900` nats on CPU `int16`) are rescored in exact `float32`; adds `--genetic-code` (18 NCBI tables, verified `93.33% / 16 mm -> 100.0% / 0 mm` on Mycoplasma Table 4), `--threads`, `--outfmt`, `--max-hsps`, `--block-aa`, `--chunk-nt`, and `--query-db`/`--subject-db`.
- **Canonical Calibration Upgrades:**
  - **Per-window Layer-3 & Bartlett `tau_LR`:** Eliminates whole-contig median dilution on long chromosomes — Blind-2 Chr III viral fossils reach **`AUPRC 0.9534`** (`#1` by `+7.3 pp`) with **`0.000 FP/Mb`** (down from `0.470 FP/Mb` in `v0.7.0`) and `0` FPs across 20 × 25-kb biased-island null contigs.
  - **Smooth Clamp-Free Renewal Edge Correction:** Replaces the `0.72 / 0.50 / 5 / 100` effective-length clamps with smooth Gaussian renewal `E[max(0, L - X)] + L/(L + mu)` — Dev 150 bp F1 rises `0.558 -> 0.576` and Blind-1 150 bp F1 rises `0.616 -> 0.626`, both at `100.0%` precision (`0` FPs).
  - **One-Shot Adaptive DP Extension:** Extends saturated sparse windows from `128` up to `max_target_seqs` when the 128th candidate passes `min(evalue, 1e-3)` (`Dev SCOPe40`: **`Fam 0.620 / SF 0.376 / Fold 0.0159`**, `10 / 0 / 0` decoys).

---

## Benchmarks at a Glance (`v0.8.0`)

Head-to-head on identical hardware (**1× NVIDIA H100 80GB + 32-core CPU**) against **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, **NCBI BLAST+ 2.17.0**, and **Foldseek-ProstT5** (`blastp` protein-only baseline) using PARALLAX `v0.8.0`'s single unified default (every cell generated directly from `benchmarks/scorecard.json`; [Full benchmarks ↓](#benchmarks)):

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.8.0** |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.688 / 0.446 / 0.0120** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (`3.49 s`) | — | 0.381 / 0.182 / 0.0006 (`1.54 s`) | — | **0.694 / 0.450 / 0.0132 (`1.57 s`, `638.7 q/s`)** *(Foldseek-ProstT5 protein-only: 0.856 / 0.672 / 0.091, `30/3` decoys, `458 s` incl. CPU enc)* |
| **Short Reads `150 bp` Top-1 SF (Dev / Blind-1)** | 0.569 / 0.577 | 0.575 / 0.580 | 0.549 / 0.597 | 0.581 / 0.620 | **0.657 / 0.707** (`F1@1e-3` 0.576 / 0.626 at **100% precision**) |
| **Long Noisy Frameshifts (2% indel, Dev / Blind-1) Non-Self SF · Cov** | 0.385 / 0.420 · 0.657 / 0.651 | 0.593 / 0.602 · 0.994 / 0.993 | 0.398 / 0.408 · 0.881 / 0.875 | 0.430 / 0.455 · 0.833 / 0.846 | **0.635 / 0.630 · 0.996 / 0.997** |
| **Held-Out Viral Fossils (Chr III EVEs): AUPRC · FP/Mb · Cov** | 0.7600 · 0.00 · 0.550 | 0.8800 · 0.00 · 0.818 | 0.7987 · 0.00 · 0.599 | 0.8800 · 0.00 · 0.607 | **0.9534 · 0.000 · 0.821** (`Rec@1e-5` **0.840**) |
| **5,000-Query Adversarial Null (`E <= 1e-1 / 1e-3 / 1e-5`)** | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | **0.14% / 0.00% / 0.00%** |
| **571k Swiss-Prot (570,865 targets, 10,000q) Speed · Index Disk** | `203.6 q/s` · — | `124.0 q/s` · — | `232.9 q/s` · — | `21.4 q/s` *(500q)* · — | **`53.9 q/s` (`2.5×` NCBI) · `1.085 GB`** (`8.3×` smaller than v0.7.1) |
| **Real Genes: Blind-3 *S. pombe* / Blind-4 Viral (Disc@1e-5 · MeanQcov)** | 0.608 · 0.727 / 0.802 · 0.825 | 0.630 · 0.762 / 0.806 · 0.835 | 0.600 · 0.750 / 0.806 · 0.828 | — / — | **0.611 · 0.779** / **0.802 · 0.843** (`#1` coverage on both!) |

> *Note on figures:* The 4 plates currently checked into `figures/` were rendered on `v0.7.0` and will be refreshed for `v0.8.0` on release; every number in this README and `benchmarks/scorecard.json` is from the fresh `v0.8.0` benchmark run.

---

## Installation & Quick Start

Precompiled binary wheels on PyPI ship a portable multi-core C++ shared library (`libparallax_fast.so` on Linux x86_64/aarch64 via OpenMP; `libparallax_fast.dylib` on macOS arm64/x86_64 via C++17 `std::thread` with zero `libomp` conflict against PyTorch).

```bash
pip install parallax-align

# Optional: compile host AVX2/AVX-512 and CUDA sm_80/sm_90 kernels for maximum speed
parallax build-native --cuda-arch auto
```

Pretrained MIT-licensed weights (~125 MB, including bundled `esm_config.json` and dual `blastx`/`blastp` `alp_dual.json` calibration) auto-download once with SHA-256 verification on first use from the [v0.8.0 GitHub Release](https://github.com/openevidence/parallax/releases/tag/v0.8.0) and load **100% offline** with zero HuggingFace weight downloads. For air-gapped clusters, extract `parallax_esm35m_v0.8.0.tar.gz` and set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m_v08` (or pass `--model-dir`).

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

# Search returns all hit lines by default (pass return_hits=False for O(1)-RAM huge streaming runs)
hits = parallax.search("reads.fna", idx, out_tsv="hits.tsv", genetic_code=1)
hits_p = parallax.blastp("proteins.faa", idx, out_tsv="hits_p.tsv")
hits_tn = parallax.tblastn("proteins.faa", "contigs.fna", out_tsv="hits_tn.tsv")
hits_tx = parallax.tblastx("queries.fna", "subjects.fna", out_tsv="hits_tx.tsv")
```

---

## Method & Constant Audit

1. **Single-Pass Neural Structural-Evolutionary Encoding (`esm3di.py`):** A distilled 35M-parameter ESM-2 backbone (pure MIT weights, offline `EsmConfig` + `AutoModel.from_config`) predicts per-residue 20-state structural-alphabet tokens (`3Di`), continuous confidence weights `alpha_i = 0.58 * conf_i`, and Bayesian-shrunk evolutionary PSSM residuals (`0.5 * p_BLOSUM62 + 0.5 * p_ESM`) quantized into `2 B/res` RVQ-4×16 codes. Query frames and `1,050`-nt (`525`-nt step) window embeddings are computed in a single forward pass.
2. **Block-Sharded `mmap` v2 Index & PQ-60 Embeddings (`engine.py`, `quantize.py`):** Each block (`--block-aa`, default `250M` AA) stores `5 B/res` hot DP arrays (`t_aa`, `t_3di`, `t_rvq`, `t_bias`) plus `60 B/target` PQ-60 product-quantized dense embeddings (`60` sub-vectors × `256` centroids, `16×` smaller than `fp16`), eliminating persistent `36 B/res` CSR storage on disk.
3. **Transient DB-Scaled Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** Builds 4 spaced M11 + 2 3Di CSR tables transiently in parallel C++ with `uint32` target positions and one uniform seed-key load rule for both alphabets: choose the smallest `w` with `n_aa / |Sigma|^w <= 256` (`M11`: `w=6` `<= 453.5M` AA, `w=7` `<= 4.99B` AA into `2^22` hashed buckets, `w=8` above into `2^23` buckets; `3Di`: `w=5` `<= 819.2M` AA, `w=6` above into `2^23` buckets; `max_df = clip(n_aa // 40_000, 4096, 2_000_000)`). GPU CUDA, C++ OpenMP/`std::thread`, and Numba execute the same 2-pass order-independent accumulator (`u >= 2.0`, ungapped X-drop `5.5`, `b1 >= 2.8` pass-1 filter, secondary-diagonal window `4 <= |d - d1| <= 60`, `b1 + 0.65 * b2^2 / (b2 + 2.8)`, `min_u = 4.2`) with deterministic `(score desc, tid asc)` top-`K` (`128` sparse + `48` PQ-60 dense per window; one-shot extension up to `max_target_seqs` when the 128th sparse candidate passes `min(evalue, 1e-3)`).
4. **Native Frameshift DP, Batched Chaining & Exact `float32` Rescore (`dp.py`, `engine.py`):** Runs dual-channel Gotoh Smith-Waterman (`go = 3.8`, `ge = 0.55`, `fs = 4.2`, `stop_pen = -1.8` symmetric across query & target stops) in `q_stride = 3` (`blastx`) or native `q_stride = 1` (`blastp`, `3×` fewer cells, `fs = 500`, `stop_pen = -500`). Saturated pairs (`>= 480` nats on GPU `fp16` or `>= 900` nats on CPU `int16`) are rescored in exact `float32`. Collinear hits across adjacent windows (span `<= 15,000` nt, query gap `<= 360` nt, target gap `>= -60` AA, diagonal consistency `<= 120` AA) are chained via batched GPU/C++ traceback.
5. **Continuous 3-Layer Statistical Calibration (`evalue.py`):**
   - **Smooth Renewal Edge Correction:** `L_eff(L, mu) = (L - mu)*Phi(z) + sig*phi(z) + L/(L + mu)` (`z = (L - mu)/sqrt(max(1, mu))`, zero hard length clamps).
   - **Layer 1 (Per-Window Bartlett `tau_LR`):** Continuous Dirichlet-shrunk autocorrelation inflation computed on each surviving window's actual residue span (`pair_len`).
   - **Layer 2 (Ungated Compositional Adjustment):** Exact Yu–Altschul MGF (evolutionary; `10.0` total Dirichlet pseudocounts, `0.05` non-negative expectation floor) and exact Product-MGF (joint, using pair-specific Dirichlet-shrunk AA & 3Di compositions and full DP bidirectional bias, `0.30` ratio floor) with zero KL gates.
   - **Layer 3 (Per-Window Reverse-Target Null & Two-Distribution EVD):** Separate `(lam0, K0)` (untrimmed Gumbel-IQR) and `(lam_rev, K_rev)` (untrimmed pairwise `Q vs rev(T)` grid MLE) fitted independently for `blastx` and `blastp`, using per-window length `pair_len` for `mu_rev` (`E_final >= E_nom` exact branch-and-bound).

### Fixed Algorithmic Constants Audit

| Component | Constant(s) | Value | Justification |
|---|---|---|---|
| **Scoring** | `go`, `ge`, `fs`, `stop_pen`, `w_3di_max`, `blastp fs/stop` | `3.8`, `0.55`, `4.2`, `-1.8`, `0.58`, `500 / -500` | Standard log-odds gap/frameshift/stop penalties; `alp_dual.json` calibrated for these exact values |
| **3Di Comp-Bias** | `scale`, `half_win`, `global_bg` | `0.95`, `20`, `-0.60` | Local query/target 3Di background subtraction along each reading frame |
| **Windowing** | `WINDOW_SIZE_NT`, `WINDOW_STEP_NT` | `1050` nt, `525` nt | Uniform tiling for arbitrary query lengths; matches transformer context window |
| **Block Indexing** | `DEFAULT_BLOCK_AA_LIMIT`, `PQ_M`, `PQ_K` | `250M` AA, `60`, `256` | Bounds block hot DP store to `~1.25 GB` and embeddings to `60 B/target` (`16×` compression) |
| **Seed Load Law** | `_TARGET_SEED_BUCKET_LOAD`, `max_df` | `256`, `clip(n_aa // 40_000, 4096, 2M)` | Uniform `n_aa / |Sigma|^w <= 256` rule across M11 (`w in [6,8]`) and 3Di (`w in [5,6]`) |
| **Prefilter** | `SPARSE_TOP_K`, `DENSE_TOP_K`, `min_u`, `xdrop`, `b1_min`, `diag_win`, `b2_blend`, `ext_thr` | `128`, `48`, `4.2`, `5.5`, `2.8`, `4..60`, `0.65*b2^2/(b2+2.8)`, `min(evalue, 1e-3)` | Order-independent 2-pass sparse + PQ-60 dense retrieval with one-shot extension on saturated windows |
| **Chaining & Modes** | `max_span_nt`, `max_q_gap_nt`, `min_t_gap_aa`, `max_diag_diff_aa`, `overlap`, `tblast* slack/cap` | `15000`, `360`, `-60`, `120`, `0.50`, `1.1 / 1.2 / 5000` | Collinear multi-window chaining, non-overlapping multi-HSP dedup, and `tblastn`/`tblastx` inner bounds |
| **FP32 Rescore** | GPU `fp16` / CPU `int16` rescore thresholds | `480.0` / `900.0` nats | Automatic exact `float32` rescoring before half-precision step quantization or `int16` saturation |
| **Calibration** | `H_B62`, `H_joint`, `pseudocounts`, `ya_floor`, `jnt_floor`, `tau_weights` | `0.3863`, `0.2991`, `10.0`, `0.05`, `0.30`, `2.05 / 2.5 / 14.0` | Analytical Karlin-Altschul entropies; continuous Dirichlet shrinkage & MGF domain guards |
| **GPU Runtime** | `n_ctas` cap, VRAM margins (`DP` / `CSR`), seed tile | `<= 264`, `+2 GiB` / `+3 GiB`, `1024` | Hardware occupancy and OOM guards; transparent fallback to identical C++ OpenMP/`std::thread` |

---

## Benchmarks

Every number below is generated directly from `benchmarks/scorecard.json` (measured on 1× NVIDIA H100 80GB + 32-core CPU against real installed incumbents).

### 1. Remote Homology Sensitivity (SCOPe40 Dev & Blind-1 Held-Out Folds)

| Benchmark | Metric | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | Foldseek-ProstT5 | **PARALLAX v0.8.0** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (`2,000q -> 23,352t` incl. decoys) | Fam / SF / Fold / Twi | 0.404 / 0.195 / 0.0003 / 0.128 | 0.420 / 0.205 / 0.0003 / 0.133 | 0.365 / 0.179 / 0.0007 / 0.118 | 0.387 / 0.193 / 0.0005 / 0.126 | — | **0.620 / 0.376 / 0.0159 / 0.243** (`112.9 q/s`) |
| **Dev SCOPe40 Decoys** | Queries @ `1e-3 / 1e-5 / 1e-10` | `3 / 0 / 0` | `7 / 1 / 0` | `2 / 0 / 0` | `3 / 0 / 0` | — | **`10 / 0 / 0`** |
| **Blind-1 `blastx`** (`1,000q -> 6,658t`, 251 folds) | Fam / SF / Fold (Decoys) | 0.407 / 0.204 / 0.0003 (—) | 0.432 / 0.220 / 0.0006 (`7 / —`) | 0.365 / 0.176 / 0.0005 (—) | 0.408 / 0.202 / 0.0006 (—) | — | **0.688 / 0.446 / 0.0120** (`0 / 0`) |
| **Blind-1 `blastp`** (`1,000q -> 6,658t`, 251 folds) | Fam / SF / Fold (Time · Decoys) | 0.405 / 0.201 / 0.0003 (`3.49 s` · `2/1`) | — | 0.381 / 0.182 / 0.0006 (`1.54 s` · `0/0`) | — | 0.856 / 0.672 / 0.091 (`458 s` CPU enc / `2.41 s` search · `30/3`) | **0.694 / 0.450 / 0.0132 (`1.57 s` · `0/0`)** |

*Same-version `v0.8.0` Dev SCOPe40 ablations:* Sequence-profile only `0.368 / 0.179` (`1` decoy) → Sparse CSR + 3Di without PQ-60 dense `0.619 / 0.374` (`10` decoys) → Full `PARALLAX v0.8.0` **`0.620 / 0.376`** (`10` decoys); without Layer-3 reverse-target null `0.618 / 0.372` (`65` decoys — `6.5×` more decoy false hits!); without Layer-2 compositional adjustment `0.622 / 0.376` (`12` decoys).

### 2. Short Reads, Long Noisy Frameshifts, Viral Fossils & Null Calibration

| Benchmark | Metric | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.8.0** |
|---|---|---:|---:|---:|---:|---:|
| **Dev 150 bp** | Top-1 SF / `F1@1e-3` (Prec) | 0.569 / 0.589 (99.8%) | 0.575 / 0.595 (99.8%) | 0.549 / 0.581 (99.7%) | 0.581 / 0.573 (99.8%) | **0.657** / 0.576 (**100.0%**) |
| **Dev 300 bp** | Top-1 SF / `F1@1e-3` (Prec) | 0.768 / 0.829 (99.9%) | 0.790 / 0.838 (99.9%) | 0.752 / 0.809 (99.9%) | 0.762 / 0.817 (99.7%) | **0.841 / 0.852** (99.8%) |
| **Blind-1 150 bp** | Top-1 SF / `F1@1e-3` (Prec) | 0.577 / 0.639 (99.8%) | 0.580 / 0.650 (99.8%) | 0.597 / 0.629 (99.8%) | 0.620 / 0.652 (99.8%) | **0.707** / 0.626 (**100.0%**) |
| **Dev Long `fs05` (0.5% indel)** | Non-Self SF · Cov · FP | 0.633 · 0.737 · 0.00% | 0.725 · 0.998 · 0.00% | 0.592 · 0.823 · 0.00% | 0.653 · 0.792 · 0.00% | **0.732 · 0.999** · 2.67% |
| **Dev Long `fs20` (2.0% indel)** | Non-Self SF · Cov · FP | 0.385 · 0.657 · 0.33% | 0.593 · 0.994 · 0.33% | 0.398 · 0.881 · 0.00% | 0.430 · 0.833 · 0.00% | **0.635 · 0.996 · 0.00%** |
| **Dev Long `fs50` (5.0% indel)** | Non-Self SF · Cov · FP | 0.108 · 0.547 · 0.00% | 0.352 · 0.985 · 0.00% | 0.147 · 0.909 · 0.00% | 0.170 · 0.868 · 0.00% | **0.380 · 0.990 · 0.00%** |
| **Blind-1 Long `fs20`** | Non-Self SF · Cov · FP | 0.420 · 0.651 · 0.00% | 0.602 · 0.993 · 0.00% | 0.408 · 0.875 · 0.00% | 0.455 · 0.846 · 0.00% | **0.630 · 0.997 · 0.00%** |
| **Dev Viral Fossils (EVEs)** | AUPRC · `Rec@1e-5` · FP/Mb · Cov | 0.9434 · 0.733 · 0.00 · 0.591 | 0.9998 · 0.987 · 0.00 · 0.968 | 0.8438 · 0.680 · 0.00 · 0.601 | 0.9729 · 0.827 · 0.00 · 0.622 | **0.9986 · 0.973** · 0.14 · 0.958 |
| **Blind-2 Chr III EVEs** | AUPRC · `Rec@1e-5` · FP/Mb · Cov | 0.7600 · 0.720 · 0.00 · 0.550 | 0.8800 · 0.840 · 0.00 · 0.818 | 0.7987 · 0.720 · 0.00 · 0.599 | 0.8800 · 0.760 · 0.00 · 0.607 | **0.9534 · 0.840 · 0.000 · 0.821** |
| **5,000q Adversarial Null** | FP @ `1e-1 / 1e-3 / 1e-5` | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | **0.14% / 0.00% / 0.00%** |

### 3. Proteome-Scale (Exact Same 570,865-Protein Swiss-Prot DB & Host) & Real Biological Queries

| Tool | Index Disk | Index Build | 10,000q Throughput | Blind-3 *S. pombe* (`1,000` genes) Disc@1e-5 · MeanQcov · Time | Blind-4 Viral (`500` genomes) Disc@1e-5 · MeanQcov · Time |
|---|---:|---:|---:|---:|---:|
| **DIAMOND `--fast`** | — | — | `6,473 q/s` | — | — |
| **DIAMOND `--ultra`** | — | — | `203.6 q/s` | `0.608` · `0.727` · `31.1 s` | `0.802` · `0.825` · `25.8 s` |
| **DIAMOND `--ultra -F 15`** | — | — | `124.0 q/s` | `0.630` · `0.762` · `71.0 s` | `0.806` · `0.835` · `55.1 s` |
| **MMseqs2 `-s 7.5`** | — | — | `232.9 q/s` | `0.600` · `0.750` · `15.3 s` | `0.806` · `0.828` · `10.5 s` |
| **NCBI `blastx`** | — | — | `21.4 q/s` *(500q)* | — | — |
| **`PARALLAX v0.8.0`** | **`1.085 GB`** | `362.7 s` *(resumable)* | **`53.9 q/s`** (`185.6 s`, incl. `18.9 s` CSR) | **`0.611` · `0.779`** (`#1` cov) · `94.0 s` | **`0.802` · `0.843`** (`#1` cov) · `57.4 s` |

*Production-scale engineering proofs (measured live on H100, recorded in `benchmarks/scorecard.json`):*
- **Streaming O(1)-RAM Queries:** `10,000` vs `100,000` 150-bp reads (`chunk_nt = 3M`, `.tsv.gz` output): identical peak RSS (`+0.000 GB` growth across `10×` read count).
- **Multi-Block Sharding & Fingerprinted Resume:** 7-block Dev SCOPe40 index resumes in `0.051 s` (`Fam 0.6263 / SF 0.3761` vs 1-block `0.6204 / 0.3758`) with `0` leaked host/GPU block caches after search.
- **Cross-Window Chaining & Genetic Codes:** `2,400`-nt (`800`-AA) test gene chains across 3 windows into `800 AA / 100.0%` coverage; Mycoplasma Table 4 gene with 16 `TGA` (`W`) codons jumps from `93.33%` (`16` mismatches, `390.4` bits) under Table 1 to `100.0%` (`0` mismatches, `397.5` bits) under `--genetic-code 4`.

---

## Known Limitations & Honest Tradeoffs

1. **Throughput vs Pure Sequence Aligners & CPU-Only Encoding:** On 571k Swiss-Prot (`207M` AA), `PARALLAX v0.8.0` runs at `53.9 q/s` (`2.5×` faster than NCBI `blastx`, slower than DIAMOND `--ultra -F 15` at `124.0 q/s` and MMseqs2 `-s 7.5` at `232.9 q/s`) because every query is encoded through ESM-2 35M and transient CSR tables + batched chaining run per search. Building proteome-scale indexes on 65M+ UniRef50 requires GPU compute (estimated `~12 h` on 1× H100; impractical on CPU-only hosts).
2. **Posting Cap on Highly Repetitive 3Di 5-mers:** Under the uniform seed-key load rule (`n_aa / |Sigma|^w <= 256`), blocks `<= 250M` AA use exact `w_m11 = 6` and `w_3di = 5` with `max_df = max(4096, n_aa // 40_000)` (`5,169` at 207M AA). Because helix/sheet 3Di 5-mers are Markov-correlated, repetitive structural 5-mers exceed `max_df` at proteome scale; rare-word M11 seeds and PQ-60 dense retrieval carry recall on those regions.
3. **Chained HSP Bitscores:** Cross-window collinear chaining (`_chain_and_emit_chunk`) re-runs exact Gotoh traceback over the merged query span to report full-length coordinates, `length`, `pident`, and `qcovhsp`, while retaining the best single-window bitscore/E-value as a conservative lower bound (avoiding uncalibrated full-contig reverse-DP).
4. **Block-Partition Sensitivity:** Each mmap block (`--block-aa`) receives its own `128 + 48` candidate budget and block-sized seed weight; splitting a database into smaller blocks can increase sensitivity slightly (e.g. `Fam 0.626` at 7 blocks vs `0.620` at 1 block on SCOPe40) at proportionally higher DP cost.
5. **Short-Read `150 bp` `E <= 1e-3` Recall vs Precision:** `PARALLAX v0.8.0` raises 150 bp `F1@1e-3` to `0.576 / 0.626` at `100.0%` precision (`0` FPs) and leads all incumbents by `+7.7 pp` (Dev) and `+8.7 pp` (Blind-1) on Top-1 SF accuracy (`0.657 / 0.707`), while trailing DIAMOND `--ultra -F 15` (`0.595 / 0.650`) and NCBI `blastx` (`0.652` on Blind-1) on `E <= 1e-3` F1 due to conservative untrimmed joint-channel calibration.
6. **Other Honest Tradeoffs:** `long_fs05` false-positive read rate at `E <= 1e-3` is `2.67%` (vs `0.00%` on `fs20`/`fs50` and `0.00–0.33%` for incumbents); below the `480` / `900`-nat `fp32` rescore thresholds, GPU `fp16` and CPU `int16` incur small quantization error (`~0.5–2.5` nats near the threshold); the `1 < E <= 10` loose tail on random queries can return excess weak hits (`E <= 1e-3` is strictly `0 / 5,000`); and both PARALLAX's ESM-2 35M encoder and Foldseek's ProstT5 encoder were pretrained on UniRef50 (which overlaps SCOPe40 sequence space), whereas PARALLAX's 3Di/RVQ heads and 3Di matrix were distilled strictly excluding all SCOPe40 Dev/Blind and viral-fossil targets.

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.8.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
