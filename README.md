# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.8.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.8.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**Structural–evolutionary sequence alignment for `blastx`, `blastp`, `tblastn` and `tblastx`, with zero tuning knobs (v0.8.0).**

https://github.com/user-attachments/assets/7190f98a-79b9-4858-a4a3-3414acacf766

*PARALLAX v0.1.0 — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

PARALLAX finds remote homologs that amino-acid-only search misses. A distilled 35M-parameter protein language model predicts a structural alphabet (3Di) and an evolutionary profile for every residue, and a frameshift-aware aligner scores sequence and structure together.

It translates DNA/RNA with 18 NCBI genetic codes, streams FASTA, FASTQ, gzip or `stdin`, and writes standard 12-column BLAST tabular output (`outfmt 6`). One default setting covers every mode; there are no sensitivity tiers.

- **Higher remote-homology sensitivity** than any amino-acid tool on blind held-out SCOPe40 folds (family 0.688 vs 0.432 for the best).
- **Protein search 2.23× faster than DIAMOND `--ultra`**, at higher sensitivity.
- **Viral fossils on held-out chromosome III:** AUPRC 0.9534 with 0.000 false positives per Mb.
- **Calibrated E-values:** 0.14% false hits at E ≤ 1e-1 on a 5,000-query adversarial null, 0.00% at 1e-3.

![PARALLAX remote homology benchmarks](figures/fig1_remote_homology_pareto.png)

*Plate rendered on v0.7.0; it will be refreshed for v0.8.0. Every number in this README is from the v0.8.0 benchmark run.*

## Install

```bash
pip install parallax-align

# Optional: compile host AVX2/AVX-512 and CUDA sm_80/sm_90 kernels for maximum speed
parallax build-native --cuda-arch auto
```

Wheels ship a precompiled multi-core C++ library for Linux (x86_64, aarch64) and macOS (arm64, x86_64), so no compiler is needed.

MIT-licensed weights (~125 MB) download once from the [v0.8.0 release](https://github.com/openevidence/parallax/releases/tag/v0.8.0), are checked by SHA-256, and then load fully offline. On air-gapped clusters, extract `parallax_esm35m_v0.8.0.tar.gz` and set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m_v08` (or pass `--model-dir`).

## Quick start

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

## What's new in v0.8.0

- **8.3× smaller index:** block-sharded memory-mapped databases take 1.085 GB for 570,865-target Swiss-Prot (9.04 GB in v0.7.1), with resumable builds.
- **Constant-memory streaming:** peak RSS grows +0.000 GB from 10k to 100k reads.
- **Cross-window chaining for `blastx`:** mean query coverage rises from 0.672 to 0.779 on *S. pombe* genes and from 0.725 to 0.843 on viral genomes.
- **Native stride-1 `blastp`** with its own E-value calibration: 1.57 s for 1,000 blind queries.
- **Sharper calibration and a fuller CLI:** 0.000 FP/Mb on chromosome III (0.470 in v0.7.0), exact float32 rescoring of saturated alignments, and `--genetic-code` with 18 NCBI tables.

Full release notes: [CHANGELOG.md](CHANGELOG.md).

## Benchmarks

Head-to-head on identical hardware (one H100 80 GB + 32-core CPU) against DIAMOND 2.2.9, MMseqs2 15-6f452, NCBI BLAST+ 2.17.0 and, for protein queries, Foldseek-ProstT5. PARALLAX runs its single default setting.

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.8.0** |
|---|---:|---:|---:|---:|---:|
| Blind SCOPe40 `blastx`, 251 folds (Fam / SF / Fold) | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.688 / 0.446 / 0.0120** |
| Blind SCOPe40 `blastp`, 251 folds (Fam / SF / Fold, time) | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (1.54 s) | — | **0.694 / 0.450 / 0.0132 (1.57 s)** |
| 150 bp short reads, top-1 SF (Dev / Blind) | 0.569 / 0.577 | 0.575 / 0.580 | 0.549 / 0.597 | 0.581 / 0.620 | **0.657 / 0.707** |
| Long reads, 2% indels, non-self SF (Dev / Blind) | 0.385 / 0.420 | 0.593 / 0.602 | 0.398 / 0.408 | 0.430 / 0.455 | **0.635 / 0.630** |
| Held-out viral fossils, chr III (AUPRC · FP/Mb) | 0.7600 · 0.00 | 0.8800 · 0.00 | 0.7987 · 0.00 | 0.8800 · 0.00 | **0.9534 · 0.000** |
| 5,000-query null, false hits at E ≤ 1e-1 | 0.72% | 3.06% | 1.48% | 2.22% | **0.14%** |
| Swiss-Prot 570,865 targets, queries/s | 203.6 | 124.0 | **232.9** | 21.4 | 53.9 |
| Real genes, mean query coverage (*S. pombe* / viral) | 0.727 / 0.825 | 0.762 / 0.835 | 0.750 / 0.828 | — | **0.779 / 0.843** |

Foldseek-ProstT5, a protein-only structural search, scores higher on blind `blastp` (0.856 / 0.672 / 0.091) but takes 458 s including CPU encoding and returns 30/3 decoy hits, vs 0/0 for PARALLAX.

<details><summary>Full benchmark tables</summary>

**Remote homology (SCOPe40 development set and blind held-out folds)**

| Benchmark | Metric | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | Foldseek-ProstT5 | **PARALLAX v0.8.0** |
|---|---|---:|---:|---:|---:|---:|---:|
| Dev `blastx` (2,000 queries vs 23,352 targets incl. decoys) | Fam / SF / Fold / Twi | 0.404 / 0.195 / 0.0003 / 0.128 | 0.420 / 0.205 / 0.0003 / 0.133 | 0.365 / 0.179 / 0.0007 / 0.118 | 0.387 / 0.193 / 0.0005 / 0.126 | — | **0.620 / 0.376 / 0.0159 / 0.243** (112.9 q/s) |
| Dev decoys | Queries at E 1e-3 / 1e-5 / 1e-10 | 3 / 0 / 0 | 7 / 1 / 0 | 2 / 0 / 0 | 3 / 0 / 0 | — | 10 / 0 / 0 |
| Blind `blastx` (1,000 vs 6,658, 251 folds) | Fam / SF / Fold (decoys) | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 (7 / —) | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | — | **0.688 / 0.446 / 0.0120** (0 / 0) |
| Blind `blastp` (1,000 vs 6,658, 251 folds) | Fam / SF / Fold (time · decoys) | 0.405 / 0.201 / 0.0003 (3.49 s · 2/1) | — | 0.381 / 0.182 / 0.0006 (1.54 s · 0/0) | — | 0.856 / 0.672 / 0.091 (458 s CPU enc / 2.41 s search · 30/3) | **0.694 / 0.450 / 0.0132** (1.57 s · 0/0) |

Ablations on the development set (Fam / SF, decoys): sequence profile only 0.368 / 0.179 (1); sparse seeds + 3Di without dense retrieval 0.619 / 0.374 (10); full PARALLAX 0.620 / 0.376 (10). Without the reverse-target null: 0.618 / 0.372 with 65 decoys, 6.5× more. Without compositional adjustment: 0.622 / 0.376 (12).

**Short reads, long noisy reads, viral fossils and null calibration**

| Benchmark | Metric | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.8.0** |
|---|---|---:|---:|---:|---:|---:|
| Dev 150 bp | Top-1 SF / F1@1e-3 (precision) | 0.569 / 0.589 (99.8%) | 0.575 / 0.595 (99.8%) | 0.549 / 0.581 (99.7%) | 0.581 / 0.573 (99.8%) | **0.657** / 0.576 (**100.0%**) |
| Dev 300 bp | Top-1 SF / F1@1e-3 (precision) | 0.768 / 0.829 (99.9%) | 0.790 / 0.838 (99.9%) | 0.752 / 0.809 (99.9%) | 0.762 / 0.817 (99.7%) | **0.841 / 0.852** (99.8%) |
| Blind 150 bp | Top-1 SF / F1@1e-3 (precision) | 0.577 / 0.639 (99.8%) | 0.580 / 0.650 (99.8%) | 0.597 / 0.629 (99.8%) | 0.620 / 0.652 (99.8%) | **0.707** / 0.626 (**100.0%**) |
| Dev long, 0.5% indels | Non-self SF · cov · FP | 0.633 · 0.737 · 0.00% | 0.725 · 0.998 · 0.00% | 0.592 · 0.823 · 0.00% | 0.653 · 0.792 · 0.00% | **0.732 · 0.999** · 2.67% |
| Dev long, 2.0% indels | Non-self SF · cov · FP | 0.385 · 0.657 · 0.33% | 0.593 · 0.994 · 0.33% | 0.398 · 0.881 · 0.00% | 0.430 · 0.833 · 0.00% | **0.635 · 0.996 · 0.00%** |
| Dev long, 5.0% indels | Non-self SF · cov · FP | 0.108 · 0.547 · 0.00% | 0.352 · 0.985 · 0.00% | 0.147 · 0.909 · 0.00% | 0.170 · 0.868 · 0.00% | **0.380 · 0.990 · 0.00%** |
| Blind long, 2.0% indels | Non-self SF · cov · FP | 0.420 · 0.651 · 0.00% | 0.602 · 0.993 · 0.00% | 0.408 · 0.875 · 0.00% | 0.455 · 0.846 · 0.00% | **0.630 · 0.997 · 0.00%** |
| Dev viral fossils | AUPRC · Rec@1e-5 · FP/Mb · cov | 0.9434 · 0.733 · 0.00 · 0.591 | 0.9998 · 0.987 · 0.00 · 0.968 | 0.8438 · 0.680 · 0.00 · 0.601 | 0.9729 · 0.827 · 0.00 · 0.622 | **0.9986 · 0.973** · 0.14 · 0.958 |
| Blind chr III viral fossils | AUPRC · Rec@1e-5 · FP/Mb · cov | 0.7600 · 0.720 · 0.00 · 0.550 | 0.8800 · 0.840 · 0.00 · 0.818 | 0.7987 · 0.720 · 0.00 · 0.599 | 0.8800 · 0.760 · 0.00 · 0.607 | **0.9534 · 0.840 · 0.000 · 0.821** |
| 5,000-query adversarial null | FP at E 1e-1 / 1e-3 / 1e-5 | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | **0.14% / 0.00% / 0.00%** |

**Proteome scale (same 570,865-protein Swiss-Prot database and host) and real genes**

| Tool | Index disk | Index build | 10,000-query throughput | *S. pombe*, 1,000 genes: Disc@1e-5 · mean qcov · time | Viral, 500 genomes: Disc@1e-5 · mean qcov · time |
|---|---:|---:|---:|---:|---:|
| DIAMOND `--fast` | — | — | 6,473 q/s | — | — |
| DIAMOND `--ultra` | — | — | 203.6 q/s | 0.608 · 0.727 · 31.1 s | 0.802 · 0.825 · 25.8 s |
| DIAMOND `--ultra -F 15` | — | — | 124.0 q/s | 0.630 · 0.762 · 71.0 s | 0.806 · 0.835 · 55.1 s |
| MMseqs2 `-s 7.5` | — | — | 232.9 q/s | 0.600 · 0.750 · 15.3 s | 0.806 · 0.828 · 10.5 s |
| NCBI `blastx` | — | — | 21.4 q/s (500 queries) | — | — |
| **PARALLAX v0.8.0** | **1.085 GB** | 362.7 s (resumable) | 53.9 q/s (185.6 s, incl. 18.9 s seeding) | **0.611 · 0.779** · 94.0 s | **0.802 · 0.843** · 57.4 s |

- **Streaming:** 10,000 vs 100,000 150-bp reads give identical peak RSS (+0.000 GB across 10× more reads).
- **Sharding and resume:** a 7-block index resumes in 0.051 s (Fam 0.6263 / SF 0.3761 vs 0.6204 / 0.3758 for one block), with 0 leaked block caches.
- **Chaining and genetic codes:** a 2,400-nt (800-aa) test gene chains across 3 windows to 800 aa at 100.0% coverage. A *Mycoplasma* gene with 16 TGA (W) codons goes from 93.33% identity (16 mismatches, 390.4 bits) under Table 1 to 100.0% (0 mismatches, 397.5 bits) with `--genetic-code 4`.

</details>

## How it works

1. **Encode.** A distilled 35M-parameter ESM-2 model reads each query frame in one pass and predicts per-residue 3Di structural tokens, confidence weights and a shrunk evolutionary profile.
2. **Index.** Targets are stored as 5 bytes per residue for alignment plus a 60-byte compressed embedding per protein, in memory-mapped blocks.
3. **Seed.** Spaced amino-acid and 3Di seeds plus dense embedding retrieval pick candidates, with seed length set by one load rule that scales with database size.
4. **Align.** A dual-channel Smith-Waterman with native frameshift and stop-codon states aligns each candidate; collinear hits across windows are chained.
5. **Calibrate.** Smooth edge correction, compositional adjustment and a reverse-target null fit separate extreme-value statistics for `blastx` and `blastp`.

<details><summary>Method details</summary>

- **Encoder (`esm3di.py`):** pure-MIT ESM-2 35M weights loaded offline. Confidence weights are `alpha_i = 0.58 * conf_i`; profiles are `0.5 * p_BLOSUM62 + 0.5 * p_ESM`, quantized to 2 B/res RVQ-4×16 codes. Windows are 1,050 nt with a 525-nt step.
- **Index (`engine.py`, `quantize.py`):** each block (`--block-aa`, default 250M aa) stores 5 B/res DP arrays (`t_aa`, `t_3di`, `t_rvq`, `t_bias`) and 60 B/target PQ-60 embeddings (60 sub-vectors × 256 centroids, 16× smaller than fp16). No persistent 36 B/res CSR tables.
- **Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** 4 spaced M11 + 2 3Di tables built transiently with `uint32` positions. Seed length is the smallest w with n_aa / A^w ≤ 256, where A is the alphabet size. GPU, C++ and Numba run the same order-independent 2-pass accumulator and keep a deterministic top 128 sparse + 48 dense candidates per window, extended once up to `max_target_seqs` when the 128th candidate passes `min(evalue, 1e-3)`.
- **Alignment (`dp.py`, `engine.py`):** Gotoh Smith-Waterman (`go = 3.8`, `ge = 0.55`, `fs = 4.2`, `stop_pen = -1.8`) at query stride 3 (`blastx`) or 1 (`blastp`, 3× fewer cells). Pairs at ≥ 480 nats (GPU fp16) or ≥ 900 nats (CPU int16) are rescored in float32. Chaining allows spans ≤ 15,000 nt, query gaps ≤ 360 nt, target gaps ≥ -60 aa and diagonal drift ≤ 120 aa.
- **Calibration (`evalue.py`):** smooth renewal edge correction with no hard length clamps; per-window Bartlett autocorrelation inflation; ungated Yu–Altschul and product-MGF compositional adjustment; and separate (λ, K) fits for the forward and reverse-target null in each mode.

</details>

<details><summary>Fixed internal constants</summary>

| Component | Constants | Values | Purpose |
|---|---|---|---|
| Scoring | `go`, `ge`, `fs`, `stop_pen`, `w_3di_max`, `blastp fs/stop` | 3.8, 0.55, 4.2, -1.8, 0.58, 500 / -500 | Standard gap, frameshift and stop penalties; `alp_dual.json` is calibrated for these values |
| 3Di composition bias | `scale`, `half_win`, `global_bg` | 0.95, 20, -0.60 | Local 3Di background subtraction along each frame |
| Windowing | `WINDOW_SIZE_NT`, `WINDOW_STEP_NT` | 1050 nt, 525 nt | Uniform tiling matched to the encoder context |
| Block index | `DEFAULT_BLOCK_AA_LIMIT`, `PQ_M`, `PQ_K` | 250M aa, 60, 256 | Caps a block's DP store at ~1.25 GB; 60 B/target embeddings (16× compression) |
| Seed load rule | `_TARGET_SEED_BUCKET_LOAD`, `max_df` | 256, `clip(n_aa // 40_000, 4096, 2M)` | One rule for M11 (w from 6 to 8) and 3Di (w from 5 to 6) |
| Prefilter | `SPARSE_TOP_K`, `DENSE_TOP_K`, `min_u`, `xdrop`, `b1_min`, `diag_win`, `ext_thr` | 128, 48, 4.2, 5.5, 2.8, 4..60, `min(evalue, 1e-3)` | Order-independent sparse + dense retrieval with one-shot extension |
| Chaining | `max_span_nt`, `max_q_gap_nt`, `min_t_gap_aa`, `max_diag_diff_aa`, `overlap`, `tblast*` slack/cap | 15000, 360, -60, 120, 0.50, 1.1 / 1.2 / 5000 | Multi-window chaining and multi-HSP deduplication |
| Float32 rescore | GPU fp16 / CPU int16 thresholds | 480.0 / 900.0 nats | Rescore before quantization error or saturation |
| Calibration | `H_B62`, `H_joint`, `pseudocounts`, `ya_floor`, `jnt_floor`, `tau_weights` | 0.3863, 0.2991, 10.0, 0.05, 0.30, 2.05 / 2.5 / 14.0 | Karlin-Altschul entropies, Dirichlet shrinkage and MGF guards |
| GPU runtime | `n_ctas` cap, VRAM margins (DP / CSR), seed tile | ≤ 264, +2 GiB / +3 GiB, 1024 | Occupancy and out-of-memory guards, with identical CPU fallback |

</details>

## Limitations

- **Slower than pure sequence aligners:** 53.9 queries/s on Swiss-Prot (2.5× NCBI `blastx`) vs 124.0 for DIAMOND `--ultra -F 15` and 232.9 for MMseqs2, because every query runs through the encoder.
- **Large indexes need a GPU:** indexing 65M+ UniRef50 sequences is estimated at ~12 h on one H100 and is impractical on CPU only.
- **Short-read F1 at E ≤ 1e-3:** 0.576 / 0.626 at 100.0% precision trails DIAMOND `--ultra -F 15` (0.595 / 0.650), even though top-1 accuracy leads.
- **Chained hits keep a conservative score:** chained alignments report full-length coordinates but the best single-window bit score and E-value.
- **Pretraining overlap:** the ESM-2 encoder (like Foldseek's ProstT5) was pretrained on UniRef50, which overlaps SCOPe40; the 3Di heads were distilled excluding all benchmark targets.

<details><summary>Full trade-off details</summary>

- **Repetitive 3Di seeds:** at 207M aa, blocks use `w_m11 = 6` and `w_3di = 5` with `max_df = max(4096, n_aa // 40_000)` (5,169). Repetitive helix/sheet 3Di 5-mers exceed this cap at proteome scale; rare M11 seeds and dense retrieval carry recall there.
- **Block partition:** each block gets its own 128 + 48 candidate budget, so smaller blocks can raise sensitivity slightly (Fam 0.626 at 7 blocks vs 0.620 at 1 block) at higher DP cost.
- **Short reads:** PARALLAX leads top-1 SF by +7.7 pp (Dev) and +8.7 pp (Blind) at 0.657 / 0.707, but trails NCBI `blastx` (0.652 on Blind) on E ≤ 1e-3 F1 because of conservative untrimmed joint-channel calibration.
- **Low-indel long reads:** the false-positive read rate at E ≤ 1e-3 is 2.67% at 0.5% indels, vs 0.00% at 2% and 5% and 0.00–0.33% for incumbents.
- **Precision:** below the 480 / 900-nat rescore thresholds, GPU fp16 and CPU int16 carry small quantization error (~0.5–2.5 nats near the threshold).
- **Loose E-value tail:** for 1 < E ≤ 10, random queries can return excess weak hits (E ≤ 1e-3 is 0 / 5,000).

</details>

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
