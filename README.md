# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.6.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.6.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers), three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). One continuous, unified pipeline runs identically across all database sizes (exact default `seed_stride=1` everywhere) and query lengths—combining uniform 1-hit 4-shape spaced `6-M11` + 2-shape `5-3Di` GPU/CPU seeding, single-pass always-on dense embedding retrieval, native frameshift and stop-codon dynamic programming, exact two-distribution E-value calibration, and continuous ungated compositional adjustment—writing standard 12-column BLAST tabular (`outfmt 6`) output.

https://github.com/user-attachments/assets/7190f98a-79b9-4858-a4a3-3414acacf766

*PARALLAX v0.1.0 — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## Benchmarks at a Glance (`v0.6.0`)

Head-to-head on identical hardware (**1× NVIDIA H100 80GB + 32-core CPU**) against **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, and **NCBI BLAST+ 2.17.0** using PARALLAX's single unified default (`seed_stride=1`, zero tuning knobs; [Full benchmarks ↓](#benchmarks)):

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.6.0** |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.690 / 0.448 / 0.0123** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (**1.54 s**) | — | **0.708 / 0.461 / 0.0159** (2.17 s) |
| **Short 150 bp (Dev / Blind): Top-1 SF (`E ≤ 1e-3` F1)** | 0.569 (0.589) / 0.577 (0.639) | 0.575 (**0.595**) / 0.580 (0.650) | 0.549 (0.581) / 0.597 (0.629) | 0.581 (0.573) / 0.620 (**0.652**) | **0.658** (0.557) / **0.706** (0.617) |
| **Long Reads (0.5% / 2% / 5% Dev · 2% Blind): NonSelfSF** | 0.633 / 0.385 / 0.108 · 0.420 | 0.725 / 0.593 / 0.352 · 0.602 | 0.592 / 0.398 / 0.147 · 0.408 | 0.653 / 0.430 / 0.170 · 0.455 | **0.733 / 0.638 / 0.385 · 0.635** |
| **Viral Fossils (EVEs, Dev / Blind-2): AUPRC · `Rec@1e-5` (FP/Mb)** | 0.943 / 0.760 · 0.733 / 0.720 | **1.000** / 0.880 · **0.987 / 0.840** (0.0 / 0.0) | 0.844 / 0.799 · 0.680 / 0.720 | 0.973 / 0.880 · 0.827 / 0.760 | 0.999 / **0.951** · 0.973 / **0.840** (0.14 / **0.00**) |
| **Decoy & Null Control: Dev `@1e-3/5/10` · Blind-1 · Null `@1e-3`** | 3 / 0 / 0 · — · 0.00% | 7 / 1 / 0 · 7 · 0.00% | **2 / 0 / 0** · — · 0.00% | 3 / 0 / 0 · — · 0.00% | 3 / 0 / 0 · **0 / 0** · **0.00%** |
| **571k Swiss-Prot: Blind-3 Yeast / Blind-4 Viral (`E ≤ 1e-5`) · 10k q/s** | 0.608 / 0.802 · **250 q/s** | **0.630** / 0.806 · 80.8 q/s | 0.600 / 0.806 · 169 q/s | — · 16.8 q/s | 0.610 / **0.808** · **90.1 q/s** (`5.4×` blastx) |

![Remote Homology & Sensitivity-Speed Pareto](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig1_remote_homology_pareto.png)

![Short Reads & Long-Read Frameshift Stress](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig2_short_long_frameshift.png)

---

## Installation & Setup (CPU & GPU)

### CPU-Only (Linux / macOS — AVX-512, AVX2, or Portable OpenMP)

```bash
pip install parallax-align
# Compiles native C++ OpenMP unified 1-hit prefilter, 32-wide AVX-512 / 16-wide AVX2 int16 DP,
# ungated Newton Yu-Altschul & Product-MGF solvers, and 1-byte ring-buffer Gotoh traceback
parallax build-native
```

### NVIDIA GPU (CUDA 12+, H100 / A100 / RTX)

```bash
pip install parallax-align
# Auto-detects local GPU compute capability and compiles CPU + CUDA GPU prefilter, DP & traceback kernels
parallax build-native --cuda-arch auto
```

### Verify Installation

```bash
parallax --version
```

Pretrained `parallax_esm35m_v06` weights (~120 MB, MIT-licensed, compatible with both `transformers` 4.x and 5.x, calibrated via two-distribution Gumbel-IQR + pairwise `rev(T)` MLE) are downloaded automatically from [GitHub Releases](https://github.com/openevidence/parallax/releases/tag/v0.6.0) on first use with SHA-256 verification and cached under `$XDG_CACHE_HOME/parallax` (or `~/.cache/parallax`). For offline HPC clusters, set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m_v06` or pass `--model-dir`.

---

## Quickstart (All 4 Modes: `blastx`, `blastp`, `tblastn`, `tblastx`)

### CLI (Standard 12-Column BLAST `outfmt 6` Output)

```bash
parallax makedb  -i targets.faa -d targets.pxdb
parallax blastx  -d targets.pxdb -q reads.fastq.gz -o hits_blastx.tsv
parallax blastp  -d targets.pxdb -q proteins.faa   -o hits_blastp.tsv
parallax tblastn -q proteins.faa -s contigs.fna    -o hits_tblastn.tsv
parallax tblastx -q query.fna    -s subject.fna    -o hits_tblastx.tsv
```

### Python API

```python
import parallax

idx = parallax.index("targets.faa", "targets.pxdb")
hits_x, stats_x = parallax.blastx("reads.fna", idx, out_tsv="hits_blastx.tsv", return_stats=True)
hits_p, stats_p = parallax.blastp("proteins.faa", idx, out_tsv="hits_blastp.tsv", return_stats=True)
hits_tn = parallax.tblastn("proteins.faa", "contigs.fna", out_tsv="hits_tblastn.tsv")
hits_tx = parallax.tblastx("query.fna", "subject.fna", out_tsv="hits_tblastx.tsv")
```

---

## Method Overview (`v0.6.0` — One Continuous GPU-Native Pipeline, Zero Regime Switches)

![Architecture & Real-World Scale](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig4_architecture_and_scale.png)

1. **2-Strand Codon-Stride-1 Bijection & Native 3-Phase Frameshift DP (`0` extra DP cells):**
   Overlapping codons $c_i = \mathrm{nt}[i:i+3]$ along both DNA strands ($2 L_{\mathrm{nt}}$ positions) are bijective with all six reading frames ($6 \times L_{\mathrm{nt}}/3$). One strictly causal DAG recurrence handles in-frame steps ($i-3$), $+1/-1$ bp frameshifts ($i-2, i-4$), affine gaps (exact 3-state Gotoh traceback), and internal stop codons ($-\sigma_{\mathrm{stop}}$) across all 6 frames uniformly.
2. **Pure-MIT Structural–Evolutionary Representation (`5 B/res` hot DP store) & Single-Pass Encoding:**
   A 33.6M-parameter protein encoder (fine-tuned from pretrained ESM2-35M on 26,975 Swiss-Prot proteins excluding all 18,052 SCOPe40 and viral-fossil targets under `DIAMOND --ultra-sensitive` $\cup$ `MMseqs2 -s 7.5` at `E ≤ 1e-3`) computes residue 3Di states, confidence weights, and per-window pooled embeddings in **one single forward pass** per query, and compresses every target residue into `1 B` AA + `1 B` predicted 3Di state + `2 B` `RVQ-4x16` smooth Bayes-posterior evolutionary PSSM residual anchored on `BLOSUM62` + `1 B` target local 3Di compositional bias (`t_bias`, bidirectional `scale = 0.95`). The 20×20 symmetric 3Di log-odds matrix in `tables.py` is self-derived directly from 76,923 clean twilight-zone training alignments (17.14M columns), making the entire repository 100% MIT-licensed.
3. **One Unified Prefilter Across All Database Sizes & Query Lengths (GPU HBM3 + CPU Parity):**
   Every database—from 10 proteins to 571k Swiss-Prot (at the identical default `seed_stride=1`)—and every query length uses the exact same retrieval recipe: uniform 1-hit 4-shape spaced `Murphy-11` 6-mer (`111111`, `1101111`, `1110111`, `11010111`) + 2-shape `3Di` 5-mer (`11111`, `110111`) seeding with smooth $C^\infty$ secondary-diagonal accumulation ($b_1 + 0.65\, b_2^2 / (b_2 + 2.8)$), paired with always-on per-window centered dense pooled-embedding cosine retrieval (`top_k_dense = 48`) across uniform sliding windows (`w_size = 1050 nt`, `w_step = 525 nt`). When GPU memory comfortably holds the CSR tables, `parallax_cuda_prefilter_unified` runs this exact prefilter directly on GPU using a flat prefix-sum seed scan, direct-indexed lossless per-CTA accumulators, and order-independent 2-pass `(b1, b2)` accumulation, 1,024-position tiled seed scan (arbitrary query length), and log-scaled 64-bucket histogram top-$K$ with exact overflow fallback (falling back transparently to the exact C++ OpenMP/Numba implementation on CPU or smaller GPUs).
4. **Hardware-Native CUDA Warp-Shuffle Scoring & Traceback + Cached C++ OpenMP Calibration:**
   - **GPU (`libparallax_cuda.so`):** Persistent-CTA unified prefilter + `__half2`-packed warp-shuffle dual-channel DP + chunked `float32` warp-shuffle 3-state Gotoh traceback (verified against CPU).
   - **CPU (`libparallax_fast.so`):** 32-wide AVX-512 `int16`, 16-wide AVX2 `int16`, 1-byte/cell L1-ring-buffer Gotoh traceback, and unique-target/window cached ungated safeguarded Newton–Raphson pairwise Yu–Altschul & continuous Product-MGF compositional solvers in OpenMP C++.
5. **Two-Distribution EVD Calibration & Continuous Ungated 3-Layer E-Values:**
   Pairwise $Q\text{ vs }\mathrm{rev}(T)$ grid-search Gumbel MLE parameters (0.01-step $\lambda \in [0.30, 1.50]$, 5 iterations over ~6,000 coprime-strided draws) $(\lambda_{\mathrm{rev}}, K_{\mathrm{rev}})$ provide unbiased 50th-percentile Layer-3 null medians $\mu_{\mathrm{rev}}(L_Q, L_T)$ across all query lengths, while forward-vs-forward post-Layer-3 maxima parameters $(\lambda_0, K_0)$ are fit via robust Gumbel Interquartile Range ($Q_{25}, Q_{50}, Q_{75}$) across all 2,500 validation proteins ($\le 220$ AA, $\ge 50$ AA) against 100 random forward targets without post-hoc tail trimming. Significance combines evolutionary and joint channels via $E_{\mathrm{final}} = \min(2 E_{\mathrm{evo}}, 2 E_{\mathrm{joint}})$ with Altschul–Gish finite-length edge-corrected area ($H_{\mathrm{B62}} = 0.3863$, $H_{\mathrm{joint}} = 0.2991$), continuous Dirichlet-shrunk entropy + smooth quadratic autocorrelation excess $\tau_{\mathrm{LR}}(Q)$, ungated Dirichlet-shrunk pairwise Yu–Altschul & Product-MGF (accelerated via exact MGF convexity short-circuit), and uniform 2-strand reflected-window $Q\text{ vs }\mathrm{rev}(T)$ subtraction on every nominal survivor ($E_{\mathrm{nom}} \le \text{evalue}$).

---

## Fixed Algorithmic Constants (Transparent Audit)

PARALLAX requires **zero dataset-specific tuning knobs** from the user. Key fixed structural, statistical, and runtime constants in `src/parallax/` are documented below:

| Category | Constants & Values | Location | Role |
|---|---|---|---|
| **DP Scoring & Modes** | `go=3.8`, `ge=0.55`, `fs=4.2`, `stop_pen=-1.8` (`blastp` phase-0 lock `fs=500`, `stop=-500`; `tblastn` inner caps `1e6`/`5000`), unknown codon `-0.25`, ungapped stop/X `-2.0` | `engine.py`, `modes.py`, `dp.py`, `parallax_fast.cpp`, `fsw3_dual_cuda.cu` | Affine gap, frameshift, stop-codon, and unknown-residue scores (nats) |
| **Structure Channel & Bias** | `w_3di_max=0.58`, comp-bias `scale=0.95`, `half_win=20`, `global_bg=-0.60`, `cnt>=4` | `engine.py`, `dp.py` | Confidence-weighted 3Di blend ceiling and local bidirectional self-similarity bias |
| **Representation & Encoder** | Bayes-posterior mix `0.5/0.5` (`clamp 1e-5`), encoder windows `384 AA` (`overlap 48 AA`) | `engine.py`, `esm3di.py` | PSSM residual shrinkage before RVQ-4x16 and long-protein transformer tiling |
| **Uniform Windowing & Prefilter** | `w_size=1050 nt`, `w_step=525 nt`, `SPARSE_TOP_K=128`, `DENSE_TOP_K=48`, `MAX_POSTING_DF=4096`, `MIN_UNGAPPED_SCORE=4.2`, `seed_stride=1` | `engine.py`, `modes.py` | Uniform per-window tiling, sparse/dense candidate budgets, and posting-list runtime cap |
| **Ungapped Seed Extension** | X-drop `5.5 nats`, same-diagonal `<= 3`, secondary-diagonal window `<= 60`, smooth blend `0.65 * b2^2 / (b2 + 2.8)`, shared CPU/GPU entry floor `u >= 2.0`, GPU runtime params: 1024-pos tiles, 64 log buckets, 1024 shared finalists (exact fallback above), 3 GiB VRAM margin, `<= 264` CTAs (`<= free/4` scratch) | `parallax_fast.cpp`, `fsw3_dual_cuda.cu`, `prefilter.py` | BLAST-style ungapped extension and smooth two-diagonal frameshift merging |
| **Repeat-Excess `tau_LR`** | Bartlett `max_lag=8` (`n>=4` min codons), Dirichlet entropy pseudo-count `+0.5/+10.0`, entropy hinge `max(0, (2.05 - H) * 2.5)`, lag prior `+2*p_iid/+2`, quadratic weight `14.0` | `evalue.py` | Continuous low-complexity & tandem-repeat variance inflation |
| **Edge & Compositional Calibration** | Edge clamps `0.72 * L_frame` (floor `5.0`), `0.50 * mean_t` (floor `100.0`), `H` floor `0.05`; Yu–Altschul ratio floor `0.05`; Product-MGF floor `0.30` (`0.01` alpha LUT step); MGF root bracket `[0.02, 3.0]`, exp clip `25` | `evalue.py`, `parallax_fast.cpp` | Altschul–Gish finite-length edge correction and ungated compositional $\lambda$ bounds |
| **Offline EVD Calibration Design** | `seed=4242`, all `2,500` validation proteins (`<= 220 AA`, `>= 50 AA`), `100` random targets, pairwise `rev(T)` grid MLE (`~6,000` strided draws, `0.01` step in `[0.30, 1.50]`, `5` iters) + forward Gumbel-IQR (`12` iters, $\lambda \in [0.15, 1.50]$) | `engine.py`, `evalue.py` | Two-distribution Layer-3 median & forward Gumbel-IQR estimation |

---

## Benchmarks

### 1. Remote Homology Sensitivity (`blastx` & `blastp` on SCOPe40 Dev & Held-Out Blind-1)

| Method | Mode | Dev Fam | Dev SF | Dev Fold | Dev Twi | **Blind-1 Fam** | **Blind-1 SF** | **Blind-1 Fold** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DIAMOND `--sensitive` | `blastx` | 0.2805 | 0.1301 | 0.0001 | 0.0847 | 0.2708 | 0.1245 | 0.0002 |
| DIAMOND `--ultra-sensitive` | `blastx` | 0.4039 | 0.1950 | 0.0003 | 0.1275 | 0.4071 | 0.2041 | 0.0003 |
| DIAMOND `--ultra-sensitive -F 15` | `blastx` | 0.4202 | 0.2045 | 0.0003 | 0.1330 | 0.4319 | 0.2203 | 0.0006 |
| MMseqs2 `-s 7.5` | `blastx` | 0.3654 | 0.1789 | 0.0007 | 0.1180 | 0.3648 | 0.1765 | 0.0005 |
| NCBI `blastx` 2.17.0+ | `blastx` | 0.3866 | 0.1926 | 0.0005 | 0.1263 | 0.4077 | 0.2020 | 0.0006 |
| **PARALLAX v0.6.0** *(142.2 q/s dev)* | **`blastx`** | **0.6166** | **0.3715** | **0.0148** | **0.2408** | **0.6896** | **0.4478** | **0.0123** |
| DIAMOND `--ultra-sensitive` *(3.49 s)* | `blastp` | — | — | — | — | 0.4046 | 0.2014 | 0.0003 |
| MMseqs2 `-s 7.5` *(1.54 s)* | `blastp` | — | — | — | — | 0.3805 | 0.1824 | 0.0006 |
| **PARALLAX v0.6.0 *(2.17 s, 460 q/s)*** | **`blastp`** | — | — | — | — | **0.7077** | **0.4608** | **0.0159** |

*Pretrained encoder disclosure:* Base ESM2-35M and teacher ProstT5 weights were pretrained on public protein databases prior to this work; all 26,975 proteins used for PARALLAX distillation exclude every SCOPe40 Dev, SCOPe40 Blind-1, and viral-fossil target under `DIAMOND --ultra-sensitive` $\cup$ `MMseqs2 -s 7.5` (`E ≤ 1e-3`).

### 2. Short-Read Metagenomics & Long-Read Indel / Frameshift Stress

| Method | Dev 150 bp Top-1 SF (F1@1e-3) | Dev 300 bp Top-1 SF (F1@1e-3) | Dev `fs05` NonSelfSF (Cov) | Dev `fs20` NonSelfSF (Cov) | Dev `fs50` (5% indels) NonSelfSF (Cov) | **Blind-1 150 bp Top-1 SF (F1)** | **Blind-1 `fs20` NonSelfSF (Cov)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.5687 (0.5886) | 0.7677 (0.8288) | 0.6333 (0.737) | 0.3850 (0.657) | 0.1083 (0.547) | 0.5771 (0.639) | 0.4200 (0.651) |
| DIAMOND `--ultra-sensitive -F 15` | 0.5747 (**0.5946**) | 0.7905 (0.8384) | 0.7250 (**0.998**) | 0.5933 (**0.994**) | 0.3517 (0.985) | 0.5803 (0.650) | 0.6017 (0.993) |
| MMseqs2 `-s 7.5` | 0.5493 (0.5810) | 0.7523 (0.8092) | 0.5917 (0.823) | 0.3983 (0.881) | 0.1467 (0.909) | 0.5971 (0.629) | 0.4083 (0.875) |
| NCBI `blastx` 2.17.0+ | 0.5807 (0.5732) | 0.7617 (0.8166) | 0.6533 (0.792) | 0.4300 (0.833) | 0.1700 (0.868) | 0.6201 (**0.652**) | 0.4550 (0.846) |
| **PARALLAX v0.6.0** | **0.6580** (0.5570) | **0.8400** (**0.8508**) | **0.7333** (0.994) | **0.6383** (0.992) | **0.3850** (**0.987**) | **0.7062** (0.6168) | **0.6350** (**0.994**) |

### 3. Rare-Event Divergent Viral Fossil (EVE) Hunting & E-Value Calibration

![Rare-Event EVE Hunting & E-Value Calibration](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig3_eve_and_calibration.png)

| Method | Dev EVE AUPRC | Dev EVE Rec@1e-5 (FP/Mb, Cov) | **Blind-2 Chr III EVE AUPRC** | **Blind-2 Rec@1e-5 (FP/Mb, Cov)** | Dev Non-Coding Null (5,000q) FP@1e-1 / 1e-3 | Dev SCOPe40 Decoy Queries (2,000q) @1e-3 / 1e-5 / 1e-10 |
|---|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.9434 | 0.7333 (0.00, 0.591) | 0.7600 | 0.7200 (0.00, 0.550) | 0.72% / 0.00% | 3 / 0 / 0 |
| DIAMOND `--ultra-sensitive -F 15` | **0.9998** | **0.9867** (0.00, 0.968) | 0.8800 | **0.8400** (0.00, **0.818**) | 3.06% / 0.00% | 7 / 1 / 0 |
| MMseqs2 `-s 7.5` | 0.8438 | 0.6800 (0.00, 0.601) | 0.7987 | 0.7200 (0.00, 0.599) | 1.48% / 0.00% | **2 / 0 / 0** |
| NCBI `blastx` 2.17.0+ | 0.9729 | 0.8267 (0.00, 0.622) | 0.8800 | 0.7600 (0.00, 0.607) | 2.22% / 0.00% | 3 / 0 / 0 |
| **PARALLAX v0.6.0** | 0.9995 | 0.9733 (0.14, 0.948) | **0.9507** | **0.8400** (**0.00**, 0.812) | **0.10% / 0.00%** | 3 / 0 / 0 *(Blind-1: **0 / 0**)* |

### 4. Real-World 571k Swiss-Prot Scale & Biological Holdouts (Blind-3 & Blind-4)

- **Index build & throughput (`seed_stride=1`, exact CLI default):** 570,865 non-*Schizosaccharomyces* Swiss-Prot proteins (206.8M AA) build in `402.2 s` (`9.04 GB` on disk, including all 4 spaced `6-M11` + 2 `5-3Di` CSR tables and centered dense embeddings for all 570,865 targets). Running the exact same unified 1-hit GPU prefilter + always-on dense pipeline on 10,000 mixed queries runs at **`90.1 q/s`** (`111.0 s`: Encode `13.7 s`, Seed `41.4 s`, Align `25.4 s`, E-values & GPU traceback `30.4 s`) — **`1.11×` faster than DIAMOND `--ultra -F 15` (`80.8 q/s`) and `5.38×` faster than NCBI `blastx` (`16.8 q/s`)**, while slower than MMseqs2 `-s 7.5` (`169 q/s`) and DIAMOND `--ultra` (`250 q/s`).
- **Blind-3 (1,000 real *S. pombe* genes → 571k non-*Schizosaccharomyces* Swiss-Prot):** discovery at `E ≤ 1e-5` is `0.610` (`0.631` at `1e-3`) in **`28.7 s`** — higher discovery AND faster than DIAMOND `--ultra` (`0.608`, `31.1 s`), `2.48×` faster than DIAMOND `-F 15` (`0.630`, `71.0 s`), with lower single-window query coverage (`0.672` vs `0.727–0.763`).
- **Blind-4 (500 real RefSeq viral contigs → 571k Swiss-Prot):** discovery at `E ≤ 1e-5` is **`0.808`** (`0.818` at `1e-3`) in **`25.6 s`** — level with DIAMOND `-F 15` (`0.806`, `55.1 s`, `2.15×` faster) and MMseqs2 `-s 7.5` (`0.806`, `10.5 s`), and above and slightly faster than DIAMOND `--ultra` (`0.802`, `25.8 s`), with lower single-window query coverage (`0.724` vs `0.83`).

---

## Known Limitations

- **Conservative E-value calibration on 150 bp reads:** Two-distribution Gumbel-IQR calibration yields strict decoy and null control (`3/0/0` dev decoys, `0/0` blind decoys on `blastx` and `blastp`, `0.00 FP/Mb` on Blind-2 EVEs, `0.10%` at `1e-1` / `0.00%` at `1e-3` on 5,000 non-coding null queries, and `100.0%` precision at `E ≤ 1e-3` on both 150 bp sets), while keeping 150 bp `E ≤ 1e-3` F1 (`0.557` dev / `0.617` blind) below DIAMOND `-F 15` (`0.595 / 0.650`) and NCBI `blastx` (`0.573 / 0.652`), despite `#1` Top-1 superfamily accuracy (`0.658 / 0.706`). At the unfiltered `-e 10` cutoff, 150 bp top-hit-wrong rate is `16.4%` (dev, below DIAMOND `--ultra` `16.5%`) / `20.3%` (blind). On Dev EVEs, 1 host segment (`0.14 FP/Mb`) crosses `E ≤ 1e-5` (vs `0.00 FP/Mb` on Blind-2). On Dev `long_fs05`, the `E ≤ 1e-3` false-positive read rate is `2.0%` (`0.0%` on `fs20` and `fs50`).
- **Single-window query coverage & posting-list cap at proteome scale:** Because alignments are bounded to single `1050 nt` windows and one best hit per target is reported, full-gene query coverage on Blind-3 (`0.672`) and Blind-4 (`0.724`) trails multi-HSP chaining aligners (`0.73–0.83`). On massive databases (571k Swiss-Prot at `seed_stride=1`), the runtime cap `MAX_POSTING_DF=4096` skips high-frequency secondary-structure and amino-acid k-mers (~77% of 3Di 5-mer and ~13.5% of M11 6-mer postings) to bound prefilter work (mitigated by always-on dense retrieval).
- **Index size, build time, `blastp` calibration & CPU `int16` ceiling:** The unified `seed_stride=1` 571k Swiss-Prot index with 4 spaced `6-M11` + 2 `5-3Di` CSR tables and dense embeddings takes `9.04 GB` on disk (`402 s` build on H100 vs `0.29 GB` / `2 s` for AA-only DIAMOND `makedb`), and GPU prefiltering requires ~11 GB free VRAM (automatically falling back to identical C++ OpenMP prefiltering on CPU or smaller GPUs). `blastp` reuses `blastx`-calibrated $(\lambda_0, K_0)$ with single-frame area (`0/0` Blind-1 decoys). The AVX-512/AVX2 `int16` DP kernels saturate at `1,024` nats (~540+ AA near-identical matches; `E` stays `0.0`), whereas CUDA uses `fp16` (`0.25`-nat steps above `512`, `0.5` above `1,024`) and Numba uses `fp32`.

---

## Testing & Reproducing Figures

```bash
pytest -v tests/test_parallax.py
python3 scripts/make_figures.py
```

---

## References & Attributions

- **ESM-2:** Lin et al., *Science* (2023).
- **ProstT5:** Heinzinger et al., *NAR Genomics and Bioinformatics* (2024).
- **Foldseek 3Di alphabet concept:** van Kempen et al., *Nature Biotechnology* (2024). *(PARALLAX uses a self-derived MIT-licensed 20×20 3Di log-odds substitution matrix estimated from clean training alignments.)*
- **DIAMOND:** Buchfink, Reuter & Drost, *Nature Methods* (2021).
- **MMseqs2:** Steinegger & Söding, *Nature Biotechnology* (2017).
- **NCBI BLAST+:** Camacho et al., *BMC Bioinformatics* (2009).
- **SCOPe:** Chandonia et al., *Nucleic Acids Research* (2019).
- **Karlin–Altschul, Altschul–Gish edge correction & Yu–Altschul compositional adjustment:** Karlin & Altschul, *PNAS* (1990); Altschul & Gish, *Methods Enzymol.* (1996); Yu & Altschul, *Bioinformatics* (2005); Sheetlin, Park & Spouge, *NAR* (2005).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author       = {Tarashansky, Alexander},
  title        = {{PARALLAX}: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment},
  year         = {2026},
  version      = {0.6.0},
  publisher    = {OpenEvidence},
  url          = {https://github.com/openevidence/parallax}
}
```

## License

MIT License — see [LICENSE](LICENSE).
