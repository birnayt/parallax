# PARALLAX

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)
[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.2.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.2.0)

**PARALLAX** is a single-setting, three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It detects remote twilight-zone homologs missed by amino-acid k-mers, aligns natively across frameshifts and internal stop codons without a separate frameshift mode, and writes standard 12-column BLAST tabular (`outfmt 6`) output.

```bash
pip install parallax-align
```

---

## Benchmarks at a Glance (`v0.2.0`)

Head-to-head on identical hardware (**1× NVIDIA H100 80GB + 32-core AVX-512 CPU**) against **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, and **NCBI BLAST+ 2.17.0** using PARALLAX's single unified setting ([Full benchmarks ↓](#benchmarks)):

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.2.0** |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.177 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.669 / 0.430 / 0.0106** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (1.54 s) | — | **0.682 / 0.447 / 0.0128 (2.19 s)** |
| **Short Reads (150 bp held-out / 300 bp dev): Top-1 SF** | 0.577 / 0.768 | 0.580 / 0.791 | 0.597 / 0.752 | 0.620 / 0.762 | **0.673 / 0.836** |
| **Long Reads (2% indels held-out): NonSelfSF (Span Cov)** | 0.420 (0.651) | **0.602** (**0.993**) | 0.408 (0.875) | 0.455 (0.846) | 0.577 (0.973) |
| **Held-Out Chr III Viral Fossils (EVEs): AUPRC / Rec@1e-5 (FP/Mb)** | 0.760 / 0.720 (0.0) | 0.880 / 0.840 (0.0) | 0.799 / 0.720 (0.0) | 0.880 / 0.760 (0.0) | **0.925 / 0.920 (0.0)** |
| **Non-Coding Null DNA (5,000q): FP@1e-1 / FP@1e-3** | 0.72% / 0.00% | 3.06% / 0.00% | 1.48% / 0.00% | 2.22% / 0.00% | **0.08% / 0.00%** |
| **Swiss-Prot Scale (10,000q throughput)** | 250 q/s | 80.8 q/s | 169 q/s | 16.8 q/s* | **108.6 q/s** *(1.34× `-F 15`, 6.5× blastx)* |

*\*NCBI `blastx` timed on 500 queries; PARALLAX timed warmed on 570,865 non-fission-yeast Swiss-Prot proteins (2.94 GB index) vs cold-start 32-core CPU incumbents on 576,073 proteins.*

![Remote Homology & Sensitivity-Speed Pareto](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig1_remote_homology_pareto.png)

![Short Reads & Long-Read Frameshift Stress](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig2_short_long_frameshift.png)

---

## Installation & Setup (CPU & GPU)

### CPU-Only (Linux / macOS, AVX-512 or Portable OpenMP)

```bash
pip install parallax-align
# Optional: compile native C++ OpenMP prefilter, DP, and 3-state Gotoh traceback
parallax build-native
```

### NVIDIA GPU (CUDA 12+, H100 / A100 / RTX)

```bash
pip install parallax-align
# Auto-detects local GPU compute capability and compiles both C++ OpenMP + __half2 CUDA warp-shuffle kernels
parallax build-native --cuda-arch auto
```

### Verify Installation

```bash
parallax --version
```

Pretrained `parallax_esm35m_v02` weights (~120 MB, 100% MIT-licensed and compatible with both `transformers` 4.x and 5.x) are downloaded automatically from [GitHub Releases](https://github.com/openevidence/parallax/releases/tag/v0.2.0) on first use with SHA-256 verification and cached under `$XDG_CACHE_HOME/parallax` (or `~/.cache/parallax`). For offline HPC clusters, set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m_v02` or pass `--model-dir`.

---

## Quickstart (All 4 Modes: `blastx`, `blastp`, `tblastn`, `tblastx`)

### CLI (Standard 12-Column BLAST `outfmt 6` Output)

```bash
# Build a protein database index (FASTA or .fa.gz)
parallax makedb -i targets.faa -d targets.pxdb

# 1. Translated DNA/RNA -> Protein (native frameshift + stop-codon bridging)
parallax blastx  -d targets.pxdb -q reads.fastq.gz -o hits_blastx.tsv

# 2. Protein -> Protein (direct structural-evolutionary remote homology)
parallax blastp  -d targets.pxdb -q proteins.faa   -o hits_blastp.tsv

# 3. Protein -> Translated DNA/RNA (native frameshift search of genomic contigs)
parallax tblastn -q proteins.faa -s contigs.fna    -o hits_tblastn.tsv

# 4. Translated DNA/RNA -> Translated DNA/RNA (coding nucleotide vs coding nucleotide)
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

## Method Overview (`v0.2.0`)

![Architecture & Real-World Scale](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig4_architecture_and_scale.png)

1. **2-Strand Codon-Stride-1 Bijection & Native 3-Phase Frameshift DP (`0` extra DP cells):**
   Overlapping codons $c_i = \mathrm{nt}[i:i+3]$ along both DNA strands ($2 L_{\mathrm{nt}}$ positions) are bijective with all six reading frames ($6 \times L_{\mathrm{nt}}/3$). One strictly causal DAG recurrence handles in-frame steps ($i-3$), $+1/-1$ bp frameshifts ($i-2, i-4$), affine gaps (with exact 3-state Gotoh traceback), and internal stop codons ($-\sigma_{\mathrm{stop}}$).
2. **Pure-MIT Structural–Evolutionary Representation (`5 B/res` hot DP store):**
   A 33.6M-parameter protein encoder (fine-tuned from pretrained ESM2-35M on 26,975 Swiss-Prot proteins strictly excluding all 18,052 SCOPe40 and viral-fossil targets under the union of `DIAMOND --ultra-sensitive` and `MMseqs2 -s 7.5` at `E ≤ 1e-3`) compresses every target residue into `1 B` AA + `1 B` predicted 3Di state + `2 B` `RVQ-4x16` smooth Bayes-posterior evolutionary PSSM residual anchored on `BLOSUM62` + `1 B` target local 3Di compositional bias (`t_bias`). The 20×20 symmetric 3Di log-odds matrix in `tables.py` is self-derived directly from 76,923 clean twilight-zone training alignments (17.14M aligned columns), making the entire codebase 100% pure MIT.
3. **Adaptive Dual-Alphabet 2-Hit Prefilter:**
   Databases up to 50,000 proteins use `Murphy-11` 5-AA (`11111` + `110111`) + 4-3Di (`1111` + `11011` + top-1 neighbor) micro-seeds plus centered pooled-embedding fold retrieval; databases above 50,000 proteins automatically switch to high-specificity `Murphy-11` 6-AA (`111111` + `1101111`, 1.77M buckets) + 5-3Di (`11111`, 3.20M buckets) with `max_df = max(4000, n_targets // 40)`, shrinking the 571k Swiss-Prot index from 3.85 GB to **2.94 GB** and eliminating abundant-family starvation.
4. **Hardware-Native `__half2` CUDA & AVX-512 Execution:**
   A `__half2`-packed warp-shuffle CUDA kernel updates both evolutionary and structural channels simultaneously per instruction (`64.2 GCUPS` / `319k` dual-pairs/s on 1× H100), paired with a 32-wide AVX-512 `int16` OpenMP kernel (with `#ifdef __AVX512BW__` portable OpenMP fallback) and a Numba fallback.
5. **Dual-Channel Bonferroni 3-Layer Significance Scoring:**
   Combines evolutionary ($S_{\mathrm{evo}}$) and bidirectional-`compBias` structural–evolutionary ($S_{\mathrm{joint}}$) channels via $E_{\mathrm{final}} = \min(2 E_{\mathrm{evo}}, 2 E_{\mathrm{joint}})$, calibrated by exact self-consistent forward-post-Layer-3 Gumbel MLE (zero ad-hoc multipliers), repeat-excess Bartlett variance $\tau_{\mathrm{LR}}(Q)$, KL-gated pairwise Dirichlet-shrunk Yu–Altschul bisection, and per-hit $Q\text{ vs }\mathrm{rev}(T)$ null subtraction.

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
| **PARALLAX v0.2.0** | **`blastx`** | **0.6102** | **0.3682** | **0.0142** | **0.2392** | **0.6694** | **0.4300** | **0.0106** |
| DIAMOND `--ultra-sensitive` *(3.49 s)* | `blastp` | — | — | — | — | 0.4046 | 0.2014 | 0.0003 |
| MMseqs2 `-s 7.5` *(1.54 s)* | `blastp` | — | — | — | — | 0.3805 | 0.1824 | 0.0006 |
| **PARALLAX v0.2.0 *(2.19 s, 458 q/s)*** | **`blastp`** | — | — | — | — | **0.6820** | **0.4470** | **0.0128** |

*Note:* Pretrained ESM2-35M and ProstT5 weights were trained on public protein databases prior to this work; all 26,975 proteins used to distill PARALLAX `v0.2.0` have zero `DIAMOND --ultra-sensitive` or `MMseqs2 -s 7.5` homologs (`E ≤ 1e-3`) to any SCOPe40 Dev, SCOPe40 Blind-1, or viral-fossil target.

### 2. Short-Read Metagenomics & Long-Read Indel / Frameshift Stress

| Method | Dev 150 bp Top-1 SF (F1@1e-3) | Dev 300 bp Top-1 SF (F1@1e-3) | Dev `fs05` NonSelfSF (Cov) | Dev `fs20` NonSelfSF (Cov) | Dev `fs50` (5% indels) NonSelfSF (Cov) | **Blind-1 150 bp Top-1 SF (F1)** | **Blind-1 `fs20` NonSelfSF (Cov)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.5687 (0.5886) | 0.7677 (0.8288) | 0.6333 (0.737) | 0.3850 (0.657) | 0.1083 (0.547) | 0.5771 (0.639) | 0.4200 (0.651) |
| DIAMOND `--ultra-sensitive -F 15` | 0.5747 (**0.5946**) | 0.7905 (**0.8384**) | **0.7250** (**0.998**) | **0.5933** (**0.994**) | **0.3517** (**0.985**) | 0.5803 (0.650) | **0.6017** (**0.993**) |
| MMseqs2 `-s 7.5` | 0.5493 (0.5810) | 0.7523 (0.8092) | 0.5917 (0.823) | 0.3983 (0.881) | 0.1467 (0.909) | 0.5971 (0.629) | 0.4083 (0.875) |
| NCBI `blastx` 2.17.0+ | 0.5807 (0.5732) | 0.7617 (0.8166) | 0.6533 (0.792) | 0.4300 (0.833) | 0.1700 (0.868) | 0.6201 (**0.652**) | 0.4550 (0.846) |
| **PARALLAX v0.2.0** | **0.6187** (0.5141) | **0.8360** (0.8378) | 0.7150 (0.989) | 0.5783 (0.970) | 0.3200 (0.922) | **0.6726** (0.576) | 0.5767 (0.973) |

### 3. Rare-Event Divergent Viral Fossil (EVE) Hunting & E-Value Calibration

![Rare-Event EVE Hunting & E-Value Calibration](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig3_eve_and_calibration.png)

| Method | Dev EVE AUPRC | Dev EVE Rec@1e-5 (FP/Mb, Cov) | **Blind-2 Chr III EVE AUPRC** | **Blind-2 Rec@1e-5 (FP/Mb, Cov)** | Dev Non-Coding Null (5,000q) FP@1e-1 / 1e-3 | Dev SCOPe40 Decoy Queries (2,000q) @1e-3 / 1e-5 / 1e-10 |
|---|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.9434 | 0.7333 (0.00, 0.591) | 0.7600 | 0.7200 (0.00, 0.550) | 0.72% / 0.00% | 3 / 0 / 0 |
| DIAMOND `--ultra-sensitive -F 15` | **0.9998** | **0.9867** (0.00, 0.968) | 0.8800 | 0.8400 (0.00, 0.818) | 3.06% / 0.00% | 7 / 1 / 0 |
| MMseqs2 `-s 7.5` | 0.8438 | 0.6800 (0.00, 0.601) | 0.7987 | 0.7200 (0.00, 0.599) | 1.48% / 0.00% | 2 / 0 / 0 |
| NCBI `blastx` 2.17.0+ | 0.9729 | 0.8267 (0.00, 0.622) | 0.8800 | 0.7600 (0.00, 0.607) | 2.22% / 0.00% | 3 / 0 / 0 |
| **PARALLAX v0.2.0** | 0.9759 | 0.9467 (0.84, 0.920) | **0.9249** | **0.9200** (0.00, **0.895**) | **0.08% / 0.00%** | 15 / 10 / 0 *(Blind-1: **1 / 1**)* |

### 4. Real-World 571k Swiss-Prot Scale & Biological Holdouts (Blind-3 & Blind-4)

- **Index build & throughput:** Indexing 570,865 non-*Schizosaccharomyces* Swiss-Prot proteins (206.8M AA) took `418.6 s` (`2.94 GB` on disk). Warmed H100 search on 10,000 mixed queries ran at **`108.6 q/s`** (`92.1 s`, **1.34× faster than DIAMOND `--ultra -F 15` at `80.8 q/s`** and **6.5× faster than NCBI `blastx` at `16.8 q/s`**; cold-start 32-core CPU MMseqs2 `-s 7.5` is `169 q/s` and DIAMOND `--ultra` is `250 q/s`).
- **Blind-3 (1,000 real *S. pombe* genes → 571k non-*Schizosaccharomyces* Swiss-Prot):** discovery at `E ≤ 1e-5` is **`0.600`** (`0.619` at `1e-3`) in **`22.5 s`** — **3.15× faster than DIAMOND `-F 15` (`71.0 s`, `0.630`) and 1.38× faster than DIAMOND `--ultra` (`31.1 s`, `0.608`)**, matching MMseqs2 `-s 7.5` (`15.3 s`, `0.600`).
- **Blind-4 (500 real RefSeq viral contigs → 571k Swiss-Prot):** discovery at `E ≤ 1e-5` is **`0.794`** (`0.806` at `1e-3`) in **`22.7 s`** — **faster than both DIAMOND `--ultra` (`25.8 s`, `0.802`) and DIAMOND `-F 15` (`55.1 s`, `0.806`)**.

---

## Known Limitations

- **Conservative short-read E-values at 150 bp:** Pure Gumbel MLE calibration keeps non-coding false positives near zero (`0.08%` at `E ≤ 0.1`, `0/5,000` at `E ≤ 1e-3`) and delivers `100%` precision at `E ≤ 1e-3` on 150 bp reads, but yields lower `E ≤ 1e-3` F1 than DIAMOND (`0.514` vs `0.595` dev; `0.576` vs `0.650` blind) even while leading Top-1 superfamily ranking (`0.619` dev, `0.673` blind).
- **Residual β-rich decoy tail on full-length folds:** Forward-post-Layer-3 calibration reduced Dev SCOPe40 decoy hits from `42 / 21 / 5` (`v0.1.0`) to `15 / 10 / 0` (`v0.2.0`, `0` at `E ≤ 1e-10`) and Blind-1 from `7` to `1`, though β-barrel folds (`f.4`) still produce more `E ≤ 1e-5` decoy hits than amino-acid-only baselines (`0–1`).
- **CPU-only neural encoding throughput:** Native AVX-512 DP and C++ prefiltering run quickly on multi-core CPUs, while full 3Di neural encoding is fastest on an NVIDIA GPU.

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
- **Foldseek 3Di alphabet concept:** van Kempen et al., *Nature Biotechnology* (2024). *(PARALLAX v0.2.0 uses a self-derived MIT-licensed 20×20 3Di log-odds substitution matrix estimated from clean training alignments.)*
- **DIAMOND:** Buchfink, Reuter & Drost, *Nature Methods* (2021).
- **MMseqs2:** Steinegger & Söding, *Nature Biotechnology* (2017).
- **NCBI BLAST+:** Camacho et al., *BMC Bioinformatics* (2009).
- **SCOPe:** Chandonia et al., *Nucleic Acids Research* (2019).
- **Compositional E-values & ALP:** Yu & Altschul, *Bioinformatics* (2005); Sheetlin, Park & Spouge, *Nucleic Acids Research* (2005).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author       = {Tarashansky, Alexander},
  title        = {{PARALLAX}: Single-Setting Three-Phase Structural-Evolutionary Sequence Alignment},
  year         = {2026},
  version      = {0.2.0},
  publisher    = {OpenEvidence},
  url          = {https://github.com/openevidence/parallax}
}
```

## License

MIT License — see [LICENSE](LICENSE).
