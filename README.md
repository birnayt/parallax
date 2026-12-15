# PARALLAX

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.1.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.1.0)

**PARALLAX** is a single-setting, three-phase structural–evolutionary translated DNA/RNA-to-protein (`blastx`) aligner that finds remote homologs missed by amino-acid k-mers, aligns across frameshifts and premature stop codons natively without a separate frameshift mode, and writes standard 12-column BLAST tabular (`outfmt 6`) output.

```bash
pip install "git+https://github.com/openevidence/parallax.git"
```

---

## Benchmarks at a Glance

Head-to-head on identical hardware (**1× NVIDIA H100 80GB + 32-core AVX-512 CPU**) against **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, and **NCBI BLAST+ 2.17.0 (`blastx`)** using PARALLAX's single unified setting ([Full benchmarks ↓](#benchmarks)):

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX** |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 (251 folds): Family / Superfamily / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.177 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.667 / 0.433 / 0.0131** |
| **Short Reads (150 bp held-out / 300 bp dev): Top-1 SF** | 0.577 / 0.768 | 0.580 / 0.791 | 0.597 / 0.752 | 0.620 / 0.762 | **0.668 / 0.839** |
| **Long Reads (2% indels held-out): NonSelfSF (Span Cov)** | 0.420 (0.651) | 0.602 (**0.993**) | 0.408 (0.875) | 0.455 (0.846) | **0.605** (0.971) |
| **Held-Out Chr III Viral Fossils (EVEs): AUPRC / Rec@1e-5 (FP/Mb)** | 0.760 / 0.720 (0.0) | 0.880 / 0.840 (0.0) | 0.799 / 0.720 (0.0) | 0.880 / 0.760 (0.0) | **0.910 / 0.880 (0.0)** |
| **Non-Coding Null DNA (5,000q): FP@1e-1 / FP@1e-3** | 0.72% / 0.00% | 3.06% / 0.00% | 1.48% / 0.00% | 2.22% / 0.00% | **0.04% / 0.00%** |
| **Swiss-Prot Scale (10,000q throughput)** | 250 q/s | 80.8 q/s | 169 q/s | 16.8 q/s* | **59.8 q/s** *(3.6× blastx)* |

*\*NCBI `blastx` timed on 500 queries; PARALLAX timed warmed on 570,865 non-fission-yeast Swiss-Prot proteins vs cold-start 32-core CPU incumbents on 576,073 proteins.*

![Remote Homology & Sensitivity-Speed Pareto](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig1_remote_homology_pareto.png)

![Short Reads & Long-Read Frameshift Stress](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig2_short_long_frameshift.png)

---

## Installation & Setup (CPU & GPU)

### CPU-Only (Linux / macOS, AVX-512 or Portable OpenMP)

```bash
pip install "git+https://github.com/openevidence/parallax.git"
# Optional: compile native C++ OpenMP prefilter, DP, and traceback (~5-10x faster than Numba fallback)
parallax build-native
```

### NVIDIA GPU (CUDA 12+, H100 / A100 / RTX)

```bash
pip install "git+https://github.com/openevidence/parallax.git"
# Auto-detects local GPU compute capability (sm_80, sm_89, sm_90, etc.) and compiles both CPU + CUDA kernels
parallax build-native --cuda-arch auto
```

### Verify Installation

```bash
parallax --version
```

Pretrained `parallax_esm35m` weights (~120 MB) are downloaded automatically from [GitHub Releases](https://github.com/openevidence/parallax/releases/tag/v0.1.0) on first use with SHA-256 verification and cached under `$XDG_CACHE_HOME/parallax` (or `~/.cache/parallax`). For offline or air-gapped HPC clusters, set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m` or pass `--model-dir`.

---

## Quickstart

### CLI (Standard 12-Column BLAST `outfmt 6` Output)

```bash
# 1. Build a protein database index (FASTA or .fa.gz)
parallax makedb -i targets.faa -d targets.pxdb

# 2. Search DNA/RNA FASTA or FASTQ (plain or .gz) -> standard BLAST outfmt 6
parallax search -d targets.pxdb -q reads.fastq.gz -o hits.tsv
```

### Python API

```python
import parallax

idx = parallax.index("targets.faa", "targets.pxdb")
hits, stats = parallax.search("reads.fna", idx, out_tsv="hits.tsv", return_stats=True)
print(f"{stats['n_hits_out']} hits across {stats['n_queries']} queries in {stats['t_total_s']:.2f}s")
```

---

## Method Overview

![Architecture & Real-World Scale](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig4_architecture_and_scale.png)

1. **2-Strand Codon-Stride-1 Bijection & Native 3-Phase Frameshift DP (`0` extra DP cells):**
   Overlapping codons $c_i = \mathrm{nt}[i:i+3]$ along the forward and reverse-complement strands ($2 L_{\mathrm{nt}}$ positions total) are bijective with all six reading frames ($6 \times L_{\mathrm{nt}}/3$). A single strictly causal DAG recurrence natively traverses in-frame steps ($i-3$), $+1/-1$ bp frameshifts ($i-2, i-4$), affine gaps (with exact 3-state Gotoh traceback), and internal stop codons ($-\sigma_{\mathrm{stop}}$).
2. **Distilled Structural–Evolutionary Representation (`4 B/res` hot DP store; `18.6 B/res` full on-disk index at 571k scale):**
   A 33.6M-parameter protein encoder (fine-tuned from pretrained ESM2-35M on 30,000 Swiss-Prot proteins against ProstT5-predicted 3Di distributions and 6-pass ESM2-650M evolutionary profiles) stores each database residue for DP in 4 bytes: `1 B` exact AA + `1 B` predicted 3Di state + `2 B` `RVQ-4x16` smooth Bayes-posterior evolutionary PSSM residual anchored on `BLOSUM62`.
3. **Dual-Alphabet 2-Hit Prefilter with Top-2 Frameshift Diagonal Chaining:**
   Combines `Murphy-11` reduced-alphabet 5-AA micro-seeds (`11111` + spaced `110111`) with 3Di micro-seeds (`1111` + `11011` + top-1 `MAT3DI` single-substitution neighbors), evaluated by compositional-bias-adjusted ungapped X-drop diagonal extensions and strict top-2 distinct frameshift diagonal accumulation (plus centered pooled-embedding retrieval for intact 220–1,250 nt queries on databases up to 100,000 targets).
4. **Hardware-Native Execution (CUDA Warp-Shuffle + 32-Wide AVX-512 `int16` + Portable CPU Fallback):**
   A single-pass fused dual-channel DP runs via a register-only `__shfl_up_sync` 5-cycle warp-prefix-max CUDA kernel on NVIDIA GPUs, a 32-wide AVX-512 `int16` OpenMP kernel on AVX-512 CPUs, or a portable OpenMP/Numba CPU fallback.
5. **Dual-Channel Bonferroni 3-Layer Significance Scoring:**
   Combines an unattenuated evolutionary channel ($S_{\mathrm{evo}}$) and a Shannon-confidence-gated structural–evolutionary channel ($S_{\mathrm{joint}}$) via the union bound $E_{\mathrm{final}} = \min(2 E_{\mathrm{evo}}, 2 E_{\mathrm{joint}})$, guarded by repeat-excess Markov lag-$k$ Bartlett variance inflation $\tau_{\mathrm{LR}}(Q)$, KL-gated pairwise Dirichlet-shrunk Yu–Altschul bisection, and per-hit $Q\text{ vs }\mathrm{rev}(T)$ local null subtraction (preserving Sens@1FP on 129 internally symmetric folds: `0.433` vs `0.424` Superfamily).

---

## Benchmarks

### 1. Remote Homology Sensitivity (SCOPe40 Back-Translated DNA → Protein DB + Reversed Decoys)

| Method | Dev Fam | Dev SF | Dev Fold | Dev Twilight | **Held-Out Blind-1 Fam** | **Blind-1 SF** | **Blind-1 Fold** |
|---|---:|---:|---:|---:|---:|---:|---:|
| DIAMOND `--sensitive` | 0.2805 | 0.1301 | 0.0001 | 0.0847 | 0.2708 | 0.1245 | 0.0002 |
| DIAMOND `--ultra-sensitive` | 0.4039 | 0.1950 | 0.0003 | 0.1275 | 0.4071 | 0.2041 | 0.0003 |
| DIAMOND `--ultra-sensitive -F 15` | 0.4202 | 0.2045 | 0.0003 | 0.1330 | 0.4319 | 0.2203 | 0.0006 |
| MMseqs2 `-s 7.5` | 0.3654 | 0.1789 | 0.0007 | 0.1180 | 0.3648 | 0.1765 | 0.0005 |
| NCBI `blastx` 2.17.0+ | 0.3866 | 0.1926 | 0.0005 | 0.1263 | 0.4077 | 0.2020 | 0.0006 |
| **PARALLAX (single setting)** | **0.6024** | **0.3671** | **0.0122** | **0.2397** | **0.6673** | **0.4328** | **0.0131** |
| *PARALLAX (Blind-1 strict 911q clean subset)* | — | — | — | — | **0.662** *(vs `-F 15` 0.430)* | **0.431** *(vs `-F 15` 0.226)* | — |

*Homology-exclusion check:* Offline distillation excluded SCOPe40 homologs at default DIAMOND `E > 1e-3`. Post-hoc checking with the union of `DIAMOND --ultra-sensitive` and `MMseqs2 -s 7.5` identified distant homologs (median 29% AA identity) in the 32,000-protein distillation set for 89 of 1,000 Blind-1 queries. Evaluating strictly on the remaining **911 queries with zero such homologs** yields virtually identical sensitivity (`Family 0.662`, `Superfamily 0.431` vs DIAMOND `-F 15` `0.430 / 0.226`). Pretrained ESM2-35M and ProstT5 weights were trained on public protein databases prior to this work, so "251 held-out folds" refers to folds held out from PARALLAX tuning and evaluation.

### 2. Short-Read Metagenomics & Long-Read Indel / Frameshift Stress

| Method | Dev 150 bp Top-1 SF (F1@1e-3) | Dev 300 bp Top-1 SF (F1@1e-3) | Dev `fs05` NonSelfSF (Cov) | Dev `fs20` NonSelfSF (Cov) | Dev `fs50` (5% indels) NonSelfSF (Cov) | **Blind-1 150 bp Top-1 SF (F1)** | **Blind-1 `fs20` NonSelfSF (Cov)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.5687 (0.5886) | 0.7677 (0.8288) | 0.6333 (0.737) | 0.3850 (0.657) | 0.1083 (0.547) | 0.5771 (0.638) | 0.4200 (0.651) |
| DIAMOND `--ultra-sensitive -F 15` | 0.5747 (**0.5946**) | 0.7905 (0.8384) | 0.7250 (**0.998**) | 0.5933 (**0.994**) | **0.3517** (**0.985**) | 0.5803 (0.650) | 0.6017 (**0.993**) |
| MMseqs2 `-s 7.5` | 0.5493 (0.5810) | 0.7523 (0.8092) | 0.5917 (0.823) | 0.3983 (0.881) | 0.1467 (0.909) | 0.5971 (0.629) | 0.4083 (0.875) |
| NCBI `blastx` 2.17.0+ | 0.5807 (0.5732) | 0.7617 (0.8166) | 0.6533 (0.792) | 0.4300 (0.833) | 0.1700 (0.868) | 0.6201 (**0.652**) | 0.4550 (0.846) |
| **PARALLAX (single setting)** | **0.6260** (0.5458) | **0.8394** (**0.8565**) | **0.7367** (0.986) | **0.6000** (0.970) | 0.3483 (0.921) | **0.6684** (0.611) | **0.6050** (0.971) |

### 3. Rare-Event Divergent Viral Fossil (EVE) Hunting & E-Value Calibration Profile

![Rare-Event EVE Hunting & E-Value Calibration](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig3_eve_and_calibration.png)

| Method | Dev EVE AUPRC | Dev EVE Rec@1e-5 (FP/Mb, Cov) | **Blind-2 Chr III EVE AUPRC** | **Blind-2 Rec@1e-5 (FP/Mb, Cov)** | Dev Non-Coding Null (5,000q) FP@1e-1 / 1e-3 | Dev SCOPe40 Decoy Queries (2,000q) @1e-3 / 1e-5 / 1e-10 |
|---|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.9434 | 0.7333 (0.00, 0.591) | 0.7600 | 0.7200 (0.00, 0.550) | 0.72% / 0.00% | 3 / 0 / 0 |
| DIAMOND `--ultra-sensitive -F 15` | **0.9998** | **0.9867** (0.00, 0.968) | 0.8800 | 0.8400 (0.00, 0.818) | 3.06% / 0.00% | 7 / 1 / 0 |
| MMseqs2 `-s 7.5` | 0.8438 | 0.6800 (0.00, 0.601) | 0.7987 | 0.7200 (0.00, 0.599) | 1.48% / 0.00% | 2 / 0 / 0 |
| NCBI `blastx` 2.17.0+ | 0.9729 | 0.8267 (0.00, 0.622) | 0.8800 | 0.7600 (0.00, 0.607) | 2.22% / 0.00% | 3 / 0 / 0 |
| **PARALLAX (single setting)** | 0.9699 | 0.9467 (1.12, 0.955) | **0.9097** | **0.8800** (0.00, **0.888**) | **0.04% / 0.00%** | 42 / 21 / 5 *(Blind-1: 7 @1e-3)* |

### 4. Real-World 571k Swiss-Prot Scale & Biological Holdouts (Blind-3 & Blind-4)

- **Index build & throughput:** Indexing 570,865 non-*Schizosaccharomyces* Swiss-Prot proteins (206.8M AA) took `449.2 s` (`3.85 GB` on disk). Warmed H100 search on 10,000 mixed queries ran at `59.8 q/s` (`167.2 s`) vs cold-start 32-core CPU incumbents (`NCBI blastx 16.8 q/s`, `DIAMOND --ultra -F 15 80.8 q/s`, `MMseqs2 -s 7.5 169 q/s`, `DIAMOND --ultra 250 q/s`, `DIAMOND --sensitive 766 q/s`).
- **Blind-3 (1,000 real *S. pombe* genes → 571k non-*Schizosaccharomyces* Swiss-Prot):** discovery at `E ≤ 1e-5` is `0.580` (`67.0 s`) vs `DIAMOND --ultra 0.608` (`31.1 s`), `DIAMOND -F 15 0.630` (`71.0 s`), `MMseqs2 -s 7.5 0.600` (`15.3 s`).
- **Blind-4 (500 real RefSeq viral contigs → 571k Swiss-Prot):** discovery at `E ≤ 1e-5` is `0.798` (`57.9 s`) vs `0.802–0.806`.

---

## Known Limitations & Roadmap (`v0.2.0`)

- **Throughput vs amino-acid-only modes:** On SCOPe40 (`53.6 q/s` vs `229 q/s` for DIAMOND `-F 15`) and Swiss-Prot (`59.8 q/s` vs `80.8 q/s` for `-F 15`, `169 q/s` for MMseqs2 `-s 7.5`, `250 q/s` for DIAMOND `--ultra`), PARALLAX trades throughput for structural remote-homology sensitivity while remaining `3.6×` faster than NCBI `blastx`.
- **Ubiquitous family posting cap at >500k scale:** The fixed 4-mer/5-mer posting-list frequency cap (`max_df = 1,400`) attenuates abundant >1,400-member families on 571k Swiss-Prot (Blind-3/4). Replacing 4/5-mers with high-specificity 6-AA / 5-3Di impact-sorted lists is the main retrieval upgrade for `v0.2.0`.
- **E-value calibration on β-rich full-length folds vs 150 bp short reads:** E-values are conservative on non-coding DNA (`0.04%` at `E ≤ 0.1`, slightly reducing 150 bp `E ≤ 1e-3` F1) while still showing decoy tail inflation on full-length β-rich folds (`42/2,000` dev SCOPe40 queries vs `2–7` for incumbents; `7/1,000` on Blind-1). Bidirectional target+query 3Di compositional bias and self-consistent ALP fitting are targeted for `v0.2.0`.
- **3Di substitution matrix license note:** In `v0.1.0`, the 20×20 3Di substitution matrix in `src/parallax/tables.py` is attributed to Foldseek (GPL-3.0). Re-estimating a clean 20×20 log-odds matrix directly from our own training alignments is planned for `v0.2.0` so the entire repository carries zero GPL-3.0 material.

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
- **Foldseek 3Di alphabet & matrix:** van Kempen et al., *Nature Biotechnology* (2024).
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
  title        = {{PARALLAX}: Single-Setting Three-Phase Structural-Evolutionary Translated Sequence Alignment},
  year         = {2026},
  version      = {0.1.0},
  publisher    = {OpenEvidence},
  url          = {https://github.com/openevidence/parallax}
}
```

## License

MIT License — see [LICENSE](LICENSE).
