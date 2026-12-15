# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.4.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.4.0)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a single-setting, three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It detects remote twilight-zone homologs missed by amino-acid k-mers, aligns natively across frameshifts and internal stop codons without a separate frameshift mode, calibrates short and full-length E-values via Altschul–Gish finite-length edge correction and continuous Product-MGF compositional control, and executes end-to-end on native CUDA warp-shuffle (scoring + 3-state Gotoh traceback), AVX-512/AVX2 SIMD, and C++ OpenMP kernels with standard 12-column BLAST tabular (`outfmt 6`) output.

```bash
pip install parallax-align
```

---

## Benchmarks at a Glance (`v0.4.0`)

Head-to-head on identical hardware (**1× NVIDIA H100 80GB + 32-core CPU**) against **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, and **NCBI BLAST+ 2.17.0** using PARALLAX's single unified setting ([Full benchmarks ↓](#benchmarks)):

| Benchmark | DIAMOND `--ultra` | DIAMOND `--ultra -F 15` | MMseqs2 `-s 7.5` | NCBI `blastx` | **PARALLAX v0.4.0** |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.683 / 0.442 / 0.0121** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (**1.54 s**) | — | **0.701 / 0.464 / 0.0147** (1.57 s, **2.2× DIAMOND**) |
| **Short 150 bp (Dev / Blind): Top-1 SF (`E ≤ 1e-3` F1)** | 0.569 (0.589) / 0.577 (0.639) | 0.575 (0.595) / 0.580 (0.650) | 0.549 (0.581) / 0.597 (0.629) | 0.581 (0.573) / 0.620 (0.652) | **0.644 (0.614) / 0.697 (0.660)** |
| **Long Reads (2% indels, Blind): NonSelfSF (Span Cov)** | 0.420 (0.651) | 0.602 (**0.993**) | 0.408 (0.875) | 0.455 (0.846) | **0.615** (0.974) |
| **Held-Out Chr III Viral Fossils (EVEs): AUPRC / Rec@1e-5 (FP/Mb)** | 0.760 / 0.720 (0.0) | 0.880 / 0.840 (0.0) | 0.799 / 0.720 (0.0) | 0.880 / 0.760 (0.0) | **0.925 / 0.920 (0.0)** |
| **Decoy & Null Control: Dev Decoys `@1e-3/5/10` · Blind-1 · Null `@1e-3`** | 3 / 0 / 0 · — · 0.00% | 7 / 1 / 0 · 7 · 0.00% | **2 / 0 / 0** · — · 0.00% | 3 / 0 / 0 · — · 0.00% | 8 / 1 / 0 · **0 / 0** · **0.00%** |
| **571k Swiss-Prot: Blind-3 Yeast / Blind-4 Viral (`E ≤ 1e-5`) · 10k q/s** | 0.608 / 0.802 · **250 q/s** | **0.630** / **0.806** · 80.8 q/s | 0.600 / **0.806** · 169 q/s | — · 16.8 q/s | 0.613 / 0.800 · **124.8 q/s** (`1.54× -F 15`) |

![Remote Homology & Sensitivity-Speed Pareto](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig1_remote_homology_pareto.png)

![Short Reads & Long-Read Frameshift Stress](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig2_short_long_frameshift.png)

---

## Installation & Setup (CPU & GPU)

### CPU-Only (Linux / macOS — AVX-512, AVX2, or Portable OpenMP)

```bash
pip install parallax-align
# Compiles native C++ OpenMP compact 2-hit prefilter, 32-wide AVX-512 / 16-wide AVX2 int16 DP,
# safeguarded Newton Yu-Altschul & Product-MGF solvers, and 1-byte ring-buffer Gotoh traceback
parallax build-native
```

On CPU-only servers, PARALLAX shards neural encoding across length-balanced CPU workers (**6,804–7,573 AA/s** on 32 cores vs **3,295 AA/s** single-stream — **~2.1×–2.3× faster** with deterministic FP32 parity) and runs a native **16-wide AVX2 `int16` DP kernel** (**7.3–8.5 GCUPS** on 32 cores), delivering **30.9 reads/s** end-to-end on 150 bp short reads without a GPU.

### NVIDIA GPU (CUDA 12+, H100 / A100 / RTX)

```bash
pip install parallax-align
# Auto-detects local GPU compute capability and compiles both CPU + CUDA warp-shuffle scoring & traceback kernels
parallax build-native --cuda-arch auto
```

### Verify Installation

```bash
parallax --version
```

Pretrained `parallax_esm35m_v03` weights (~120 MB, MIT-licensed and compatible with both `transformers` 4.x and 5.x; unchanged in `v0.4.0`) are downloaded automatically from [GitHub Releases](https://github.com/openevidence/parallax/releases/tag/v0.3.0) on first use with SHA-256 verification and cached under `$XDG_CACHE_HOME/parallax` (or `~/.cache/parallax`). For offline HPC clusters, set `PARALLAX_MODEL_DIR=/path/to/parallax_esm35m_v03` or pass `--model-dir`.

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

## Method Overview (`v0.4.0`)

![Architecture & Real-World Scale](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig4_architecture_and_scale.png)

1. **2-Strand Codon-Stride-1 Bijection & Native 3-Phase Frameshift DP (`0` extra DP cells):**
   Overlapping codons $c_i = \mathrm{nt}[i:i+3]$ along both DNA strands ($2 L_{\mathrm{nt}}$ positions) are bijective with all six reading frames ($6 \times L_{\mathrm{nt}}/3$). One strictly causal DAG recurrence handles in-frame steps ($i-3$), $+1/-1$ bp frameshifts ($i-2, i-4$), affine gaps (with exact 3-state Gotoh traceback), and internal stop codons ($-\sigma_{\mathrm{stop}}$).
2. **Pure-MIT Structural–Evolutionary Representation (`5 B/res` hot DP store):**
   A 33.6M-parameter protein encoder (fine-tuned from pretrained ESM2-35M on 26,975 Swiss-Prot proteins excluding all 18,052 SCOPe40 and viral-fossil targets under `DIAMOND --ultra-sensitive` $\cup$ `MMseqs2 -s 7.5` at `E ≤ 1e-3`) compresses every target residue into `1 B` AA + `1 B` predicted 3Di state + `2 B` `RVQ-4x16` smooth Bayes-posterior evolutionary PSSM residual anchored on `BLOSUM62` + `1 B` target local 3Di compositional bias (`t_bias`, bidirectional `scale = 0.95`). The 20×20 symmetric 3Di log-odds matrix in `tables.py` is self-derived directly from 76,923 clean twilight-zone training alignments (17.14M columns), making the entire repository 100% MIT-licensed.
3. **Cache-Efficient Exact Dual-Alphabet Seeding:**
   Seed k-mer length scales from expected random Murphy-11 5-mer posting-list length $\bar{\ell}_5 = N_{\mathrm{AA}} / (s \cdot \exp(H_{\mathrm{M11}})^5)$ using the exact Shannon effective alphabet $\exp(H_{\mathrm{M11}}) = 8.93$: smaller databases ($\bar{\ell}_5 \le 90$) use `Murphy-11` 5-AA + 4-3Di plus on-device centered pooled-embedding fold retrieval; larger proteomes ($\bar{\ell}_5 > 90$, e.g. 571k Swiss-Prot) switch automatically to `Murphy-11` 6-AA (`111111` + `1101111`) + 5-3Di (`11111`) using a compact 4 B/target exact 2-hit filter (zero collision evictions) paired with an L2-resident open-addressing scoring table (`2.94 GB` index, zero abundant-family starvation).
4. **Hardware-Native CUDA Warp-Shuffle Scoring & Traceback + AVX-512/AVX2 & C++ OpenMP Calibration:**
   - **GPU (`libparallax_cuda.so`):** `__half2`-packed warp-shuffle dual-channel DP + chunked `float32` warp-shuffle 3-state Gotoh traceback (exact to float32 tie-breaking against CPU across multi-strip targets).
   - **CPU (`libparallax_fast.so`):** 32-wide AVX-512 `int16`, 16-wide AVX2 `int16`, 1-byte/cell L1-ring-buffer Gotoh traceback, safeguarded Newton–Raphson pairwise Yu–Altschul, and exact convexity-short-circuited continuous Product-MGF compositional solvers in OpenMP C++.
5. **Altschul–Gish + Continuous Product-MGF 3-Layer Calibration:**
   Combines evolutionary ($S_{\mathrm{evo}}$) and bidirectional-`compBias` structural–evolutionary ($S_{\mathrm{joint}}$) channels via $E_{\mathrm{final}} = \min(2 E_{\mathrm{evo}}, 2 E_{\mathrm{joint}})$ with Altschul–Gish finite-length edge-corrected area ($H_{\mathrm{B62}} = 0.3863$, $H_{\mathrm{joint}} = 0.2991$), Bartlett repeat-excess $\tau_{\mathrm{LR}}(Q)$, pairwise Dirichlet-shrunk Yu–Altschul + continuous Product-MGF compositional adjustment, and targeted 2-strand reflected-window $Q\text{ vs }\mathrm{rev}(T)$ subtraction.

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
| **PARALLAX v0.4.0** *(78.9 q/s dev)* | **`blastx`** | **0.6141** | **0.3710** | **0.0151** | **0.2419** | **0.6828** | **0.4422** | **0.0121** |
| DIAMOND `--ultra-sensitive` *(3.49 s)* | `blastp` | — | — | — | — | 0.4046 | 0.2014 | 0.0003 |
| MMseqs2 `-s 7.5` *(1.54 s)* | `blastp` | — | — | — | — | 0.3805 | 0.1824 | 0.0006 |
| **PARALLAX v0.4.0 *(1.57 s, 637 q/s)*** | **`blastp`** | — | — | — | — | **0.7012** | **0.4644** | **0.0147** |

*Pretrained encoder disclosure:* Base ESM2-35M and teacher ProstT5 weights were pretrained on public protein databases prior to this work; all 26,975 proteins used for PARALLAX distillation exclude every SCOPe40 Dev, SCOPe40 Blind-1, and viral-fossil target under `DIAMOND --ultra-sensitive` $\cup$ `MMseqs2 -s 7.5` (`E ≤ 1e-3`).

### 2. Short-Read Metagenomics & Long-Read Indel / Frameshift Stress

| Method | Dev 150 bp Top-1 SF (F1@1e-3) | Dev 300 bp Top-1 SF (F1@1e-3) | Dev `fs05` NonSelfSF (Cov) | Dev `fs20` NonSelfSF (Cov) | Dev `fs50` (5% indels) NonSelfSF (Cov) | **Blind-1 150 bp Top-1 SF (F1)** | **Blind-1 `fs20` NonSelfSF (Cov)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.5687 (0.5886) | 0.7677 (0.8288) | 0.6333 (0.737) | 0.3850 (0.657) | 0.1083 (0.547) | 0.5771 (0.639) | 0.4200 (0.651) |
| DIAMOND `--ultra-sensitive -F 15` | 0.5747 (0.5946) | 0.7905 (0.8384) | **0.7250** (**0.998**) | **0.5933** (**0.994**) | **0.3517** (**0.985**) | 0.5803 (0.650) | 0.6017 (**0.993**) |
| MMseqs2 `-s 7.5` | 0.5493 (0.5810) | 0.7523 (0.8092) | 0.5917 (0.823) | 0.3983 (0.881) | 0.1467 (0.909) | 0.5971 (0.629) | 0.4083 (0.875) |
| NCBI `blastx` 2.17.0+ | 0.5807 (0.5732) | 0.7617 (0.8166) | 0.6533 (0.792) | 0.4300 (0.833) | 0.1700 (0.868) | 0.6201 (0.652) | 0.4550 (0.846) |
| **PARALLAX v0.4.0** | **0.6440** (**0.6137**) | **0.8373** (**0.8613**) | 0.7233 (0.988) | 0.5917 (0.964) | 0.3433 (0.910) | **0.6967** (**0.6596**) | **0.6150** (0.974) |

### 3. Rare-Event Divergent Viral Fossil (EVE) Hunting & E-Value Calibration

![Rare-Event EVE Hunting & E-Value Calibration](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig3_eve_and_calibration.png)

| Method | Dev EVE AUPRC | Dev EVE Rec@1e-5 (FP/Mb, Cov) | **Blind-2 Chr III EVE AUPRC** | **Blind-2 Rec@1e-5 (FP/Mb, Cov)** | Dev Non-Coding Null (5,000q) FP@1e-1 / 1e-3 | Dev SCOPe40 Decoy Queries (2,000q) @1e-3 / 1e-5 / 1e-10 |
|---|---:|---:|---:|---:|---:|---:|
| DIAMOND `--ultra-sensitive` | 0.9434 | 0.7333 (0.00, 0.591) | 0.7600 | 0.7200 (0.00, 0.550) | 0.72% / 0.00% | 3 / 0 / 0 |
| DIAMOND `--ultra-sensitive -F 15` | **0.9998** | **0.9867** (0.00, 0.968) | 0.8800 | 0.8400 (0.00, 0.818) | 3.06% / 0.00% | 7 / 1 / 0 |
| MMseqs2 `-s 7.5` | 0.8438 | 0.6800 (0.00, 0.601) | 0.7987 | 0.7200 (0.00, 0.599) | 1.48% / 0.00% | **2 / 0 / 0** |
| NCBI `blastx` 2.17.0+ | 0.9729 | 0.8267 (0.00, 0.622) | 0.8800 | 0.7600 (0.00, 0.607) | 2.22% / 0.00% | 3 / 0 / 0 |
| **PARALLAX v0.4.0** | 0.9844 | **0.9867** (1.40, 0.961) | **0.9246** | **0.9200** (**0.00**, **0.895**) | **0.32% / 0.00%** | 8 / 1 / 0 *(Blind-1: **0 / 0**)* |

### 4. Real-World 571k Swiss-Prot Scale & Biological Holdouts (Blind-3 & Blind-4)

- **Index build & throughput:** 570,865 non-*Schizosaccharomyces* Swiss-Prot proteins (206.8M AA) build in `418.6 s` (`2.94 GB` on disk). Warmed H100 search on 10,000 mixed queries runs at **`124.8 q/s`** (`80.1 s`: Encode `11.5 s`, Seed `32.5 s`, Align `15.0 s`, E-values & GPU traceback `21.1 s`) — **`1.54×` faster than DIAMOND `--ultra -F 15` (`80.8 q/s`) and `7.45×` faster than NCBI `blastx` (`16.8 q/s`)**; cold-start 32-core CPU MMseqs2 `-s 7.5` is `169 q/s` and DIAMOND `--ultra` is `250 q/s`.
- **Blind-3 (1,000 real *S. pombe* genes → 571k non-*Schizosaccharomyces* Swiss-Prot):** discovery at `E ≤ 1e-5` is **`0.613`** (`0.634` at `1e-3`) in **`27.8 s`** — higher discovery than DIAMOND `--ultra` (`0.608`, `31.1 s`) and MMseqs2 `-s 7.5` (`0.600`, `15.3 s`), **`1.12×` faster than DIAMOND `--ultra`**, and **`2.55×` faster than DIAMOND `-F 15`** (`0.630`, `71.0 s`).
- **Blind-4 (500 real RefSeq viral contigs → 571k Swiss-Prot):** discovery at `E ≤ 1e-5` is **`0.800`** (`0.812` at `1e-3`) in **`31.8 s`** — **`1.73×` faster than DIAMOND `-F 15`** (`0.806`, `55.1 s`) while trailing slightly on query coverage (`0.729` vs `0.83`).

---

## Known Limitations

- **Unfiltered `E ≤ 10` top-hit wrong rate on short reads:** Calibrated short-read E-values assign realistic `E ∈ [0.1, 10]` scores to reads with no true homolog in the database, giving an unfiltered top-hit wrong rate at `-e 10` of `24.6%` (dev 150 bp) / `23.9%` (blind 150 bp) vs `16% / 5%` for DIAMOND `--ultra` (compare `42% / 37%` for NCBI `blastx` and `43% / 37%` for MMseqs2). At `E ≤ 1e-3`, precision is `100.0%` (`0` false calls) on both 150 bp sets.
- **Dev EVE host hits & CPU `int16` score ceiling:** On the Dev EVE set, PARALLAX reports `1.40 FP/Mb` at `E ≤ 1e-5` (`10` *S. pombe* Chr I/II host segments, vs `0.00 FP/Mb` for incumbents and `0.00 FP/Mb` for PARALLAX on Blind-2 Chr III). The AVX-512 and AVX2 `int16` DP kernels (scale `32/nat`) saturate at `1,024` nats (~540+ AA near-identical matches; `E` remains `0.0`), whereas the CUDA and Numba kernels are uncapped.
- **Index build & CPU-only throughput:** Index build time on 571k Swiss-Prot (`419 s` on H100) is dominated by neural target encoding versus ~2 s for amino-acid-only DIAMOND `makedb`, paying off whenever an index is searched repeatedly. While 32-core sharded CPU encoding (`~7–8k AA/s`) and 16-wide AVX2 DP (`~8 GCUPS`) accelerate CPU-only runs significantly, 100+ q/s searches remain substantially faster on an NVIDIA GPU.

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
  title        = {{PARALLAX}: Single-Setting Three-Phase Structural-Evolutionary Sequence Alignment},
  year         = {2026},
  version      = {0.4.0},
  publisher    = {OpenEvidence},
  url          = {https://github.com/openevidence/parallax}
}
```

## License

MIT License — see [LICENSE](LICENSE).
