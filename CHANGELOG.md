# Changelog

All notable changes to PARALLAX (`parallax-align`). Benchmarks for the current release are in the [README](README.md).

## v0.9.0 (2026-12-17)

- Bayesian soft-3Di scoring (`w = 0.58`, `int8` at `1/16` nat, ABI v9): Blind-1 unseen-fold `blastx` SF `0.4461 -> 0.4785` (+3.24 pp), Fold `2.38x`; `blastp` SF `0.4497 -> 0.4853` (+3.56 pp), Fold `2.23x`; Dev SCOPe40 decoys `10 -> 1`; Dev EVE AUPRC `1.0000` (`0` FP/Mb); Blind-2 EVE recall `0.84 -> 0.88`.
- Zero-dead-posting `max_df` CSR filtering cuts Swiss-Prot transient CSR RAM `9.882 -> 6.770 GB` (-31.5%); 10,000q throughput `53.9 -> 70.0 q/s` (`1.30x`); outer-loop multi-block × multi-chunk streaming (`1x` CSR build/block, `0` leaks).
- Fixed empirical `idx.bg3` joint entropy, `(qi, ti, canon_win_off)` Layer-3 grouping, frame-aware `blastx` diagonal, `scoring_version = 9` guard, and `scripts/fit_codebook_and_calibrate.py`. Unchanged `esm3di.pt` preserves `.pxdb` index compatibility.

## v0.8.0 — 2026-12-17

Production-scale and calibration release.

### Index and I/O

- **Block-sharded memory-mapped v2 index.** Persistent 36 B/res CSR tables are replaced by 5 B/res DP storage plus 60 B/target PQ-60 embeddings: 1.085 GB on 570,865-target Swiss-Prot vs 9.04 GB in v0.7.1 (8.3× smaller). Opt-in `--resume` fingerprints sequence names, residue bytes, `--block-aa` and the model SHA-256. v1 `.pxdb` indexes still load.
- **Streaming queries.** Chunked FASTA/FASTQ (including wrapped multi-line FASTQ), `.gz`, and `stdin`/`stdout` (`-`) hold constant peak RSS across 10× more reads (10k to 100k reads: +0.000 GB).
- **Transient database-scaled seeding.** A parallel C++ per-block builder with `uint32` target positions removes the 65,535-aa truncation and uses one load rule, n_aa / A^w ≤ 256 with A the alphabet size, for both alphabets (18.86 s build on 571k Swiss-Prot).

### Alignment

- **Cross-window collinear chaining (`blastx`).** Hits across adjacent 1,050-nt windows are chained with batched GPU/C++ traceback, lifting the 350-aa length and coverage ceiling. An 800-aa test gene chains to 800 aa at 100.0% coverage. Mean query coverage rises from 0.672 to 0.779 on *S. pombe* genes and from 0.725 to 0.843 on viral genomes, ahead of DIAMOND `--ultra`, DIAMOND `-F 15` and MMseqs2.
- **Native stride-1 `blastp`.** Protein DP, traceback and prefilter run at stride 1 (3× fewer DP cells) with a dedicated protein calibration. Blind `blastp` runs in 1.57 s (638.7 q/s), 2.23× faster than DIAMOND `--ultra` (3.49 s) and level with MMseqs2 (1.54 s), at Fam 0.694 / SF 0.450 / Fold 0.0132 with 0/0 decoys.
- **Exact float32 rescore.** Saturated alignments (≥ 480 nats on GPU fp16, ≥ 900 nats on CPU int16) are rescored in float32.
- **CLI.** Adds `--genetic-code` (18 NCBI tables; a *Mycoplasma* Table 4 gene goes from 93.33% / 16 mismatches to 100.0% / 0), `--threads`, `--outfmt`, `--max-hsps`, `--block-aa`, `--chunk-nt`, and `--query-db` / `--subject-db`.

### Calibration

- **Per-window reverse-target null and Bartlett autocorrelation.** Removes whole-contig median dilution on long chromosomes: chromosome III viral fossils reach AUPRC 0.9534 (#1 by +7.3 pp) at 0.000 FP/Mb (0.470 FP/Mb in v0.7.0), with 0 false positives across 20 × 25-kb biased-island null contigs.
- **Smooth clamp-free edge correction.** The 0.72 / 0.50 / 5 / 100 effective-length clamps become a smooth Gaussian renewal correction. Dev 150 bp F1 rises from 0.558 to 0.576 and Blind 150 bp F1 from 0.616 to 0.626, both at 100.0% precision.
- **One-shot adaptive DP extension.** Saturated sparse windows extend from 128 candidates up to `max_target_seqs` when the 128th candidate passes `min(evalue, 1e-3)` (Dev SCOPe40: Fam 0.620 / SF 0.376 / Fold 0.0159, 10 / 0 / 0 decoys).

## v0.7.1

- Precompiled multi-core C++ wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64); no compiler needed. No changes to the math.

## v0.7.0

- Fixes from community issues #1–#4: compositional adjustment, symmetric stop codons and bidirectional `tblastx`, macOS ARM builds and fully offline model loading, and multi-copy HSPs in `tblastn` / `tblastx`.
- Adds a Foldseek-ProstT5 baseline for `blastp` and same-database Swiss-Prot timings.
