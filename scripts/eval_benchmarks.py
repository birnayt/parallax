#!/usr/bin/env python3
"""Standard benchmark evaluator for BLAST outfmt-6 alignments across SCOPe40 remote homology,
short-read metagenomics, long-read frameshift stress, rare-event viral fossils (EVEs),
and guaranteed-null E-value calibration.
"""

from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def parse_outfmt6(path: Path) -> dict[str, list[dict]]:
    hits = defaultdict(list)
    if not path.exists():
        return hits
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 12: continue
            q, s = parts[0], parts[1]
            qs, qe = int(parts[6]), int(parts[7])
            hits[q].append({
                "s": s, "pident": float(parts[2]), "alen": int(parts[3]),
                "qstart": min(qs, qe), "qend": max(qs, qe),
                "sstart": int(parts[8]), "send": int(parts[9]),
                "evalue": float(parts[10]), "bitscore": float(parts[11]),
            })
    for q in hits:
        hits[q].sort(key=lambda h: (h["evalue"], -h["bitscore"]))
    return hits


def eval_scope40_full(tsv_path: Path, meta_path: Path) -> dict:
    meta = json.loads(meta_path.read_text())
    targets, queries = meta["targets"], meta["queries"]
    hits = parse_outfmt6(tsv_path)
    fam_totals, sf_totals, fold_totals = defaultdict(int), defaultdict(int), defaultdict(int)
    for tid, tm in targets.items():
        fam_totals[tm["fam"]] += 1; sf_totals[tm["sf"]] += 1; fold_totals[tm["fold"]] += 1

    fam_s, sf_s, fold_s, twi_s = [], [], [], []
    decoy_q_1e3, decoy_q_1e5, decoy_q_1e10 = 0, 0, 0
    for qid, qm in queries.items():
        qfam, qsf, qfold = qm["fam"], qm["sf"], qm["fold"]
        n_fam = fam_totals[qfam] - 1
        n_sf = sf_totals[qsf] - fam_totals[qfam]
        n_fold = fold_totals[qfold] - sf_totals[qsf]
        seen, tp_fam, tp_sf, tp_fold = set(), 0, 0, 0
        got_d3 = got_d5 = got_d10 = False
        hit_fp = False
        for h in hits.get(qid, []):
            sid = h["s"]
            if sid == qid or sid in seen: continue
            seen.add(sid)
            if sid.startswith("DECOY_"):
                if h["evalue"] <= 1e-3: got_d3 = True
                if h["evalue"] <= 1e-5: got_d5 = True
                if h["evalue"] <= 1e-10: got_d10 = True
                hit_fp = True
                continue
            tm = targets.get(sid)
            if tm is None: continue
            if tm["fold"] != qfold:
                hit_fp = True; continue
            if not hit_fp:
                if tm["fam"] == qfam: tp_fam += 1
                elif tm["sf"] == qsf: tp_sf += 1
                else: tp_fold += 1
        decoy_q_1e3 += int(got_d3); decoy_q_1e5 += int(got_d5); decoy_q_1e10 += int(got_d10)
        if n_fam > 0: fam_s.append(tp_fam / n_fam)
        if n_sf > 0: sf_s.append(tp_sf / n_sf)
        if n_fold > 0: fold_s.append(tp_fold / n_fold)
        if n_sf + n_fold > 0: twi_s.append((tp_sf + tp_fold) / (n_sf + n_fold))
    return {
        "n_queries": len(queries),
        "sens1fp_family": round(float(np.mean(fam_s)), 4),
        "sens1fp_superfamily": round(float(np.mean(sf_s)), 4),
        "sens1fp_fold": round(float(np.mean(fold_s)), 4),
        "sens1fp_twilight": round(float(np.mean(twi_s)), 4),
        "decoy_queries_1e3": decoy_q_1e3,
        "decoy_queries_1e5": decoy_q_1e5,
        "decoy_queries_1e10": decoy_q_1e10,
    }


def eval_evalue_null(tsv_path: Path, null_fasta: Path) -> dict:
    cats = {}
    with open(null_fasta) as f:
        for line in f:
            if line.startswith(">"):
                toks = line[1:].strip().split()
                if len(toks) > 1 and "=" in toks[1]:
                    cats[toks[0]] = toks[1].split("=")[1]
                elif "rand_gc" in toks[0] or "randgc" in toks[0] or "random" in toks[0]:
                    cats[toks[0]] = "random_gc"
                elif "revgen" in toks[0] or "rev_" in toks[0]:
                    cats[toks[0]] = "rev_genomic"
                elif "lowcomp" in toks[0] or "repeat" in toks[0]:
                    cats[toks[0]] = "low_complexity"
                else:
                    cats[toks[0]] = "unknown"
    hits = parse_outfmt6(tsv_path)
    out = {}; by_cat = {}
    cat_list = sorted(set(cats.values()))
    for thr in (1e-1, 1e-3, 1e-5, 1e-10):
        key = f"E<={thr:.0e}"
        n_fp = sum(1 for q in cats if hits.get(q) and hits[q][0]["evalue"] <= thr)
        out[key] = {"n_fp_queries": n_fp, "fp_query_rate": round(n_fp / max(1, len(cats)), 5)}
        by_cat[key] = {}
        for c in cat_list:
            qs_c = [q for q, v in cats.items() if v == c]
            n_c = sum(1 for q in qs_c if hits.get(q) and hits[q][0]["evalue"] <= thr)
            by_cat[key][c] = round(n_c / max(1, len(qs_c)), 5)
    return {"n_queries": len(cats), "overall": out, "by_category": by_cat}
