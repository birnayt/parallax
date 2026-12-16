"""Render the four PARALLAX comparison plates from benchmarks/scorecard.json.

Every plotted number is read from the scorecard; ratios and Wilson intervals are
computed here from scorecard fields. Usage: python scripts/make_figures.py [1 2 3 4]
"""
import json, math, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path(os.environ["PARALLAX_ROOT"])
S = json.load(open(ROOT / "benchmarks" / "scorecard.json"))
OUT = Path(os.environ.get("PARALLAX_FIG_OUT", ROOT / "figures")); OUT.mkdir(exist_ok=True)

DEV = S["dev_benchmarks"]; INC = DEV["incumbents"]["tools"]; PX = DEV["parallax"]
ABL = S["ablations"]; BH = S["blind_holdout"]
def blind(name):
    d = dict(BH[name]); k = [x for x in d if x.startswith("parallax")][0]
    d["parallax"] = d.pop(k); return d
B1 = blind("blind1_scope40_251_disjoint_folds"); B2 = blind("blind2_chr3_rare_event_eves")
B3 = blind("blind3_real_spombe_cds_1000"); B4 = blind("blind4_real_refseq_viral_500")
BP = S["blastp_blind1"]; VER = S["version"]

def _norm(d, ref=None):
    """Fill fields that PARALLAX runs name differently or leave to the shared benchmark definition."""
    d = dict(d)
    if "top1_fp_rate" not in d and "top1_wrong_rate" in d: d["top1_fp_rate"] = d["top1_wrong_rate"]
    for k in ("n_eve_pos", "n_contigs"):
        if ref is not None and k not in d and k in ref: d[k] = ref[k]   # same benchmark set as the other tools
    return d
PX = {k: _norm(v, DEV["incumbents_eve_pure"]["diamond_ultra_fs15"] if k == "eve_pure" else None) for k, v in PX.items()}
B1["parallax"] = {k: _norm(v) for k, v in B1["parallax"].items()}
B2["parallax"] = _norm(B2["parallax"], B2["diamond_ultra_fs15"])

NAVY, GOLD, GOLDINK = "#2E3B8E", "#E6A020", "#9A6200"
C = {"parallax": NAVY, "parallax_8m": "#7C87C8", "diamond_ultra_fs15": GOLD, "diamond_ultra_sensitive": "#5F5F5F",
     "diamond_sensitive": "#ABABAB", "diamond_very_sensitive": "#8A8A8A", "diamond_fast": "#C9C9C9",
     "mmseqs_s7.5": "#2A9D8F", "mmseqs_s4.0": "#8CCBC3", "ncbi_blastx": "#7B5EA7", "foldseek": "#B8457A"}
HATCHED = {"foldseek"}          # protein-only structural search: drawn as an open hatched bar, never as a peer of the DNA-capable tools
INK = dict(C); INK.update({"diamond_ultra_fs15": GOLDINK, "diamond_sensitive": "#6E6E6E", "diamond_fast": "#6E6E6E",
                           "diamond_very_sensitive": "#6E6E6E", "mmseqs_s7.5": "#1F776D", "mmseqs_s4.0": "#1F776D",
                           "parallax_8m": "#5661A8"})
NAME = {"parallax": "PARALLAX", "parallax_8m": "PARALLAX-8M", "diamond_fast": "DIAMOND fast",
        "diamond_sensitive": "DIAMOND sensitive", "diamond_very_sensitive": "DIAMOND very-sensitive",
        "diamond_ultra_sensitive": "DIAMOND ultra-sensitive", "diamond_ultra_fs15": "DIAMOND ultra-sensitive, frameshift mode (-F 15)",
        "mmseqs_s4.0": "MMseqs2 (-s 4.0)", "mmseqs_s7.5": "MMseqs2 (-s 7.5)", "ncbi_blastx": "NCBI blastx",
        "foldseek": "Foldseek-ProstT5 (panel C)"}
SHORT = dict(NAME); SHORT.update({"diamond_ultra_fs15": "DIAMOND ultra -F 15", "diamond_ultra_sensitive": "DIAMOND ultra",
                                  "mmseqs_s7.5": "MMseqs2 -s 7.5", "mmseqs_s4.0": "MMseqs2 -s 4.0"})
MAIN = ["diamond_sensitive", "diamond_ultra_sensitive", "diamond_ultra_fs15", "mmseqs_s7.5", "ncbi_blastx", "parallax"]
ROWS = ["parallax", "diamond_ultra_fs15", "diamond_ultra_sensitive", "diamond_sensitive", "mmseqs_s7.5", "ncbi_blastx"]
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]
GREYTXT = "#555555"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.2, "axes.labelsize": 7.6, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.linewidth": 0.75, "axes.edgecolor": "#2A2A2A", "xtick.major.width": 0.75, "ytick.major.width": 0.75,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.labelpad": 3,
})

def wilson(p, n, z=1.959964):
    k = round(p * n); p = k / n
    den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def ptitle(ax, letter, title, dx=-30, up=7):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, up), textcoords="offset points",
                fontsize=11.5, fontweight="bold", color="#111111", ha="left", va="bottom", annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(dx + 13, up + 1), textcoords="offset points",
                fontsize=8.3, color="#222222", ha="left", va="bottom", annotation_clip=False)

def legend_row(fig, keys, y, x0=0.065, names=NAME, size=7.0, gap=0.012):
    """One shared colour key, drawn as coloured squares + names on a single line."""
    r = fig.canvas.get_renderer(); x = x0
    for k in keys:
        if k in HATCHED:
            fig.patches.append(Rectangle((x, y - 0.004), 0.011, 0.0085, transform=fig.transFigure, fc="white", ec=C[k], lw=0.7, hatch="//////"))
        else:
            fig.patches.append(Rectangle((x, y - 0.004), 0.011, 0.0085, transform=fig.transFigure, fc=C[k], ec="none"))
        t = fig.text(x + 0.015, y, names[k], fontsize=size, color="#222222", va="center", ha="left",
                     fontweight="bold" if k == "parallax" else "normal")
        x = fig.transFigure.inverted().transform_bbox(t.get_window_extent(r)).x1 + gap

def spread(ys, gap):
    """Move label positions apart to at least `gap`, keeping order."""
    order = np.argsort(ys); out = np.array(ys, float)
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            d = out[b] - out[a]
            if d < gap - 1e-9:
                s = (gap - d) / 2; out[a] -= s; out[b] += s; moved = True
        if not moved: break
    return out

def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300); fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig); print("saved", OUT / f"{stem}.png")

def fmt(v):
    if v == 0: return "0"
    if v < 0.001: return f"{v:.4f}"
    if v < 0.1: return f"{v:.3f}"
    return f"{v:.2f}"

# ---------------------------------------------------------------- Figure 1
def fig1():
    fig = plt.figure(figsize=(7.8, 10.7))
    fig.text(0.012, 0.988, "PARALLAX finds remote homologs that amino-acid-only search misses, from DNA and from protein queries",
             fontsize=9.6, color="#111111", va="top", ha="left")
    fig.canvas.draw()
    legend_row(fig, MAIN + ["foldseek"], 0.961, x0=0.012, names=SHORT, size=6.8, gap=0.009)
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1.02, 1.42], hspace=0.56, left=0.092, right=0.985, top=0.915, bottom=0.045)
    levels = [("sens1fp_family", "Family", 0.84), ("sens1fp_superfamily", "Superfamily", 0.54),
              ("sens1fp_twilight", "Twilight zone", 0.32), ("sens1fp_fold", "Fold", 0.0165)]
    dev = {k: INC[k]["scope40_full"] for k in MAIN[:-1]}; dev["parallax"] = PX["scope40_full"]
    bl = {k: B1[k]["full"] for k in MAIN}
    for row, (data, letter, title) in enumerate([
            (dev, "A", "Development set: 2,000 translated queries, SCOPe40"),
            (bl, "B", "Frozen blind set: 1,000 queries from 251 held-out folds")]):
        sub = gs[row].subgridspec(1, 4, wspace=0.42)
        for j, (m, lab, ymax) in enumerate(levels):
            ax = fig.add_subplot(sub[j])
            vals = [data[k][m] for k in MAIN]
            ax.bar(range(6), vals, width=0.78, color=[C[k] for k in MAIN], ec="none")
            ax.set_ylim(0, ymax); ax.set_xlim(-0.6, 5.6); ax.set_xticks([])
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            best_k = max(MAIN[:-1], key=lambda k: data[k][m]); best = data[best_k][m]; p = data["parallax"][m]
            ax.text(5, p + ymax * 0.015, fmt(p), ha="center", va="bottom", fontsize=6.8, color=NAVY, fontweight="bold")
            bi = MAIN.index(best_k)
            ax.text(bi, best + ymax * 0.015, fmt(best), ha="center", va="bottom", fontsize=6.5, color=INK[best_k])
            ratio = p / best
            gain = f"{ratio:.1f}\u00d7" if ratio < 10 else f"{ratio:.0f}\u00d7"
            extra = f"\n(+{100 * (p - best):.0f} points)" if m == "sens1fp_family" else ""
            ax.text(0.02, 0.97, lab, transform=ax.transAxes, fontsize=7.8, va="top", ha="left", color="#222222")
            ax.text(0.02, 0.875, f"{gain} best other{extra}", transform=ax.transAxes, fontsize=6.8, va="top", ha="left", color=NAVY, linespacing=1.25)
            if j == 0:
                ax.set_ylabel("Sensitivity up to the\nfirst false positive")
                ptitle(ax, letter, title, dx=-34)
            print(f"fig1{letter} {lab}: PARALLAX {p:.4f} best other {best_k} {best:.4f} ratio {ratio:.2f} diff {p-best:+.3f}")
    # ---- C: protein queries (blastp mode) on the same blind set; Foldseek-ProstT5 is a protein-only structural baseline
    bpk = [("diamond_blastp_ultra", "diamond_ultra_sensitive"), ("mmseqs_blastp_s7.5", "mmseqs_s7.5"), ("parallax_blastp", "parallax"),
           ("foldseek_prostt5_blastp", "foldseek")]
    FS = BP["foldseek_prostt5_blastp"]; PB = BP["parallax_blastp"]
    def cbar(ax, i, v, c):
        if c in HATCHED: ax.bar(i, v, width=0.78, fc="white", ec=C[c], lw=0.7, hatch="//////")
        else: ax.bar(i, v, width=0.78, color=C[c], ec="none")
    sub = gs[2].subgridspec(1, 5, wspace=0.52)
    for j, (m, lab, _) in enumerate(levels):
        ax = fig.add_subplot(sub[j])
        vals = [BP[a_][m] for a_, _ in bpk]
        for i, (v, (_, c)) in enumerate(zip(vals, bpk)): cbar(ax, i, v, c)
        ymax = max(vals) * 1.62                                                    # headroom so the note clears the bars
        ax.set_ylim(0, ymax); ax.set_xlim(-0.75, 3.6); ax.set_xticks([])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        p = vals[2]; bi = int(np.argmax(vals[:2])); best = vals[bi]
        ax.text(2, p + ymax * 0.015, fmt(p), ha="center", va="bottom", fontsize=6.8, color=NAVY, fontweight="bold", path_effects=HALO, zorder=5)
        ax.text(bi + 0.42 if m == "sens1fp_fold" else bi, best + ymax * 0.015, fmt(best), ha="right" if m == "sens1fp_fold" else "center", va="bottom", fontsize=6.5, color=INK[bpk[bi][1]])
        ax.text(3, vals[3] + ymax * 0.015, fmt(vals[3]), ha="center", va="bottom", fontsize=6.5, color=C["foldseek"])
        ratio = p / best; gain = f"{ratio:.1f}\u00d7" if ratio < 10 else f"{ratio:.0f}\u00d7"
        ax.text(0.03, 0.97, lab, transform=ax.transAxes, fontsize=7.8, va="top", ha="left", color="#222222")
        ax.text(0.03, 0.865, f"{gain} best\namino-acid tool", transform=ax.transAxes, fontsize=6.8, va="top", ha="left", color=NAVY, linespacing=1.2)
        if j == 0:
            ax.set_ylabel("Sensitivity up to the\nfirst false positive")
            bo = lambda mm: PB[mm] / max(BP[a_][mm] for a_, _ in bpk[:2])
            ptitle(ax, "C", f"Protein queries (blastp mode), same blind set: {bo('sens1fp_superfamily'):.1f}\u00d7 the best amino-acid tool at superfamily level, "
                            f"{bo('sens1fp_fold'):.0f}\u00d7 at fold level", dx=-34, up=28)
            ax.annotate(f"Foldseek-ProstT5 (hatched; protein-only structural search, 1.2-billion-parameter encoder) scores higher on protein queries, in {FS['t_total_s']:.0f} s including CPU encoding.\n"
                        f"Queries with a shuffled-decoy hit at E \u2264 0.001 / 10\u207b\u2075: PARALLAX {PB['decoy_queries_1e3']} / {PB['decoy_queries_1e5']};  "
                        f"Foldseek-ProstT5 {FS['decoy_queries_1e3']} / {FS['decoy_queries_1e5']};  DIAMOND ultra {BP['diamond_blastp_ultra']['decoy_queries_1e3']} / {BP['diamond_blastp_ultra']['decoy_queries_1e5']};  "
                        f"MMseqs2 -s 7.5 {BP['mmseqs_blastp_s7.5']['decoy_queries_1e3']} / {BP['mmseqs_blastp_s7.5']['decoy_queries_1e5']} (of {FS['n_queries']:,} queries).", linespacing=1.3,
                        xy=(0, 1), xycoords="axes fraction", xytext=(-21, 7), textcoords="offset points", fontsize=6.6, color=GREYTXT, ha="left", va="bottom", annotation_clip=False)
        print(f"fig1C {lab}: PARALLAX blastp {p:.4f} best amino-acid {bpk[bi][0]} {best:.4f} ratio {ratio:.2f}; foldseek {vals[3]:.4f}")
    ax = fig.add_subplot(sub[4])
    ts = [BP[a_]["t_total_s"] for a_, _ in bpk]; nqb = PB["n_queries"]
    for i, (t_, (_, c)) in enumerate(zip(ts, bpk)):
        ax.plot([i, i], [0.6, t_], color="#DDDDDD", lw=0.8, zorder=1)
        ax.scatter([i], [t_], s=34, color=C[c], ec="white", lw=0.5, zorder=3, marker="D" if c == "parallax" else "o")

    ax.scatter([3], [FS["t_search_only_s"]], s=30, fc="white", ec=C["foldseek"], lw=1.1, zorder=3)
    ax.text(3.45, FS["t_search_only_s"], f"{FS['t_search_only_s']:.2f}\nsearch\nonly", ha="left", va="center", fontsize=6.2, color=C["foldseek"], linespacing=1.1)
    ax.set_yscale("log"); ax.set_ylim(0.6, 60000); ax.set_xlim(-0.75, 5.3)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{t_:.2f}" if t_ < 100 else f"{t_:.0f}" for t_ in ts], fontsize=6.3, rotation=90); ax.tick_params(axis="x", length=0, pad=2)
    for tl, (_, c) in zip(ax.get_xticklabels(), bpk):
        tl.set_color(INK[c]); tl.set_fontweight("bold" if c == "parallax" else "normal")
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1,000"]); ax.minorticks_off()
    ax.set_ylabel("Wall time (s, log scale)", labelpad=1)
    ax.text(0.03, 0.97, "Time", transform=ax.transAxes, fontsize=7.8, va="top", ha="left", color="#222222")
    qps = nqb / round(ts[2], 2)                                                    # from the time as printed on the mark
    ax.text(0.03, 0.865, f"PARALLAX: {qps:.0f}\nqueries/s end to end", transform=ax.transAxes, fontsize=6.8, va="top", ha="left", color=NAVY, linespacing=1.2)
    print(f"fig1C time: parallax {ts[2]} s ({nqb / ts[2]:.1f} q/s) diamond {ts[0]} mmseqs {ts[1]} foldseek {ts[3]} (search only {FS['t_search_only_s']})")
    sub = gs[3].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.62)
    # ---- D: sensitivity vs throughput
    ax = fig.add_subplot(sub[0])
    pts = {k: (v["scope40_full"]["q_per_s"], v["scope40_full"]["sens1fp_superfamily"]) for k, v in INC.items()}
    nq = PX["scope40_full"]["n_queries"]
    pts["parallax"] = (nq / PX["scope40_full"]["t_total_s"], PX["scope40_full"]["sens1fp_superfamily"])
    g8 = ABL["ablation_esm8m_scope40"]; pts["parallax_8m"] = (nq / g8["t_total_s"], g8["sens1fp_superfamily"])
    ceil_k = max(INC, key=lambda k: pts[k][1]); ceil = pts[ceil_k][1]
    ax.axhspan(0, ceil, color="#F3F4F6", zorder=0)
    ax.axhline(ceil, color="#9A9A9A", lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(3050, ceil + 0.006, "best amino-acid-only result", fontsize=6.6, color=GREYTXT, ha="right", va="bottom")
    dia = ["diamond_fast", "diamond_very_sensitive", "diamond_sensitive", "diamond_ultra_sensitive", "diamond_ultra_fs15"]
    ax.plot([pts[k][0] for k in dia], [pts[k][1] for k in dia], color="#BDBDBD", lw=0.9, zorder=2)
    ax.plot([pts[k][0] for k in ["mmseqs_s4.0", "mmseqs_s7.5"]], [pts[k][1] for k in ["mmseqs_s4.0", "mmseqs_s7.5"]], color="#8CCBC3", lw=0.9, zorder=2)
    ax.plot([pts[k][0] for k in ["parallax_8m", "parallax"]], [pts[k][1] for k in ["parallax_8m", "parallax"]], color="#7C87C8", lw=0.9, zorder=2)
    for k, (x, y) in pts.items():
        big = k.startswith("parallax")
        ax.scatter([x], [y], s=46 if big else 26, color=C[k], ec="white", lw=0.6, zorder=4, marker="D" if big else "o")
    lab = {"parallax": (8, 0, "left", f"PARALLAX {VER}\n{pts['parallax'][0]:.1f} queries/s"), "parallax_8m": (8, -2, "left", "PARALLAX-8M\n(smaller encoder,\nv0.1.0 run)"),
           "diamond_ultra_fs15": (-6, 4, "right", "DIAMOND ultra -F 15"), "diamond_ultra_sensitive": (7, -2, "left", "ultra"),
           "diamond_very_sensitive": (7, 1, "left", "very-sens."), "diamond_sensitive": (-6, -6, "right", "sensitive"),
           "diamond_fast": (-7, 0, "right", "DIAMOND fast"), "mmseqs_s7.5": (-12, -17, "right", "MMseqs2 -s 7.5"),
           "mmseqs_s4.0": (-7, -2, "right", "MMseqs2 -s 4.0"), "ncbi_blastx": (-16, -7, "right", "NCBI blastx")}
    for k, (dx, dy, ha, t) in lab.items():
        ax.annotate(t, pts[k], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.6,
                    color=INK[k], fontweight="bold" if k == "parallax" else "normal", path_effects=HALO, zorder=5)
    ax.set_xscale("log"); ax.set_xlim(20, 4600); ax.set_ylim(0, 0.54)
    ax.set_xticks([30, 100, 300, 1000, 3000]); ax.set_xticklabels(["30", "100", "300", "1,000", "3,000"]); ax.minorticks_off()
    ax.set_xlabel("Queries per second (log scale) \u2192 faster"); ax.set_ylabel("Superfamily sensitivity")
    ax.text(0.985, 0.985, "DNA queries, development set\nPARALLAX: one GPU + 32 cores, one setting\nOthers: 32 cores, one point per sensitivity tier",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.4, color=GREYTXT, linespacing=1.35)
    ptitle(ax, "D", "Above the amino-acid ceiling, but slower", dx=-34)
    for k in pts: print(f"fig1D {k}: {pts[k][0]:.1f} q/s, SF {pts[k][1]:.4f}")
    # ---- E: ablation strip. The five rows above the gap are all runs of the current version; only the smaller-encoder row is a v0.1.0 run.
    rows = [("Sequence-profile only", ABL["ablation_evo_only"], "#A9B0DC"),
            ("+ structure-alphabet channel", ABL["ablation_sparse_csr_no_pooled_gemm"], "#6C78C0"),
            (f"+ pooled fold prefilter = PARALLAX {VER}", PX["scope40_full"], NAVY),
            ("without reverse-target null", ABL["ablation_no_layer3_rev"], "#7C87C8"),
            ("without composition correction", ABL["ablation_no_layer2_comp"], "#7C87C8"),
            None,
            ("PARALLAX-8M (smaller encoder,\nv0.1.0 run)", ABL["ablation_esm8m_scope40"], "#C3C8E6")]
    best_inc = {m: max(INC[k]["scope40_full"][m] for k in INC) for m in ["sens1fp_family", "sens1fp_superfamily"]}
    sd = sub[1].subgridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.12)
    for j, (m, lab_, xmax) in enumerate([("sens1fp_family", "Family", 0.75), ("sens1fp_superfamily", "Superfamily", 0.5)]):
        ax = fig.add_subplot(sd[j])
        ys = []
        for i, r in enumerate(rows):
            if r is None: continue
            y = len(rows) - 1 - i; ys.append((y, r[0]))
            ax.barh(y, r[1][m], height=0.66, color=r[2], ec="none")
            ax.text(r[1][m] + xmax * 0.02, y, f"{r[1][m]:.3f}", va="center", ha="left", fontsize=6.6,
                    color=NAVY if r[2] == NAVY else "#333333", fontweight="bold" if r[2] == NAVY else "normal", path_effects=HALO, zorder=5)
            print(f"fig1E {r[0]!r} {lab_}: {r[1][m]:.4f} decoys@1e-3 {r[1].get('decoy_queries_1e3')}")
        ax.axvline(best_inc[m], color=GOLDINK, lw=0.8, ls=(0, (3, 2)), zorder=3)
        ax.set_xlim(0, xmax * 1.24); ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xticks([0, 0.25, 0.5] if xmax > 0.5 else [0, 0.2, 0.4]); ax.set_xlabel(f"{lab_}\nsensitivity")
        ax.set_yticks([y for y, _ in ys]); ax.set_yticklabels([t for _, t in ys] if j == 0 else []); ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(j == 0)
        if j == 1:
            ax.text(best_inc[m], 1.0, " best other tool", color=GOLDINK, fontsize=6.4, va="center", ha="left", path_effects=HALO)
        if j == 0:
            ptitle(ax, "E", "The structure channel gives the gain; the null cuts decoy hits", dx=-146)
    ax = fig.add_subplot(sd[2]); ax.axis("off"); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(0, 1)
    ax.text(0.5, -0.75, "Queries with\na decoy hit,\nE \u2264 0.001", ha="center", va="top", fontsize=6.6, color="#222222", linespacing=1.2, clip_on=False)
    for i, r in enumerate(rows):
        if r is None: continue
        d_ = r[1].get("decoy_queries_1e3")
        ax.text(0.5, len(rows) - 1 - i, "not run" if d_ is None else str(d_), ha="center", va="center", fontsize=6.6 if d_ is not None else 6.2,
                color=NAVY if r[2] == NAVY else (GREYTXT if d_ is None else "#333333"), fontweight="bold" if r[2] == NAVY else "normal")
    save(fig, "fig1_remote_homology_pareto")

# ---------------------------------------------------------------- Figure 2
def end_labels(ax, x, items, gap, size=6.6, dx=5):
    """items: [(y, text, color)] -> labels right of x, spread apart, thin leaders."""
    ys = spread([i[0] for i in items], gap)
    for (y, t, c), yl in zip(items, ys):
        ax.annotate(t, (x, y), xytext=(x + dx, yl), textcoords=("data"), ha="left", va="center", fontsize=size, color=c,
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=c, lw=0.5, shrinkA=0, shrinkB=2))

def fig2():
    fig = plt.figure(figsize=(7.8, 8.9))
    _o = [k for k in MAIN if k != "parallax"]
    _rec = lambda d_: d_["nonself_sf_recall_1e3"]
    long_lead = (all(_rec(PX[r]) > max(_rec(INC[k][r]) for k in _o) for r in ("long_fs05", "long_fs20", "long_fs50"))
                 and _rec(B1["parallax"]["long_fs20"]) > max(_rec(B1[k]["long_fs20"]) for k in _o))
    fig.text(0.012, 0.987, "One PARALLAX setting has the highest short-read top-hit accuracy and " +
             ("the highest recall on indel-rich long reads" if long_lead else "keeps pace with a frameshift mode"),
             fontsize=9.4, color="#111111", va="top", ha="left")
    fig.canvas.draw()
    legend_row(fig, MAIN, 0.955, x0=0.012, names=SHORT)
    gs = [fig.add_gridspec(1, 1, left=0.20, right=0.985, top=0.850, bottom=0.675),
          fig.add_gridspec(1, 1, left=0.085, right=0.985, top=0.575, bottom=0.335),
          fig.add_gridspec(1, 1, left=0.20, right=0.985, top=0.235, bottom=0.055)]
    gs = [g[0] for g in gs]
    # ---- A: short reads
    sets = [("150 bp reads", {**{k: INC[k]["short_150bp"] for k in ROWS[1:]}, "parallax": PX["short_150bp"]}),
            ("300 bp reads", {**{k: INC[k]["short_300bp"] for k in ROWS[1:]}, "parallax": PX["short_300bp"]}),
            ("150 bp, blind set", {k: B1[k]["short_150bp"] for k in ROWS})]
    sub = gs[0].subgridspec(1, 3, wspace=0.34); lead, clean = {}, {}
    for j, (title, d) in enumerate(sets):
        ax = fig.add_subplot(sub[j])
        n = d["parallax"]["n_reads"]
        for i, k in enumerate(ROWS):
            y = len(ROWS) - 1 - i; v = d[k]
            if k == "parallax": ax.axhspan(y - 0.5, y + 0.5, color="#EEF0FA", zorder=0)
            lo, hi = wilson(v["top1_sf_recall"], v["n_reads"])
            ax.plot([lo, hi], [y, y], color=C[k], lw=1.3, zorder=2, solid_capstyle="butt")
            ax.scatter([v["top1_sf_recall"]], [y], s=30, color=C[k], ec="white", lw=0.5, zorder=3)
            ax.scatter([v["e1e3_f1"]], [y], s=26, marker="D", fc="white", ec=C[k], lw=1.1, zorder=3)
            ax.text(1.0, y, f"{100 * v['top1_fp_rate']:.0f}%", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=6.6, color=NAVY if k == "parallax" else "#444444", fontweight="bold" if k == "parallax" else "normal")
            print(f"fig2A {title} {k}: top1 {v['top1_sf_recall']:.4f} F1 {v['e1e3_f1']:.4f} top1 wrong {v['top1_fp_rate']:.4f} n {v['n_reads']}")
        ax.set_xlim(0.44, 1.0); ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xticks([0.5, 0.6, 0.7, 0.8])
        ax.spines["bottom"].set_bounds(0.44, 0.88)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([SHORT[k] for k in ROWS[::-1]] if j == 0 else []); ax.tick_params(axis="y", length=0)
        if j == 0:
            ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_color(NAVY)
        ax.text(0.0, 1.10, f"{title}  (n = {n:,})", transform=ax.transAxes, fontsize=7.2, color="#222222", ha="left", va="bottom")
        ax.text(1.0, 1.02, "top hit wrong", transform=ax.transAxes, fontsize=6.4, color=GREYTXT, ha="right", va="bottom")
        ax.set_xlabel("Score (0 to 1)")
        others = [k for k in ROWS if k != "parallax"]
        lead[title] = all(d["parallax"][m] > max(d[k][m] for k in others) for m in ("top1_sf_recall", "e1e3_f1"))
        clean[title] = d["parallax"].get("e1e3_precision") == 1.0
        if j == 0: axA = ax
    n150 = sum(clean[t] for t in clean if t.startswith("150"))
    others = [k for k in ROWS if k != "parallax"]
    top1_lead = [t for t, d in sets if d["parallax"]["top1_sf_recall"] > max(d[k]["top1_sf_recall"] for k in others)]
    f1_lead = [t for t, d in sets if d["parallax"]["e1e3_f1"] > max(d[k]["e1e3_f1"] for k in others)]
    tA = ("Short reads: highest top-hit accuracy on all three sets" if len(top1_lead) == 3
          else f"Short reads: highest top-hit accuracy on {len(top1_lead)} of 3 sets")
    if len(f1_lead) == 3: tA += "; highest F1 on all three"
    elif f1_lead == ["300 bp reads"]: tA += "; highest F1 at 300 bp, below DIAMOND ultra and NCBI blastx at 150 bp"
    else: tA += f"; highest F1 on {len(f1_lead)} of 3"
    print("fig2A title:", tA, "| top1 lead", top1_lead, "| F1 lead", f1_lead, "| precision at 1e-3", clean)
    ptitle(axA, "A", tA, dx=-108, up=44)
    h = [Line2D([], [], marker="o", ls="-", color="#444444", ms=4.5, lw=1.2, label="Top hit in the correct superfamily (95% interval)"),
         Line2D([], [], marker="D", ls="none", mfc="white", mec="#444444", ms=4.2, mew=1.0, label="F1 of hits called at E \u2264 0.001")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.195, 0.912), ncol=2, fontsize=6.6, handletextpad=0.4, columnspacing=1.4, borderaxespad=0)
    # ---- B, C: indel stress
    sub = gs[1].subgridspec(1, 4, width_ratios=[1, 0.82, 1, 0.66], wspace=0.0)
    rates = [("long_fs05", 0.5), ("long_fs20", 2.0), ("long_fs50", 5.0)]
    def series(metric):
        d = {k: [INC[k][r][metric] for r, _ in rates] for k in MAIN[:-1]}; d["parallax"] = [PX[r][metric] for r, _ in rates]; return d
    xs = [x for _, x in rates]
    for j, (metric, ylab, ylim, letter, title, gap) in enumerate([
            ("nonself_sf_recall_1e3", "Remote-homolog recall at E \u2264 0.001", (0, 0.85), "B", "Highest recall at every indel rate" if long_lead else "Recall holds up as indels accumulate", 0.042),
            ("mean_best_hsp_coverage", "Fraction of the true region covered\nby the best alignment", (0.5, 1.02), "C", "Alignments stay in one piece, as in the frameshift mode", 0.026)]):
        ax = fig.add_subplot(sub[2 * j]); d = series(metric)
        for k in MAIN:
            top = k in ("parallax", "diamond_ultra_fs15")
            ax.plot(xs, d[k], color=C[k], lw=2.0 if k == "parallax" else 1.3, marker="o", ms=4.2 if top else 3.4,
                    mec="white", mew=0.5, zorder=4 if k == "parallax" else 3, ls="-" if k != "diamond_ultra_fs15" else (0, (4, 1.5)))
            if metric == "nonself_sf_recall_1e3" and top:
                n = PX["long_fs05"]["n_domains"]
                for x, v in zip(xs, d[k]):
                    lo, hi = wilson(v, n); xo = x + (0.07 if k == "parallax" else -0.07)
                    ax.plot([xo, xo], [lo, hi], color=C[k], lw=0.8, zorder=2)
            print(f"fig2{letter} {k}: {[round(v, 4) for v in d[k]]}")
        names = dict(SHORT)
        items = [(d[k][-1], names[k], INK[k]) for k in MAIN]
        if metric == "mean_best_hsp_coverage":
            items = [(d[k][-1], names[k], INK[k]) for k in MAIN if k != "diamond_sensitive"]
            items = [(y, "DIAMOND sensitive and ultra" if t == "DIAMOND ultra" else t, c) for y, t, c in items]
        end_labels(ax, 5.0, items, gap, dx=0.35)
        ax.set_xlim(0.2, 5.25); ax.set_ylim(*ylim); ax.set_xticks(xs); ax.set_xticklabels(["0.5%", "2%", "5%"])
        ax.set_xlabel("Indel rate in long reads"); ax.set_ylabel(ylab)
        ptitle(ax, letter, title, dx=-36)
        if j == 0:
            ax.text(0.03, 0.04, "300 reads, 600 domains per rate\nbars: 95% intervals", transform=ax.transAxes, fontsize=6.4, color=GREYTXT, va="bottom", linespacing=1.35)
        else:
            ax.text(0.03, 0.04, "y-axis starts at 0.5", transform=ax.transAxes, fontsize=6.4, color=GREYTXT, va="bottom")
    # ---- D: blind long reads
    sub = gs[2].subgridspec(1, 2, wspace=0.16)
    for j, (metric, xlab, xlim) in enumerate([("nonself_sf_recall_1e3", "Remote-homolog recall at E \u2264 0.001 (95% interval)", (0, 0.75)),
                                             ("mean_best_hsp_coverage", "Fraction of true region covered by best alignment", (0, 1.12))]):
        ax = fig.add_subplot(sub[j])
        for i, k in enumerate(ROWS):
            y = len(ROWS) - 1 - i; v = B1[k]["long_fs20"][metric]
            ax.barh(y, v, height=0.66, color=C[k], ec="none")
            if metric == "nonself_sf_recall_1e3":
                lo, hi = wilson(v, B1[k]["long_fs20"]["n_domains"]); ax.plot([lo, hi], [y, y], color="#222222", lw=0.8)
                tx = hi
            else: tx = v
            ax.text(tx + xlim[1] * 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=6.6,
                    color=NAVY if k == "parallax" else "#333333", fontweight="bold" if k == "parallax" else "normal")
            print(f"fig2D {k} {metric}: {v:.4f}")
        ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlabel(xlab)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([SHORT[k] for k in ROWS[::-1]] if j == 0 else []); ax.tick_params(axis="y", length=0)
        if j == 0:
            ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_color(NAVY)
            rk = sorted(ROWS, key=lambda q: -B1[q]["long_fs20"]["nonself_sf_recall_1e3"])
            tD = ("Blind set, 2% indels: highest recall of any tool, within sampling error of the frameshift mode (600 domains)" if rk[0] == "parallax"
                  else "Blind set, 2% indels: level with the frameshift mode, ahead of standard modes (600 domains)")
            ptitle(ax, "D", tD, dx=-108)
        else:
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    save(fig, "fig2_short_long_frameshift")

# ---------------------------------------------------------------- Figure 3
def fig3():
    fig = plt.figure(figsize=(7.8, 9.6))
    fig.text(0.012, 0.987, "PARALLAX recovers viral fossils on a held-out chromosome and reports almost no hits on null sequence",
             fontsize=9.4, color="#111111", va="top", ha="left")
    fig.canvas.draw()
    legend_row(fig, MAIN, 0.957, x0=0.012, names=SHORT)
    L = 0.20
    # ---- A: viral fossils
    gA = fig.add_gridspec(1, 4, left=L, right=0.985, top=0.850, bottom=0.675, width_ratios=[1, 1, 1, 0.55], wspace=0.14)
    devE = {k: DEV["incumbents_eve_pure"][k] for k in ROWS[1:]}; devE["parallax"] = PX["eve_pure"]
    cols = [("auprc", "Area under precision-recall", False), ("eve_recall_at_1e5", "Fossils found at E \u2264 10\u207b\u2075\n(with 95% interval)", True),
            ("mean_eve_span_cov", "Fraction of each fossil covered", False)]
    for j, (m, xlab, ci) in enumerate(cols):
        ax = fig.add_subplot(gA[j])
        for i, k in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            if k == "parallax": ax.axhspan(y - 0.5, y + 0.5, color="#EEF0FA", zorder=0)
            for d, off, filled in [(devE[k], 0.17, False), (B2[k], -0.17, True)]:
                v = d[m]
                if ci:
                    lo, hi = wilson(v, d["n_eve_pos"]); ax.plot([lo, hi], [y + off] * 2, color=C[k], lw=1.1, zorder=2, solid_capstyle="butt")
                ax.scatter([v], [y + off], s=30, marker="o", fc=C[k] if filled else "white", ec=C[k], lw=1.1, zorder=3)
                print(f"fig3A {k} {m} {'blind' if filled else 'dev'}: {v:.4f}")
        ax.set_xlim(0.4, 1.03); ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlabel(xlab)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([SHORT[k] for k in ROWS[::-1]] if j == 0 else []); ax.tick_params(axis="y", length=0)
        if j == 0:
            ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_color(NAVY)
            b2p = B2["parallax"]; top = b2p["auprc"] >= max(B2[q]["auprc"] for q in ROWS[1:])
            fpo = max(max(devE[q]["fp_per_mb_at_1e5"], B2[q]["fp_per_mb_at_1e5"]) for q in ROWS[1:])
            tA3 = "Viral fossils in host DNA: " + ("best precision-recall area on the held-out chromosome" if top else "development and held-out chromosome")
            if b2p["fp_per_mb_at_1e5"] == 0 and PX["eve_pure"]["fp_per_mb_at_1e5"] == 0: tA3 += ", no false hit"
            else: tA3 += f", at {b2p['fp_per_mb_at_1e5']:.2f} false hits per Mb" + (" (other tools: none)" if fpo == 0 else "")
            print("fig3A title:", tA3)
            ptitle(ax, "A", tA3, dx=-108, up=46)
    ax = fig.add_subplot(gA[3]); ax.axis("off"); ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlim(0, 1)
    ax.axhspan(len(ROWS) - 1.5, len(ROWS) - 0.5, color="#EEF0FA", zorder=0)
    ax.text(1.0, 1.02, "False hits per Mb\ndevelop. / blind", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color=GREYTXT, linespacing=1.3)
    for i, k in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        ax.text(0.97, y, f"{devE[k]['fp_per_mb_at_1e5']:.2f} / {B2[k]['fp_per_mb_at_1e5']:.2f}", ha="right", va="center", fontsize=6.8,
                color=NAVY if k == "parallax" else "#444444", fontweight="bold" if k == "parallax" else "normal")
    nd, nb = PX["eve_pure"], B2["parallax"]
    h = [Line2D([], [], marker="o", ls="none", mfc="white", mec="#444444", ms=4.6, mew=1.0,
                label=f"Development: {nd['n_eve_pos']} fossils in {nd['n_contigs']:,} host segments"),
         Line2D([], [], marker="o", ls="none", mfc="#444444", mec="#444444", ms=4.6, mew=1.0,
                label=f"Frozen blind test, held-out chromosome: {nb['n_eve_pos']} fossils in {nb['n_contigs']} segments"),
         ]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(L - 0.005, 0.898), ncol=2, fontsize=6.6, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
    # ---- B: null calibration
    gB = [fig.add_gridspec(1, 1, left=0.085, right=0.335, top=0.560, bottom=0.345)[0],
          fig.add_gridspec(1, 1, left=0.655, right=0.985, top=0.560, bottom=0.345)[0]]
    AM = S["additional_metrics"]; dd = AM["dev_scope40_decoy_queries_2000"]; bd = AM["blind1_scope40_decoy_queries_1000"]
    trip = lambda q: " / ".join(str(q[e]) for e in ("E<=1e-3", "E<=1e-5", "E<=1e-10") if e in q)
    fig.text(0.085, 0.295, "Shuffled decoy targets: number of queries with a decoy hit at E \u2264 10\u207b\u00b3 / 10\u207b\u2075 / 10\u207b\u00b9\u2070.\n"
             f"Development set ({PX['scope40_full']['n_queries']:,} queries): PARALLAX {trip(dd['parallax'])};  DIAMOND ultra {trip(dd['diamond_ultra_sensitive'])};  "
             f"DIAMOND ultra -F 15 {trip(dd['diamond_ultra_fs15'])}.\n"
             f"Blind set ({B1['parallax']['full']['n_queries']:,} queries): PARALLAX {bd['parallax']['E<=1e-3']} at E \u2264 10\u207b\u00b3 and {bd['parallax']['E<=1e-5']} at E \u2264 10\u207b\u2075;  "
             f"DIAMOND ultra -F 15 {bd['diamond_ultra_fs15']['E<=1e-3']} at E \u2264 10\u207b\u00b3.",
             fontsize=6.6, color="#333333", va="top", ha="left", linespacing=1.4)
    ax = fig.add_subplot(gB[0])
    thr = [("E<=1e-10", 1e-10), ("E<=1e-05", 1e-5), ("E<=1e-03", 1e-3), ("E<=1e-01", 1e-1)]
    nul = {k: INC[k]["evalue_null"] for k in MAIN[:-1]}; nul["parallax"] = PX["evalue_null"]
    nq = nul["parallax"]["n_queries"]; floor = 1.0 / nq; zero_y = floor * 0.55
    xx = np.logspace(-11, 0, 50); ax.plot(xx, np.minimum(xx, 1), color="#444444", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(1.2e-3, 6e-3, "expected if E-values\nwere exact", fontsize=6.4, color=GREYTXT, ha="right", va="bottom", linespacing=1.3)
    ax.axhspan(1e-5, floor * 0.8, color="#F3F4F6", zorder=0)
    ax.text(3e-8, zero_y, f"none in {nq:,}", fontsize=6.4, color=GREYTXT, va="center", ha="center")
    items = []
    for i, k in enumerate(MAIN):
        jit = 10 ** ((i - 2.5) * 0.11)
        for key, x in thr:
            o = nul[k]["overall"][key]; r = o["fp_query_rate"]
            if r == 0:
                ax.scatter([x * jit], [zero_y], s=20, marker="v", color=C[k], ec="white", lw=0.4, zorder=3)
            else:
                lo, hi = wilson(r, nq); ax.plot([x] * 2, [max(lo, floor * 0.8), hi], color=C[k], lw=0.9, zorder=2)
                ax.scatter([x], [r], s=30, color=C[k], ec="white", lw=0.5, zorder=4)
                items.append((math.log10(r), f"{SHORT[k]}  {100 * r:.2f}%", INK[k], r))
            print(f"fig3B {k} {key}: {r} ({o['n_fp_queries']} queries)")
    ys = spread([i[0] for i in items], 0.17)
    for (ly, t, c, r), yl in zip(items, ys):
        ax.annotate(t, (0.1, r), xytext=(0.45, 10 ** yl), ha="left", va="center", fontsize=6.6, color=c, annotation_clip=False,
                    fontweight="bold" if t.startswith("PARALLAX") else "normal",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.5, shrinkA=0, shrinkB=3))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-11, 0.25); ax.set_ylim(floor * 0.36, 0.3)
    ax.set_xticks([1e-10, 1e-5, 1e-3, 1e-1]); ax.set_xticklabels(["10\u207b\u00b9\u2070", "10\u207b\u2075", "0.001", "0.1"]); ax.minorticks_off()
    ax.set_yticks([1e-3, 1e-2, 1e-1]); ax.set_yticklabels(["0.1%", "1%", "10%"])
    ax.set_xlabel("E-value cutoff (log scale)"); ax.set_ylabel(f"Null queries with any hit (log scale)")
    ptitle(ax, "B", f"{nq:,} sequences with no true homolog", dx=-36, up=30)
    # ---- C: by category at E<=0.1
    cats = [("random_gc", "Random,\nGC-matched"), ("rev_genomic", "Reversed\ngenome"), ("low_complexity", "Repeats and\nlow complexity")]
    sub = gB[1].subgridspec(1, 3, wspace=0.12)
    for j, (cat, lab) in enumerate(cats):
        ax = fig.add_subplot(sub[j])
        for i, k in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            if "by_category" not in nul[k]:      # run reported only the overall rate
                if j == 0:
                    o = nul[k]["overall"]["E<=1e-01"]
                    fig.text(0.0005, y, f"{100 * o['fp_query_rate']:.2f}% overall ({o['n_fp_queries']} of {nul[k]['n_queries']:,}); not split by category",
                             transform=ax.transData, fontsize=6.6, color=NAVY, fontweight="bold", va="center", ha="left", zorder=6)
                continue
            v = nul[k]["by_category"]["E<=1e-01"][cat]
            ax.barh(y, v, height=0.66, color=C[k], ec="none")
            ax.text(v + 0.002, y, "0" if v == 0 else f"{100 * v:.2g}%", va="center", ha="left", fontsize=6.6,
                    color=NAVY if k == "parallax" else "#333333", fontweight="bold" if k == "parallax" else "normal")
            print(f"fig3C {k} {cat}: {v}")
        ax.set_xlim(0, 0.085); ax.set_xticks([0, 0.03, 0.06]); ax.set_xticklabels(["0", "3%", "6%"]); ax.set_ylim(-0.6, len(ROWS) - 0.4)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([SHORT[k] for k in ROWS[::-1]] if j == 0 else []); ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(j == 0)
        ax.text(0.0, 1.02, lab, transform=ax.transAxes, fontsize=6.8, color="#222222", ha="left", va="bottom", linespacing=1.25)
        if j == 1: ax.set_xlabel("Null queries with a hit at E \u2264 0.1")
        if j == 0:
            ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_color(NAVY)
            ptitle(ax, "C", "Where the false hits come from", dx=-100, up=30)
    # ---- D: symmetric folds
    gD = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.195, bottom=0.040, wspace=0.26)
    sym = ABL["ablation_symmetric_folds"]
    groups = [(f"{sym['n_sym_queries']} queries from symmetric folds (propellers, barrels, solenoids); v0.1.0 runs", sym["with_layer3"], sym["without_layer3"]),
              (f"All {PX['scope40_full']['n_queries']:,} development queries; {VER} runs", PX["scope40_full"], ABL["ablation_no_layer3_rev"])]
    mets = [("sens1fp_family", "Family"), ("sens1fp_superfamily", "Superfamily"), ("sens1fp_twilight", "Twilight zone"), ("sens1fp_fold", "Fold")]
    for j, (title, w, wo) in enumerate(groups):
        ax = fig.add_subplot(gD[j])
        for i, (m, lab) in enumerate(mets):
            ax.bar(i - 0.2, w[m], width=0.36, color=NAVY, ec="none"); ax.bar(i + 0.2, wo[m], width=0.36, color="#B9BFE3", ec="none")
            ax.text(i - 0.2, w[m] + 0.012, f"{w[m]:.3f}", ha="center", va="bottom", fontsize=6.4, color=NAVY)
            ax.text(i + 0.2, wo[m] + 0.012, f"{wo[m]:.3f}", ha="center", va="bottom", fontsize=6.4, color="#5661A8")
            print(f"fig3D {title[:12]} {lab}: with {w[m]:.4f} without {wo[m]:.4f}")
        ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in mets]); ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 0.78); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_xlim(-0.6, 3.6)
        ax.text(0.0, 1.0, title, transform=ax.transAxes, fontsize=6.9, color="#222222", ha="left", va="bottom")
        if j == 0:
            ax.set_ylabel("Sensitivity up to the\nfirst false positive")
            ptitle(ax, "D", "The reversed-target check does not cost sensitivity on internally repetitive folds", dx=-36, up=20)
        else:
            ax.text(0.99, 0.97, "with reversed-target check", transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=NAVY)
            ax.text(0.99, 0.88, "without", transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color="#5661A8")
    save(fig, "fig3_eve_and_calibration")

# ---------------------------------------------------------------- Figure 4
def badge(ax, x, y, n, text):
    ax.add_patch(Circle((x + 1.1, y), 1.15, fc=NAVY, ec="none", zorder=5))
    ax.text(x + 1.1, y - 0.03, str(n), color="white", fontsize=6.8, ha="center", va="center", zorder=6, fontweight="bold")
    ax.text(x + 3.0, y, text, color="#111111", fontsize=7.8, ha="left", va="center")

def arrow(ax, p0, p1, color="#8C8C8C", lw=0.9, head=4.5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head},head_width={head * 0.5}", color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=4, mutation_scale=1.0))

def fig4():
    TEAL, CRIM = "#2A9D8F", "#C0392B"
    fig = plt.figure(figsize=(7.8, 9.3))
    fig.text(0.012, 0.988, "How PARALLAX works, and what it costs at database scale", fontsize=9.6, color="#111111", va="top", ha="left")
    fig.text(0.988, 0.986, f"PARALLAX {VER}: MIT-licensed (code, matrix & weights)", fontsize=6.8, color=GREYTXT, va="top", ha="right")
    axw, axh = 0.976, 0.4235
    ax = fig.add_axes([0.012, 0.535, axw, axh]); H = 100 * (axh * 9.3) / (axw * 7.8)
    ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0, H - 0.2, "A", fontsize=11.5, fontweight="bold", color="#111111", ha="left", va="top")
    ax.text(3.2, H - 0.75, "One pipeline, one setting, four modes (blastx, blastp, tblastn, tblastx): from query to scored protein hit", fontsize=8.3, color="#222222", ha="left", va="top")
    W, GAP, Y0, Y1 = 23.6, 1.85, 9.0, H - 4.6
    X = [0.0 + i * (W + GAP) for i in range(4)]
    for x in X:
        ax.add_patch(FancyBboxPatch((x, Y0), W, Y1 - Y0, boxstyle="round,pad=0,rounding_size=1.2", fc="#F5F6FA", ec="none", zorder=0))
    for i in range(3):
        arrow(ax, (X[i] + W + 0.15, (Y0 + Y1) / 2 + 3), (X[i + 1] - 0.15, (Y0 + Y1) / 2 + 3), color="#6E6E6E", lw=1.1, head=4)
    heads = ["Translate every frame", "Seed in two alphabets", "Align across frames", "Score significance"]
    for i, x in enumerate(X): badge(ax, x + 1.2, Y1 - 2.6, i + 1, heads[i])
    cap = dict(fontsize=6.5, color="#333333", ha="left", va="top", linespacing=1.32)
    yc = Y0 + 9.6
    # --- stage 1: DNA -> codons at every offset -> amino acids + structure letters
    x = X[0] + 1.6; y = Y1 - 7.2
    dna = "ATGGCTAAGTTCGAC"
    for j, ch in enumerate(dna):
        ax.text(x + 0.7 + j * 1.36, y, ch, fontsize=6.6, family="monospace", ha="center", va="center", color="#222222")
    ax.text(x + 0.7 + 15 * 1.36, y, "\u2026", fontsize=6.6, ha="center", va="center", color="#222222")
    shades = ["#C9CEEA", "#DADDF1", "#E9EBF7"]
    for fr in range(3):
        yy = y - 2.5 - fr * 1.75
        for c in range(3):
            xs = x + (fr + 3 * c) * 1.36 + 0.06
            ax.add_patch(Rectangle((xs, yy - 0.6), 3 * 1.36 - 0.12, 1.2, fc=shades[fr], ec="none"))
        ax.text(x + 20.6, yy, f"offset {fr}", fontsize=6.3, color=GREYTXT, ha="right", va="center")
    ax.text(x + 20.6, y - 2.5 - 3 * 1.75, "\u00d7 both strands", fontsize=6.3, color=GREYTXT, ha="right", va="center")
    arrow(ax, (x + 6, y - 8.4), (x + 6, y - 10.6), color="#6E6E6E")
    ya = y - 12.2
    aa = "MAKFD"; rng = np.random.default_rng(3)
    for j, ch in enumerate("MAKFDLSGTEVRPQ"):
        ax.text(x + 0.7 + j * 1.36, ya, ch, fontsize=6.6, family="monospace", ha="center", va="center", color=NAVY)
    pal3 = ["#2A9D8F", "#8CCBC3", "#1F776D", "#BFE3DE"]
    for j in range(14):
        ax.add_patch(Rectangle((x + 0.12 + j * 1.36, ya - 2.55), 1.12, 1.2, fc=pal3[int(rng.integers(0, 4))], ec="none"))
    prof = rng.random((3, 14))
    for r in range(3):
        for j in range(14):
            ax.add_patch(Rectangle((x + 0.12 + j * 1.36, ya - 4.3 - r * 0.62), 1.12, 0.5, fc=GOLD, alpha=0.15 + 0.85 * prof[r, j], ec="none"))
    ax.text(X[0] + 1.6, yc, "A small protein language model\nreads each translation and adds\nstructure letters (teal) and a\nsubstitution profile (gold).", **cap)
    # --- stage 2: index rows + seed matrix
    x = X[1] + 1.6; y = Y1 - 9.6
    for r in range(5):
        yy = y - r * 1.9
        ax.add_patch(Rectangle((x, yy - 0.25), 7.5 - (r % 3) * 1.1, 0.5, fc=NAVY, ec="none"))
        ax.add_patch(Rectangle((x, yy - 0.8), 7.5 - (r % 3) * 1.1, 0.5, fc=TEAL, ec="none"))
        ax.add_patch(Rectangle((x, yy - 1.35), 7.5 - (r % 3) * 1.1, 0.5, fc=GOLD, ec="none"))
    ax.text(x, y - 10.4, "protein index", fontsize=6.3, color=GREYTXT, ha="left", va="center")
    mx, my, ms = x + 10.2, y - 9.6, 10.4
    ax.add_patch(Rectangle((mx, my), ms, ms, fc="white", ec="#9AA1AD", lw=0.6))
    ax.text(mx + ms / 2, my - 0.9, "protein", fontsize=6.3, color=GREYTXT, ha="center", va="center")
    ax.text(mx - 0.9, my + ms / 2, "read", fontsize=6.3, color=GREYTXT, ha="center", va="center", rotation=90)
    for (a, b, col) in [(1.2, 8.9, NAVY), (2.6, 7.5, TEAL), (4.6, 5.5, NAVY)]:
        ax.plot([mx + a, mx + a + 1.2], [my + b, my + b - 1.2], color=col, lw=2.2, solid_capstyle="round")
    for (a, b, col) in [(6.6, 4.0, TEAL), (8.2, 2.4, NAVY)]:
        ax.plot([mx + a, mx + a + 1.2], [my + b, my + b - 1.2], color=col, lw=2.2, solid_capstyle="round")
    ax.plot([mx + 0.6, mx + 6.2], [my + 9.9, my + 4.3], color="#9AA1AD", lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.plot([mx + 6.1, mx + 9.9], [my + 4.9, my + 1.1], color="#9AA1AD", lw=0.5, ls=(0, (2, 2)), zorder=1)
    for sc_ in [(3.4, 2.6), (8.3, 8.4), (1.4, 3.9)]:
        ax.add_patch(Circle((mx + sc_[0], my + sc_[1]), 0.28, fc="#C9C9C9", ec="none"))
    ax.text(X[1] + 1.6, yc, "High-specificity seeds in a reduced\namino-acid alphabet (navy) and\nstructure letters (teal), plus dense\npooled embeddings, send top\ncandidates to alignment.", **cap)
    # --- stage 3: three-frame alignment path
    x = X[2] + 1.6; y = Y1 - 10.6
    for fr in range(3):
        yy = y - fr * 3.3
        ax.add_patch(Rectangle((x + 3.4, yy - 1.0), 16.8, 2.0, fc=shades[fr], ec="none"))
        ax.text(x + 3.0, yy, f"offset {fr}", fontsize=6.3, color=GREYTXT, ha="right", va="center")
    px = [x + 4.0, x + 9.0, x + 9.8, x + 15.2, x + 16.0, x + 19.6]; py = [y, y, y - 3.3, y - 3.3, y - 6.6, y - 6.6]
    ax.plot(px, py, color=NAVY, lw=2.0, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    for (cx, cy) in [(x + 9.4, y - 1.65), (x + 15.6, y - 4.95)]:
        ax.add_patch(Circle((cx, cy), 0.62, fc="white", ec=CRIM, lw=1.0, zorder=4))
    ax.text(x + 12.4, y - 3.3, "*", fontsize=9, color=CRIM, ha="center", va="center", zorder=5, fontweight="bold")
    ax.add_patch(Circle((x + 4.6, y - 10.0), 0.55, fc="white", ec=CRIM, lw=1.0)); ax.text(x + 5.8, y - 10.0, "indel: switch offset", fontsize=6.3, color=GREYTXT, va="center")
    ax.text(x + 4.6, y - 11.9, "*", fontsize=9, color=CRIM, ha="center", va="center", fontweight="bold"); ax.text(x + 5.8, y - 11.7, "stop codon: read through", fontsize=6.3, color=GREYTXT, va="center")
    ax.text(X[2] + 1.6, yc, "One dynamic-programming pass\nfollows the protein through indels\nand stop codons. It runs on a GPU,\nor on CPU vector instructions.", **cap)
    # --- stage 4: two channels -> three null corrections -> E
    x = X[3] + 1.6; y = Y1 - 9.4
    ax.add_patch(FancyBboxPatch((x, y - 1.0), 9.6, 2.0, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=NAVY, lw=0.8))
    ax.text(x + 4.8, y, "profile score", fontsize=6.4, color=NAVY, ha="center", va="center")
    ax.add_patch(FancyBboxPatch((x + 10.6, y - 1.0), 10.2, 2.0, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=TEAL, lw=0.8))
    ax.text(x + 15.7, y, "+ structure", fontsize=6.4, color="#1F776D", ha="center", va="center")
    for r, t in enumerate(["repeat-aware null model", "composition correction", "reversed-target check"]):
        yy = y - 3.4 - r * 2.25
        ax.add_patch(FancyBboxPatch((x + 1.2, yy - 0.9), 18.4, 1.8, boxstyle="round,pad=0,rounding_size=0.9", fc="#E4E6F0", ec="none"))
        ax.text(x + 10.4, yy, t, fontsize=6.4, color="#333333", ha="center", va="center")
    arrow(ax, (x + 4.8, y - 1.1), (x + 4.8, y - 2.35), color=NAVY, head=3); arrow(ax, (x + 15.7, y - 1.1), (x + 15.7, y - 2.35), color=TEAL, head=3)
    arrow(ax, (x + 10.4, y - 8.95), (x + 10.4, y - 10.3), color="#6E6E6E", head=3)
    ax.text(x + 10.4, y - 11.7, r"$E=\min(2E_{\mathrm{profile}},\ 2E_{\mathrm{joint}})$", fontsize=7.0, color="#111111", ha="center", va="center")
    ax.text(X[3] + 1.6, yc, "Each score channel gets its own\nE-value after three corrections;\nthe better one is reported, doubled\nto pay for testing two channels.", **cap)
    # --- timing strip (measured)
    st = S["scale_swissprot_571k"]["parallax_h100"]; t = st["stats"]
    segs = [("Encode", t["t_encode_s"], "#A9B0DC"), ("Seed", t["t_prefilter_s"], "#7C87C8"), ("Align", t["t_dp_s"], "#4C59A8"),
            ("E-values and traceback", t["t_evalue_tb_s"], NAVY)]
    tot = sum(s[1] for s in segs); x = 0.0
    ax.text(0, 6.6, f"Measured wall time by stage: {st['n_queries']:,} DNA queries against Swiss-Prot ({st['n_targets']:,} proteins), {st['wall_s']:.1f} s in total = {st['n_queries'] / st['wall_s']:.1f} queries/s",
            fontsize=6.9, color="#222222", ha="left", va="center")
    for name, v, col in segs:
        w = 100 * v / tot
        ax.add_patch(Rectangle((x + 0.15, 1.0), w - 0.3, 3.4, fc=col, ec="none"))
        dark = col in (NAVY, "#4C59A8", "#7C87C8")
        ax.text(x + w / 2, 2.7, f"{name}  {v:.1f} s" if w > 20 else f"{name}\n{v:.1f} s", fontsize=6.6 if w > 20 else 6.2, color="white" if dark else "#111111",
                ha="center", va="center", linespacing=1.1)
        print(f"fig4A stage {name}: {v} s ({100 * v / tot:.1f}%)"); x += w
    print("fig4A stage sum", tot, "wall", st["wall_s"])
    # ---- B: Swiss-Prot throughput
    axb = fig.add_axes([0.205, 0.135, 0.26, 0.30])
    I571 = S["scale_swissprot_571k"]["incumbents_571k"]; sp = I571["tools"]      # same 570,865-protein database and host as the PARALLAX run
    assert I571["n_targets"] == st["n_targets"]
    rows = sorted(sp, key=lambda k: -sp[k]["q_per_s"]); pq = st["n_queries"] / st["wall_s"]
    rows = [k for k in rows if sp[k]["q_per_s"] > pq] + ["parallax"] + [k for k in rows if sp[k]["q_per_s"] <= pq]
    for i, k in enumerate(rows):
        y = len(rows) - 1 - i; v = pq if k == "parallax" else sp[k]["q_per_s"]
        if k == "parallax": axb.axhspan(y - 0.5, y + 0.5, color="#EEF0FA", zorder=0)
        axb.plot([8, v], [y, y], color="#DDDDDD", lw=0.8, zorder=1)
        openm = k == "ncbi_blastx"
        axb.scatter([v], [y], s=34, color="white" if openm else C[k], ec=C[k], lw=1.1 if openm else 0.5, zorder=3)
        axb.text(v * 1.28, y, f"{v:,.0f}" if v >= 100 else f"{v:.1f}", fontsize=6.6, va="center", ha="left",
                 color=NAVY if k == "parallax" else "#333333", fontweight="bold" if k == "parallax" else "normal")
        print(f"fig4B {k}: {v} q/s")
    axb.set_xscale("log"); axb.set_xlim(8, 40000); axb.set_ylim(-0.6, len(rows) - 0.4)
    axb.set_xticks([10, 100, 1000, 10000]); axb.set_xticklabels(["10", "100", "1,000", "10,000"]); axb.minorticks_off()
    axb.set_yticks(range(len(rows))); axb.set_yticklabels([SHORT[k] for k in rows[::-1]]); axb.tick_params(axis="y", length=0)
    axb.get_yticklabels()[len(rows) - 1 - rows.index("parallax")].set_fontweight("bold"); axb.get_yticklabels()[len(rows) - 1 - rows.index("parallax")].set_color(NAVY)
    axb.set_xlabel("Queries per second against Swiss-Prot (log scale)")
    nb = sp["ncbi_blastx"]
    axb.text(-0.72, -0.2, f"All tools: the same {st['n_targets']:,}-protein Swiss-Prot database, same host. Open circle: timed on {nb['n_queries']} queries; all others on {st['n_queries']:,}.\n"
             f"Index: PARALLAX {st['index_mb'] / 1000:.2f} GB ({st['total_aa'] / 1e6:.1f} M residues, built in {st['build_s']:.0f} s, including dense embeddings of every target);\n"
             f"DIAMOND database {sp['diamond_ultra_fs15']['index_mb'] / 1000:.2f} GB, built in {sp['diamond_ultra_fs15']['build_s']:.1f} s.\n"
             f"Without a GPU (32 cores): encoding {S['cpu_benchmark']['sharded_32core_aa_per_s']:,.0f} residues/s; alignment {S['cpu_benchmark']['avx2_16wide_gcups']:.2f} billion cell updates/s (AVX2).",
             transform=axb.transAxes, fontsize=6.4, color=GREYTXT, va="top", ha="left", linespacing=1.35)
    fsq = sp["diamond_ultra_fs15"]["q_per_s"]
    rB = pq / fsq
    slowest_dia = min(sp[k]["q_per_s"] for k in sp if k.startswith("diamond"))
    slowest_mm = min(sp[k]["q_per_s"] for k in sp if k.startswith("mmseqs"))
    tB = (f"Swiss-Prot: {pq / nb['q_per_s']:.1f}\u00d7 faster than NCBI blastx,\nslower than DIAMOND" + (" and MMseqs2" if pq < slowest_mm else "") if nb["q_per_s"] < pq < slowest_dia else
          f"Swiss-Prot: faster than DIAMOND's frameshift\nmode, {pq / nb['q_per_s']:.1f}\u00d7 faster than NCBI blastx" if rB > 1.05 else "Swiss-Prot scale: slower than every other tool" if pq < nb["q_per_s"] else
          f"Swiss-Prot: level with DIAMOND's frameshift\nmode, {pq / nb['q_per_s']:.1f}\u00d7 faster than NCBI blastx")
    ptitle(axb, "B", tB, dx=-110, up=27)
    axb.annotate(f"{pq / fsq:.2f}\u00d7 -F 15 mode\n{pq / nb['q_per_s']:.1f}\u00d7 NCBI blastx", (pq, len(rows) - 1 - rows.index("parallax")), xytext=(36, 0), textcoords="offset points",
                 fontsize=6.6, color=NAVY, va="center", ha="left", linespacing=1.3)
    print(f"fig4B ratio vs blastx {pq / nb['q_per_s']:.2f}; fs15/parallax {sp['diamond_ultra_fs15']['q_per_s'] / pq:.2f}")
    # ---- C: real genes
    rws = ["parallax", "diamond_ultra_fs15", "diamond_ultra_sensitive", "diamond_sensitive", "mmseqs_s7.5"]
    cols = [("discovery_rate_1e5", "Hit rate\n(E \u2264 10\u207b\u2075)", (0.5, 0.9), [0.5, 0.6, 0.7, 0.8]),
            ("mean_query_cov_1e5", "Query\ncovered", (0.6, 0.9), [0.6, 0.7, 0.8]),
            ("wall_s", "Wall time (s)", (0, 110), [0, 50, 100])]
    x0, wtot, g = 0.655, 0.33, 0.02; wc = (wtot - 2 * g) / 3
    for j, (m, xlab, xlim, ticks) in enumerate(cols):
        a = fig.add_axes([x0 + j * (wc + g), 0.135, wc, 0.30])
        for i, k in enumerate(rws):
            y = len(rws) - 1 - i
            if k == "parallax": a.axhspan(y - 0.5, y + 0.5, color="#EEF0FA", zorder=0)
            for d, off, mk in [(B3[k], 0.17, "o"), (B4[k], -0.17, "s")]:
                v = d[m] if m in d else d["t_total_s"]      # PARALLAX runs report wall time as t_total_s
                if m == "discovery_rate_1e5":
                    lo, hi = wilson(v, d["n_queries"]); a.plot([lo, hi], [y + off] * 2, color=C[k], lw=1.1, zorder=2, solid_capstyle="butt")
                a.scatter([v], [y + off], s=26, marker=mk, fc=C[k] if mk == "s" else "white", ec=C[k], lw=1.1, zorder=3)
                print(f"fig4C {k} {m} {'viral' if mk == 's' else 'pombe'}: {v}")
        a.set_xlim(*xlim); a.set_xticks(ticks); a.set_ylim(-0.6, len(rws) - 0.4); a.set_xlabel(xlab)
        a.set_yticks(range(len(rws))); a.set_yticklabels([SHORT[k] for k in rws[::-1]] if j == 0 else []); a.tick_params(axis="y", length=0)
        if j == 0:
            a.get_yticklabels()[-1].set_fontweight("bold"); a.get_yticklabels()[-1].set_color(NAVY)
            u = "diamond_ultra_sensitive"; tP = lambda d_: d_["parallax"]["t_total_s"]
            hit = all(d_["parallax"]["discovery_rate_1e5"] >= d_[u]["discovery_rate_1e5"] for d_ in (B3, B4))
            fast = [tP(d_) < d_[u]["wall_s"] for d_ in (B3, B4)]
            fsr = [d_["diamond_ultra_fs15"]["wall_s"] / tP(d_) for d_ in (B3, B4)]
            ptitle(a, "C", "Real genes, blind: " + ("hit rate at or above\nultra, " if hit else "similar hit rate,\n") +
                   (f"{min(fsr):.1f}\u2013{max(fsr):.1f}\u00d7 faster than -F 15" if min(fsr) > 1.2 else
                    "faster than ultra" if all(fast) else "similar time" if any(fast) else "slower than ultra"), dx=-100, up=27)
    h = [Line2D([], [], marker="o", ls="none", mfc="white", mec="#444444", ms=4.4, mew=1.0, label=f"{B3['parallax']['n_queries']:,} fission-yeast genes"),
         Line2D([], [], marker="s", ls="none", mfc="#444444", mec="#444444", ms=4.2, mew=1.0, label=f"{B4['parallax']['n_queries']} viral genomes")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(x0 - 0.005, 0.440), ncol=2, fontsize=6.6, handletextpad=0.3, columnspacing=1.0, borderaxespad=0)
    save(fig, "fig4_architecture_and_scale")

if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for w in which: globals()[f"fig{w}"]()
