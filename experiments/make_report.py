"""Turn results/*.csv into tables (results/RESULTS.md), figures (docs/figures/)
and the auto-generated sections of README.md. Every number in the README comes
from here."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# palette (validated reference palette; see CONTRIBUTING.md)
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
BLUE_RAMP = ["#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]


def fmt_mu(m):
    return "inf" if m in ("inf", np.inf) or (isinstance(m, float) and np.isinf(m)) else f"{float(m):g}"


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--figures", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    res, figd = Path(args.results), Path(args.figures)
    figd.mkdir(parents=True, exist_ok=True)
    nat = load(res / "natural_order.csv")
    blk = load(res / "block_sweep.csv")
    subjects = sorted({int(r["subject"]) for r in nat})
    nsub = len(subjects)
    seeds = sorted({int(r["seed"]) for r in blk})

    # ------------------------------------------------ natural order table
    acc = defaultdict(dict)  # method-key -> subject -> acc
    for r in nat:
        key = (r["method"], r["memory"], r["update_order"])
        acc[key][int(r["subject"])] = float(r["accuracy"])
    fixed = acc[("fixed (no adaptation)", "-", "-")]

    def row(label, key):
        a = np.array([acc[key][s] for s in subjects])
        f = np.array([fixed[s] for s in subjects])
        g = a - f
        wins = int(np.sum(g > 1e-9)); losses = int(np.sum(g < -1e-9))
        return f"| {label} | {ms(a)} | {g.mean():+.3f} | {wins}/{losses} |"

    P, U = "predict-then-update", "update-then-predict"
    lines = ["| Method (session 1 → session 2, natural trial order) | Accuracy (mean ± sd) | Δ vs fixed | subjects better/worse |",
             "|---|---|---|---|",
             row("No adaptation (fixed session-1 reference)", ("fixed (no adaptation)", "-", "-")),
             row("Static Riemannian re-centring (offline, whole session 2)", ("static re-centring (offline)", "-", "-")),
             row("Euclidean alignment (offline, whole session 2)", ("Euclidean alignment (offline)", "-", "-"))]
    for mu in ["1", "4", "16", "64", "256", "inf"]:
        lines.append(row(f"Adaptive TTA, Riemannian, μ = {mu}", ("adaptive-riemann", mu, P)))
    rec_key = [k for k in acc if k[0] == "adaptive-riemann (recommended mu)"][0]
    lines.append(row(f"Adaptive TTA, μ = recommend_memory(session-1 labels) = {rec_key[1]}", rec_key))
    lines.append(row("Adaptive TTA, μ = 64, update-then-predict", ("adaptive-riemann", "64", U)))
    lines.append(row("Adaptive TTA, log-Euclidean, μ = 64", ("adaptive-logeuclid", "64", P)))
    lines.append(row("Adaptive TTA, Euclidean (online EA), μ = 64", ("adaptive-euclid", "64", P)))
    lines.append(row("Adaptive TTA, Riemannian, sliding window W = 64", ("adaptive-riemann-windowed", "64", P)))
    natural_table = "\n".join(lines)

    per_sub = ["| Subject | fixed | static re-centring | EA | adaptive μ=64 | adaptive μ=1 |", "|---|---|---|---|---|---|"]
    for s in subjects:
        per_sub.append(f"| A{s:02d} | {fixed[s]:.3f} | {acc[('static re-centring (offline)', '-', '-')][s]:.3f} | "
                       f"{acc[('Euclidean alignment (offline)', '-', '-')][s]:.3f} | "
                       f"{acc[('adaptive-riemann', '64', P)][s]:.3f} | {acc[('adaptive-riemann', '1', P)][s]:.3f} |")
    per_subject_table = "\n".join(per_sub)

    # ------------------------------------------------ block sweep
    grid = [r for r in blk if r["mu_source"] == "grid"]
    taus = sorted({float(r["tau_blk"]) for r in grid})
    Bs = sorted({int(r["block_len"]) for r in grid})
    mus = sorted({float(r["memory"]) for r in grid})
    G = defaultdict(list)
    for r in grid:
        G[(int(r["block_len"]), float(r["memory"]))].append(float(r["gain_vs_fixed"]))
    tau_of_B = {B: float(np.median([float(r["tau_blk"]) for r in grid if int(r["block_len"]) == B])) for B in Bs}
    M = np.array([[np.mean(G[(B, m)]) for m in mus] for B in Bs])
    rec = defaultdict(list)
    recmu = defaultdict(list)
    for r in blk:
        if r["mu_source"] == "recommended":
            rec[int(r["block_len"])].append(float(r["gain_vs_fixed"]))
            recmu[int(r["block_len"])].append(float(r["memory"]))

    hdr = "| τ_blk (trials) | " + " | ".join(f"μ={fmt_mu(m)}" for m in mus) + " | μ = recommended |"
    sep = "|---" * (len(mus) + 2) + "|"
    body = []
    for i, B in enumerate(Bs):
        cells = []
        for j, m in enumerate(mus):
            v = M[i, j]
            txt = f"{v:+.3f}"
            if m <= tau_of_B[B]:
                txt = f"**{txt}**"
            cells.append(txt)
        body.append(f"| {tau_of_B[B]:g} | " + " | ".join(cells) +
                    f" | {np.mean(rec[B]):+.3f} (μ≈{np.mean(recmu[B]):.0f}) |")
    block_table = "\n".join([hdr, sep] + body)

    # headline numbers
    fin = [(B, m) for B in Bs for m in mus if np.isfinite(m)]
    below = [g for (B, m) in fin if m <= tau_of_B[B] for g in G[(B, m)]]
    above = [g for (B, m) in fin if m >= 4.48 * tau_of_B[B] for g in G[(B, m)]]
    Bmax = max(Bs)
    rec_all = [g for B in Bs for g in rec[B]]
    # sign flip per stream: at mu fixed, gain changes sign between short and long blocks
    flip_mu = [m for m in mus if np.isfinite(m) and M[0, mus.index(m)] > 0 and M[-1, mus.index(m)] < 0]
    worst = float(np.min(M))
    stats = dict(
        n_subjects=nsub, n_seeds=len(seeds),
        mean_gain_mu_le_tau=float(np.mean(below)), frac_negative_mu_le_tau=float(np.mean(np.array(below) < 0)),
        n_below=len(below),
        mean_gain_mu_ge_4p5tau=float(np.mean(above)), frac_negative_mu_ge_4p5tau=float(np.mean(np.array(above) < 0)),
        n_above=len(above),
        mean_gain_recommended=float(np.mean(rec_all)),
        worst_cell_gain=worst,
        flip_memories=[float(m) for m in flip_mu],
        fixed_mean=float(np.mean([fixed[s] for s in subjects])),
        static_mean=float(np.mean([acc[("static re-centring (offline)", "-", "-")][s] for s in subjects])),
        inf_gain_longest_block=float(M[-1, -1]) if np.isinf(mus[-1]) else None,
        tau_longest=tau_of_B[Bmax],
    )
    (res / "summary.json").write_text(json.dumps(stats, indent=2))

    cells_le = [(i, j) for i, B in enumerate(Bs) for j, m in enumerate(mus)
                if np.isfinite(m) and m <= tau_of_B[B]]
    n_le_neg = sum(1 for i, j in cells_le if M[i, j] < 0)
    stats["cells_mu_le_tau"] = len(cells_le)
    stats["cells_mu_le_tau_negative"] = n_le_neg
    (res / "summary.json").write_text(json.dumps(stats, indent=2))
    headline = (
        f"On BNCI 2014-001 ({nsub} subjects, session 1 → session 2, {len(seeds)} random block orders per "
        f"block length), {n_le_neg} of the {len(cells_le)} (τ_blk, μ) cells with **μ ≤ τ_blk** lose "
        f"accuracy on average: mean gain "
        f"**{stats['mean_gain_mu_le_tau']:+.3f}** ({stats['frac_negative_mu_le_tau']:.0%} of "
        f"{stats['n_below']} subject×order×cell runs negative; worst cell {worst:+.3f}). With "
        f"**μ ≥ 4.5 τ_blk** (what `recommend_memory` returns) the mean gain is "
        f"**{stats['mean_gain_mu_ge_4p5tau']:+.3f}** ({stats['frac_negative_mu_ge_4p5tau']:.0%} negative). "
        f"For μ ∈ {{{', '.join(fmt_mu(m) for m in flip_mu)}}} the sign of the gain flips from positive on "
        f"interleaved streams (τ_blk = {tau_of_B[Bs[0]]:g}) to negative on blocked streams "
        f"(τ_blk = {tau_of_B[Bmax]:g})."
    )

    # ------------------------------------------------ figures
    cmap = LinearSegmentedColormap.from_list("div", ["#a32d2d", RED, "#f0efec", BLUE, "#104281"])
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=150)
    fig.patch.set_facecolor(SURF)
    lim = max(0.05, float(np.abs(M).max()))
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto", origin="lower")
    ax.set_xticks(range(len(mus)), [fmt_mu(m) for m in mus])
    ax.set_yticks(range(len(Bs)), [f"{tau_of_B[B]:g}" for B in Bs])
    ax.set_xlabel("reference memory μ (trials)")
    ax.set_ylabel("median class-block duration τ_blk (trials)")
    for i in range(len(Bs)):
        for j in range(len(mus)):
            v = M[i, j]
            ax.text(j, i, f"{100 * v:+.0f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if abs(v) > 0.6 * lim else INK)
    # boundary of the mu <= tau_blk region
    xs, ys = [], []
    for i, B in enumerate(Bs):
        k = sum(1 for m in mus if m <= tau_of_B[B])  # cells j < k are in the danger zone
        xs += [k - 0.5, k - 0.5]
        ys += [i - 0.5, i + 0.5]
    ax.plot(xs, ys, color=INK, lw=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("accuracy gain vs no adaptation", color=INK2, fontsize=8)
    cb.ax.tick_params(labelsize=8, colors=INK2); cb.outline.set_visible(False)
    ax.set_title(f"Label-free adaptation gain, BNCI 2014-001 cross-session ({nsub} subjects)\n",
                 color=INK, fontsize=10.5, loc="left")
    ax.text(0, 1.015, "cells: gain in percentage points  ·  left of the black line μ ≤ τ_blk: "
            "the reference tracks task state, not drift", transform=ax.transAxes, fontsize=8,
            color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(figd / "gain_heatmap.png", facecolor=SURF)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(1, color=MUTED, lw=1, ls="--")
    ax.text(1.08, 0.97, "μ = τ_blk", color=INK2, fontsize=8, transform=ax.get_xaxis_transform(),
            va="top")
    ramp = BLUE_RAMP[-len(Bs):] if len(Bs) <= len(BLUE_RAMP) else BLUE_RAMP
    for i, B in enumerate(Bs):
        fm = [j for j, m in enumerate(mus) if np.isfinite(m)]
        x = np.array([mus[j] / tau_of_B[B] for j in fm])
        y = M[i, fm]
        ax.plot(x, y, color=ramp[i % len(ramp)], lw=2, marker="o", ms=4,
                label=f"τ_blk = {tau_of_B[B]:g}")
    ax.set_xscale("log")
    ax.set_xlabel("μ / τ_blk  (memory relative to class-block duration)")
    ax.set_ylabel("accuracy gain vs no adaptation")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=2, loc="lower right")
    ax.set_title("Curves collapse onto μ/τ_blk: adaptation is safe only when μ ≫ τ_blk",
                 color=INK, fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(figd / "gain_vs_ratio.png", facecolor=SURF)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    series = [("no adaptation", fixed, INK2, "o"),
              ("static re-centring (offline)", acc[("static re-centring (offline)", "-", "-")], ORANGE, "s"),
              ("adaptive μ=64 (causal)", acc[("adaptive-riemann", "64", P)], BLUE, "D")]
    for k, (lab, d, col, mk) in enumerate(series):
        ax.scatter(np.arange(nsub) + (k - 1) * 0.18, [d[s] for s in subjects], color=col, marker=mk,
                   s=36, label=lab, edgecolor=SURF, linewidth=1, zorder=3)
    ax.axhline(0.25, color=MUTED, lw=1, ls=":")
    ax.text(nsub - 0.6, 0.26, "chance", color=MUTED, fontsize=8, ha="right")
    ax.set_xticks(range(nsub), [f"A{s:02d}" for s in subjects])
    ax.set_ylabel("4-class accuracy, session 2")
    ax.set_ylim(0.2, 1.0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(figd / "natural_order.png", facecolor=SURF)
    plt.close(fig)

    # ------------------------------------------------ write markdown
    md = ["# Results (auto-generated by experiments/make_report.py)", "",
          "## Headline", "", headline, "",
          "## A. Natural trial order", "", natural_table, "", per_subject_table, "",
          "## B. Gain vs memory μ and block duration τ_blk", "",
          "Mean accuracy gain over the fixed reference, averaged over subjects and block orders. "
          "**Bold** = μ ≤ τ_blk (the diagnostic warns).", "", block_table, "",
          "```json", json.dumps(stats, indent=2), "```", ""]
    (res / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")

    ev = ROOT / "skills" / "eeg-cross-session-check" / "references" / "evidence.md"
    ev.parent.mkdir(parents=True, exist_ok=True)
    ev.write_text("\n".join([
        "# Evidence: BNCI 2014-001 cross-session (auto-generated, do not edit)", "",
        "Train on session 1, test on session 2 streamed in time order; 4-class motor imagery, "
        "chance 0.25. Shrinkage covariances (8-30 Hz, 0.5-2.5 s after cue), tangent space + "
        "shrinkage LDA. Gain = accuracy(adaptive) - accuracy(fixed training reference).", "",
        "## Headline", "", headline, "",
        "## Gain by memory (columns) and tau_blk (rows); bold = mu <= tau_blk", "", block_table, "",
        "## Natural trial order", "", natural_table, ""]), encoding="utf-8")

    readme = Path(args.readme)
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        for tag, content in [("HEADLINE", headline), ("NATURAL", natural_table), ("BLOCKS", block_table),
                             ("PERSUBJECT", per_subject_table)]:
            text = re.sub(rf"(<!-- AUTO:{tag} -->).*?(<!-- /AUTO:{tag} -->)",
                          lambda m: f"{m.group(1)}\n{content}\n{m.group(2)}", text, flags=re.S)
        readme.write_text(text, encoding="utf-8")
    print(headline)


if __name__ == "__main__":
    main()
