#!/usr/bin/env python3
"""Figures for the PRA manuscript, built from the frozen analysis results.

Every number plotted here comes from a JSON written by the analysis scripts, never from a value
retyped into this file, so a figure cannot drift away from the result it depicts.

  fig1  the exact null and its measurement: joint versus marginal distinguishability vs exposure
  fig3  what the excess is not: the exact model puts both marginals at machine zero for every rate
        vector, fourteen orders below the measurement; beside it, the per-round firing-rate structure
  fig4  the certificate: TV envelope vs distance at q = 1e-3

Three constraints from the figure gate drive the styling, and each is easy to reintroduce by
accident:

  * mathtext renders sub- and superscripts at 0.7 of the base size, so a label such as $Z_0Z_2$ or a
    $10^{-8}$ tick is far smaller than the nominal font. Base sizes are therefore set from the
    smallest glyph that must survive, and log-axis ticks use Unicode superscripts, which are ordinary
    full-size glyphs.
  * panel labels sit outside the axes, so no line can cross them.
  * the palette is separated by luminance, not only by hue, so it survives greyscale printing.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from briefs_path import briefs_dir

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEFS = briefs_dir()
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "paper", "figures"))

# APS single-column width is 3.375 in; two-column is 6.75 in.
W1, W2 = 3.375, 6.75

# Luminance-separated palette. Approximate relative luminance in parentheses.
C = {
    "joint": "#1B3A6B",   # 55
    "A":     "#C2571A",   # 105
    "B":     "#7FBF5B",   # 170
    "model": "#4B2E83",   # 58
    "null":  "#8A8A8A",   # 138
}
TAU_TICKS = [3, 8, 18, 35, 60]
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def style(base: float) -> None:
    """Set font sizes from the smallest glyph that must clear the 7 pt floor.

    A subscript is 0.7 of the base, and the figure is scaled by roughly its width ratio when placed,
    so a base of `base` yields subscripts near 0.7*base. Single-column figures get a larger base
    because they are scaled less on the page.
    """
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": base, "ytick.labelsize": base, "legend.fontsize": base,
        "axes.linewidth": 0.7, "lines.linewidth": 1.2, "figure.dpi": 400,
        # Ticks point inward so a mark can never cross into a label's box, and the pads clear the
        # full ascent/descent of the label rather than only its ink.
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 5.0, "ytick.major.pad": 4.0, "axes.labelpad": 9.0,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    })


def load(name):
    with open(os.path.join(BRIEFS, name), encoding="utf-8") as fh:
        return json.load(fh)


def decade_labels(ax, exps):
    """Log y ticks written with Unicode superscripts, which are full-size glyphs."""
    ax.set_yticks([10.0 ** e for e in exps])
    ax.set_yticklabels([("1" if e == 0 else "10" + str(e).translate(SUP)) for e in exps])


NARROW_TICKS = [3, 10, 60]


def _logtau(ax, ticks=TAU_TICKS):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("exposure τ (μs)")
    ax.margins(x=0.09)


def panel(ax, tag):
    ax.set_title(tag, loc="left", pad=6.0)


def save(fig, stem):
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{e}"))
    plt.close(fig)


def fig1(res):
    """The null and its measurement, stacked vertically inside one column.

    Two panels side by side in a single column left the error bars and the open second-acquisition
    markers too small to read. Stacking gives each panel the full column width, and a shared x axis
    recovers the height that costs.
    """
    style(10.0)
    rows = res["acquisitions"]["e5c-20260823"]
    rep = res["acquisitions"]["e5b-20260822"]
    tau = [r["tau_us"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(W1, 3.55), sharex=True,
                             gridspec_kw={"hspace": 0.34})

    def draw(ax, keys):
        for key, mk in keys:
            y = [r[f"tv_{key}"] for r in rows]
            lo = [r[f"tv_{key}"] - r[f"lo_{key}"] for r in rows]
            hi = [r[f"hi_{key}"] - r[f"tv_{key}"] for r in rows]
            ax.errorbar(tau, y, yerr=[lo, hi], marker=mk, ms=4.2, color=C[key],
                        capsize=2.4, elinewidth=0.9)
            ax.plot([r["tau_us"] for r in rep], [r[f"tv_{key}"] for r in rep], mk, ms=3.4,
                    mfc="none", mec=C[key], mew=0.9)

    ax = axes[0]
    draw(ax, [("joint", "o"), ("A", "s"), ("B", "^")])
    ax.axhline(0.0, color="k", lw=0.6, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.margins(x=0.09)
    ax.set_ylabel("total variation")
    panel(ax, "(a)")

    ax = axes[1]
    draw(ax, [("A", "s"), ("B", "^")])
    ax.axhline(0.0, color="k", lw=1.0)
    _logtau(ax)
    ax.set_ylabel("marginals")
    ax.set_ylim(-0.008, 0.092)
    panel(ax, "(b)")
    save(fig, "pra_fig1_null")


def fig3(mech, res):
    """Main text: the per-round firing-rate structure the marginal excess has."""
    style(11.0)
    emp = mech["empirical_firing_differences"]
    tau = sorted({e["tau_us"] for e in emp})
    fig, ax = plt.subplots(figsize=(W1, 2.05))
    for col, key, mk, lab in ((C["A"], "A=Z0Z2", "o", "A"), (C["B"], "B=Z1Z3", "s", "B")):
        for t in range(3):
            y = [-1e3 * [e for e in emp if e["tau_us"] == tt and e["check"] == key][0]["diffs"][t]
                 for tt in tau]
            ax.plot(tau, y, mk + "-", ms=3.4, color=col, alpha=0.45 + 0.24 * t, lw=1.0,
                    label=(lab if t == 0 else None))
    ax.axhline(0.0, color="k", lw=1.0)
    _logtau(ax, NARROW_TICKS)
    ax.set_ylabel("rate difference (10⁻³)")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2, borderpad=0.2,
              labelspacing=1.25, handletextpad=1.2)
    save(fig, "pra_fig3_mechanism")


def fig4():
    """The certificate envelope of Eq. (10), recomputed here from the stated constants.

    This plots exactly the quantity the text quotes, min{1, 4[S(d) + S(d)^2]}, and not the tighter
    rational envelope: a figure and a formula that disagree are worse than either alone.
    """
    style(11.0)
    B, q = 583.0, 1e-3
    r = B * q
    ds = np.arange(3, 42, 2)

    def env(d):
        N = (16 * d * d - 8) * d
        S = N / (d * B) * r ** d / (1 - r)
        return min(1.0, 4.0 * (S + S * S))

    fig, ax = plt.subplots(figsize=(W1, 2.05))
    ax.semilogy(ds, [env(d) for d in ds], "o-", ms=3.4, color=C["joint"])
    ax.axhline(1e-2, color=C["null"], lw=0.8, ls="--")
    ax.set_xlabel("code distance d")
    ax.set_ylabel("upper bound on κ_P")
    ax.set_xlim(2, 42)
    ax.set_xticks([5, 15, 25, 35])
    ax.set_ylim(1e-8, 3)
    decade_labels(ax, [-8, -6, -4, -2, 0])
    save(fig, "pra_fig4_certificate")

def fig5(mech, res):
    """Appendix: the exact law's marginals against the measured range."""
    style(11.0)
    meas = res["acquisitions"]["e5c-20260823"]
    cases = mech["model_cases"]
    fig, ax = plt.subplots(figsize=(W1, 2.05))
    idx = np.arange(1, len(cases) + 1)
    ax.semilogy(idx, [abs(c["tv_A"]) for c in cases], "o", ms=3.6, color=C["model"])
    ax.semilogy(idx, [abs(c["tv_B"]) for c in cases], "s", ms=3.0, mfc="none", mec=C["model"])
    lo = min(r["tv_A"] for r in meas)
    hi = max(r["tv_A"] for r in meas)
    ax.axhspan(lo, hi, color=C["A"], alpha=0.30, lw=0)
    ax.set_xticks(idx)
    ax.set_xlim(0.3, len(cases) + 0.7)
    ax.set_ylim(1e-18, 3.0)
    decade_labels(ax, [-18, -14, -10, -6, -2])
    ax.set_xlabel("rate vector")
    ax.set_ylabel("marginal TV")
    save(fig, "pra_fig5_modelmarginal")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    jm = load("joint_vs_marginal_results.json")
    fig1(jm)
    mech = load("marginal_mechanism_results.json")
    fig3(mech, jm)
    fig4()
    fig5(mech, jm)
    for f in sorted(os.listdir(OUT)):
        if f.startswith("pra_fig") and f.endswith(".pdf"):
            print(" ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")


if __name__ == "__main__":
    main()
