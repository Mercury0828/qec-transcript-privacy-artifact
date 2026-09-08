#!/usr/bin/env python3
"""The two-column main-results figure: the support swap and the echo, side by side.

Both panels are built from the frozen analysis JSONs, never from retyped numbers, so the figure
cannot drift away from the tables it summarises.

  (a)  the support-swap control.  Two representatives of the same logical gate send the preparation
       to the same state and touch different recorded pairs.  The single-check excess moves with the
       gate while the joint separation does not.
  (b)  the echo.  Both arms carry the same total idle and the same relaxation and differ in how far
       the idle channel sits from a Pauli channel.  Plotted as the interval each arm actually
       supports, since the echoed point estimates are close to what the shot count can resolve and
       the honest statement is the pair of bounds rather than a ratio of point estimates.

Styling follows make_pra_figures.py: sizes set from the smallest glyph that must survive, panel
labels outside the axes, palette separated by luminance rather than hue alone.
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

W2 = 6.75                       # APS two-column width, inches
C = {"joint": "#1B3A6B", "A": "#C2571A", "B": "#7FBF5B", "plain": "#C2571A", "echo": "#1B3A6B"}
CONTROL_TAG = "e6-20260907"
ECHO_TAG = "e7-20260907"


def style(base: float) -> None:
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": base, "ytick.labelsize": base, "legend.fontsize": base,
        "axes.linewidth": 0.7, "lines.linewidth": 1.2, "figure.dpi": 400,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 5.0, "ytick.major.pad": 4.0, "axes.labelpad": 8.0,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        # Nothing may fall back to the default cycle; an unset colour is how a greyscale
        # collision gets in without anyone choosing it.
        "axes.prop_cycle": plt.cycler(color=["#1B3A6B", "#C2571A", "#7FBF5B"]),
    })


def load(name):
    with open(os.path.join(BRIEFS, name), encoding="utf-8") as fh:
        return json.load(fh)


def panel(ax, tag):
    ax.set_title(tag, loc="left", pad=6.0)


def main() -> None:
    style(10.0)
    ctl = {(r["arm"], r["tau_us"], r["stat"]): r for r in load(f"{CONTROL_TAG}_control_results.json")["rows"]}
    ech = {(r["arm"], r["tau_us"], r["stat"]): r for r in load(f"{ECHO_TAG}_echo_results.json")["rows"]}

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(W2, 2.85),
                                   gridspec_kw={"wspace": 0.34})

    # ---------------------------------------------------------------- (a) the support swap
    tau_c = 60
    arms = [("gA", "$X_0X_2$"), ("gB", "$X_1X_3$")]
    stats = [("joint", "joint", "joint"), ("A", "$A$", "A"), ("B", "$B$", "B")]
    width, x = 0.26, np.arange(len(arms))
    for i, (key, lab, col) in enumerate(stats):
        vals = [ctl[(a, tau_c, key)]["tv"] for a, _ in arms]
        lo = [v - ctl[(a, tau_c, key)]["lo"] for v, (a, _) in zip(vals, arms)]
        hi = [ctl[(a, tau_c, key)]["hi"] - v for v, (a, _) in zip(vals, arms)]
        axa.bar(x + (i - 1) * width, vals, width * 0.86, color=C[col], label=lab,
                edgecolor="k", linewidth=0.4)
        axa.errorbar(x + (i - 1) * width, vals, yerr=[lo, hi], fmt="none",
                     ecolor="k", capsize=2.2, elinewidth=0.8)
    axa.set_xticks(x)
    axa.set_xticklabels([lab for _, lab in arms])
    axa.set_xlabel("logical-$X$ representative")
    axa.set_ylabel("total variation")
    axa.set_ylim(0, 0.40)
    axa.legend(frameon=False, loc="upper center", ncol=3, handlelength=0.9,
               columnspacing=1.4, borderaxespad=0.25)
    panel(axa, "(a)")

    # ---------------------------------------------------------------- (b) the echo
    taus = sorted({t for (a, t, s) in ech if a == "pl"})
    off = {"pl": -0.5, "ec": 0.5}
    for arm, lab, col, mk in (("pl", "plain", "plain", "o"), ("ec", "echoed", "echo", "s")):
        xs = np.arange(len(taus)) + 0.11 * off[arm]
        ys = [ech[(arm, t, "joint")]["tv"] for t in taus]
        lo = [ys[i] - ech[(arm, t, "joint")]["lo"] for i, t in enumerate(taus)]
        hi = [ech[(arm, t, "joint")]["hi"] - ys[i] for i, t in enumerate(taus)]
        axb.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, ms=4.4, color=C[col], label=lab,
                     capsize=2.6, elinewidth=0.9, linestyle="none")
    axb.set_xticks(np.arange(len(taus)))
    axb.set_xticklabels([str(t) for t in taus])
    axb.set_xlim(-0.5, len(taus) - 0.5)
    axb.set_xlabel("exposure τ (μs)")
    axb.set_ylabel("joint total variation")
    axb.set_ylim(0, 0.185)
    axb.axhline(0.0, color="k", lw=0.6, ls=(0, (4, 3)))
    axb.legend(frameon=False, loc="upper center", ncol=2, handlelength=0.9,
               columnspacing=1.6, borderaxespad=0.25)
    panel(axb, "(b)")

    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"pra_fig2_main.{e}"))
    plt.close(fig)
    print(f"wrote {os.path.join(OUT, 'pra_fig2_main.pdf')}")


if __name__ == "__main__":
    main()
