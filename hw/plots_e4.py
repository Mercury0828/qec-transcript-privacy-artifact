"""
E4 figure -- what the theorem's closed bound would need from a device, and how far today's hardware is.

Panel (a) breaks eps_0 into its channels for representative devices and puts the convergence requirement on the
same axis. Two things read off it immediately: how far the total misses, and which channel is responsible. On
heron-class parameters the answer is readout error, not relaxation -- so the channel blocking the THEOREM is not
the one blocking H1*, and a device team optimising for one would not fix the other.

Panel (b) is the question that matters more than convergence. TV is at most 1 by definition, so a bound of 10^6 is
not a guarantee; the theorem says nothing operational until its right-hand side crosses one. Satisfying
Kotecky-Preiss turns out to be necessary and nowhere near sufficient: at an error rate that only just converges,
the bound still needs d ~ 150 before it drops below 1. This panel plots that crossover distance against eps_0, so
a reader can see exactly how much better a device has to get for the theorem to say something usable at a
distance anyone is planning to build.

Panel (c) shows the whole conclusion is robust to the two model constants the manuscript never assigns values to.
The requirement moves with them; the verdict for today's hardware does not.

Usage:  python plots_e4.py [--out fig_e4_certificate.png]
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import noise as noise_mod
from certificate import (bound_crossover_distance, epsilon_components, evaluate, required_eps0, sensitivity)

HERE = os.path.dirname(os.path.abspath(__file__))

CHANNELS = [("eps_dep", "relaxation + gates", "#c0392b"),
            ("eps_meas", "readout", "#2f6fb0"),
            ("eps_reset", "reset residual", "#e08214"),
            ("eps_xtalk", "crosstalk", "#7b52ab"),
            ("eps_leak", "leakage", "#2e8b57")]
PRESETS = ("heron_typical", "eagle_typical")
DEGREE = 12


def make_figure(out_path, distance=11, rounds=11):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    requirement = required_eps0(DEGREE)

    # ------------------------------------------------------------------ (a) eps_0 budget by channel
    ax = axes[0]
    reports = {name: evaluate(noise_mod.PRESETS[name], distance, rounds, detector_degree=DEGREE)
               for name in PRESETS}
    # Grouped by channel, not stacked. The channels span two and a half decades so the axis has to be logarithmic,
    # and segments of a stacked bar do not visually add up on a log axis -- a stacked version of this panel would
    # misstate the budget. Totals go on as horizontal lines instead, which also keeps the legend to four entries.
    positions = np.arange(len(CHANNELS), dtype=float)
    width = 0.34
    preset_colour = {"heron_typical": "#2f6fb0", "eagle_typical": "#c0392b"}
    for k, name in enumerate(PRESETS):
        offset = (k - (len(PRESETS) - 1) / 2) * width
        values = np.array([max(reports[name][key], 1e-12) for key, _, _ in CHANNELS])
        ax.bar(positions + offset, values, width=width * 0.9, color=preset_colour[name], alpha=0.88,
               label=name.replace("_typical", "-class"))
        ax.axhline(reports[name]["eps_0"], color=preset_colour[name], ls=":", lw=1.5, alpha=0.9)
        ax.annotate(r"total $\varepsilon_0$, {:.1f}x too large".format(reports[name]["eps_0_excess_factor"]),
                    xy=(len(CHANNELS) - 0.55, reports[name]["eps_0"]), xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7.5,
                    color=preset_colour[name], fontweight="bold")

    ax.axhline(requirement, color="0.15", ls="--", lw=1.7,
               label=r"convergence needs $\varepsilon_0<${:.1e}".format(requirement))
    ax.set_xticks(positions)
    ax.set_xticklabels([label.replace(" + ", "\n+ ") for _, label, _ in CHANNELS], fontsize=8)
    ax.set_ylabel(r"$\varepsilon_0$ contribution  (non-identity branch weight)")
    ax.set_title("(a) which channel blocks convergence", loc="left", fontsize=11)
    ax.set_yscale("log")
    ax.set_ylim(min(min(reports[n][key] for key, _, _ in CHANNELS if reports[n][key] > 0)
                    for n in PRESETS) / 4,
                max(reports[n]["eps_0"] for n in PRESETS) * 3.5)
    ax.grid(alpha=0.22, axis="y", which="both")
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.94)

    # ------------------------------------------------------------------ (b) where the bound crosses 1
    ax = axes[1]
    eps_grid = np.logspace(-5.4, np.log10(requirement * 0.98), 90)
    for ell_star, style in ((8.0, dict(ls=":", lw=1.2)), (12.0, dict(ls="-", lw=2.0)),
                            (18.0, dict(ls="--", lw=1.2))):
        crossings = [bound_crossover_distance(e, detector_degree=DEGREE, ell_star=ell_star) for e in eps_grid]
        good = [(e, d) for e, d in zip(eps_grid, crossings) if d is not None]
        if good:
            ax.plot([e for e, _ in good], [d for _, d in good], color="#2f6fb0",
                    label=r"$\ell_*={:g}$".format(ell_star), **style)

    ax.axvline(requirement, color="0.15", ls="--", lw=1.4)
    ax.annotate("Kotecky-Preiss\nlimit", xy=(requirement, 200), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center", fontsize=7.5, color="0.25")
    for name, colour, y_label in zip(PRESETS, ("#c0392b", "#8a4a12"), (150, 60)):
        eps = epsilon_components(noise_mod.PRESETS[name])["eps_0"]
        ax.axvline(eps, color=colour, ls="-", lw=1.3, alpha=0.75)
        ax.annotate(name.replace("_typical", "-class today"), xy=(eps, y_label), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7.2, color=colour,
                    rotation=90)
    ax.axhspan(3, 30, color="0.75", alpha=0.22, lw=0)
    ax.annotate("distances anyone is planning to build", xy=(4.5e-6, 4.2), fontsize=7.5, color="0.35")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\varepsilon_0$")
    ax.set_ylabel("code distance where the bound first drops below 1")
    ax.set_title("(b) convergence is necessary, nowhere near sufficient", loc="left", fontsize=10.5)
    ax.grid(alpha=0.22, which="both")
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.94)

    # ------------------------------------------------------------------ (c) robustness to the model constants
    ax = axes[2]
    rows = sensitivity(noise_mod.PRESETS["heron_typical"], detector_degree=DEGREE)
    products = sorted({row["c_blk"] * row["K_rod"] for row in rows})
    needed = [min(r["required_eps_0"] for r in rows if r["c_blk"] * r["K_rod"] == p) for p in products]
    ax.plot(products, needed, marker="o", color="#2f6fb0", label=r"required $\varepsilon_0$")
    for name, colour in zip(PRESETS, ("#c0392b", "#8a4a12")):
        eps = epsilon_components(noise_mod.PRESETS[name])["eps_0"]
        ax.axhline(eps, color=colour, ls="-", lw=1.4, alpha=0.8,
                   label="{} measured".format(name.replace("_typical", "-class")))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$c_{\rm blk}\times K_{\rm rod}$   (constants the manuscript leaves unassigned)")
    ax.set_ylabel(r"$\varepsilon_0$")
    ax.set_title("(c) the verdict does not depend on the free constants", loc="left", fontsize=10.5)
    ax.grid(alpha=0.22, which="both")
    ax.legend(fontsize=7.5, framealpha=0.94)

    fig.suptitle("E4 -- the theorem's own convergence condition, evaluated on representative device rates "
                 "(most generous constants). NOT device data.", fontsize=10, y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("wrote {}".format(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "fig_e4_certificate.png"))
    ap.add_argument("--distance", type=int, default=11)
    ap.add_argument("--rounds", type=int, default=11)
    args = ap.parse_args()
    make_figure(args.out, distance=args.distance, rounds=args.rounds)


if __name__ == "__main__":
    main()
