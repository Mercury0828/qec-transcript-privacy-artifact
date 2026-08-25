"""
E3 figure -- the converse arm: what makes a charged record reliable, and what does not.

Panel (a) is the mechanism and its hardware cutoff on one axis. Repeating the merge suppresses readout error
exponentially in the number of rounds; relaxation destroys the parity being measured and grows with rounds. Where
they cross is the optimal merge duration, marked on each curve. Improving T1 moves the crossing point out and
deepens the minimum -- which is the resource-constraint statement the manuscript needs, in a form an engineer can
act on.

Panel (b) is the limitation, plotted rather than buried. On a line the seam is ONE stabilizer at every distance,
so the merged-parity error does not fall with d. A surface-code seam is d stabilizers long; that experiment is not
reachable on this hardware, and the paper should say so instead of showing a repetition-code curve in its place.

Panel (c) is the dichotomy itself, on one line, one noise model, one analysis chain: the honest transcript gives a
small advantage that grows slowly with d, and adding the charged calibrated record takes the same adversary to
near-certainty.

Usage:  python plots_e3.py [--results e3_preview_results.json] [--out fig_e3_preview.png]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T1_COLORS = {"1.0": "#c0392b", "4.0": "#e08214", "20.0": "#2e8b57"}


def make_figure(results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # ------------------------------------------------------------------ (a) p_LS vs merge rounds
    ax = axes[0]
    rows = results["arm_a_merge_rounds"]
    factors = sorted({r["t1_factor"] for r in rows})
    for factor in factors:
        subset = sorted((r for r in rows if r["t1_factor"] == factor), key=lambda r: r["merge_rounds"])
        ms = np.array([r["merge_rounds"] for r in subset], dtype=float)
        ps = np.array([r["p_ls"] for r in subset], dtype=float)
        lo = np.array([r["ci95"][0] for r in subset])
        hi = np.array([r["ci95"][1] for r in subset])
        color = T1_COLORS.get(str(factor), "0.4")
        gamma = subset[0]["gamma_down"]
        ax.plot(ms, ps, marker="o", ms=4.5, color=color,
                label=r"$T_1\times{:g}$   $\gamma_\downarrow={:.1e}$".format(factor, gamma))
        ax.fill_between(ms, lo, hi, color=color, alpha=0.2, lw=0)
        best = int(np.argmin(ps))
        ax.plot(ms[best], ps[best], marker="*", ms=15, color=color, mec="white", mew=0.8, zorder=5)
        ax.annotate("$m^*={:g}$".format(ms[best]), xy=(ms[best], ps[best]), xytext=(2, -13),
                    textcoords="offset points", fontsize=8, color=color)
    ax.set_xlabel("merge rounds $m$")
    ax.set_ylabel(r"merged-parity error $p_{\rm LS}$")
    ax.set_title("(a) repetition suppresses readout error;\n     relaxation undoes it. $\\star$ = optimum",
                 loc="left", fontsize=10.5)
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, framealpha=0.92)

    # ------------------------------------------------------------------ (b) p_LS vs distance
    ax = axes[1]
    dist = results["arm_b_distance"]
    d = np.array([r["distance"] for r in dist], dtype=float)
    p = np.array([r["p_ls"] for r in dist], dtype=float)
    lo = np.array([r["ci95"][0] for r in dist])
    hi = np.array([r["ci95"][1] for r in dist])
    ax.plot(d, p, marker="s", color="#c0392b", label="measured, 1D merge (seam length 1)")
    ax.fill_between(d, lo, hi, color="#c0392b", alpha=0.2, lw=0)
    ref = p[0] * np.exp(-0.35 * (d - d[0]))
    ax.plot(d, ref, ls="--", color="0.35", lw=1.3, label="2D seam would give $e^{-\\Theta(d)}$ (schematic)")
    ax.set_xlabel("code distance $d$   (merge rounds $m={}$)".format(dist[0]["merge_rounds"]))
    ax.set_ylabel(r"merged-parity error $p_{\rm LS}$")
    ax.set_title("(b) a line has no spatial seam to protect the parity", loc="left", fontsize=10.5)
    ax.set_yscale("log")
    ax.set_xticks(d)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, framealpha=0.92, loc="lower left")

    # ------------------------------------------------------------------ (c) the dichotomy
    ax = axes[2]
    adv = results["arm_c_adversary"]
    distances = sorted({r["distance"] for r in adv})
    width = 0.36
    pos = np.arange(len(distances), dtype=float)
    for offset, include, color, label in ((-width / 2, False, "#2f6fb0", "honest transcript only"),
                                          (+width / 2, True, "#c0392b", "with the merge records")):
        values, errs = [], []
        for dd in distances:
            row = next(r for r in adv if r["distance"] == dd and r["include_merge"] is include)
            values.append(row["tv_lower"])
            errs.append([row["tv_lower"] - row["tv_lower_ci95"][0], row["tv_lower_ci95"][1] - row["tv_lower"]])
        ax.bar(pos + offset, values, width=width, color=color, alpha=0.88, label=label,
               yerr=np.array(errs).T, capsize=3, ecolor="0.3")
        for x, value in zip(pos + offset, values):
            ax.text(x, value + 0.025, "{:.2f}".format(value), ha="center", fontsize=8, color=color)
    floor = np.mean([r["tv_null_floor_95"] for r in adv])
    ax.axhline(floor, color="0.35", ls=":", lw=1.3, label="permutation null floor (95%)")
    ax.set_xticks(pos)
    ax.set_xticklabels(["$d={}$".format(dd) for dd in distances])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(r"$\widehat{\mathrm{TV}}$ lower bound on reading $\bar Z_A\bar Z_B$")
    ax.set_title("(c) the dichotomy, same line and same adversary", loc="left", fontsize=10.5)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7.5, framealpha=0.92, loc="center left")

    fig.suptitle("E3 PREVIEW (simulator, preset '{}') -- the converse arm. NOT device data.".format(
        results["device_preset"]["name"]), fontsize=10, y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("wrote {}".format(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "e3_preview_results.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "fig_e3_preview.png"))
    args = ap.parse_args()
    with open(args.results) as fh:
        results = json.load(fh)
    make_figure(results, args.out)


if __name__ == "__main__":
    main()
