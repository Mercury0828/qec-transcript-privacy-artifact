"""
E1 figure -- the measured transcript-distinguishing advantage against the theorem's bound.

Panel (a) is the headline. It plots the TV LOWER BOUND, not the AUC, because the lower bound is the quantity the
theorem bounds from above: Theorem 1 says TV(P_0, P_1) <= exp(-Theta(d)), a curve that must FALL with distance.
Arm B rises with distance. The two curves going opposite directions on one axis is the entire experimental claim,
and it is a claim about which hypothesis fails on hardware (H1*), not about whether the theorem is true.

Panel (b) prices the mitigation: logical error rate per logical input, plain versus frame-randomized. Randomization
removes the leak by moving both inputs to the mean, which is a real cost to whichever input was cheaper.

Panel (c) shows the mechanism, so the leak cannot be dismissed as a classifier artifact: the per-round detector
density simply differs between the two logical inputs, by roughly the T1 asymmetry rate.

Usage:  python plots_e1.py [--results e1_preview_results.json] [--out ../../paper/figures/fig_e1_preview.png]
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

ARM_STYLE = {
    "sym_control":   dict(label="A  state-independent noise (H1* holds)", color="#2f6fb0", marker="o", ls="-"),
    "t1_asym":       dict(label="B  T1 left state-dependent (device)",    color="#c0392b", marker="s", ls="-"),
    "t1_asym_frame": dict(label="C  B + logical-frame randomization",     color="#2e8b57", marker="^", ls="-"),
}


def _series(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def make_figure(results, out_path):
    arms = results["arms"]
    device = results["device_preset"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # ---------------------------------------------------------------- (a) TV lower bound vs distance
    ax = axes[0]
    dvals = _series(arms["t1_asym"], "distance")
    for name, style in ARM_STYLE.items():
        rows = arms[name]
        d = _series(rows, "distance")
        tv = _series(rows, "tv_lower")
        lo = np.array([r["tv_lower_ci95"][0] for r in rows])
        hi = np.array([r["tv_lower_ci95"][1] for r in rows])
        ax.plot(d, tv, **style)
        ax.fill_between(d, lo, hi, color=style["color"], alpha=0.18, lw=0)

    floor = np.array([r["tv_null_floor_95"] for r in arms["sym_control"]], dtype=float)
    ax.plot(dvals, floor, color="0.45", ls=":", lw=1.4, label="permutation null floor (95%)")

    ref = 0.5 * np.exp(-0.35 * (dvals - dvals[0]))
    ax.plot(dvals, ref, color="0.25", ls="--", lw=1.3, label=r"theorem: $\mathrm{TV}\leq e^{-\Theta(d)}$ (schematic)")

    ax.set_xlabel("code distance $d$   (rounds $T=d$)")
    ax.set_ylabel(r"$\widehat{\mathrm{TV}}$ lower bound  $\max_\tau(\mathrm{TPR}-\mathrm{FPR})$")
    ax.set_title("(a) transcript distinguishability vs distance", loc="left", fontsize=11)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.0)
    ax.set_xticks(dvals)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.92)

    # ---------------------------------------------------------------- (b) mitigation cost
    ax = axes[1]
    cost = arms["cost"]
    d = np.array([c["distance"] for c in cost], dtype=float)
    # A point with zero decoded logical errors is not a measurement of p_L = 0; it is an upper limit. Plot those at
    # the rule-of-three 95% limit 3/N with an open down-caret, so the eye does not read a floor as data.
    for key, mark, col, lab in (("plain", "o", "#c0392b", "plain"),
                                ("randomized", "^", "#2e8b57", "frame-randomized")):
        for b, ls in (("0", "-"), ("1", "--")):
            raw = np.array([c[key][b] for c in cost])
            shots = np.array([c["shots"] for c in cost], dtype=float)
            limit = 3.0 / shots
            y = np.where(raw > 0, raw, limit)
            alpha = 0.95 if b == "0" else 0.55
            ax.plot(d, y, marker=mark, ls=ls, color=col, alpha=alpha,
                    label="{}  $|{}_L\\rangle$".format(lab, b))
            zero = raw == 0
            if zero.any():
                ax.plot(d[zero], y[zero], marker="v", ls="none", mfc="white", mec=col, mew=1.4,
                        ms=8, alpha=alpha)
    ax.set_xlabel("code distance $d$")
    ax.set_ylabel(r"decoded logical error rate $p_L$")
    ax.set_title(r"(b) what the mitigation costs  (open $\nabla$ = 95% upper limit, 0 events)",
                 loc="left", fontsize=11)
    ax.set_yscale("log")
    ax.set_xticks(d)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, framealpha=0.92)

    # ---------------------------------------------------------------- (c) mechanism
    ax = axes[2]
    for name in ("sym_control", "t1_asym"):
        rows = arms[name]
        d = _series(rows, "distance")
        style = ARM_STYLE[name]
        ax.plot(d, _series(rows, "detector_density_0L"), color=style["color"], marker="o", ls="-",
                label=r"{}  $|0_L\rangle$".format(name))
        ax.plot(d, _series(rows, "detector_density_1L"), color=style["color"], marker="s", ls="--", alpha=0.6,
                label=r"{}  $|1_L\rangle$".format(name))
    ax.axhline(device["asymmetry"], color="0.35", ls=":", lw=1.3,
               label=r"$\gamma_\downarrow-\gamma_\uparrow$ (H1* violation rate)")
    ax.set_xlabel("code distance $d$")
    ax.set_ylabel("detection-event density per detector")
    ax.set_title("(c) mechanism: the two inputs emit different syndrome densities", loc="left", fontsize=11)
    ax.set_xticks(d)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, framealpha=0.92)

    fig.suptitle(
        "E1 PREVIEW (simulator, preset '{}') -- pre-registered predictions for the CCQC run. NOT device data.".format(
            device["name"]),
        fontsize=10, y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("wrote {}".format(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "e1_preview_results.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "fig_e1_preview.png"))
    args = ap.parse_args()
    with open(args.results) as fh:
        results = json.load(fh)
    make_figure(results, args.out)


if __name__ == "__main__":
    main()
