"""
HARDWARE figures -- the measured result on ibm_cleveland, in the form the paper needs.

These are not the preview figures with new numbers dropped in. The preview compares four SIMULATED arms, one of
which (arm A, state-independent noise) cannot exist on hardware: you cannot switch off a device's amplitude
damping. On hardware the control is arm C, randomized encoding -- same chip, same qubit line, same
calibration, same circuit depth, with only the logical frame randomised. That is what licenses reading the plain
arm as a property of the device rather than of the analysis, and it is why the frame arm is drawn on the same
axes as the plain arm rather than in a panel of its own.

FIGURE 1 (E1)
  (a) TV lower bound against distance, for the honest transcript, the mitigation, and the charged positive
      control, with the finite-sample null floor drawn as a band. The repetition code has d_Z = 1, so the law
      TV = Theta(M_d gamma^{d_Z}) predicts a first-order leak that lengthening the code does not suppress.
  (b) The per-cell asymmetry, flat in n as that mechanism requires -- which is what rules out reading the rise
      in (a) as mere accumulation over a longer record.
  A separate figure carries the mitigation price, because it was unreadable as a third panel.

FIGURE 2 (E2/E3)
  (a) The d_Z contrast, one device, one session. Drawn with the null floors visible, because the surface code's
      point IS that it sits on its floor. Hatching marks it as a bound rather than a measurement: its circuit is
      routing-dominated on heavy-hex (1125 two-qubit gates against the repetition code's 48), and that extra
      error pushes it toward MORE leak. Both entries are TV LOWER bounds, so the panel reports which lower
      bound is smaller and does not claim a measured suppression of the underlying total variation.
  (b) E3 p_LS against merge rounds, one line per distance. The curves do not separate downward with distance --
      on a line the seam is one stabilizer at every d, so there is no spatial protection. Stating that is the
      point of the panel.
  (c) E3's converse: the adversary reading logical parity, with and without the merge records. The gap between
      the pairs is the converse. The fact that the honest arm is itself above the floor is the E1 result again.

Usage:
    python plots_hw.py --e1 e1_hardware_results_<tag>.json --e2e3 e2e3_hardware_results_<tag>.json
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
FIGDIR = os.path.abspath(os.path.join(HERE, "..", "..", "paper", "figures"))

# Figures are read at journal column width, where the default matplotlib sizes are illegible. Set them once here
# rather than per-axis, and keep in-panel prose to a minimum: an explanation that has to be printed inside a panel
# belongs in the caption, where it can be read.
matplotlib.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.titlesize": 15,
})

STYLE = {
    "plain":   dict(label="honest transcript (device)", color="#c0392b", marker="s", ls="-"),
    "frame":   dict(label="+ randomized encoding (E5)", color="#2e8b57", marker="^", ls="-"),
    "witness": dict(label="charged record (positive control)", color="#7f5aa8", marker="o", ls="--"),
}


def _col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def _ci(rows, key="tv_lower_ci95"):
    lo = np.array([r[key][0] for r in rows], dtype=float)
    hi = np.array([r[key][1] for r in rows], dtype=float)
    return lo, hi



def _finish_e1(fig, meta, arms, out_path, title=None):
    backend = meta.get("backend", "?")
    stamp = meta.get("submitted_utc", "")
    rep = meta.get("rep_delay_s")
    sub = "{}   {}   rep_delay = {}   shots/class = {}".format(
        backend, stamp, "{:.0f} us".format(rep * 1e6) if rep else "default",
        arms["plain"][0].get("shots_per_class", "?"))
    if title:
        fig.suptitle(title, y=1.02)
    fig.text(0.5, -0.04, sub, ha="center", fontsize=10, color="#555555")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("wrote {}".format(out_path))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 1
def figure_e1(res, out_path, replicate=None, interleaved=None):
    """`interleaved` is the randomised, label-balanced re-acquisition: a list of per-cell records."""
    arms = res["arms"]
    meta = res.get("meta", {})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    rep_arms = replicate["arms"] if replicate else None

    # ---- (a) the headline -------------------------------------------------------------------------
    ax = axes[0]
    for name in ("plain", "frame", "witness"):
        rows = sorted(arms[name], key=lambda r: r["distance"])
        d = _col(rows, "distance")
        tv = _col(rows, "tv_lower")
        lo, hi = _ci(rows)
        st = STYLE[name]
        ax.errorbar(d, tv, yerr=[np.maximum(tv - lo, 0), np.maximum(hi - tv, 0)],
                    capsize=3, lw=1.8, ms=6, **st)

    # The replicate: the SAME sweep on a disjoint set of physical qubits. Each distance needs a different line
    # length, so one sweep measures every d on different qubits and the d-trend is entangled with qubit identity.
    # Open markers on the same axes are the control for that, and they need no recalibration to be meaningful.
    if rep_arms:
        for name in ("plain", "frame", "witness"):
            rows = sorted(rep_arms[name], key=lambda r: r["distance"])
            ax.plot(_col(rows, "distance"), _col(rows, "tv_lower"), ls="none",
                    marker=STYLE[name]["marker"], mfc="none", mec=STYLE[name]["color"], ms=8, mew=1.4,
                    label="_nolegend_")
        ax.plot([], [], ls="none", marker="o", mfc="none", mec="0.35", ms=8,
                label="open: replicate on disjoint qubits")

    # The randomised, label-balanced re-acquisition. These are the numbers the abstract quotes, so they belong
    # in the figure that reports them. The grouped sweep is kept beside them because the DIFFERENCE is the
    # result: at n = 7 the bound falls from 0.880 to 0.660, which is the control detecting contamination
    # rather than ratifying what was there before.
    if interleaved:
        rows = sorted([r for r in interleaved if r.get("variant") == "plain"], key=lambda r: r["n"])
        if rows:
            ax.plot([r["n"] for r in rows], [r["lower_95_one_sided"] for r in rows],
                    ls="none", marker="D", mfc="#1a7f37", mec="black", ms=9, mew=0.9, zorder=5,
                    label="randomised, label-balanced re-acquisition")

    floor = np.array([r["tv_null_floor_95"] for r in sorted(arms["plain"], key=lambda r: r["distance"])])
    d = _col(sorted(arms["plain"], key=lambda r: r["distance"]), "distance")
    ax.fill_between(d, 0, floor, color="0.75", alpha=0.55, lw=0,
                    label="finite-sample null floor (95%)")
    ax.set_yscale("log")
    ax.set_xlabel("repetition length $n$   (rounds $T = n$)")
    ax.set_ylabel("TV lower bound   $\\max_\\tau(\\mathrm{TPR}-\\mathrm{FPR})$")
    ax.set_title("(a) measured distinguishability")
    ax.set_xticks(d)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=10, loc="lower right", framealpha=0.95)

    # ---- (b) the mechanism ------------------------------------------------------------------------
    # The per-CELL asymmetry, not the raw densities. This is the quantity the theorem constrains: if the leak
    # were exponentially suppressed in d, this would decay. It does not -- it is flat across a 7x range of d,
    # while the transcript itself grows as d(d-1). Distinguishability therefore ACCUMULATES rather than decaying,
    # and that, not the raw rise of TV, is the precise statement of what fails.
    ax = axes[1]
    rows = sorted(arms["plain"], key=lambda r: r["distance"])
    d = _col(rows, "distance")
    diff = _col(rows, "detector_density_1L") - _col(rows, "detector_density_0L")
    ax.plot(d, diff, marker="s", color="#c0392b", lw=1.8,
            label="measured  $\\rho_{1_L}-\\rho_{0_L}$  (per cell)")
    if rep_arms:
        rrows = sorted(rep_arms["plain"], key=lambda r: r["distance"])
        rdiff = _col(rrows, "detector_density_1L") - _col(rrows, "detector_density_0L")
        ax.plot(_col(rrows, "distance"), rdiff, ls="none", marker="s", mfc="none", mec="#c0392b",
                ms=8, mew=1.4, label="replicate, disjoint qubits (median {:.3f})".format(float(np.median(rdiff))))
    if interleaved:
        irows = sorted([r for r in interleaved if r.get("variant") == "plain" and "asymmetry" in r],
                       key=lambda r: r["n"])
        if irows:
            ax.plot([r["n"] for r in irows], [r["asymmetry"] for r in irows], ls="none", marker="D",
                    mfc="#1a7f37", mec="black", ms=9, mew=0.9, zorder=5,
                    label="randomised re-acquisition (spread {:.4f})".format(
                        max(r["asymmetry"] for r in irows) - min(r["asymmetry"] for r in irows)))
    ax.axhline(float(np.median(diff)), color="#c0392b", ls=":", lw=1.2, alpha=0.8,
               label="median = {:.3f}  (flat in $n$)".format(float(np.median(diff))))
    decay = diff[0] * np.exp(-(d - d[0]) / 3.0)
    ax.plot(d, decay, color="#2f6fb0", ls="--", lw=1.5,
            label="what $\\exp(-\\Theta(d))$ would look like")
    ax.set_yscale("log")
    ax.set_xlabel("repetition length $n$")
    ax.set_ylabel("per-cell detector-density asymmetry")
    ax.set_title("(b) per-cell asymmetry is flat in $n$")
    ax.set_xticks(d)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", fontsize=10)
    twin = ax.twinx()
    twin.plot(d, d * (d - 1), color="0.55", ls="-.", lw=1.2)
    twin.set_yscale("log")
    twin.set_ylabel("transcript cells per shot  $d(d{-}1)$", color="0.45", fontsize=11)
    twin.tick_params(axis="y", colors="0.45", labelsize=10)

    _finish_e1(fig, meta, arms, out_path,
               title="Observed transcript distinguishability on {}: grouped acquisition (circles) and randomised, label-balanced re-acquisition (diamonds)".format(meta.get("backend", "?")))
    return


def figure_e1_cost(res, out_path):
    """The mitigation price, on its own axes: it was unreadable as a third panel."""
    arms = res["arms"]
    meta = res.get("meta", {})
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 5.0))
    cost = sorted(arms.get("cost", []), key=lambda r: r["distance"])
    if cost:
        n_shots = float(arms["plain"][0].get("shots_per_class") or 20000)
        d = _col(cost, "distance")

        def series(key, sub):
            return np.array([r[key][sub] for r in cost], dtype=float)

        # p_L = 0 is not a measurement of zero. With n shots and no observed failure the 95% upper limit is 3/n
        # (rule of three); plotting the zero on a log axis would either vanish or read as a real value.
        floor_ul = 3.0 / n_shots
        for key, sub, color, mk, ls, lab in (
                ("plain", "0", "#2f6fb0", "o", "--", "plain, $|0_L\\rangle$"),
                ("plain", "1", "#c0392b", "s", "--", "plain, $|1_L\\rangle$"),
                ("randomized", "0", "#2e8b57", "o", "-", "randomized, $|0_L\\rangle$"),
                ("randomized", "1", "#6aa84f", "^", "-", "randomized, $|1_L\\rangle$")):
            v = series(key, sub)
            obs = v > 0
            ax.plot(d[obs], v[obs], marker=mk, ls=ls, color=color, label=lab, ms=5)
            if (~obs).any():
                ax.plot(d[~obs], np.full((~obs).sum(), floor_ul), marker="v", ls="none",
                        mfc="none", mec=color, ms=7)
        ax.axhline(floor_ul, color="0.6", ls=":", lw=1.0)
        ax.set_yscale("log")
        ax.set_ylim(floor_ul / 3.5, None)
        ax.set_xticks(d)
        ax.set_xlabel("repetition length $n$")
        ax.set_ylabel("decoded logical error rate $p_L$")
        ax.set_title("")
        ax.grid(alpha=0.25, which="both")
        handles, labels = ax.get_legend_handles_labels()
        handles.append(plt.Line2D([], [], marker="v", ls="none", mfc="none", mec="0.35", ms=7))
        labels.append("no failure seen: 95% u.l. $3/n$")
        # Legend goes upper-right: the interesting points (plain |0_L>, which is 100x below plain |1_L>) sit in
        # the lower-left corner, and a legend there hides exactly the thing the panel exists to show.
        ax.legend(handles, labels, fontsize=10, loc="upper right", framealpha=0.95)

    _finish_e1(fig, meta, arms, out_path,
               title="What randomized encoding costs")


# ------------------------------------------------------------------------------------------------ figure 2
def figure_e2(res, out_path):
    """The d_Z contrast on its own, at a size where the axis labels survive the downscale to \\linewidth."""
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.0))
    rows = res.get("e2", [])
    if rows:
        names = [r["code"] for r in rows]
        tv = [r["tv_lower"] for r in rows]
        lo = [r["tv_lower_ci95"][0] for r in rows]
        hi = [r["tv_lower_ci95"][1] for r in rows]
        fl = [r["tv_null_floor_95"] for r in rows]
        xs = np.arange(len(rows))
        colors = ["#c0392b" if "repetition" in n else "#2f6fb0" for n in names]
        hatch = [None if "repetition" in n else "//" for n in names]
        for i, (x, v, c, h) in enumerate(zip(xs, tv, colors, hatch)):
            ax.bar(x, v, width=0.55, color=c, hatch=h, edgecolor="white", linewidth=0.8)
        ax.errorbar(xs, tv, yerr=[np.array(tv) - np.array(lo), np.array(hi) - np.array(tv)],
                    fmt="none", ecolor="0.25", capsize=4, lw=1.2)
        for x, f in zip(xs, fl):
            ax.hlines(f, x - 0.32, x + 0.32, color="0.25", ls=":", lw=1.6)
        labels = ["{}\n$d_Z={}$".format("repetition $d{=}3$" if "repetition" in n else "rot. surface $d{=}3$",
                                        1 if "repetition" in n else 3) for n in names]
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_ylabel("TV lower bound")
        ax.set_title("The $d_Z$ criterion, one device, one session")
        ax.grid(alpha=0.25, axis="y")
        if len(rows) == 2:
            ratio = rows[0]["tv_lower"] / max(rows[1]["tv_lower"], 1e-12)
            if "repetition" not in rows[0]["code"]:
                ratio = 1.0 / ratio
            # NOT "suppression": both entries are TV LOWER bounds, so their ratio bounds nothing about the ratio
            # of the underlying total variations. The label has to say which quantity is 11x smaller.
            ax.annotate("{:.0f}$\\times$ smaller\nTV lower bound".format(abs(ratio)),
                        xy=(0.5, max(tv) * 0.62), ha="center", fontsize=10, color="#333333")
        ax.plot([], [], " ", label="dotted = null floor;  hatched = bound,\nnot measurement (routing-dominated)")
        ax.legend(fontsize=11, loc="upper right", handlelength=0, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("wrote {}".format(out_path))
    plt.close(fig)


def figure_e3(res, out_path):
    """The two merge-rounds panels, at 1x2 rather than sharing a row with panel (a)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    e3 = res.get("e3", {})

    # ---- (a) p_LS: no spatial protection on a line -------------------------------------------------
    ax = axes[0]
    ps = e3.get("p_ls", [])
    if ps:
        for d in sorted({r["distance"] for r in ps}):
            sel = sorted([r for r in ps if r["distance"] == d], key=lambda r: r["merge_rounds"])
            ax.plot([r["merge_rounds"] for r in sel], [r["p_LS"] for r in sel],
                    marker="o", label="$d = {}$".format(d))
        ax.set_xscale("log")
        ax.set_xlabel("merge rounds $m$")
        ax.set_ylabel("$p_{LS}$  (logical parity error of the merge)")
        ax.set_title("(a) no spatial protection: the seam is one stabilizer")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=11)

    # ---- (b) the converse --------------------------------------------------------------------------
    ax = axes[1]
    arm_c = e3.get("arm_c", [])
    if arm_c:
        for d in sorted({r["distance"] for r in arm_c}):
            for include, ls, mk in ((False, "--", "o"), (True, "-", "s")):
                sel = sorted([r for r in arm_c if r["distance"] == d and r["include_merge"] == include],
                             key=lambda r: r["merge_rounds"])
                if not sel:
                    continue
                ax.plot([r["merge_rounds"] for r in sel], [r["tv_lower"] for r in sel],
                        ls=ls, marker=mk, ms=5,
                        label="$d={}$ {}".format(d, "+ merge records" if include else "honest only"))
        floors = [r["tv_null_floor_95"] for r in arm_c]
        ax.axhline(float(np.mean(floors)), color="0.5", ls=":", lw=1.4, label="null floor")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("merge rounds $m$")
        ax.set_ylabel("TV lower bound on the logical parity")
        ax.set_title("(b) the converse: charged records hand the parity over")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=10, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("wrote {}".format(out_path))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default=None, help="e1_hardware_results_<tag>.json")
    ap.add_argument("--e1-replicate", default=None,
                    help="a second e1_hardware_results_<tag>.json, run on disjoint qubits, overlaid as open markers")
    ap.add_argument("--e1-interleaved", default=None,
                    help="threeway_tv_interleaved.json: the randomised, label-balanced re-acquisition")
    ap.add_argument("--e2e3", default=None, help="e2e3_hardware_results_<tag>.json")
    ap.add_argument("--outdir", default=FIGDIR)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    if args.e1:
        rep = None
        if args.e1_replicate:
            with open(args.e1_replicate) as fh:
                rep = json.load(fh)
        with open(args.e1) as fh:
            payload = json.load(fh)
        inter = json.load(open(args.e1_interleaved)) if args.e1_interleaved else None
        figure_e1(payload, os.path.join(args.outdir, "fig_e1_hardware.png"), replicate=rep,
                  interleaved=inter)
        figure_e1_cost(payload, os.path.join(args.outdir, "fig_e1_cost.png"))
    if args.e2e3:
        with open(args.e2e3) as fh:
            payload = json.load(fh)
        figure_e2(payload, os.path.join(args.outdir, "fig_e2_dz.png"))
        figure_e3(payload, os.path.join(args.outdir, "fig_e3_converse.png"))


if __name__ == "__main__":
    main()
