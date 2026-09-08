#!/usr/bin/env python3
"""The system figure: what produces the records, why either alone should be blind, what is charged.

Three panels, full width. The gate-by-gate circuit and the fault-location graph are deliberately
absent: a faithful picture of the resummation would have to distinguish selected locations, their
Pauli boundary and the unexpanded exterior, and would also have to allow two differently charged
components to combine, so a single highlighted cluster would misrepresent the argument.

  (a) the two disjoint check supports, each feeding its own three-round record
  (b) the branch structure of the codewords in the pair variables, which is why a single record is
      blind and the pair of them is not
  (c) the relaxation exposure inside one measured round, and the local split the theorem charges

Styling follows the figure gate: every glyph clears 7 pt at final size once mathtext subscripts are
taken at 0.7 of the base, fills are separated by luminance rather than hue, and text boxes are laid
out with clearance for the full ascent and descent rather than the ink.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "paper", "figures"))

W, H = 6.75, 3.00
BASE, MATH = 10.0, 11.0

WHITE, LIGHT, MEDIUM, DARK = "#FFFFFF", "#D9D9D9", "#A6A6A6", "#4D4D4D"
STROKE = 0.85

# Measured round budget, in nanoseconds.
T_ROUND, T_MEAS, T_RESET = 5568.0, 2652.0, 2684.0
T_REST = T_ROUND - T_MEAS - T_RESET

# Panel (a) is 1.60 of 6.15 width units wide and 0.87 of the figure height tall, so one x unit is
# shorter than one y unit by this factor. A circle must be widened by it to look circular.
ASPECT_A = (H * 0.87) / (W * 1.60 / 6.15)


def blank(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def panel_letter(ax, tag):
    ax.text(-0.02, 1.03, tag, transform=ax.transAxes, fontsize=BASE, va="bottom", ha="left")


def panel_a(ax):
    blank(ax)
    for lo, hi, qs, check, rec in ((0.62, 0.93, ("q_0", "q_2"), "A=Z_0Z_2", "r_A"),
                                   (0.10, 0.41, ("q_1", "q_3"), "B=Z_1Z_3", "r_B")):
        mid = (lo + hi) / 2
        ax.add_patch(FancyBboxPatch((0.135, lo), 0.45, hi - lo,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="none", ec="k", lw=STROKE))
        for y in (hi - 0.07, lo + 0.07):
            ax.add_patch(Ellipse((0.235, y), 2 * 0.030 * ASPECT_A, 2 * 0.030,
                                 fc=WHITE, ec="k", lw=STROKE, zorder=3))
            ax.plot([0.235 + 0.030 * ASPECT_A, 0.44], [y, mid], color="k", lw=STROKE,
                    zorder=1)
        ax.add_patch(Rectangle((0.44, mid - 0.045), 0.10, 0.09,
                               fc=LIGHT, ec="k", lw=STROKE, zorder=3))
        ax.annotate("", xy=(0.68, mid), xytext=(0.55, mid),
                    arrowprops=dict(arrowstyle="-|>", lw=STROKE, color="k"))
        for k in range(3):
            ax.add_patch(Rectangle((0.70 + 0.085 * k, mid - 0.045), 0.075, 0.09,
                                   fc=WHITE, ec="k", lw=STROKE))
        # Labels sit at the symbols they name, clear of the enclosure edge: the gate measures a
        # full ascent/descent box, so a label placed on a rule counts as crossed by it.
        ax.text(0.115, hi - 0.07, f"${qs[0]}$", fontsize=MATH, ha="right", va="center")
        ax.text(0.115, lo + 0.07, f"${qs[1]}$", fontsize=MATH, ha="right", va="center")
        ax.text(0.40, hi + 0.115, f"${check}$", fontsize=MATH, ha="center", va="center")
        ax.text(0.83, mid - 0.16, f"${rec}$", fontsize=MATH, ha="center", va="center")


def panel_b(ax):
    blank(ax)
    cw, ch = 0.30, 0.17
    xs = (0.34, 0.75)
    for row_y, label, cells in ((0.68, r"$|0_L\rangle$", (("00", "00"), ("11", "11"))),
                                (0.30, r"$|1_L\rangle$", (("11", "00"), ("00", "11")))):
        ax.text(0.03, row_y, label, fontsize=MATH, ha="left", va="center")
        for x, pair in zip(xs, cells):
            for j, val in enumerate(pair):
                fc = DARK if val == "11" else WHITE
                tc = WHITE if val == "11" else "k"
                x0 = x - cw / 2 + j * cw / 2
                ax.add_patch(Rectangle((x0, row_y - ch / 2), cw / 2, ch,
                                       fc=fc, ec="k", lw=STROKE))
                ax.text(x0 + cw / 4, row_y, val, fontsize=BASE, ha="center", va="center",
                        color=tc)
        ax.text((xs[0] + xs[1]) / 2, row_y, "+", fontsize=MATH, ha="center", va="center")
    for x in xs:
        ax.text(x - cw / 4, 0.83, "$A$", fontsize=MATH, ha="center", va="bottom")
        ax.text(x + cw / 4, 0.83, "$B$", fontsize=MATH, ha="center", va="bottom")
    ax.text(0.5, 0.12, "factorized:", fontsize=BASE, ha="center", va="center")
    ax.text(0.5, 0.02, r"$\mathrm{TV}_A=\mathrm{TV}_B=0$", fontsize=MATH,
            ha="center", va="center")


def panel_c(ax):
    blank(ax)
    bar_y, bar_h, x0, x1 = 0.80, 0.09, 0.06, 0.97
    span = x1 - x0
    segs = ((T_REST, WHITE, None), (T_MEAS, LIGHT, "measurement"), (T_RESET, MEDIUM, "reset"))
    x = x0
    centers = {}
    for dur, fc, name in segs:
        w = span * dur / T_ROUND
        ax.add_patch(Rectangle((x, bar_y), w, bar_h, fc=fc, ec="k", lw=STROKE))
        if name:
            centers[name] = (x + w / 2, dur)
        x += w
    ax.text((x0 + x1) / 2, bar_y + bar_h + 0.05, "5568 ns", fontsize=BASE,
            ha="center", va="bottom")
    for name, (cx, dur) in centers.items():
        ax.text(cx, bar_y - 0.055, name, fontsize=BASE, ha="center", va="top")
        ax.text(cx, bar_y - 0.175, f"{dur:.0f}", fontsize=BASE, ha="center", va="top")

    wire_y = 0.44
    wx0 = x0 + span * T_REST / T_ROUND
    bx = (wx0 + x1) / 2
    # Break the wire either side of the box rather than drawing through it: the gate reads
    # geometry and not z-order, so a hidden line still counts as crossing the label.
    ax.plot([wx0, bx - 0.075], [wire_y, wire_y], color="k", lw=STROKE)
    ax.plot([bx + 0.075, x1], [wire_y, wire_y], color="k", lw=STROKE)
    ax.add_patch(Rectangle((bx - 0.075, wire_y - 0.045), 0.15, 0.09,
                           fc=WHITE, ec="k", lw=STROKE, zorder=3))
    ax.text(bx, wire_y, r"$\mathcal{N}_v$", fontsize=MATH, ha="center", va="center", zorder=4)
    ax.annotate("", xy=(x1, wire_y - 0.11), xytext=(wx0, wire_y - 0.11),
                arrowprops=dict(arrowstyle="<|-|>", lw=STROKE, color="k"))
    ax.text((wx0 + x1) / 2, wire_y - 0.155, "$t$", fontsize=MATH, ha="center", va="top")

    ax.text(0.5, 0.16, r"$\mathcal{N}_v=\mathcal{B}_v+\mathcal{D}_v$", fontsize=MATH,
            ha="center", va="center")
    ax.text(0.335, 0.055, "Pauli", fontsize=BASE, ha="center", va="center")
    ax.text(0.70, 0.055, "charged", fontsize=BASE, ha="center", va="center")


def main() -> None:
    plt.rcParams.update({
        "font.size": BASE, "axes.linewidth": STROKE, "figure.dpi": 400,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    })
    fig, axes = plt.subplots(
        1, 3, figsize=(W, H),
        gridspec_kw={"width_ratios": [1.60, 2.40, 2.15], "wspace": 0.16,
                     "left": 0.02, "right": 0.99, "bottom": 0.03, "top": 0.90},
    )
    for ax, fn, tag in zip(axes, (panel_a, panel_b, panel_c), ("(a)", "(b)", "(c)")):
        fn(ax)
        panel_letter(ax, tag)
    os.makedirs(OUT, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"pra_fig0_system.{e}"))
    plt.close(fig)
    print("  pra_fig0_system.pdf",
          os.path.getsize(os.path.join(OUT, "pra_fig0_system.pdf")), "bytes")


if __name__ == "__main__":
    main()
