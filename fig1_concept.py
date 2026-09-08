"""
Fig 1 - concept figure (redrawn for clarity and aesthetics). A clean dataflow on top: a logical input enters a
fault-tolerant surface-code memory that emits the observed transcript U while the logical output Y stays hidden.
Two distribution insets below carry the dichotomy visually: for ordinary telemetry U the two input-conditioned laws
nearly coincide (private); for a calibrated logical witness W they separate (leaks). No explanatory text block.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = '#2b2b2b'
GREEN = '#2e7d32'
GREY = '#9aa0a6'
RED = '#c0392b'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})

fig = plt.figure(figsize=(8.8, 4.4))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.18,
                       left=0.04, right=0.97, top=0.98, bottom=0.10)

# ---------------- top: dataflow ----------------
axf = fig.add_subplot(gs[0, :]); axf.set_xlim(0, 10); axf.set_ylim(0, 3); axf.axis('off')


def rbox(x, y, w, h, ec, fc='white', lw=1.4):
    axf.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.12',
                                 ec=ec, fc=fc, lw=lw, mutation_aspect=0.6))


def arr(x1, y1, x2, y2, color=INK, lw=1.5):
    axf.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12,
                                  lw=lw, color=color, shrinkA=2, shrinkB=2))


# input
rbox(0.20, 1.05, 1.95, 0.95, INK)
axf.text(1.17, 1.52, 'Logical input', ha='center', va='center', fontsize=9, weight='bold', color=INK)
axf.text(1.17, 1.24, '$|0_L\\rangle$ or $|1_L\\rangle$', ha='center', va='center', fontsize=9, color=INK)
arr(2.15, 1.52, 2.95, 1.52)
# memory
rbox(2.95, 0.95, 2.45, 1.15, INK, fc='#f6f6f6')
axf.text(4.18, 1.78, 'fault-tolerant', ha='center', va='center', fontsize=8.4, color=INK)
axf.text(4.18, 1.57, 'surface-code memory', ha='center', va='center', fontsize=8.4, color=INK)
for ix in range(4):
    for iy in range(2):
        axf.plot(3.45 + 0.34 * ix, 1.12 + 0.20 * iy, 'o', ms=4.4, color=GREEN, zorder=5)
# split
arr(5.40, 1.72, 6.15, 2.02, color=GREEN)
arr(5.40, 1.32, 6.15, 0.88, color=GREY)
# U node
rbox(6.15, 1.62, 3.65, 0.82, GREEN, fc='#edf6ed')
axf.text(7.97, 2.20, 'Observed transcript  $U$', ha='center', va='center', fontsize=9.2, weight='bold', color=GREEN)
axf.text(7.97, 1.90, 'syndromes  ·  decoder  ·  resets  ·  timing', ha='center', va='center', fontsize=7.2, color=GREEN)
# Y node
rbox(6.15, 0.55, 3.65, 0.62, GREY, fc='#f2f3f4')
axf.text(7.97, 0.86, 'Hidden output  $Y$   (never seen)', ha='center', va='center', fontsize=8.4, color='#6b7075')

# ---------------- bottom: the two distributions ----------------
x = np.linspace(-4, 4, 400)


def gauss(mu, s=1.0):
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


# private: nearly coincident
axL = fig.add_subplot(gs[1, 0])
axL.plot(x, gauss(-0.12), color=GREEN, lw=1.8, label='$P(U\\,|\\,0_L)$')
axL.fill_between(x, gauss(-0.12), color=GREEN, alpha=0.13)
axL.plot(x, gauss(0.12), color=INK, lw=1.4, ls='--', label='$P(U\\,|\\,1_L)$')
axL.set_title('Ordinary telemetry $U$ is private', fontsize=9.2, color=GREEN, weight='bold', pad=4)
axL.text(0.5, -0.20, 'advantage $=\\frac{1}{2}\\mathrm{TV}\\leq e^{-\\Theta(d)}$',
         transform=axL.transAxes, ha='center', fontsize=8.6, color=INK)
axL.legend(fontsize=7.6, loc='upper right', frameon=False, handlelength=1.4)

# leak: separated
axR = fig.add_subplot(gs[1, 1])
axR.plot(x, gauss(-1.7, 0.85), color=RED, lw=1.8, label='$P(W\\,|\\,0_L)$')
axR.fill_between(x, gauss(-1.7, 0.85), color=RED, alpha=0.12)
axR.plot(x, gauss(1.7, 0.85), color=INK, lw=1.4, ls='--', label='$P(W\\,|\\,1_L)$')
axR.set_title('A calibrated witness $W$ leaks', fontsize=9.2, color=RED, weight='bold', pad=4)
axR.text(0.5, -0.20, '$\\mathrm{TV}\\to 1$  as  $e^{-\\Theta(d)}$',
         transform=axR.transAxes, ha='center', fontsize=8.6, color=INK)
axR.legend(fontsize=7.6, loc='upper right', frameon=False, handlelength=1.4)

for a in (axL, axR):
    a.set_yticks([]); a.set_xticks([])
    for sp in ('top', 'right', 'left'):
        a.spines[sp].set_visible(False)
    a.spines['bottom'].set_color('#cccccc')
    a.set_ylim(0, 1.25)

fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig1_concept.png'), dpi=180, bbox_inches='tight')
print('wrote sim/fig1_concept.png')
