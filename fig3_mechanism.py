"""
Fig 2 -- the quantum-information mechanism (concept figure): logical charge costs distance. On a rotated surface-code
patch, a homologically trivial bra-ket fault pair acts as a scalar on the logical space and cancels in P_0 - P_1
(Knill-Laflamme), while an input-sensitive contribution must wrap a homologically nontrivial loop of length >= d, so it
occupies a detecting region of size >= d/l_*. This is why logical information is forced into a code-distance-sized
sector. Self-contained concept schematic, with the surface-code plaquette checkerboard drawn so the patch reads as a
real code rather than an empty grid.

NOTE: the committed paper/figures/fig3_mechanism.png is a hand-beautified, higher-resolution version of this design,
cropped so the bottom explanatory text is omitted (that explanation lives in the LaTeX figure caption, to avoid
duplication). This script is the design reference; it likewise omits the bottom caption text and keeps only the
in-panel labels.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

NEUTRAL = '#2e7d32'
CHARGED = '#c62828'
XPLAQ = '#e7eef8'   # very light blue  (one stabilizer type)
ZPLAQ = '#f7ece7'   # very light orange (the other)
DOT = '#9aa3ad'

d = 5
fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.4, 3.9))

for ax, title, kind in [(axA, '(a) Correctable cluster: cancels', 'corr'),
                        (axB, '(b) Charged loop: costs distance $d$', 'charged')]:
    # --- surface-code plaquette checkerboard (interior faces between four data qubits) ---
    for i in range(d - 1):
        for j in range(d - 1):
            c = XPLAQ if (i + j) % 2 == 0 else ZPLAQ
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor=c, edgecolor='#dfe4ea', lw=0.8, zorder=0))
    # --- data-qubit lattice on top ---
    for i in range(d):
        for j in range(d):
            ax.plot(i, j, 'o', ms=7.5, mfc='white', mec=DOT, mew=1.0, zorder=4)
    ax.set_xlim(-0.7, d - 0.3); ax.set_ylim(-0.85, d - 0.4)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=11, weight='bold', pad=8)
    # boundary frame
    ax.add_patch(FancyBboxPatch((-0.5, -0.5), d - 1 + 1, d - 1 + 1,
                                boxstyle='round,pad=0.04', ec='#8a929b', fc='none', lw=1.4, zorder=5))

    if kind == 'corr':
        # detecting region (shaded) around a small correctable cluster of size 2
        ax.add_patch(FancyBboxPatch((0.55, 0.55), 1.9, 0.9, boxstyle='round,pad=0.06',
                                    fc=NEUTRAL, ec=NEUTRAL, alpha=0.14, lw=0, zorder=2))
        for (i, j) in [(1, 1), (2, 1)]:
            ax.plot(i, j, 'o', ms=12, color=NEUTRAL, zorder=6)
        ax.plot([1, 2], [1, 1], '-', color=NEUTRAL, lw=3.5, zorder=5)
        # NOT "weight < d": the condition that makes a bra-ket pair scalar on the code space is trivial HOMOLOGY,
        # not small support. A large but homologically trivial region is free; a support-d region that wraps is not.
        ax.text(1.5, 1.92, 'homologically trivial', ha='center', va='bottom', fontsize=8.5,
                color=NEUTRAL, weight='bold', zorder=7)
    else:
        # detecting region (shaded strip) along a boundary-to-boundary logical string of length d
        ys = 2
        ax.add_patch(FancyBboxPatch((-0.45, ys - 0.45), d - 0.1, 0.9, boxstyle='round,pad=0.06',
                                    fc=CHARGED, ec=CHARGED, alpha=0.13, lw=0, zorder=2))
        ax.plot(list(range(d)), [ys] * d, '-', color=CHARGED, lw=3.5, zorder=5)
        for i in range(d):
            ax.plot(i, ys, 'o', ms=12, color=CHARGED, zorder=6)
        ax.annotate('', xy=(d - 1, ys + 0.7), xytext=(0, ys + 0.7),
                    arrowprops=dict(arrowstyle='<->', color=CHARGED, lw=1.4), zorder=7)
        ax.text((d - 1) / 2, ys + 0.82, r'nontrivial: support $\geq d$', ha='center', va='bottom',
                fontsize=8.5, color=CHARGED, weight='bold', zorder=7)

fig.subplots_adjust(wspace=0.08, left=0.02, right=0.98, top=0.9, bottom=0.04)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig3_mechanism.png'), dpi=170, bbox_inches='tight')
print('wrote sim/fig3_mechanism.png')
