"""
Step 4 — publication-quality dichotomy + scaling figure (no-go vs converse), from the frozen numerics.
Panel A: honest non-output transcript TV(|0_L>,|1_L>) vs d (≈ sampling null ⇒ PRIVATE, the no-go side).
Panel B: converse — a decoded logical-Z̄ record leaks; 1−TV = 2 p_L(d) on a log axis with an exp fit ⇒ e^{−Θ(d)}.
Inputs: sim/L1_results.json (honest + null), sim/converse_embedded_results.json (decoded p_L), sim/L1_gadget_check_results.json (H1*).
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('sim/L1_results.json') as f:
    L1 = json.load(f)
with open('sim/converse_embedded_results.json') as f:
    CV = json.load(f)
with open('sim/L1_gadget_check_results.json') as f:
    GC = json.load(f)

hd = [h['d'] for h in L1['honest']]
htv = [h['honest_TV_defectcount'] for h in L1['honest']]
hnull = [h['sampling_null_TV_defectcount'] for h in L1['honest']]
cd = [r['d'] for r in CV['results']]
cpl = [r['p_L'] for r in CV['results']]
c1mtv = [2 * p for p in cpl]  # 1 - TV = 2 p_L

fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.5, 4.3))

# Panel A: no-go (private)
axA.plot(hd, htv, 'o-', color='C2', label='honest transcript  TV(|0_L>,|1_L>)')
axA.plot(hd, hnull, 's--', color='grey', label='Monte-Carlo sampling null (floor)')
axA.set_xlabel('code distance $d$')
axA.set_ylabel('distinguishing advantage  TV')
axA.set_title('(A) NO-GO: honest FT transcript is PRIVATE\nTV $\\approx$ sampling null (exact-zero theorem)')
axA.set_xticks(hd)
axA.set_ylim(-0.001, max(max(htv), max(hnull)) * 1.6 + 0.002)
axA.legend(fontsize=8, loc='upper left')
axA.grid(alpha=0.3)
# annotate the machine-checked H1*
ok = all(g['H1star_holds_GB_subset_S'] for g in GC)
axA.text(0.5, 0.06, f"machine-checked H1*: $G_B\\subseteq S$ at d={','.join(str(g['d']) for g in GC)}  ({'PASS' if ok else 'FAIL'})",
         transform=axA.transAxes, fontsize=7.5, ha='center',
         bbox=dict(boxstyle='round', fc='honeydew', ec='C2', alpha=0.8))

# Panel B: converse (leaks), log-scale 1-TV with exp fit
axB.semilogy(cd, c1mtv, '^-', color='C3', label='converse: lattice-surgery / logical-$\\bar Z$\nmeasurement record  $1-$TV $= 2p_L(d)$')
# exponential fit log(1-TV) = a - b d
coef = np.polyfit(cd, np.log(c1mtv), 1)
b = -coef[0]
fit = np.exp(np.polyval(coef, cd))
axB.semilogy(cd, fit, 'k:', alpha=0.7, label=f'exp fit: $1-$TV $\\sim e^{{-{b:.2f}\\,d}}$')
axB.set_xlabel('code distance $d$')
axB.set_ylabel('$1 - $ TV   (log scale)')
axB.set_title('(B) CONVERSE: a logical measurement LEAKS\n$1-$TV $= 2p_L = e^{-\\Theta(d)}\\to$ TV $\\to 1$')
axB.set_xticks(cd)
axB.legend(fontsize=8, loc='upper right')
axB.grid(alpha=0.3, which='both')

fig.suptitle('Transcript-privacy DICHOTOMY (rotated surface code, output hidden; Stim+PyMatching)', fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig('sim/dichotomy_figure.png', dpi=150, bbox_inches='tight')
print(f'wrote sim/dichotomy_figure.png   (converse decay rate b={b:.3f} per unit distance; H1* PASS={ok})')
