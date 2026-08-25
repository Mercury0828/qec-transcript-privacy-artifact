"""
Fig 2 — results (self-contained, supersedes the old defect-count dichotomy figure). Four panels from the de-risk suite:
 (a) D1 adversarial full-transcript classifier: honest U at chance vs charged witness W → 1 (the operational dichotomy);
 (b) D2 hard-regime stress (coherent over-rotations + leakage, exact statevector d=3): privacy survives non-Clifford noise;
 (c) D3 lattice-surgery merged-parity converse: p_LS(d) = e^{−Θ(d)} (MWPM);
 (d) D4 PWTS calibration: cluster-tail rate μ = K_rod η̄ < 1, → 1 at threshold (PWTS = the sub-threshold condition).
All panels: rotated surface code, circuit-level depolarizing noise; transcript U = syndromes + decoder actions + resets
+ timing (logical output Y hidden). Error bars / bands = bootstrap 95% CI. 🔴 illustration, not a proof.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


clf = load('transcript_classifier_results.json')
coh = load('coherent_leakage_results.json')
ls = load('lattice_surgery_results.json')
pw = load('pwts_calibration_results.json')

fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
(axA, axB), (axC, axD) = axes

# ---- (a) D1 adversarial classifier ----
d = [r['d'] for r in clf]
au = [r['AUC_honest_U'] for r in clf]
au_err = [[r['AUC_honest_U'] - r['AUC_honest_U_CI'][0] for r in clf], [r['AUC_honest_U_CI'][1] - r['AUC_honest_U'] for r in clf]]
aw = [r['AUC_with_witness_W'] for r in clf]
aw_err = [[r['AUC_with_witness_W'] - r['AUC_with_witness_W_CI'][0] for r in clf], [r['AUC_with_witness_W_CI'][1] - r['AUC_with_witness_W'] for r in clf]]
axA.errorbar(d, au, yerr=au_err, fmt='o-', color='#2e7d32', capsize=4, label='honest transcript $U$')
axA.errorbar(d, aw, yerr=aw_err, fmt='s-', color='#c62828', capsize=4, label='$U$ + charged witness $W$')
axA.axhline(0.5, ls=':', color='grey', lw=1)
axA.text(d[0], 0.515, 'chance (private)', fontsize=7.5, color='grey')
axA.set_xlabel('code distance $d$'); axA.set_ylabel('adversary AUC (best classifier)')
axA.set_title('(a) Adversarial full-transcript classifier', fontsize=10, weight='bold')
axA.set_xticks(d); axA.set_ylim(0.45, 1.03); axA.legend(fontsize=8, loc='center right'); axA.grid(alpha=0.3)

# ---- (b) D2 hard-regime stress ----
labels = [c['case'].replace(' (theta=0)', '').replace('over-rotation', 'rot.') for c in coh]
aucs = [c['AUC_honest_U'] for c in coh]
errs = [[c['AUC_honest_U'] - c['AUC_CI'][0] for c in coh], [c['AUC_CI'][1] - c['AUC_honest_U'] for c in coh]]
ypos = np.arange(len(labels))
axB.barh(ypos, aucs, xerr=errs, color='#2e7d32', alpha=0.8, capsize=3, height=0.6)
axB.axvline(0.5, ls=':', color='grey', lw=1.2)
axB.set_yticks(ypos); axB.set_yticklabels(labels, fontsize=7.5); axB.invert_yaxis()
axB.set_xlabel('adversary AUC on honest $U$'); axB.set_xlim(0.4, 0.65)
axB.set_title('(b) Hard regime: coherent + leakage (exact, $d{=}3$)', fontsize=10, weight='bold')
axB.text(0.5, len(labels) - 0.4, '0.5 = private', fontsize=7.5, color='grey', ha='center')
axB.grid(alpha=0.3, axis='x')

# ---- (c) D3 lattice-surgery converse ----
lsd = [r['d'] for r in ls['results']]
pls = [r['p_LS'] for r in ls['results']]
pls_err = [[r['p_LS'] - r['p_LS_CI'][0] for r in ls['results']], [r['p_LS_CI'][1] - r['p_LS'] for r in ls['results']]]
axC.errorbar(lsd, pls, yerr=pls_err, fmt='^-', color='#c62828', capsize=4, label='merged-parity error $p_{LS}$')
rate = ls['decay_rate']
fit = np.exp(np.polyval(np.polyfit(lsd, np.log(pls), 1), lsd))
axC.plot(lsd, fit, 'k:', alpha=0.7, label=f'$e^{{-{rate:.2f}\\,d}}$ ($\\Rightarrow$ TV$\\to$1)')
axC.set_yscale('log'); axC.set_xlabel('code distance $d$'); axC.set_ylabel('merged-parity error $p_{LS}$  ($\\mathrm{TV}\\geq 1-2p_{LS}$)')
axC.set_title('(c) Converse: lattice-surgery merged parity leaks', fontsize=10, weight='bold')
axC.set_xticks(lsd); axC.legend(fontsize=8); axC.grid(alpha=0.3, which='both')

# ---- (d) D4 PWTS calibration ----
ps = [r['p'] for r in pw['p_sweep']]
mu = [r['mu_KrodEtaBar'] for r in pw['p_sweep']]
mu_err = [[r['mu_KrodEtaBar'] - r['mu_CI'][0] for r in pw['p_sweep']], [r['mu_CI'][1] - r['mu_KrodEtaBar'] for r in pw['p_sweep']]]
axD.errorbar(ps, mu, yerr=mu_err, fmt='o-', color='#1565c0', capsize=4, label='cluster-tail rate $\\mu=K_{rod}\\bar\\eta$ ($d{=}7$)')
axD.axhline(1.0, ls='--', color='#c62828', lw=1.2)
axD.text(ps[0], 1.01, 'PWTS fails ($\\mu\\geq1$)', fontsize=7.5, color='#c62828')
axD.set_xlabel('physical error rate $p$'); axD.set_ylabel('$\\mu = K_{rod}\\bar\\eta$')
axD.set_title('(d) PWTS calibration: $\\mu<1$ below threshold', fontsize=10, weight='bold')
axD.set_ylim(0.4, 1.05); axD.legend(fontsize=8, loc='lower right'); axD.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(HERE, 'fig2_results.png'), dpi=150, bbox_inches='tight')
print('wrote sim/fig2_results.png')
