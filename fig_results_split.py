"""
Split the de-risk suite into two results figures (the manuscript wants more than one results figure):
  fig_nogo.png      -- the no-go side: (a) adversarial full-transcript classifier AUC vs d; (b) coherent+leakage hard
                       regime at d=3.
  fig_converse.png  -- the converse + calibration: (a) lattice-surgery merged-parity error p_LS(d); (b) PWTS
                       cluster-tail rate mu vs physical error rate.
Reads the same committed result JSONs. Error bars are bootstrap 95% CIs.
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

# ============ Figure: the no-go ============
figN, (axA, axB) = plt.subplots(1, 2, figsize=(10, 3.7))

d = [r['d'] for r in clf]
au = [r['AUC_honest_U'] for r in clf]
au_err = [[r['AUC_honest_U'] - r['AUC_honest_U_CI'][0] for r in clf], [r['AUC_honest_U_CI'][1] - r['AUC_honest_U'] for r in clf]]
aw = [r['AUC_with_witness_W'] for r in clf]
aw_err = [[r['AUC_with_witness_W'] - r['AUC_with_witness_W_CI'][0] for r in clf], [r['AUC_with_witness_W_CI'][1] - r['AUC_with_witness_W'] for r in clf]]
axA.errorbar(d, au, yerr=au_err, fmt='o-', color='#2e7d32', capsize=4, label='honest transcript $U$')
axA.errorbar(d, aw, yerr=aw_err, fmt='s-', color='#c62828', capsize=4, label='$U$ + charged witness $W$')
axA.axhline(0.5, ls=':', color='#888', lw=1.1)
axA.text(d[0], 0.522, 'chance (private)', fontsize=9, color='#555', va='bottom')
axA.set_xlabel('code distance $d$'); axA.set_ylabel('adversary AUC (best classifier)')
axA.set_title('(a) Adversarial full-transcript classifier', fontsize=10, weight='bold')
axA.set_xticks(d); axA.set_ylim(0.45, 1.03); axA.legend(fontsize=8, loc='center right'); axA.grid(alpha=0.3)

labels = [c['case'].replace(' (theta=0)', '').replace('over-rotation', 'rot.') for c in coh]
aucs = [c['AUC_honest_U'] for c in coh]
errs = [[c['AUC_honest_U'] - c['AUC_CI'][0] for c in coh], [c['AUC_CI'][1] - c['AUC_honest_U'] for c in coh]]
ypos = np.arange(len(labels))
axB.barh(ypos, aucs, xerr=errs, color='#2e7d32', alpha=0.85, capsize=3, height=0.6)
axB.axvline(0.5, ls=':', color='#888', lw=1.3)
axB.set_yticks(ypos); axB.set_yticklabels(labels, fontsize=8.5); axB.invert_yaxis()
axB.set_xlabel('adversary AUC on honest $U$'); axB.set_xlim(0.4, 0.65)
axB.set_title('(b) Hard regime: coherent + leakage (exact, $d{=}3$)', fontsize=10, weight='bold')
axB.text(0.515, 0.1, '0.5 = private', fontsize=9, color='#555', ha='left', va='center')
axB.grid(alpha=0.3, axis='x')
figN.tight_layout()
figN.savefig(os.path.join(HERE, 'fig_nogo.png'), dpi=160, bbox_inches='tight')

# ============ Figure: the converse + calibration ============
figC, (axC, axD) = plt.subplots(1, 2, figsize=(10, 3.7))

lsd = [r['d'] for r in ls['results']]
pls = [r['p_LS'] for r in ls['results']]
pls_err = [[r['p_LS'] - r['p_LS_CI'][0] for r in ls['results']], [r['p_LS_CI'][1] - r['p_LS'] for r in ls['results']]]
axC.errorbar(lsd, pls, yerr=pls_err, fmt='^-', color='#c62828', capsize=4, label='merged-parity error $p_{LS}$')
rate = ls['decay_rate']
fit = np.exp(np.polyval(np.polyfit(lsd, np.log(pls), 1), lsd))
axC.plot(lsd, fit, 'k:', alpha=0.7, label=f'$e^{{-{rate:.2f}\\,d}}$ ($\\Rightarrow$ TV$\\to$1)')
axC.set_yscale('log'); axC.set_xlabel('code distance $d$'); axC.set_ylabel('merged-parity error $p_{LS}$  ($\\mathrm{TV}\\geq 1-2p_{LS}$)')
axC.set_title('(a) Converse: lattice-surgery merged parity leaks', fontsize=10, weight='bold')
axC.set_xticks(lsd); axC.legend(fontsize=8); axC.grid(alpha=0.3, which='both')

ps = [r['p'] for r in pw['p_sweep']]
mu = [r['mu_KrodEtaBar'] for r in pw['p_sweep']]
mu_err = [[r['mu_KrodEtaBar'] - r['mu_CI'][0] for r in pw['p_sweep']], [r['mu_CI'][1] - r['mu_KrodEtaBar'] for r in pw['p_sweep']]]
# The plotted quantity is an EMPIRICAL cluster-tail rate fitted to observed fired-detector component sizes. It is
# not the polymer activity that PWTS and Kotecky-Preiss constrain, and the previous version of this panel implied
# that it was: it was labelled mu = K_rod*etabar and drew the failure line at 1.0. The real requirement is e*a < 1
# with a = e*nu*K_rod*etabar and nu = e*deg, i.e. K_rod*etabar < 1/(e^3*deg), about 4.2e-3 at detector degree 12 --
# some 240x below the line that was drawn. Both are now shown on a log axis so the gap is visible instead of a
# reassuring "mu < 1".
DET_DEG = 12
KP_REQUIRED = 1.0 / (np.e ** 3 * DET_DEG)
axD.errorbar(ps, mu, yerr=mu_err, fmt='o-', color='#1565c0', capsize=4,
             label='empirical cluster-tail rate $\\mu_{\\rm freq}$ ($d{=}7$)')
axD.axhline(1.0, ls=':', color='#888', lw=1.1)
axD.text(ps[0], 1.06, 'geometric tail needs $\\mu_{\\rm freq}<1$', fontsize=7, color='#666')
axD.axhline(KP_REQUIRED, ls='--', color='#c62828', lw=1.4)
axD.text(ps[0], KP_REQUIRED * 1.18,
         'Kotecky--Preiss needs $K_{rod}\\bar\\eta<%.1e$' % KP_REQUIRED, fontsize=7, color='#c62828')
_mid = len(ps) // 2
axD.annotate('', xy=(ps[_mid], KP_REQUIRED), xytext=(ps[_mid], mu[_mid]),
             arrowprops=dict(arrowstyle='<->', color='#c62828', lw=1.0))
axD.text(ps[_mid] * 1.04, (KP_REQUIRED * mu[_mid]) ** 0.5,
         '%.0f$\\times$' % (mu[_mid] / KP_REQUIRED), fontsize=8, color='#c62828')
axD.set_yscale('log')
axD.set_xlabel('physical error rate $p$'); axD.set_ylabel('rate (log scale)')
axD.set_title('(b) Empirical locality indicator, not the polymer activity', fontsize=10, weight='bold')
axD.set_ylim(KP_REQUIRED / 3, 2.0); axD.legend(fontsize=7.5, loc='lower right'); axD.grid(alpha=0.3, which='both')
figC.tight_layout()
figC.savefig(os.path.join(HERE, 'fig_converse.png'), dpi=160, bbox_inches='tight')
print('wrote sim/fig_nogo.png and sim/fig_converse.png')
