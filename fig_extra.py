"""
Figures for the extra experiments.
 fig_robustness.png -- the no-go is robust: (a) three classifiers (linear, gradient-boosted, MLP) all at chance on
   honest U but ~1 on the witness; (b) realistic noise (Z-biased, crosstalk); (c) coherent noise to d=11 (twirl bridge).
 fig_threshold.png  -- the privacy regime: (a) honest AUC vs physical rate p stays at chance; (b) memory logical error
   vs p for d=5,7,9 (curves cross at the code threshold); (c) PWTS cluster-tail rate mu vs p.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
def load(n):
    with open(os.path.join(HERE, n)) as f: return json.load(f)

def results(obj):
    return obj['results'] if isinstance(obj, dict) and 'results' in obj else obj

nl = results(load('nonlinear_classifier_results.json'))
rn = results(load('realistic_noise_results.json'))
lc = results(load('largeD_coherent_results.json'))
pt = load('privacy_threshold_results.json')

# ---------- robustness ----------
figR, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11, 3.4))
d = [r['d'] for r in nl]
for key, col, mk, lab in [('logistic', '#2e7d32', 'o', 'logistic'), ('grad_boost', '#1565c0', 's', 'grad. boost'), ('mlp', '#8e24aa', '^', 'MLP')]:
    a1.plot(d, [r['honest'][key][0] for r in nl], mk + '-', color=col, label=lab)
a1.plot(d, [r['witness']['grad_boost'][0] for r in nl], 'x--', color='#c62828', label='witness (GBM)')
a1.axhline(0.5, ls=':', color='grey'); a1.set_xticks(d); a1.set_ylim(0.45, 1.03)
a1.set_xlabel('code distance $d$'); a1.set_ylabel('adversary AUC')
a1.set_title('(a) Linear and nonlinear classifiers', fontsize=9.5, weight='bold'); a1.legend(fontsize=7); a1.grid(alpha=0.3)

labs = sorted(set(r['case'] for r in rn))
xpos = np.arange(len(labs))
for off, dd, col in [(-0.18, 3, '#2e7d32'), (0.18, 5, '#1565c0')]:
    vals = [next(r for r in rn if r['case'] == L and r['d'] == dd)['AUC_GBM'] for L in labs]
    a2.bar(xpos + off, vals, width=0.34, color=col, alpha=0.8, label=f'$d={dd}$')
a2.axhline(0.5, ls=':', color='grey'); a2.set_xticks(xpos); a2.set_xticklabels([L.replace(' ', '\n') for L in labs], fontsize=6.8)
a2.set_ylim(0.4, 0.62); a2.set_ylabel('AUC on honest $U$'); a2.set_title('(b) Realistic noise', fontsize=9.5, weight='bold')
a2.legend(fontsize=7.5); a2.grid(alpha=0.3, axis='y')

dl = [r['d'] for r in lc]
a3.errorbar(dl, [r['AUC_GBM'] for r in lc], yerr=[[r['AUC_GBM'] - r['CI'][0] for r in lc], [r['CI'][1] - r['AUC_GBM'] for r in lc]],
            fmt='o-', color='#ef6c00', capsize=3)
a3.axhline(0.5, ls=':', color='grey'); a3.set_xticks(dl); a3.set_ylim(0.45, 0.6)
a3.set_xlabel('code distance $d$'); a3.set_ylabel('AUC on honest $U$')
a3.set_title('(c) Coherent noise to $d{=}11$ (twirl)', fontsize=9.5, weight='bold'); a3.grid(alpha=0.3)
figR.tight_layout(); figR.savefig(os.path.join(HERE, 'fig_robustness.png'), dpi=160, bbox_inches='tight')

# ---------- threshold ----------
figT, (b1, b2, b3) = plt.subplots(1, 3, figsize=(11, 3.4))
ps = pt['p']
b1.plot(ps, pt['auc_honest_d5'], 'o-', color='#2e7d32'); b1.axhline(0.5, ls=':', color='grey')
b1.set_xlabel('physical error rate $p$'); b1.set_ylabel('AUC on honest $U$ ($d{=}5$)')
b1.set_ylim(0.45, 0.56); b1.set_title('(a) Privacy robust in $p$', fontsize=9.5, weight='bold'); b1.grid(alpha=0.3)
for d_, col in [('5', '#2e7d32'), ('7', '#1565c0'), ('9', '#c62828')]:
    b2.semilogy(ps, pt['logical_error'][d_], 'o-', color=col, label=f'$d={d_}$')
b2.set_xlabel('physical error rate $p$'); b2.set_ylabel('memory logical error $p_L$')
b2.set_title('(b) Code threshold (curves cross)', fontsize=9.5, weight='bold'); b2.legend(fontsize=8); b2.grid(alpha=0.3, which='both')
for d_, col in [('5', '#2e7d32'), ('7', '#1565c0'), ('9', '#c62828')]:
    b3.plot(ps, [m[0] for m in pt['mu'][d_]], 'o-', color=col, label=f'$d={d_}$')
b3.axhline(1.0, ls='--', color='#c62828'); b3.set_xlabel('physical error rate $p$'); b3.set_ylabel('$\\mu=K_{rod}\\bar\\eta$')
b3.set_ylim(0.4, 1.05); b3.set_title('(c) PWTS rate $\\mu$ vs $p$', fontsize=9.5, weight='bold'); b3.legend(fontsize=8); b3.grid(alpha=0.3)
figT.tight_layout(); figT.savefig(os.path.join(HERE, 'fig_threshold.png'), dpi=160, bbox_inches='tight')
print('wrote sim/fig_robustness.png and sim/fig_threshold.png')
