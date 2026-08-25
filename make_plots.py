"""Regenerate Phase-0 de-risk figures from the frozen result JSONs. One script per figure (guide §7)."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- Crux-1: Adv vs d_c (state-dependent vs idealized null), two Delta values ----
with open('sim/crux1_results_delta002.json') as f:
    r02 = json.load(f)
with open('sim/crux1_results_delta0005.json') as f:
    r005 = json.load(f)

def series(r, key):
    ds = [x['d'] for x in r['sweep']]
    adv = [x['state_dep']['adv_clf'] for x in r['sweep']]
    lo = [x['state_dep']['adv_clf_ci'][0] for x in r['sweep']]
    hi = [x['state_dep']['adv_clf_ci'][1] for x in r['sweep']]
    null = [x['idealized_null']['adv_clf'] for x in r['sweep']]
    return ds, adv, lo, hi, null

fig, ax = plt.subplots(figsize=(6, 4.2))
for r, lbl, col in [(r02, 'state-dep Δ=0.02', 'C0'), (r005, 'state-dep Δ=0.005', 'C1')]:
    ds, adv, lo, hi, null = series(r, 'state_dep')
    yerr = [[a - l for a, l in zip(adv, lo)], [h - a for a, h in zip(adv, hi)]]
    ax.errorbar(ds, adv, yerr=yerr, marker='o', capsize=3, label=lbl, color=col)
ds, adv, lo, hi, null = series(r02, 'idealized_null')
ax.plot(ds, null, marker='s', linestyle='--', color='grey', label='idealized null (state-indep)')
ax.axhline(0.05, color='red', linestyle=':', label='pre-registered threshold 0.05')
ax.set_xlabel('code distance $d_c$')
ax.set_ylabel('distinguishing advantage  Adv (classifier lower bound)')
ax.set_title('Crux-1: non-output transcript leak vs code distance\n(adversarial input, output Y unseen)')
ax.set_xticks([3, 5, 7])
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('sim/crux1_adv_vs_d.png', dpi=140)
print('wrote sim/crux1_adv_vs_d.png')

# ---- Crux-2: p_priv vs native logical error curve ----
with open('sim/crux2_results.json') as f:
    c2 = json.load(f)
fig2, ax2 = plt.subplots(figsize=(6, 4.2))
pp = c2['p_priv']
for e, v in pp.items():
    ax2.axhline(v, linestyle='--', alpha=0.7, label=f'$p_{{priv}}(\\epsilon={e})$={v:.3f}')
curve = c2['logical_error_curve']
ps = sorted(float(p) for p in next(iter(curve.values())).keys())
for d, row in curve.items():
    ys = [row[str(p)] if str(p) in row else row[f'{p}'] for p in ps]
    ax2.plot(ps, ys, marker='o', label=f'native $\\epsilon_L$, d={d}')
ax2.set_yscale('log')
ax2.set_xlabel('physical error rate $p$')
ax2.set_ylabel('rate')
ax2.set_title('Crux-2: privacy floor $p_{priv}$ vs native post-QEC logical error\n(window empty at ε≤1; QEC lowers ε_L AWAY from p_priv)')
ax2.legend(fontsize=7, ncol=2)
ax2.grid(alpha=0.3, which='both')
fig2.tight_layout()
fig2.savefig('sim/crux2_frontier.png', dpi=140)
print('wrote sim/crux2_frontier.png')


# ---- L1 dichotomy: honest transcript (private) vs embedded logical record (leaks) ----
import json as _json
with open('sim/L1_results.json') as f:
    L1 = _json.load(f)
fig3, ax3 = plt.subplots(figsize=(6, 4.2))
hd = [h['d'] for h in L1['honest']]
htv = [h['honest_TV_defectcount'] for h in L1['honest']]
hnull = [h['sampling_null_TV_defectcount'] for h in L1['honest']]
cd = [c['d'] for c in L1['converse']]
ctv = [c['leak_TV'] for c in L1['converse']]
ax3.plot(hd, htv, 'o-', color='C2', label='honest transcript TV (private)')
ax3.plot(hd, hnull, 's--', color='grey', label='sampling null (MC floor)')
ax3.plot(cd, ctv, '^-', color='C3', label='embedded logical record TV (leaks)')
ax3.axhline(1.0, color='C3', ls=':', alpha=0.4)
ax3.set_xlabel('code distance $d$')
ax3.set_ylabel('transcript distinguishing advantage  TV(|0_L>, |1_L>)')
ax3.set_title('Transcript-privacy DICHOTOMY (Pauli regime, output hidden)\nhonest telemetry -> 0;  embedded logical measurement -> 1 - exp(-c d)')
ax3.set_xticks([3, 5, 7, 9, 11])
ax3.legend(fontsize=8, loc='center right')
ax3.grid(alpha=0.3)
fig3.tight_layout()
fig3.savefig('sim/L1_dichotomy.png', dpi=140)
print('wrote sim/L1_dichotomy.png')
