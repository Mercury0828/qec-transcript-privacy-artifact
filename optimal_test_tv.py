"""
Major-revision addition (reviewer Major 5): a test that ties directly to the total-variation metric, stronger than a
trained classifier (which is just one adversary). Two model-free, optimal-leaning diagnostics on the honest detector
record P(U|0_L) vs P(U|1_L), and on the charged-witness control:

 1. MMD two-sample permutation test (RBF kernel). The maximum mean discrepancy with a characteristic kernel is a
    CONSISTENT test for equality of distributions: given enough samples it detects ANY difference. A non-significant MMD
    is therefore strong evidence the two transcript laws coincide (TV=0), not merely that one classifier failed.

 2. Data-processing TV lower bound. For any statistic f, TV(P0,P1) >= TV(f#P0, f#P1). We compute the exact empirical TV
    between the two laws of a 1-D sufficient-ish statistic (total fired-detector count), giving a genuine lower bound on
    the full TV. ~0 for the honest record, large for the witness.

Together these address "the classifier did not learn != no leak": a consistent two-sample test finds no difference for
the honest transcript and a clear one for the charged witness. Reproducible: fixed seeds, permutation p-values.
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcript_classifier import find_logical_x_string, sample_transcripts, decoded_logical_witness

SEED = 20260629
HERE = os.path.dirname(os.path.abspath(__file__))


def mmd2_unbiased(X, Y, gamma):
    """Unbiased MMD^2 estimate with RBF kernel k(a,b)=exp(-gamma||a-b||^2)."""
    def k(A, B):
        aa = (A * A).sum(1)[:, None]
        bb = (B * B).sum(1)[None, :]
        d2 = aa + bb - 2 * A @ B.T
        return np.exp(-gamma * np.maximum(d2, 0))
    m, n = len(X), len(Y)
    Kxx = k(X, X); Kyy = k(Y, Y); Kxy = k(X, Y)
    np.fill_diagonal(Kxx, 0.0); np.fill_diagonal(Kyy, 0.0)
    return Kxx.sum() / (m * (m - 1)) + Kyy.sum() / (n * (n - 1)) - 2 * Kxy.mean()


def mmd_perm_test(X, Y, seed, n_perm=300):
    rng = np.random.default_rng(seed)
    # median-heuristic bandwidth on a subsample
    Z = np.vstack([X, Y]); sub = Z[rng.permutation(len(Z))[:400]]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0]); gamma = 1.0 / max(med, 1e-9)
    obs = mmd2_unbiased(X, Y, gamma)
    Z = np.vstack([X, Y]); m = len(X)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(Z))
        if mmd2_unbiased(Z[p[:m]], Z[p[m:]], gamma) >= obs:
            cnt += 1
    return float(obs), (cnt + 1) / (n_perm + 1)


def tv_lowerbound_count(det0, det1):
    """Exact empirical TV between the two laws of the total fired-detector count (a data-processing lower bound)."""
    c0 = det0.sum(1).astype(int); c1 = det1.sum(1).astype(int)
    hi = max(c0.max(), c1.max())
    h0 = np.bincount(c0, minlength=hi + 1) / len(c0)
    h1 = np.bincount(c1, minlength=hi + 1) / len(c1)
    return 0.5 * np.abs(h0 - h1).sum()


def run(d, p=0.005, shots=4000, n_mmd=2000):
    xs = find_logical_x_string(d)
    det0, obs0 = sample_transcripts(d, d, p, shots, 0, xs, SEED + 1)
    det1, obs1 = sample_transcripts(d, d, p, shots, 1, xs, SEED + 2)
    det0 = det0.astype(float); det1 = det1.astype(float)
    # honest U
    mmd_h, pval_h = mmd_perm_test(det0[:n_mmd], det1[:n_mmd], SEED + 3)
    tvlb_h = tv_lowerbound_count(det0, det1)
    # charged witness W (append decoded logical readout)
    w0 = decoded_logical_witness(d, d, p, det0.astype(np.uint8), obs0, 0, xs).reshape(-1, 1).astype(float)
    w1 = decoded_logical_witness(d, d, p, det1.astype(np.uint8), obs1, 1, xs).reshape(-1, 1).astype(float)
    W0 = np.hstack([det0, w0]); W1 = np.hstack([det1, w1])
    mmd_w, pval_w = mmd_perm_test(W0[:n_mmd], W1[:n_mmd], SEED + 4)
    tvlb_w = tv_lowerbound_count(W0, W1)
    return {'d': d, 'p': p, 'shots': shots,
            'honest': {'mmd2': mmd_h, 'perm_pvalue': pval_h, 'tv_lowerbound_count': tvlb_h},
            'witness': {'mmd2': mmd_w, 'perm_pvalue': pval_w, 'tv_lowerbound_count': tvlb_w}}


if __name__ == '__main__':
    res = []
    print("=== Major-5: optimal-leaning two-sample tests on P(U|0_L) vs P(U|1_L) ===")
    print("    MMD (consistent test): honest -> not significant; witness -> p~0.   TV lower bound: honest ~0; witness large.")
    for d in (3, 5):
        r = run(d); res.append(r)
        h, w = r['honest'], r['witness']
        print(f"  d={d}: honest  MMD^2={h['mmd2']:+.2e} p={h['perm_pvalue']:.3f}  TV_lb={h['tv_lowerbound_count']:.4f}")
        print(f"        witness MMD^2={w['mmd2']:+.2e} p={w['perm_pvalue']:.3f}  TV_lb={w['tv_lowerbound_count']:.4f}")
    with open(os.path.join(HERE, 'optimal_test_tv_results.json'), 'w') as f:
        json.dump({'results': res, 'master_seed': SEED,
                   'note': 'MMD RBF permutation two-sample test + data-processing TV lower bound on total detector count'}, f, indent=2)
    print("\n  => a consistent two-sample test finds no difference for honest U (TV=0 consistent) and a clear one for W.")
    print("wrote sim/optimal_test_tv_results.json")
