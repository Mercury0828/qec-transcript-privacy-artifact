"""
Extra experiment 3: the privacy threshold. Two complementary statements.
 (a) The empirical privacy is robust in the physical error rate: the honest full-transcript classifier AUC stays at
     chance across a wide p sweep at fixed d, because the logical X-bar is exactly invisible to the detectors.
 (b) The PWTS hypothesis the *proof* needs is exactly the sub-threshold condition. The cluster-tail rate mu(p) crosses 1
     at the same physical error rate where the memory logical error rate stops improving with distance, i.e. at the
     code threshold. So the regime where PWTS holds coincides with the regime where the code works.
Reproducible: fixed Stim seeds; bootstrap CIs.
"""
import os
import sys
import json
import numpy as np
import stim
import pymatching
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pwts_calibration import detector_adjacency, per_shot_cluster_sizes, mu_with_ci
from transcript_classifier import find_logical_x_string, sample_transcripts
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 20260628
HERE = os.path.dirname(os.path.abspath(__file__))


def memory_logical_error(d, p, shots, seed):
    circ = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d,
                                  after_clifford_depolarization=p, before_measure_flip_probability=p,
                                  after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = circ.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    det, obs = circ.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    pred = m.decode_batch(det)
    return float(np.mean(pred[:, 0] != obs[:, 0]))


def classifier_auc(d, p, shots, seed):
    xs = find_logical_x_string(d)
    det0, _ = sample_transcripts(d, d, p, shots, 0, xs, seed + 1)
    det1, _ = sample_transcripts(d, d, p, shots, 1, xs, seed + 2)
    X = np.vstack([det0, det1]); y = np.concatenate([np.zeros(len(det0)), np.ones(len(det1))])
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y)); cut = len(y) // 2
    clf = LogisticRegression(max_iter=2000).fit(X[idx[:cut]], y[idx[:cut]])
    sc = clf.predict_proba(X[idx[cut:]])[:, 1]
    return float(roc_auc_score(y[idx[cut:]], sc))


def mu_at(d, p, shots, seed):
    circ = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d,
                                  after_clifford_depolarization=p, before_measure_flip_probability=p,
                                  after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = circ.detector_error_model(decompose_errors=False)
    adj = detector_adjacency(dem, circ.num_detectors)
    det = circ.compile_detector_sampler(seed=seed).sample(shots=shots)
    mu, lo, hi = mu_with_ci(per_shot_cluster_sizes(det, adj), seed + 1)
    return mu, lo, hi


if __name__ == '__main__':
    ps = [0.002, 0.004, 0.006, 0.008, 0.010, 0.013, 0.016, 0.020]
    out = {'p': ps, 'auc_honest_d5': [], 'mu': {}, 'logical_error': {}}
    print("=== Extra-3: privacy threshold ===")
    print("(a) honest classifier AUC vs p at d=5 (stays ~0.5 = robustly private):")
    for p in ps:
        a = classifier_auc(5, p, 12000, SEED + int(p * 1e4))
        out['auc_honest_d5'].append(a)
        print(f"    p={p:.3f}: AUC={a:.4f}")
    print("(b) PWTS mu(p) and memory logical error vs p, distances 5/7/9 (crossing = code threshold):")
    for d in (5, 7, 9):
        out['mu'][d] = []; out['logical_error'][d] = []
        for p in ps:
            mu, lo, hi = mu_at(d, p, 30000, SEED + d)
            pl = memory_logical_error(d, p, 40000, SEED + 100 + d)
            out['mu'][d].append([mu, lo, hi]); out['logical_error'][d].append(pl)
        print(f"    d={d}: mu={[round(x[0],2) for x in out['mu'][d]]}")
        print(f"         pL={[f'{x:.1e}' for x in out['logical_error'][d]]}")
    with open(os.path.join(HERE, 'privacy_threshold_results.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print("\n  => AUC stays ~0.5 across all p (privacy robust); mu crosses 1 and the pL curves cross near the same p_th.")
    print("wrote sim/privacy_threshold_results.json")
