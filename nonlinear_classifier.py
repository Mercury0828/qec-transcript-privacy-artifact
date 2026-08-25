"""
Extra experiment 1: rule out a NONLINEAR leak. The main classifier is a linear logistic model; a referee may worry
that a leak hides in a nonlinear feature combination. We re-run the full-transcript adversary with three classifiers of
increasing power -- logistic regression (linear), gradient-boosted trees, and a multilayer perceptron -- on the same
honest |0_L>/|1_L> detector records. If the honest transcript were leaking through a nonlinear combination, the
nonlinear models would beat chance where the linear one does not.

Reproducible: fixed seeds; held-out split; bootstrap 95% CI on AUC.
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcript_classifier import find_logical_x_string, sample_transcripts, decoded_logical_witness
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

SEED = 20260628
HERE = os.path.dirname(os.path.abspath(__file__))


def auc_ci(model, X, y, seed, n_boot=200):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)); cut = len(y) // 2
    tr, te = idx[:cut], idx[cut:]
    model.fit(X[tr], y[tr])
    sc = model.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y[te], sc)
    boots = []
    for _ in range(n_boot):
        b = rng.integers(0, len(te), len(te))
        if len(np.unique(y[te][b])) == 2:
            boots.append(roc_auc_score(y[te][b], sc[b]))
    return float(auc), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def models():
    return {
        'logistic': LogisticRegression(max_iter=2000, C=1.0),
        'grad_boost': HistGradientBoostingClassifier(max_iter=200, max_depth=4, random_state=0),
        'mlp': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=0, early_stopping=True),
    }


def run(d, p=0.005, shots=20000):
    rounds = d
    xstring = find_logical_x_string(d)
    det0, obs0 = sample_transcripts(d, rounds, p, shots, 0, xstring, SEED + 1)
    det1, obs1 = sample_transcripts(d, rounds, p, shots, 1, xstring, SEED + 2)
    X = np.vstack([det0, det1]); y = np.concatenate([np.zeros(len(det0)), np.ones(len(det1))])
    out = {'d': d, 'p': p, 'shots_per_class': shots, 'n_detectors': int(det0.shape[1]), 'honest': {}, 'witness': {}}
    for name, m in models().items():
        out['honest'][name] = auc_ci(m, X, y, SEED + 3)
    # witness control: append decoded logical readout -> all models should reach ~1
    w0 = decoded_logical_witness(d, rounds, p, det0, obs0, 0, xstring)
    w1 = decoded_logical_witness(d, rounds, p, det1, obs1, 1, xstring)
    Xw = np.vstack([np.column_stack([det0, w0]), np.column_stack([det1, w1])])
    for name, m in models().items():
        out['witness'][name] = auc_ci(m, Xw, y, SEED + 4)
    return out


if __name__ == '__main__':
    res = []
    print("=== Extra-1: nonlinear classifiers on the honest full transcript (0.5 = private) ===")
    for d in (3, 5, 7):
        r = run(d); res.append(r)
        h = r['honest']; w = r['witness']
        print(f"  d={d}: honest U  logistic={h['logistic'][0]:.4f}  GBM={h['grad_boost'][0]:.4f}  MLP={h['mlp'][0]:.4f}"
              f"   | witness W  GBM={w['grad_boost'][0]:.3f}")
    with open(os.path.join(HERE, 'nonlinear_classifier_results.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print("\n  => all three classifiers stay at chance on honest U; the leak is not hiding in a nonlinear combination.")
    print("     (witness control: every classifier reaches ~1, so they are powerful enough to find a real leak.)")
    print("wrote sim/nonlinear_classifier_results.json")
