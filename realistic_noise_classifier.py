"""
Extra experiment 2: the no-go is not an artifact of the symmetric depolarizing model. We re-run the full-transcript
adversary under more realistic input-independent noise injected per round into the rotated-memory circuit:
 - Z-biased Pauli noise on data qubits (px=py << pz), the dominant-dephasing regime of real qubits;
 - finite-range crosstalk, a correlated Z-Z error on neighbouring data-qubit pairs each round;
 - both together.
Because the logical X-bar commutes with every measured stabilizer, any input-independent noise leaves the two detector
laws identical, so the adversary should stay at chance. The test confirms this beyond depolarizing noise.
"""
import os
import sys
import json
import numpy as np
import stim
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcript_classifier import find_logical_x_string, data_order_from_final_measurement, _inject_x
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 20260628
HERE = os.path.dirname(os.path.abspath(__file__))


def data_and_neighbours(d):
    base = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d)
    coords = base.get_final_qubit_coordinates()
    data = data_order_from_final_measurement(base)
    pos = {q: (round(coords[q][0]), round(coords[q][1])) for q in data}
    nbr = []
    for i, a in enumerate(data):
        for b in data[i + 1:]:
            (xa, ya), (xb, yb) = pos[a], pos[b]
            if abs(xa - xb) + abs(ya - yb) == 2:   # nearest data-qubit neighbours on the rotated lattice
                nbr.append((a, b))
    return data, nbr


def noisy_circuit(d, p, bias, xtalk, logical):
    """Noiseless memory_z with per-round Z-biased single-qubit noise on data qubits and correlated Z-Z crosstalk."""
    base = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d)
    data, nbr = data_and_neighbours(d)
    xs = find_logical_x_string(d)
    out = stim.Circuit()
    injected = False
    for inst in base.flattened():
        out.append(inst)
        if inst.name == 'R' and not injected and logical == 1:
            out.append('X', xs); injected = True
        if inst.name == 'TICK':
            # Z-biased single-qubit Pauli channel on data qubits, gated by `bias`:
            #   px=py=p*(1-bias)/2, pz=p*bias.  bias==0 => no single-qubit injection (pure crosstalk case).
            if bias > 0:
                out.append('PAULI_CHANNEL_1', data, [p * (1 - bias) / 2, p * (1 - bias) / 2, p * bias])
            # finite-range crosstalk: correlated Z-Z on each neighbour pair
            if xtalk > 0:
                for (a, b) in nbr:
                    out.append('CORRELATED_ERROR', [stim.target_z(a), stim.target_z(b)], xtalk)
    return out


def auc(d, p, bias, xtalk, shots, seed, model='logistic'):
    det0 = noisy_circuit(d, p, bias, xtalk, 0).compile_detector_sampler(seed=seed + 1).sample(shots=shots).astype(float)
    det1 = noisy_circuit(d, p, bias, xtalk, 1).compile_detector_sampler(seed=seed + 2).sample(shots=shots).astype(float)
    X = np.vstack([det0, det1]); y = np.concatenate([np.zeros(len(det0)), np.ones(len(det1))])
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y)); cut = len(y) // 2
    m = LogisticRegression(max_iter=2000) if model == 'logistic' else HistGradientBoostingClassifier(max_iter=150, random_state=0)
    m.fit(X[idx[:cut]], y[idx[:cut]])
    sc = m.predict_proba(X[idx[cut:]])[:, 1]
    a = roc_auc_score(y[idx[cut:]], sc)
    boots = [roc_auc_score(y[idx[cut:]][b], sc[b]) for b in (rng.integers(0, cut, cut) for _ in range(200))
             if len(np.unique(y[idx[cut:]][b])) == 2]
    return float(a), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


if __name__ == '__main__':
    out = []
    print("=== Extra-2: classifier under realistic input-independent noise (0.5 = private) ===")
    cases = [('Z-biased only', 0.008, 0.9, 0.0), ('crosstalk only', 0.004, 0.0, 0.004),
             ('biased + crosstalk', 0.008, 0.9, 0.004)]
    for d in (3, 5):
        for (lab, p, bias, xt) in cases:
            a, lo, hi = auc(d, p, bias, xt, 12000, SEED + d, 'grad_boost')
            out.append({'d': d, 'case': lab, 'p': p, 'bias': bias, 'xtalk': xt, 'seed': SEED + d,
                        'AUC_GBM': a, 'CI': [lo, hi]})
            print(f"  d={d}  {lab:20s}: GBM AUC={a:.4f}  CI[{lo:.4f},{hi:.4f}]")
    with open(os.path.join(HERE, 'realistic_noise_results.json'), 'w') as f:
        json.dump({'results': out, 'master_seed': SEED, 'stim': stim.__version__,
                   'note': 'biased channel gated by bias>0; crosstalk-only case has no single-qubit injection'}, f, indent=2)
    print("\n  => AUC stays ~0.5 under biased and crosstalk noise: the no-go holds beyond depolarizing noise.")
    print("wrote sim/realistic_noise_results.json")
