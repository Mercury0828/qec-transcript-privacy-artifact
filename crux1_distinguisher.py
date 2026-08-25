"""
Crux-1 de-risk: transcript-EXCLUDING-OUTPUT distinguisher for a fault-tolerant
rotated surface-code memory experiment.

Pre-registered (docs/research_line_ledger.md, frozen 2026-06-27, BEFORE this ran):
  - Adjacency (D-1): classical-input-encoded, prepared logical state |0_L> vs |1_L>.
  - State-dependent noise (D-2): logical-state-dependent amplitude-damping asymmetry,
    modelled (mean-field) as extra X-error rate Delta applied ONLY to the data qubits on a
    logical-X representative string (the qubits that prepare |1_L> sit in |1> and relax),
    layered on a standard state-INDEPENDENT circuit-level depolarizing background p.
  - Quantity: Adv = 1/2 || P_{U|0} - P_{U|1} ||_TV over U = non-output transcript
    (here: the full syndrome/detector history S; output observable Y held UNSEEN).
  - Estimators (both are LOWER BOUNDS on the true Adv, the correct direction for "leak exists"):
      (a) exact 1-D TV of the total-defect-count distribution;
      (b) optimal-classifier bound Adv >= 2*balanced_acc - 1 (logistic reg on full syndrome),
          with bootstrap CI.
  - Sweep d_c = 3,5,7. Pass = Adv>=0.05, CI excluding 0, non-decreasing in d_c.
  - T1 control: idealized regime (Delta=0) must give Adv ~ 0 (logical prep is transparent to
    stabilizers under state-INDEPENDENT Pauli noise) -> validates the estimator's null.

HONEST CAVEATS (carried to the verdict, not hidden):
  * This is an EFFECTIVE mean-field model of amplitude damping, not a coherent AD simulation
    (Stim is Clifford). Delta is the load-bearing knob; depolarizing is only the background.
  * A non-vanishing Adv establishes Crux-1's NECESSARY condition (leak exists, does not vanish
    with d_c). It does NOT by itself establish a *structure-using* theorem (Crux-3 / boundary
    B1: "is this more than 'a noise sensor sees the input'?") -- that is for the Codex attack loop.
  * Adversarial input only (worst-case adjacency on the logical-X support), per guide 9.7.
"""
import json
import numpy as np
import stim
from sklearn.linear_model import LogisticRegression

RNG = np.random.default_rng(20260627)


def data_and_logical_string(circuit):
    coords = circuit.get_final_qubit_coordinates()
    data = {q: xy for q, xy in coords.items() if int(xy[0]) % 2 == 1 and int(xy[1]) % 2 == 1}
    xmin = min(xy[0] for xy in data.values())
    string = sorted(q for q, xy in data.items() if xy[0] == xmin)  # left data column ~ logical-X rep, weight d
    return sorted(data), string


def build_circuit(d, rounds, p, inject_delta):
    """Base rotated_memory_z with state-independent circuit noise p; if inject_delta>0 add
    X_ERROR(inject_delta) on the logical-X string once per round (models |1_L> relaxation)."""
    base = stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
    if inject_delta <= 0:
        return base
    _, string = data_and_logical_string(base)
    flat = base.flattened()
    out = stim.Circuit()
    data_set = None
    for inst in flat:
        out.append(inst)
        # before_round_data_depolarization appears as DEPOLARIZE1(p) on ALL data qubits each round.
        if inst.name == 'DEPOLARIZE1':
            targs = [t.value for t in inst.targets_copy()]
            if data_set is None:
                data_set = set(t for t in targs)  # first DEPOLARIZE1 = data qubits
            if set(targs) == data_set:
                out.append('X_ERROR', string, inject_delta)
    return out


def sample_syndrome(circuit, shots):
    sampler = circuit.compile_detector_sampler()
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    return dets.astype(np.float64), obs  # obs (output) is held UNSEEN by the adversary below


def tv_defect_count(d0, d1):
    """Exact 1-D TV of the total-defect-count distribution (lower bound on full-U TV)."""
    c0 = d0.sum(axis=1).astype(int)
    c1 = d1.sum(axis=1).astype(int)
    m = max(c0.max(), c1.max()) + 1
    h0 = np.bincount(c0, minlength=m) / len(c0)
    h1 = np.bincount(c1, minlength=m) / len(c1)
    return 0.5 * np.abs(h0 - h1).sum()


def classifier_adv(d0, d1, seed=0):
    """Adv >= 2*balanced_test_acc - 1, with bootstrap CI on the test set."""
    X = np.vstack([d0, d1])
    y = np.concatenate([np.zeros(len(d0)), np.ones(len(d1))])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    cut = int(0.7 * len(y))
    Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    correct = (pred == yte).astype(np.float64)
    # balanced accuracy (classes ~equal here, but compute balanced to be safe)
    acc = 0.5 * (correct[yte == 0].mean() + correct[yte == 1].mean())
    adv = max(0.0, 2 * acc - 1)
    # bootstrap CI
    boots = []
    n = len(correct)
    for _ in range(500):
        bi = rng.integers(0, n, n)
        cc = correct[bi]; yy = yte[bi]
        if (yy == 0).any() and (yy == 1).any():
            a = 0.5 * (cc[yy == 0].mean() + cc[yy == 1].mean())
            boots.append(max(0.0, 2 * a - 1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return adv, lo, hi, acc


def run(d, p=0.003, delta=0.02, shots=200000):
    rounds = d
    # Input 0: |0_L>, no state-dependent term.  Input 1: |1_L>, AD asymmetry on logical string.
    c0 = build_circuit(d, rounds, p, inject_delta=0.0)
    c1 = build_circuit(d, rounds, p, inject_delta=delta)
    d0, _ = sample_syndrome(c0, shots)
    d1, _ = sample_syndrome(c1, shots)
    tv = tv_defect_count(d0, d1)
    adv, lo, hi, acc = classifier_adv(d0, d1, seed=d)
    # T1 idealized control: compare two independent samples of the SAME |0_L> distribution.
    d0b, _ = sample_syndrome(c0, shots)
    tv_null = tv_defect_count(d0, d0b)
    adv_null, lo_null, hi_null, _ = classifier_adv(d0, d0b, seed=100 + d)
    return {
        'd': d, 'rounds': rounds, 'p': p, 'delta': delta, 'shots': shots,
        'num_detectors': int(d0.shape[1]),
        'state_dep': {'tv_defectcount': tv, 'adv_clf': adv, 'adv_clf_ci': [lo, hi], 'bal_acc': acc},
        'idealized_null': {'tv_defectcount': tv_null, 'adv_clf': adv_null, 'adv_clf_ci': [lo_null, hi_null]},
    }


if __name__ == '__main__':
    import sys
    delta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
    results = []
    for d in (3, 5, 7):
        r = run(d, delta=delta)
        results.append(r)
        sd = r['state_dep']; nl = r['idealized_null']
        print(f"d={d} det={r['num_detectors']:4d}  STATE-DEP: Adv_clf={sd['adv_clf']:.4f} "
              f"CI[{sd['adv_clf_ci'][0]:.4f},{sd['adv_clf_ci'][1]:.4f}] TV_cnt={sd['tv_defectcount']:.4f}"
              f"  ||  IDEAL-NULL: Adv_clf={nl['adv_clf']:.4f} TV_cnt={nl['tv_defectcount']:.4f}")
    out = {'delta': delta, 'sweep': results,
           'preregistration': 'docs/research_line_ledger.md (frozen 2026-06-27)'}
    with open('sim/crux1_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote sim/crux1_results.json')
