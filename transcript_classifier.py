"""
D1 — ADVERSARIAL full-transcript classifier (the operational dichotomy).

A hostile adversary is GIVEN the entire non-output transcript U (all detector events across all rounds) and trains the
best classifier it can to decide the logical input |0_L> vs |1_L>. Privacy = the held-out AUC is at chance (0.5). We
then hand the adversary a CHARGED CALIBRATED WITNESS W (the decoded logical-Z value appended to U) and show the AUC
jumps to ~1. This is the operational, adversarial form of TV(P_{U|0},P_{U|1}) ≈ 0 (no-go) vs TV→1 (converse) — it
answers "could a leak hide in higher-order transcript correlations a defect-count TV would miss?"

Construction: rotated_memory_z prepares |0_L>; |1_L> = inject a VERIFIED logical-X string after the initial reset
(verified = in the noiseless circuit the final Z-bar observable becomes deterministically 1). The logical X-bar
commutes with every Z-stabilizer, so it is invisible to the Z-detectors — that is exactly why U is private; the
classifier puts that to an adversarial empirical test rather than assuming it.

Reproducible: fixed seeds; held-out split; bootstrap 95% CI on AUC.
🔴 illustration of the theorem's operational content, not a proof.
"""
import json
import numpy as np
import stim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 20260628


def data_order_from_final_measurement(circuit):
    """Ordered data qubits measured in the FINAL data-readout M layer of memory_z (only 'M'/'MZ', not ancilla 'MR')."""
    last_m = []
    for inst in circuit.flattened():
        if inst.name in ("M", "MZ"):
            last_m = [t.value for t in inst.targets_copy() if t.is_qubit_target]
    return last_m


def logical_z_support(circuit):
    """Data qubits in the logical Z-bar observable, parsed from OBSERVABLE_INCLUDE rec[-k] over the final M order."""
    data_order = data_order_from_final_measurement(circuit)
    n = len(data_order)
    support = []
    for inst in circuit.flattened():
        if inst.name == "OBSERVABLE_INCLUDE":
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    k = -t.value  # rec[-k] -> value is negative
                    support.append(data_order[n - k])
    return set(support)


def _detector_silent_noiseless(d, qubits):
    """True if injecting X on `qubits` fires NO detector in the noiseless circuit (commutes with all stabilizers)."""
    base = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d)
    det = _inject_x(base, qubits).compile_detector_sampler().sample(shots=32)
    return not bool(det.any())


def find_logical_x_string(d):
    """Return data-qubit indices forming a VERIFIED logical X-bar for rotated_memory_z(d):
    detector-silent (commutes with all measured stabilizers) AND odd overlap with the Z-bar support
    (anticommutes with Z-bar ⇒ genuinely flips the logical state, while staying invisible to the detectors)."""
    base = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d)
    coords = base.get_final_qubit_coordinates()
    data = set(data_order_from_final_measurement(base))
    zsup = logical_z_support(base)
    groups = {}  # candidate strings: rows then columns
    for q in data:
        x, y = coords[q]
        groups.setdefault(('row', round(y)), []).append((x, q))
        groups.setdefault(('col', round(x)), []).append((y, q))
    for key in sorted(groups):
        qs = [q for _, q in sorted(groups[key])]
        if len(set(qs) & zsup) % 2 == 1 and _detector_silent_noiseless(d, qs):
            return qs
    raise RuntimeError(f"no verified logical-X string found for d={d}")


def _inject_x(circuit, qubits):
    """Insert an X on `qubits` immediately after the FIRST reset block (initial state prep)."""
    out = stim.Circuit()
    injected = False
    for inst in circuit:
        out.append(inst)
        if not injected and inst.name in ("R", "RZ", "QUBIT_COORDS"):
            # inject after the first reset layer
            if inst.name in ("R", "RZ"):
                out.append("X", qubits)
                injected = True
    if not injected:
        out.append("X", qubits)
    return out


def sample_transcripts(d, rounds, p, shots, logical, xstring, seed):
    circ = stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
    if logical == 1:
        circ = _inject_x(circ, xstring)
    sampler = circ.compile_detector_sampler(seed=seed)
    # obs = observable FLIP relative to this circuit's deterministic reference = the per-shot logical-error indicator
    det, obs = sampler.sample(shots=shots, separate_observables=True)
    return det.astype(np.float64), obs[:, 0].astype(np.uint8)


def decoded_logical_witness(d, rounds, p, det, obs_flip, logical, xstring):
    """A charged calibrated witness: a DECODED absolute logical-Z readout (what a leaked logical/lattice-surgery record
    would expose). Absolute value = logical_input XOR residual, residual = obs_flip XOR decoder_pred (=1 w.p. p_L).
    So W = logical XOR (obs_flip XOR pred) — depends on the logical input ⇒ distinguishes, with decoder error p_L."""
    import pymatching
    circ = stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
    if logical == 1:
        circ = _inject_x(circ, xstring)
    dem = circ.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    pred = matcher.decode_batch(det.astype(np.uint8))[:, 0].astype(np.uint8)
    residual = obs_flip ^ pred                  # 1 exactly when the decoder fails (rate p_L)
    return (logical ^ residual).astype(np.float64)


def auc_with_ci(X, y, seed, n_boot=400):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    cut = n // 2
    tr, te = idx[:cut], idx[cut:]
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X[tr], y[tr])
    score = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y[te], score)
    # bootstrap CI on the held-out AUC
    boots = []
    yte = y[te]
    for _ in range(n_boot):
        b = rng.integers(0, len(te), len(te))
        if len(np.unique(yte[b])) < 2:
            continue
        boots.append(roc_auc_score(yte[b], score[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


def run(d, p=0.005, shots=20000):
    rounds = d
    xstring = find_logical_x_string(d)
    det0, obs0 = sample_transcripts(d, rounds, p, shots, 0, xstring, SEED + 1)
    det1, obs1 = sample_transcripts(d, rounds, p, shots, 1, xstring, SEED + 2)
    X = np.vstack([det0, det1])
    y = np.concatenate([np.zeros(len(det0)), np.ones(len(det1))])
    auc_u, lo_u, hi_u = auc_with_ci(X, y, SEED + 3)
    # witness: append the decoded absolute logical readout (charged calibrated witness)
    w0 = decoded_logical_witness(d, rounds, p, det0, obs0, 0, xstring)
    w1 = decoded_logical_witness(d, rounds, p, det1, obs1, 1, xstring)
    Xw = np.vstack([np.column_stack([det0, w0]), np.column_stack([det1, w1])])
    auc_w, lo_w, hi_w = auc_with_ci(Xw, y, SEED + 4)
    return {
        'd': d, 'p': p, 'rounds': rounds, 'shots_per_class': shots,
        'n_detectors': int(det0.shape[1]),
        'AUC_honest_U': auc_u, 'AUC_honest_U_CI': [lo_u, hi_u],
        'AUC_with_witness_W': auc_w, 'AUC_with_witness_W_CI': [lo_w, hi_w],
        'logical_X_string_len': len(xstring),
    }


if __name__ == '__main__':
    out = []
    print("=== D1: adversarial full-transcript classifier (AUC; 0.5 = private, 1.0 = leaks) ===")
    for d in (3, 5, 7):
        r = run(d)
        out.append(r)
        print(f"  d={d}: detectors={r['n_detectors']:4d}  "
              f"AUC(honest U)={r['AUC_honest_U']:.4f} CI[{r['AUC_honest_U_CI'][0]:.4f},{r['AUC_honest_U_CI'][1]:.4f}]  "
              f"AUC(U+witness W)={r['AUC_with_witness_W']:.4f} CI[{r['AUC_with_witness_W_CI'][0]:.4f},{r['AUC_with_witness_W_CI'][1]:.4f}]")
    with open('sim/transcript_classifier_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("\n  => honest U: AUC ~ 0.5 (adversary cannot beat chance) = PRIVATE.")
    print("     U + charged calibrated witness W: AUC -> 1 = LEAKS. The operational dichotomy.")
    print("wrote sim/transcript_classifier_results.json")
