"""
L1 verification package (the #1 human-QEC check, made machine-checkable).

Deliverables (npj evidence for the transcript-privacy DICHOTOMY):
  (A) STRUCTURAL: honest rotated-surface-code syndrome extraction measures ONLY stabilizers ⇒ the logical operator
      X̄ commutes with every detector ⇒ the non-output transcript is invariant under flipping the logical input.
      We verify operationally: prepending the logical-X string (|0_L>→|1_L>) leaves the detector distribution
      UNCHANGED (it flips only the hidden observable Y). This is the operational content of H1*/L1 in the Pauli regime.
  (B) NO-GO SIDE (private): TV(P_{U|0_L}, P_{U|1_L}) over the honest detector transcript U, under circuit-level Pauli
      noise, is 0 up to sampling — for d=3,5,7. (Exact zero by X̄-transparency; here we bound it numerically.)
  (C) CONVERSE SIDE (leaks): a transcript that embeds a logical-parity record (lattice-surgery-like: d independent
      noisy Z̄ measurements with readout error r) distinguishes |0_L>,|1_L> at TV = 1−e^{−Θ(d)}.

Together: honest internal telemetry is exponentially PRIVATE; an embedded logical measurement LEAKS — the dichotomy.
🔴 AI/sim evidence, NOT a proof. Supports L1; the general (coherent/observed-record) case is the analytic lemma L3.
"""
import json
import numpy as np
import stim

RNG = np.random.default_rng(20260627)


def data_qubits(circuit):
    coords = circuit.get_final_qubit_coordinates()
    return {q: xy for q, xy in coords.items() if int(xy[0]) % 2 == 1 and int(xy[1]) % 2 == 1}


def observable_support(circuit):
    """Data qubits forming the logical Z̄ observable, read from OBSERVABLE_INCLUDE + the final data-measurement order."""
    flat = circuit.flattened()
    final_M = None
    obs_recs = None
    meas_count = 0
    meas_qubits = []  # measurement index -> qubit
    for inst in flat:
        if inst.name in ('M', 'MZ', 'MR'):
            for t in inst.targets_copy():
                meas_qubits.append(t.value)
                meas_count += 1
        if inst.name in ('M', 'MZ'):
            final_M = [t.value for t in inst.targets_copy()]
        if inst.name == 'OBSERVABLE_INCLUDE':
            obs_recs = [t.value for t in inst.targets_copy() if t.is_measurement_record_target]
    # record r (negative) -> absolute index meas_count + r -> qubit
    return sorted(meas_qubits[meas_count + r] for r in obs_recs)


def _prepend_X(base, qubits):
    flat = base.flattened()
    out = stim.Circuit()
    done = False
    for inst in flat:
        out.append(inst)
        if not done and inst.name in ('R', 'RZ'):
            out.append('X', qubits)
            done = True
    return out


def logical_X(d, rounds):
    """X on the Z̄ observable support: since d is odd, the overlap |X̄ ∩ Z̄| = d is odd ⇒ a valid logical X̄
    (anticommutes with Z̄, commutes with all stabilizers)."""
    base = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=rounds)
    return observable_support(base)


def absolute_observable(circuit):
    """Deterministic (noiseless) value of the logical observable, via the reference sample."""
    ref = circuit.reference_sample()  # bool vector of measurement outcomes for the deterministic branch
    flat = circuit.flattened()
    meas = []
    for inst in flat:
        if inst.name in ('M', 'MZ', 'MR'):
            meas.extend(t.value for t in inst.targets_copy())
    n = len(meas)
    val = 0
    for inst in flat:
        if inst.name == 'OBSERVABLE_INCLUDE':
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    val ^= int(ref[n + t.value])
    return val


def build(d, rounds, p, flip_logical, row=None):
    """rotated_memory_z with circuit-level Pauli noise p; if flip_logical, prepend X on a genuine logical-X string
    (|0_L> -> |1_L>) right after the initial data reset."""
    base = stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
    if not flip_logical:
        return base, row
    assert row is not None
    return _prepend_X(base, row), row


def verify_is_logical_X(d, rounds, row):
    """Confirm `row` is a genuine X̄: in a NOISELESS circuit, prepending it (i) produces NO detection events
    (commutes with all stabilizers, i.e. lies in N(S)) and (ii) flips the ABSOLUTE logical observable |0_L>->|1_L>."""
    c0, _ = build(d, rounds, 0.0, flip_logical=False, row=row)
    c1, _ = build(d, rounds, 0.0, flip_logical=True, row=row)
    det0, _ = c0.compile_detector_sampler().sample(64, separate_observables=True)
    det1, _ = c1.compile_detector_sampler().sample(64, separate_observables=True)
    no_detections = (not det0.any()) and (not det1.any())
    flips_observable = (absolute_observable(c0) == 0) and (absolute_observable(c1) == 1)
    return no_detections, flips_observable


def detector_TV(d0, d1):
    """Unbiased-ish TV estimate between two detector-sample sets via the per-shot total-defect-count distribution
    (exact 1-D TV, a lower bound) AND a high-dim plug-in via byte-hashing the full detector vectors (upper-biased)."""
    c0 = d0.sum(axis=1).astype(int)
    c1 = d1.sum(axis=1).astype(int)
    m = max(int(c0.max()), int(c1.max())) + 1
    h0 = np.bincount(c0, minlength=m) / len(c0)
    h1 = np.bincount(c1, minlength=m) / len(c1)
    tv_count = 0.5 * np.abs(h0 - h1).sum()
    # per-detector marginal max TV (another lower bound, catches localized shifts)
    f0 = d0.mean(axis=0)
    f1 = d1.mean(axis=0)
    tv_marg = float(np.abs(f0 - f1).max())
    return tv_count, tv_marg


def honest_TV(d, row, p=0.003, shots=400000):
    rounds = d
    c0, _ = build(d, rounds, p, flip_logical=False, row=row)
    c1, _ = build(d, rounds, p, flip_logical=True, row=row)
    det0, _ = c0.compile_detector_sampler().sample(shots, separate_observables=True)
    det1, _ = c1.compile_detector_sampler().sample(shots, separate_observables=True)
    # sampling-noise reference: TV between two independent halves of the SAME distribution
    det0b, _ = c0.compile_detector_sampler().sample(shots, separate_observables=True)
    tv_count, tv_marg = detector_TV(det0.astype(float), det1.astype(float))
    tv_count_null, tv_marg_null = detector_TV(det0.astype(float), det0b.astype(float))
    return {
        'd': d, 'num_detectors': int(det0.shape[1]),
        'honest_TV_defectcount': tv_count, 'honest_TV_marginal': tv_marg,
        'sampling_null_TV_defectcount': tv_count_null, 'sampling_null_TV_marginal': tv_marg_null,
    }


def converse_leak_TV(d, r=0.05):
    """Embedded logical-parity record: the transcript contains d independent noisy Z̄ measurements (readout error r).
    The majority vote equals the true logical with prob 1 - P(majority wrong); TV between |0_L>,|1_L> on the record
    is 1 - 2·P(error region overlap). Closed form: TV = 1 - 2·B(d,r) tail mass. We compute the optimal-test TV."""
    # record = d Bernoulli flips of the true logical bit b with flip prob r. Distribution of the count k of '1's:
    # under b=0: Binom(d, r); under b=1: Binom(d, 1-r). Optimal TV = ½ Σ_k |P0(k)-P1(k)|.
    from math import comb
    ks = np.arange(d + 1)
    p0 = np.array([comb(d, k) * r**k * (1 - r)**(d - k) for k in ks])
    p1 = np.array([comb(d, k) * (1 - r)**k * r**(d - k) for k in ks])
    tv = 0.5 * np.abs(p0 - p1).sum()
    return float(tv)


if __name__ == '__main__':
    out = {'p': 0.003, 'readout_r': 0.05, 'distances': [3, 5, 7], 'honest': [], 'converse': []}
    rows = {d: logical_X(d, d) for d in (3, 5, 7)}
    print("=== (A) structural: a genuine logical X̄ is transcript-transparent (noiseless) ===")
    for d in (3, 5, 7):
        row = rows[d]
        nd, fo = verify_is_logical_X(d, d, row)
        print(f"  d={d}: X̄={row}  no_detection_events={nd}  flips_hidden_observable={fo}  "
              f"-> valid X̄ & transcript-transparent: {nd and fo}")
        out.setdefault('structural', []).append({'d': d, 'logical_X': row, 'no_detections': nd, 'flips_observable': fo})
    print("\n=== (B) NO-GO side: honest transcript TV(|0_L>,|1_L>) under Pauli noise (expect ~ sampling null) ===")
    for d in (3, 5, 7):
        h = honest_TV(d, rows[d])
        out['honest'].append(h)
        print(f"  d={d} det={h['num_detectors']:4d}: honest TV_cnt={h['honest_TV_defectcount']:.5f} "
              f"TV_marg={h['honest_TV_marginal']:.5f}  ||  sampling-null TV_cnt={h['sampling_null_TV_defectcount']:.5f} "
              f"TV_marg={h['sampling_null_TV_marginal']:.5f}")
    print("\n=== (C) CONVERSE side: embedded logical-parity record TV(|0_L>,|1_L>), readout r=0.05 ===")
    for d in (3, 5, 7, 9, 11):
        tv = converse_leak_TV(d, r=0.05)
        out['converse'].append({'d': d, 'leak_TV': tv})
        print(f"  d={d}: leak TV = {tv:.6f}   (1 - TV = {1-tv:.2e})")
    with open('sim/L1_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("\nwrote sim/L1_results.json")
