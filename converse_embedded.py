"""
Converse demonstration on the REAL noisy surface-code circuit (positive branch of the dichotomy).

A faithful intentional logical measurement is FAULT-TOLERANT: it decodes the syndrome and reads the corrected logical
value (a naive transversal parity of d noisy physical qubits is NOT reliable — its error -> 1/2 with d). The decoded
logical readout has logical error p_L(d) = e^{-Theta(d)} below threshold.

So an adversary who sees an embedded *decoded* logical-Z̄ record distinguishes |0_L>,|1_L> at
    TV(P_{rec|0_L}, P_{rec|1_L}) = |(1 - p_L) - p_L| = 1 - 2 p_L(d) = 1 - e^{-Theta(d)},
while the honest SYNDROME-only transcript gives TV ~ 0 (sim/L1_verification.py). The SAME circuit flips from private
to leaking the instant a (decoded) logical-measurement record enters the transcript — the converse of the dichotomy.

This uses the real Stim circuit + PyMatching MWPM decoder (the standard surface-code memory logical-error experiment).
🔴 sim/AI evidence, not a proof.
"""
import json
import numpy as np
import stim
import pymatching


def logical_error_rate(d, rounds, p, shots=400000):
    circ = stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = circ.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    dets, obs = circ.compile_detector_sampler().sample(shots=shots, separate_observables=True)
    pred = matching.decode_batch(dets)
    fails = int(np.sum(pred[:, 0] != obs[:, 0]))
    return fails / shots


if __name__ == '__main__':
    p = 0.003
    out = {'p': p, 'results': []}
    print("=== Converse on the real circuit: a DECODED logical-Z̄ record leaks at TV = 1 - 2 p_L(d) ===")
    print("    (contrast: honest syndrome-only transcript TV ~ 0, see sim/L1_verification.py)")
    for d in (3, 5, 7, 9):
        pL = logical_error_rate(d, rounds=d, p=p)
        tv = 1.0 - 2.0 * pL
        out['results'].append({'d': d, 'p_L': pL, 'converse_TV': tv})
        print(f"  d={d}: decoded logical error p_L = {pL:.3e}   ->  converse TV = {tv:.6f}   (1-TV = 2 p_L = {2*pL:.3e})")
    with open('sim/converse_embedded_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("wrote sim/converse_embedded_results.json")
