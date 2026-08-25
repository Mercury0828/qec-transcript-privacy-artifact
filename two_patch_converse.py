"""
Extra experiment 4: the converse with two genuine surface-code patches. We simulate two independent distance-d rotated
surface-code memories (patch A and patch B), each a real Stim circuit decoded by minimum-weight perfect matching, and
form the joint logical parity Z-bar_A * Z-bar_B from the two decoded logical readouts. This is the quantity a
lattice-surgery merge reads out. The joint readout is wrong with probability p_join = 1 - (1-p_L)^2 - p_L^2 = 2p_L(1-p_L),
so the converse total-variation bound is TV >= 1 - 2 p_join = 1 - e^{-Theta(d)}.

Scope: this uses two genuine patches and decodes each with a real decoder. The independent-patch joint readout is an
upper bound on the merged-seam error of a true lattice surgery (the merge shares its distance-d seam protection), so the
true merge leaks at least as strongly. Both scale as e^{-Theta(d)} and drive TV -> 1.
"""
import os
import json
import numpy as np
import stim
import pymatching

SEED = 20260628
HERE = os.path.dirname(os.path.abspath(__file__))


def patch_logical_error(d, p, shots, seed):
    circ = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d,
                                  after_clifford_depolarization=p, before_measure_flip_probability=p,
                                  after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = circ.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    det, obs = circ.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    pred = m.decode_batch(det)
    fail = (pred[:, 0] != obs[:, 0])     # per-shot logical-readout error indicator
    return fail


def run(distances=(3, 5, 7, 9, 11), p=0.003, shots=200000):
    out = []
    for d in distances:
        fa = patch_logical_error(d, p, shots, SEED + d)
        fb = patch_logical_error(d, p, shots, SEED + 1000 + d)
        pjoin = float(np.mean(fa ^ fb))               # joint parity wrong iff exactly one patch fails
        rng = np.random.default_rng(SEED + d)
        boots = [float(np.mean((fa ^ fb)[rng.integers(0, len(fa), len(fa))])) for _ in range(300)]
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        out.append({'d': d, 'p': p, 'shots': shots, 'p_join': pjoin, 'p_join_CI': [lo, hi],
                    'TV_lowerbound': 1 - 2 * pjoin})
    ds = np.array([r['d'] for r in out], float); pj = np.array([r['p_join'] for r in out])
    rate = -float(np.polyfit(ds[pj > 0], np.log(pj[pj > 0]), 1)[0])
    return out, rate


if __name__ == '__main__':
    print("=== Extra-4: two-patch joint-parity converse (two genuine Stim patches, MWPM) ===")
    res, rate = run()
    for r in res:
        print(f"  d={r['d']:2d}: p_join={r['p_join']:.3e}  CI[{r['p_join_CI'][0]:.3e},{r['p_join_CI'][1]:.3e}]  "
              f"=> TV >= {r['TV_lowerbound']:.6f}")
    print(f"\n  exponential decay: p_join ~ e^(-{rate:.3f} d)  =>  TV -> 1 as e^(-Theta(d)).")
    with open(os.path.join(HERE, 'two_patch_results.json'), 'w') as f:
        json.dump({'results': res, 'decay_rate': rate, 'stim': stim.__version__, 'pymatching': pymatching.__version__}, f, indent=2)
    print("wrote sim/two_patch_results.json")
