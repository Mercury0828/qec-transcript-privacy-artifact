"""
Crux-2 de-risk: is the privacy-utility-resource frontier non-empty at meaningful epsilon?

Pre-registered (docs/research_line_ledger.md, frozen 2026-06-27):
  - p_priv(eps0) = dD / (e^{eps0} - 1 + dD)   [prior-paper output-DP formula, arXiv:2312.14521], dD=1 baseline.
  - p_util(delta): the physical error rate at which the surface-code logical error per round stays <= delta,
    measured from a Stim+PyMatching MWPM memory experiment (distances 3..9).
  - The window is [must keep p_eff <= p_util(delta)] for utility AND [p_eff >= p_priv(eps0)] for privacy.
  - Falsifier: window empty at eps0<=1 for all defensible workloads; OR non-empty only because q* (deliberately
    re-added noise) must be ~ p_priv, collapsing QEC's role ("why encode at all").

HONEST FRAMING: this is the scalar, output-level, depolarizing picture (== prior-paper algebra). It is a
de-risk numbers-confrontation, NOT the transcript-level theorem. If the window is empty, that emptiness is the
candidate Thesis-A no-go and must be RESTATED at the channel level (contraction coefficient) to avoid the
prior-paper rebadge (guide B1). Reported as evidence, not proof.
"""
import json
import numpy as np
import stim
import pymatching


def p_priv(eps0, dD=1.0):
    return dD / (np.exp(eps0) - 1.0 + dD)


def logical_error_per_round(d, rounds, p, shots=200000):
    circ = stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = circ.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circ.compile_detector_sampler()
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    pred = matching.decode_batch(dets)
    fails = np.sum(pred[:, 0] != obs[:, 0])
    p_fail = fails / shots
    # per-round logical error rate from p_fail over `rounds` rounds: eps_round = (1 - (1-2 p_fail)^(1/rounds))/2
    val = 1.0 - 2.0 * p_fail
    if val <= 0:
        eps_round = 0.5
    else:
        eps_round = 0.5 * (1.0 - val ** (1.0 / rounds))
    return p_fail, eps_round


def main():
    eps_list = [0.1, 0.5, 1.0]
    print("p_priv(eps0), dD=1:")
    for e in eps_list:
        print(f"  eps={e}: p_priv={p_priv(e):.4f}")

    # surface-code logical-error curve: per-round logical error vs physical p, for several distances
    p_phys = [0.001, 0.002, 0.003, 0.005, 0.008]
    distances = [3, 5, 7, 9]
    curve = {}
    print("\nper-round logical error eps_L(d, p):")
    for d in distances:
        row = {}
        for p in p_phys:
            _, epsr = logical_error_per_round(d, rounds=d, p=p, shots=100000)
            row[p] = epsr
        curve[d] = row
        print(f"  d={d}: " + "  ".join(f"p={p}:{row[p]:.2e}" for p in p_phys))

    # Frontier window analysis at the physically realistic operating point (below threshold).
    # Real surface codes target eps_L ~ 1e-3 per round; take best-case d=9, p=0.001.
    eps_L_best = curve[9][0.001]
    analysis = {
        'p_priv': {str(e): p_priv(e) for e in eps_list},
        'logical_error_curve': {str(d): {str(p): curve[d][p] for p in p_phys} for d in distances},
        'eps_L_best_d9_p0.001': eps_L_best,
    }
    # The window [p_priv(eps0), p_util(delta)]: utility wants p_eff <= p_util (small logical error),
    # privacy wants p_eff >= p_priv(eps0). For QEC to "earn its keep" we want p_eff to be the *native*
    # post-QEC effective rate, i.e. ~ eps_L, WITHOUT re-adding noise. Check if eps_L >= p_priv(eps0):
    verdict = {}
    for e in eps_list:
        pp = p_priv(e)
        native_meets_privacy = eps_L_best >= pp  # does the native post-QEC rate already give privacy?
        q_star = max(0.0, pp - eps_L_best)        # extra noise that must be re-added to reach privacy
        verdict[str(e)] = {
            'p_priv': pp,
            'native_post_qec_eps_L': eps_L_best,
            'native_meets_privacy': bool(native_meets_privacy),
            'q_star_to_readd': q_star,
            'q_star_approx_p_priv': bool(abs(q_star - pp) / pp < 0.05),
        }
    analysis['window_verdict'] = verdict
    with open('sim/crux2_results.json', 'w') as f:
        json.dump(analysis, f, indent=2)
    print("\nWindow verdict (native post-QEC eps_L vs p_priv):")
    for e, v in verdict.items():
        print(f"  eps0={e}: p_priv={v['p_priv']:.3f}  native eps_L={v['native_post_qec_eps_L']:.2e}  "
              f"native_meets_privacy={v['native_meets_privacy']}  q*_to_readd={v['q_star_to_readd']:.3f} "
              f"(~p_priv: {v['q_star_approx_p_priv']})")
    print("\nwrote sim/crux2_results.json")


if __name__ == '__main__':
    main()
