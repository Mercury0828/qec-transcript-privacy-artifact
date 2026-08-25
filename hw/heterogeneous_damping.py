# -*- coding: utf-8 -*-
"""Does a per-qubit T1 spread explain the d_Z = 2 crossing, without any extra leak mechanism?

THE PROBLEM WITH THE SINGLE-GAMMA LAW.  Every prediction in this project so far evaluates the exact transcript
law at ONE gamma, i.e. it assumes all data qubits decay at the same rate.  On ibm_cleveland they do not, and
they do not even stay put: the seven qubits the e5c [[4,1,2]] arm ran on were recorded at T1 = 234-250 us at
submission, and one calibration later the same four data qubits read 180, 278, 100 and 260 us.  A 2.8-fold
spread is not a small correction to a single-gamma curve; it is a different curve.

WHY IT WOULD PRODUCE EXACTLY THE OBSERVED CROSSING.  A leak of order gamma^2 is dominated, at small exposure,
by whichever qubit decays fastest -- the fast qubit contributes far more than its share, so the measurement
sits ABOVE a law evaluated at the median.  At large exposure that same qubit has already decayed, so it stops
contributing and the measurement falls BELOW the median-gamma law.  Up at the small end, down at the large
end: that is the crossing, and it needs no mechanism beyond amplitude damping with unequal rates.

This is a free test.  It reuses the exact law with a per-qubit gamma vector taken from the measured T1s, and
asks whether the e5c measurement lands on it.

Run:  python heterogeneous_damping.py
"""
from __future__ import print_function

import argparse
import json
import math
import os

import numpy as np

from codes import code_412_light
from damping_order import PRUNE, _apply_1q, codeword_density, pauli_operator

HERE = os.path.dirname(os.path.abspath(__file__))


def amplitude_damp_per_qubit(rho, gammas, n):
    """Amplitude damping with its OWN rate on each data qubit."""
    for q in range(n):
        g = float(gammas[q])
        s = math.sqrt(1.0 - g)
        k0 = np.array([[1.0, 0.0], [0.0, s]], dtype=complex)
        k1 = np.array([[0.0, math.sqrt(g)], [0.0, 0.0]], dtype=complex)
        a = _apply_1q(_apply_1q(rho, k0, q, n).conj().T, k0, q, n).conj().T
        b = _apply_1q(_apply_1q(rho, k1, q, n).conj().T, k1, q, n).conj().T
        rho = a + b
    return rho


def law_zchecks_heterogeneous(code, logical_bit, gammas, rounds):
    """The Z-checks-only transcript law with a per-qubit damping rate."""
    n = code.n
    eye = np.eye(1 << n, dtype=complex)
    zero = np.zeros(n, dtype=np.uint8)
    projectors = []
    for row in np.atleast_2d(code.z_stabilizers):
        S = pauli_operator(zero, row, n)
        projectors.append((0.5 * (eye + S), 0.5 * (eye - S)))

    law = {}

    def recurse(rho, weight, record, rnd):
        if weight < PRUNE:
            return
        if rnd == rounds:
            law[tuple(record)] = law.get(tuple(record), 0.0) + weight
            return
        rho = amplitude_damp_per_qubit(rho, gammas, n)
        branches = [(rho, weight, [])]
        for p_plus, p_minus in projectors:
            nxt = []
            for state, w, bits in branches:
                for proj, bit in ((p_plus, 0), (p_minus, 1)):
                    new = proj @ state @ proj
                    pr = np.trace(new).real
                    if pr > PRUNE:
                        nxt.append((new / pr, w * pr, bits + [bit]))
            branches = nxt
        for state, w, bits in branches:
            recurse(state, w, record + bits, rnd + 1)

    recurse(codeword_density(code, logical_bit), 1.0, [], 0)
    return law


def tv_heterogeneous(code, gammas, rounds):
    a = law_zchecks_heterogeneous(code, 0, gammas, rounds)
    b = law_zchecks_heterogeneous(code, 1, gammas, rounds)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def gammas_from_t1(t1_us_list, t_round_us):
    return [1.0 - math.exp(-t_round_us / t1) for t1 in t1_us_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "heterogeneous_damping.json"))
    args = ap.parse_args()

    code = code_412_light()
    t_round_base = 5.472
    rounds = 3

    # e5c: what the selector recorded at submission, and what the same qubits read one calibration later.
    scenarios = {
        "recorded at submission (spread 1.07x)": [234.0, 250.0, 241.0, 246.0],
        "measured one calibration later (spread 2.8x)": [180.0, 278.0, 100.0, 260.0],
    }
    measured = {3.0: 0.0523, 8.0: 0.0949, 18.0: 0.1664, 35.0: 0.2546, 60.0: 0.2962}
    lower = {3.0: 0.0427, 8.0: 0.0849, 18.0: 0.1564, 35.0: 0.2448, 60.0: 0.2843}

    print("Does a per-qubit T1 spread explain the e5c d_Z = 2 crossing?")
    print("[[4,1,2]] Z-checks-only, {} recorded rounds, round = {:.2f} us + tau".format(rounds, t_round_base))
    print("")
    results = {}
    for name, t1s in scenarios.items():
        med = float(np.median(t1s))
        print("  {}".format(name))
        print("     T1 = {} us   median {:.0f}".format(", ".join("%.0f" % v for v in t1s), med))
        print("     %8s %10s %12s %12s %10s" % ("tau", "measured", "law@median", "law@per-qubit", "meas/het"))
        rows = []
        for tau in sorted(measured):
            t_round = t_round_base + tau
            g_med = 1.0 - math.exp(-t_round / med)
            g_vec = gammas_from_t1(t1s, t_round)
            tv_med = tv_heterogeneous(code, [g_med] * 4, rounds)
            tv_het = tv_heterogeneous(code, g_vec, rounds)
            rows.append({"tau_us": tau, "gamma_median": g_med, "law_median": tv_med,
                         "law_heterogeneous": tv_het, "measured": measured[tau], "lower": lower[tau]})
            print("     %8.1f %10.4f %12.4f %12.4f %10.2f"
                  % (tau, measured[tau], tv_med, tv_het, measured[tau] / tv_het))
        # how well does each version explain the measurement?
        def resid(key):
            return float(sum((math.log(r["measured"]) - math.log(max(r[key], 1e-9))) ** 2 for r in rows))
        r_med, r_het = resid("law_median"), resid("law_heterogeneous")
        viol_med = [r["tau_us"] for r in rows if r["lower"] > r["law_median"]]
        viol_het = [r["tau_us"] for r in rows if r["lower"] > r["law_heterogeneous"]]
        print("     residual against the median-gamma law {:.4f};  against the per-qubit law {:.4f}"
              .format(r_med, r_het))
        print("     cells where the 95% LOWER bound exceeds the law:  median-gamma {}   per-qubit {}"
              .format(len(viol_med), len(viol_het)))
        results[name] = {"t1_us": t1s, "rows": rows, "residual_median": r_med,
                         "residual_heterogeneous": r_het,
                         "violations_median": viol_med, "violations_heterogeneous": viol_het}
        print("")

    print("READING.  A lower confidence bound sitting above the law is the one thing that cannot be explained")
    print("away as noise, so the scenario that removes those violations is the one that explains the data.")
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print("wrote {}".format(args.out))


if __name__ == "__main__":
    main()
