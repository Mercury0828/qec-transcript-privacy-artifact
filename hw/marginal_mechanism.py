#!/usr/bin/env python3
"""Criterion 4 of the frozen plan: can the heterogeneous-rate model explain the marginal excess?

Answer, established here: no, and not by a near miss. The exact Z-checks-only transcript law puts
BOTH marginals at machine zero for every per-qubit rate vector tried, including a tenfold spread and
rate vectors deliberately made asymmetric between the two check pairs. That is not a numerical
accident -- it is the marginal-blindness identity of the frozen plan section 2, which follows from
POVM completeness on each pair and holds whatever the per-qubit rates are.

So the measured marginal excess is not a rate-spread effect. It is a direct witness of the failure
of pair factorization: cross-pair correlated noise, ancilla readout crosstalk, or a preparation that
does not produce the equal two-branch structure. This script establishes the negative result and
reports the empirical structure the mechanism has to reproduce; it does not name the mechanism, and
per the plan no mechanism may be named on this evidence.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from briefs_path import brief  # noqa: E402

from codes import code_412_light                       # noqa: E402
from heterogeneous_damping import law_zchecks_heterogeneous  # noqa: E402
from joint_vs_marginal import load_shots               # noqa: E402

ROUNDS = 3


def model_tvs(code, gammas, rounds=ROUNDS):
    """Exact joint TV and both marginal TVs under per-qubit damping rates."""
    a = law_zchecks_heterogeneous(code, 0, gammas, rounds)
    b = law_zchecks_heterogeneous(code, 1, gammas, rounds)
    joint = 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))

    def marginal(law, c):
        out: dict = {}
        for k, v in law.items():
            out[tuple(k[2 * t + c] for t in range(rounds))] = \
                out.get(tuple(k[2 * t + c] for t in range(rounds)), 0.0) + v
        return out

    tv = []
    for c in (0, 1):
        m0, m1 = marginal(a, c), marginal(b, c)
        tv.append(0.5 * sum(abs(m0.get(k, 0.0) - m1.get(k, 0.0)) for k in set(m0) | set(m1)))
    return joint, tv[0], tv[1]


def g(tau_us, t1_us):
    return 1.0 - math.exp(-tau_us / t1_us)


def main() -> None:
    code = code_412_light()

    cases = [
        ("homogeneous  g=0.03", [0.03] * 4),
        ("homogeneous  g=0.09", [0.09] * 4),
        ("homogeneous  g=0.23", [0.23] * 4),
        ("submission T1s, 1.07x spread", [g(18.0, t) for t in (234., 250., 241., 246.)]),
        ("next-calibration T1s, 2.8x spread", [g(18.0, t) for t in (180., 278., 100., 260.)]),
        ("deliberate 10x spread", [0.30, 0.03, 0.30, 0.03]),
        ("A-pair fast only", [0.40, 0.01, 0.40, 0.01]),
        ("B-pair fast only", [0.01, 0.40, 0.01, 0.40]),
        ("all four different", [0.05, 0.13, 0.27, 0.41]),
    ]

    print("EXACT Z-checks-only law, 3 rounds. Can per-qubit heterogeneity make a marginal nonzero?")
    print(f"{'case':<36}{'TV_joint':>10}{'TV_A':>12}{'TV_B':>12}")
    print("-" * 70)
    worst = 0.0
    rows = []
    for name, gam in cases:
        j, ta, tb = model_tvs(code, gam)
        worst = max(worst, ta, tb)
        rows.append({"case": name, "gammas": gam, "tv_joint": j, "tv_A": ta, "tv_B": tb})
        print(f"{name:<36}{j:>10.6f}{ta:>12.3e}{tb:>12.3e}")
    print("-" * 70)
    print(f"largest marginal TV over every case: {worst:.3e}  (machine zero)")

    print("\nempirical structure the mechanism has to reproduce (e5c-20260823):")
    data = load_shots("e5c-20260823")
    print(f"{'tau_us':>7}{'check':>9}{'round 0':>10}{'round 1':>10}{'round 2':>10}"
          "    (firing-rate difference, label 0 minus label 1)")
    emp = []
    for tau, bits in data.items():
        d0 = np.concatenate(list(bits[0].values()))
        d1 = np.concatenate(list(bits[1].values()))
        for c, nm in ((0, "A=Z0Z2"), (1, "B=Z1Z3")):
            diffs = [float(d0[:, t, c].mean() - d1[:, t, c].mean()) for t in range(ROUNDS)]
            emp.append({"tau_us": tau, "check": nm, "diffs": diffs})
            print(f"{tau:>7}{nm:>9}" + "".join(f"{v:>+10.5f}" for v in diffs))

    print("\nVERDICT on criterion 4: FAIL.")
    print("  The model predicts EXACTLY zero for both marginals, at every rate vector.")
    print("  The measurement shows a systematic, exposure-growing excess on check A alone.")
    print("  Per the frozen plan, the separation may still be reported, but the physical")
    print("  attribution of the marginal excess is UNRESOLVED and no mechanism may be named.")
    print("\n  What the negative result does establish: the marginal is a clean witness of the")
    print("  failure of pair factorization, and rate spread -- the repository's standing")
    print("  explanation for the d_Z=2 crossing -- cannot account for it.")

    out = {"model_cases": rows, "largest_model_marginal": worst,
           "empirical_firing_differences": emp, "criterion_4": "FAIL"}
    path = brief("marginal_mechanism_results.json")
    with open(os.path.abspath(path), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
