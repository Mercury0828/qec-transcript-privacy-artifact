#!/usr/bin/env python3
"""Can any static local preparation difference reproduce the measured A-marginal at every exposure?

Under pair-local recording the A-record law is a linear image of the A-pair input:

    TV_A(tau) = (1/2) || M_A^(tau) ( rho~_{0,A} - rho~_{1,A} ) ||_1 ,

with M_A^(tau) the A-pair recording map at exposure tau. A preparation-origin account of the
measured marginal says the difference Delta = rho~_{0,A} - rho~_{1,A} is a property of the
preparation, so it is ONE fixed operator shared by all five exposures and every bit of the exposure
dependence has to come from M_A^(tau). That is falsifiable without any QPU time, because
M_A^(tau) is computable exactly.

Two facts make the question finite. The recorded observable is the Z_0 Z_2 parity, and both the
damping and the parity projectors preserve the computational-basis diagonal, so record
probabilities depend on the diagonal of Delta alone; coherences are invisible here and cost no free
parameters. And Delta is traceless. So Delta lives in a three-dimensional space, subject to the one
physical constraint (1/2)||Delta||_1 <= 1 that holds for any two states.

The test is then an exact linear program, not a search. Since ||v||_1 = max_s s.v over sign
vectors s, the quantity to bound,

    max (1/2)||M^(60) Delta||_1  subject to  (1/2)||Delta||_1 <= 1
                                 and  (1/2)||M^(tau) Delta||_1 <= UCB(tau) for tau < 60,

is the largest of 256 linear programs over a polytope with 4 + 4*256 facets. If that maximum falls
below the measured lower bound at tau = 60, then no static difference between the two local inputs
reproduces the measurement, in any direction and at any strength. The bounds used are the same
Bonferroni-corrected intervals the paper reports, so the conclusion carries the paper's confidence
level, and the recording model enters only through M, whose sensitivity is swept at the end.

Run:  python prep_static_test.py
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from briefs_path import briefs_dir  # noqa: E402

from codes import code_412_light                            # noqa: E402
from damping_order import PRUNE, pauli_operator             # noqa: E402
from heterogeneous_damping import (                         # noqa: E402
    amplitude_damp_per_qubit, law_zchecks_heterogeneous)

ROUNDS = 3
BRIEFS = briefs_dir()
T1_US = (234.0, 250.0, 241.0, 246.0)   # calibrated data-qubit T1 on the pinned line
ROUND_US = 5.472                       # fixed cost of a recorded round beyond the idle,
                                       # from the backend's own instruction durations:
                                       # 2*t_2q + t_meas + t_reset = 2*68 + 2652 + 2684 ns
TAG = "e5c-20260823"
TARGET = 60                            # the exposure whose measured lower bound must be reached

_BASIS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], float)
_S4 = np.array(list(itertools.product([1, -1], repeat=4)), float)
_S8 = np.array(list(itertools.product([1, -1], repeat=2 ** ROUNDS)), float)


# --------------------------------------------------------------- the recording map
def pair_record_law(rho0, g_a, g_b, rounds=ROUNDS):
    """Exact law of the Z_0 Z_2 parity history from a given A-pair input."""
    eye = np.eye(4, dtype=complex)
    zz = np.kron(np.diag([1.0, -1.0]), np.diag([1.0, -1.0])).astype(complex)
    p_plus, p_minus = 0.5 * (eye + zz), 0.5 * (eye - zz)
    law: dict[tuple, float] = {}

    def rec(rho, w, record, r):
        if w < PRUNE:
            return
        if r == rounds:
            law[tuple(record)] = law.get(tuple(record), 0.0) + w
            return
        rho = amplitude_damp_per_qubit(rho, (g_a, g_b), 2)
        for proj, bit in ((p_plus, 0), (p_minus, 1)):
            new = proj @ rho @ proj
            p = float(np.trace(new).real)
            if p > PRUNE:
                rec(new / p, w * p, record + [bit], r + 1)

    rec(rho0, 1.0, [], 0)
    return law


def recording_matrix(g_a, g_b, rounds=ROUNDS) -> np.ndarray:
    """Columns are the record laws of the four diagonal A-pair basis states, in order 00,01,10,11."""
    keys = [tuple((i >> t) & 1 for t in range(rounds)) for i in range(2 ** rounds)]
    m = np.zeros((len(keys), 4))
    for j in range(4):
        rho = np.zeros((4, 4), dtype=complex)
        rho[j, j] = 1.0
        for k, v in pair_record_law(rho, g_a, g_b, rounds).items():
            m[keys.index(k), j] = v
    return m


def readout_kernel(p: float) -> np.ndarray:
    """Independent assignment error p on each of the recorded bits."""
    n = 2 ** ROUNDS
    k = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            d = bin(a ^ b).count("1")
            k[b, a] = (p ** d) * ((1.0 - p) ** (ROUNDS - d))
    return k


def maps(taus, t1_a, t1_b, readout=0.0, round_us=ROUND_US) -> dict:
    out = {}
    for tau in taus:
        t = round_us + tau
        m = recording_matrix(1.0 - math.exp(-t / t1_a), 1.0 - math.exp(-t / t1_b))
        out[tau] = (readout_kernel(readout) @ m) if readout > 0 else m
    return out


def crosscheck(gammas, m) -> float:
    """The label-0 A-marginal of the exact four-qubit law must equal the mean of columns 00 and 11."""
    full = law_zchecks_heterogeneous(code_412_light(), 0, gammas, ROUNDS)
    keys = [tuple((i >> t) & 1 for t in range(ROUNDS)) for i in range(2 ** ROUNDS)]
    obs = np.zeros(len(keys))
    for recd, w in full.items():
        obs[keys.index(tuple(recd[2 * t] for t in range(ROUNDS)))] += w
    return float(np.max(np.abs(obs - 0.5 * (m[:, 0] + m[:, 3]))))


# --------------------------------------------------------------------- the exact bound
def max_target(m: dict, caps: dict) -> tuple[float, np.ndarray | None]:
    """Largest TV_A(TARGET) a static Delta can produce while respecting every cap."""
    rows_a = [_S4 @ _BASIS]
    rhs = [np.full(len(_S4), 2.0)]
    for tau, cap in caps.items():
        rows_a.append(_S8 @ m[tau] @ _BASIS)
        rhs.append(np.full(len(_S8), 2.0 * cap))
    a_ub, b_ub = np.vstack(rows_a), np.concatenate(rhs)
    best, arg = 0.0, None
    for row in _S8 @ m[TARGET] @ _BASIS:
        res = linprog(-row / 2.0, A_ub=a_ub, b_ub=b_ub,
                      bounds=[(None, None)] * 3, method="highs")
        if res.status == 0 and -res.fun > best:
            best, arg = float(-res.fun), _BASIS @ res.x
    return best, arg


def main() -> None:
    with open(os.path.join(BRIEFS, "joint_vs_marginal_results.json"), encoding="utf-8") as fh:
        rows = json.load(fh)["acquisitions"][TAG]
    by_tau = {r["tau_us"]: r for r in rows}
    taus = [r["tau_us"] for r in rows]
    caps = {t: by_tau[t]["hi_A"] for t in taus if t != TARGET}
    target_lcb = by_tau[TARGET]["lo_A"]

    m = maps(taus, T1_US[0], T1_US[2])
    worst = max(crosscheck([1.0 - math.exp(-(ROUND_US + t) / t1) for t1 in T1_US], m[t])
                for t in taus)
    print(f"recording map cross-check against the exact four-qubit law: max error {worst:.1e}\n")

    print(f"{'tau (us)':>9}{'TV_A':>10}{'LCB':>9}{'UCB':>9}")
    print("-" * 37)
    for t in taus:
        r = by_tau[t]
        print(f"{t:>9}{r['tv_A']:>10.5f}{r['lo_A']:>9.4f}{r['hi_A']:>9.4f}")

    best, arg = max_target(m, caps)
    excluded = best < target_lcb
    print(f"\n  largest TV_A({TARGET}) a static local difference can produce : {best:.5f}")
    print(f"  measured lower bound at tau = {TARGET} us                     : {target_lcb:.5f}")
    print(f"  the maximiser has (1/2)||Delta||_1 = {0.5 * np.abs(arg).sum():.4f}, "
          f"diagonal {np.round(arg, 4)}")
    solo, arg_solo = max_target(m, {3: by_tau[3]["hi_A"]})
    print(f"  against the tau = 3 upper bound alone the maximum is {solo:.5f}, "
          f"at (1/2)||Delta||_1 = {0.5 * np.abs(arg_solo).sum():.4f}")
    if excluded:
        print(f"\n  No static difference between the two local inputs reproduces the measured")
        print(f"  exposure dependence, in any direction and at any strength; the largest one")
        print(f"  available falls short of the measured lower bound by a factor "
              f"{target_lcb / best:.3f}.")
    else:
        print("\n  A static local input difference remains consistent with the measurement.")

    # How much recording-model error the conclusion tolerates. Only T1 matters at the percent
    # level; assignment error and the round duration move the bound far less.
    print("\n  sensitivity of the conclusion to the recording model")
    print(f"  {'case':<34}{'max':>10}{'verdict':>12}")
    sweep = [("assignment error 1%", dict(readout=0.01)),
             ("assignment error 5%", dict(readout=0.05)),
             ("round 15 us instead of 23.5", dict(round_us=15.0)),
             ("round 30 us instead of 23.5", dict(round_us=30.0)),
             ("both T1 = 180 us", dict(t1_a=180.0, t1_b=180.0)),
             ("both T1 = 300 us", dict(t1_a=300.0, t1_b=300.0)),
             ("both T1 = 400 us", dict(t1_a=400.0, t1_b=400.0))]
    for name, kw in sweep:
        args = {"t1_a": T1_US[0], "t1_b": T1_US[2]}
        args.update(kw)
        v, _ = max_target(maps(taus, **args), caps)
        print(f"  {name:<34}{v:>10.5f}{('excluded' if v < target_lcb else 'not excluded'):>12}")

    lo_t1, hi_t1 = 250.0, 500.0
    for _ in range(11):
        mid = 0.5 * (lo_t1 + hi_t1)
        v, _ = max_target(maps(taus, mid, mid), caps)
        if v < target_lcb:
            lo_t1 = mid
        else:
            hi_t1 = mid
    print(f"\n  the conclusion holds for recorded-pair T1 up to {lo_t1:.0f} us, a factor "
          f"{lo_t1 / (0.5 * (T1_US[0] + T1_US[2])):.2f} above calibration")

    out = {"tag": TAG, "target_tau_us": TARGET, "target_lcb": target_lcb,
           "max_static": best, "excluded": bool(excluded),
           "maximiser_diagonal": [float(x) for x in arg],
           "shortfall_factor": target_lcb / best if best > 0 else None,
           "t1_breaking_us": lo_t1, "crosscheck_max_error": worst}
    path = os.path.join(BRIEFS, "prep_static_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
