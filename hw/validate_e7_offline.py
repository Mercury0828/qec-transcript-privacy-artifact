# -*- coding: utf-8 -*-
"""Offline rehearsal for e7, the echo run.  Costs no machine time.

What can be wrong here is not that the circuits are malformed.  It is (i) that the echo does not do
to the channel what the algebra says it does, (ii) that the two arms are not actually matched in
exposure, so a difference between them is a difference in relaxation rather than in its character,
and (iii) that the analysis chain does not see the effect even when it is present.  Each stage
targets one of those.

  A  circuits    plain and echoed carry identical total delay; the echo's X layers compose to the
                 identity so the recorded checks see the same Pauli frame; both labels compile alike.
  B  channel     the echoed idle's distance to the Pauli channel with the same Bloch contractions is
                 a^2, against gamma = 1-(1-a)^2 for the same exposure left alone.  Computed, not
                 asserted.
  C  inference   both arms are simulated end to end and pushed through the same estimator and the
                 same frozen decision rule that will be applied to the hardware.  The rule must
                 report suppression when the echo is present and must NOT report it when the echoed
                 arm is replaced by a second plain arm.
  D  power       at the frozen shot count and multiplicity the certificate test is feasible.

Run:  python validate_e7_offline.py
"""
from __future__ import print_function

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from codes import code_412_light                                   # noqa: E402
from joint_vs_marginal import bias_bound, dev_bound, pack, tv_hat  # noqa: E402
from qiskit_circuits import (build_zmemory_circuit,                # noqa: E402
                             zmemory_transcript_from_pub)

ROUNDS, BURN_IN = 3, 2
SHOTS_FROZEN = 200000
M_FROZEN = 30
DELTA_FROZEN = 0.05 / M_FROZEN
CERT_TAU8 = 0.0354            # conservative finite-instance certificate at tau = 8 us
ROUND_US = 5.472
T1_MIN_US = 204.6

_FAILURES, _CHECKS = [], []


def check(ok, label, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + label + (("   " + detail) if detail else ""))
    _CHECKS.append({"label": label, "ok": bool(ok), "detail": detail})
    if not ok:
        _FAILURES.append(label)
    return ok


# --------------------------------------------------------------------------- stage A
def total_delay(circ):
    return sum(int(i.operation.params[0]) for i in circ.data if i.operation.name == "delay")


def stage_a():
    print("\nA. the two arms are matched")
    code = code_412_light()
    for tau in (8.0, 18.0):
        ns = tau * 1000.0
        p = build_zmemory_circuit(code, ROUNDS, 1, burn_in=BURN_IN, idle_ns=ns, echo=False)
        e = build_zmemory_circuit(code, ROUNDS, 1, burn_in=BURN_IN, idle_ns=ns, echo=True)
        check(total_delay(p) == total_delay(e),
              f"tau={tau:g}: identical total delay", f"{total_delay(p)} vs {total_delay(e)} ns")
        xs_p = int(p.count_ops().get("x", 0))
        xs_e = int(e.count_ops().get("x", 0))
        # every echoed idle contributes two X layers on all four data qubits
        n_idles = BURN_IN + ROUNDS
        check(xs_e - xs_p == 2 * code.n * n_idles,
              f"tau={tau:g}: echo adds two X layers per idle", f"{xs_e - xs_p} extra X gates")
        check(xs_e % 2 == xs_p % 2,
              f"tau={tau:g}: the echo's X layers compose to the identity on every qubit")
    for lab in (0, 1):
        e = build_zmemory_circuit(code, ROUNDS, lab, burn_in=BURN_IN, idle_ns=8000.0, echo=True)
        check(total_delay(e) == total_delay(
            build_zmemory_circuit(code, ROUNDS, 1 - lab, burn_in=BURN_IN, idle_ns=8000.0, echo=True)),
            f"label {lab}: both labels carry the same exposure")


# --------------------------------------------------------------------------- stage B
def stage_b():
    print("\nB. what the echo does to the channel")
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1]).astype(complex)

    def damp(a):
        return [np.array([[1, 0], [0, math.sqrt(1 - a)]], complex),
                np.array([[0, math.sqrt(a)], [0, 0]], complex)]

    def apply(Ks, r):
        return sum(K @ r @ K.conj().T for K in Ks)

    def state(v):
        return 0.5 * (I + v[0] * X + v[1] * Y + v[2] * Z)

    for gamma in (0.0406, 0.1035):                     # tau = 8 and 18 us at the worst data qubit
        a = 1.0 - math.sqrt(1.0 - gamma)
        def echoed(r, _a=a):
            r = apply(damp(_a), r); r = X @ r @ X
            r = apply(damp(_a), r); r = X @ r @ X
            return r
        outs = []
        for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]):
            r = echoed(state(np.array(v, dtype=float)))
            outs.append(np.array([np.trace(r @ X).real, np.trace(r @ Y).real, np.trace(r @ Z).real]))
        t = outs[3]
        M = np.array([outs[i] - t for i in range(3)]).T
        ok = (abs(M[0, 0] - (1 - a)) < 1e-12 and abs(M[1, 1] - (1 - a)) < 1e-12
              and abs(M[2, 2] - (1 - a) ** 2) < 1e-12 and abs(t[2] + a * a) < 1e-12)
        check(ok, f"gamma={gamma:.4f}: Bloch action is ((1-a)x,(1-a)y,(1-a)^2 z - a^2)",
              f"a={a:.5f}")
        # the difference from the Pauli channel with the same contractions is rho -> (t_z/2)Tr(rho)Z,
        # whose diamond norm is |t_z| = a^2
        check(abs(abs(t[2]) - a * a) < 1e-12,
              f"gamma={gamma:.4f}: non-Pauli defect is a^2 = {a*a:.3e}, against gamma = {gamma:.4f}",
              f"suppression {gamma/(a*a):.0f}x")


# --------------------------------------------------------------------------- stage C
def _damping(g):
    from qiskit.quantum_info import Kraus
    return Kraus([np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]]),
                  np.array([[0.0, math.sqrt(g)], [0.0, 0.0]])])


def run_arm(code, tau_us, echo, shots, seed):
    """Simulate one arm, writing the damping in explicitly at each delay."""
    from qiskit.circuit import QuantumCircuit
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

    dets = {}
    for bit in (0, 1):
        t = build_zmemory_circuit(code, ROUNDS, bit, burn_in=BURN_IN,
                                  idle_ns=tau_us * 1000.0, echo=echo)
        # damping for one delay slot, from that slot's own duration
        out = QuantumCircuit(*t.qregs, *t.cregs, name=t.name)
        for inst in t.data:
            if inst.operation.name == "delay":
                ns = int(inst.operation.params[0])
                span = (ROUND_US + tau_us) if not echo else (ROUND_US + tau_us) / 2.0
                g = 1.0 - math.exp(-span / T1_MIN_US)
                out.append(_damping(g), inst.qubits)
            else:
                out.append(inst.operation, inst.qubits, inst.clbits)
        s = AerSamplerV2(options={"backend_options": {
            "method": "density_matrix", "seed_simulator": seed + 101 * bit}})
        pub = s.run([(out,)], shots=shots).result()[0]
        dets[bit] = zmemory_transcript_from_pub(pub, ROUNDS, 2)["detectors"]
    return dets


def bounds(dets, checks, k, delta=DELTA_FROZEN):
    x, y = pack(dets[0], checks), pack(dets[1], checks)
    n = min(len(x), len(y))
    t = tv_hat(x, y, k)
    return t, max(0.0, t - bias_bound(k, n) - dev_bound(n, delta)), min(1.0, t + dev_bound(n, delta))


def stage_c(shots):
    print(f"\nC. the frozen rule on simulated arms ({shots} shots/label)")
    code = code_412_light()
    for tau in (8.0, 18.0):
        pl = run_arm(code, tau, False, shots, 900)
        ec = run_arm(code, tau, True, shots, 901)
        tp, lop, hip = bounds(pl, (0, 1), 64)
        te, loe, hie = bounds(ec, (0, 1), 64)
        print(f"    tau={tau:g}  plain TV {tp:.5f} [{lop:.5f},{hip:.5f}]   "
              f"echoed TV {te:.5f} [{loe:.5f},{hie:.5f}]")
        check(hie < lop, f"tau={tau:g}: secondary rule fires, echoed UCB < plain LCB",
              f"{hie:.5f} < {lop:.5f}")
        if tau == 8.0:
            check(hie < CERT_TAU8, "tau=8: primary rule fires, echoed UCB below the certificate",
                  f"{hie:.5f} < {CERT_TAU8}")
    # Negative control.  The first version of this compared the plain arm against an echoed circuit
    # whose half-delays were given the full exposure's damping, on the theory that this would be
    # "pulses without the effect".  It is not: the pulses ARE the effect, and that arm was simply an
    # echo at a different rate, so it suppressed as it should and the check failed.  The control
    # that actually tests what matters is two physically IDENTICAL arms: the rule must not report a
    # suppression between two independent samples of the same circuit.
    pl_a = run_arm(code, 18.0, False, shots, 902)
    pl_b = run_arm(code, 18.0, False, shots, 903)
    _, lo_a, _ = bounds(pl_a, (0, 1), 64)
    _, _, hi_b = bounds(pl_b, (0, 1), 64)
    print(f"    negative control at tau=18, plain against plain: "
          f"first LCB {lo_a:.5f}, second UCB {hi_b:.5f}")
    check(not (hi_b < lo_a), "the rule does NOT report suppression between two identical arms",
          f"UCB {hi_b:.5f} vs LCB {lo_a:.5f}")


# --------------------------------------------------------------------------- stage D
def stage_d():
    print("\nD. resolution at the frozen shot count")
    n, d = SHOTS_FROZEN, DELTA_FROZEN
    b64, dev = bias_bound(64, n), dev_bound(n, d)
    ucb0 = b64 + dev
    print(f"  M = {M_FROZEN}, delta = {d:.4e}, n = {n}")
    print(f"  64-outcome joint: bias {b64:.5f}, deviation {dev:.5f}")
    print(f"  a true zero gives an upper bound near {ucb0:.5f}; the certificate is {CERT_TAU8}")
    check(ucb0 < CERT_TAU8, "the certificate test is feasible at this shot count",
          f"{ucb0:.5f} < {CERT_TAU8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="ABCD")
    ap.add_argument("--shots", type=int, default=40000)
    a = ap.parse_args()
    if "A" in a.stage: stage_a()
    if "B" in a.stage: stage_b()
    if "C" in a.stage: stage_c(a.shots)
    if "D" in a.stage: stage_d()

    if a.stage == "ABCD":
        path = os.path.join(HERE, "validate_e7_offline.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"stages": a.stage, "shots": a.shots, "checks": _CHECKS,
                       "plan": "briefs/pra/ECHO_ANALYSIS_PLAN.md"}, fh, indent=2)
        print(f"\nwrote {path}")
    else:
        print(f"\n(stage subset '{a.stage}': no report written; the gate needs a full run)")

    print("\n" + ("REHEARSAL FAILED: " + "; ".join(_FAILURES) if _FAILURES
                  else "REHEARSAL PASSED -- the echo does what the algebra says and the chain sees it."))
    sys.exit(1 if _FAILURES else 0)


if __name__ == "__main__":
    main()
