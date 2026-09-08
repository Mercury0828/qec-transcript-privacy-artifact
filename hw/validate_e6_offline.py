# -*- coding: utf-8 -*-
"""Offline rehearsal for e6, the label-gate-support control.  Costs no machine time.

The project rule is that the whole analysis chain is rehearsed before any QPU submission, and that
checking the circuits are valid is not enough.  The thing that can be wrong here is not the
circuits; it is the INFERENCE.  So stage C builds two synthetic worlds in which the answer is known
by construction and runs each through the same estimator and the same frozen decision rule that
will be applied to the hardware, and demands that the rule return the right world.

  A  algebra          X_1X_3 really is a logical X, it equals Xbar*S_X, and both representatives
                      send the prepared mixture to the same state.
  B  circuits         both label gates give the same transpiled two-qubit gate count and depth on
                      the pinned line, so the comparison is not confounded by circuit cost.
  C  inference        world P (damping BEFORE the gate) must be classified "preparation"; world H
                      (a pair-crossing coupling DURING the recorded rounds, on a perfect pre-gate
                      state) must be classified "hardware".  Both are run through the real
                      estimator.
  D  power            at the frozen shot count and multiplicity, the intervals separate the two
                      hypotheses.

Run:  python validate_e6_offline.py
      python validate_e6_offline.py --stage C --shots 60000
"""
from __future__ import print_function

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from codes import code_412_light                                   # noqa: E402
from damping_order import pauli_operator                           # noqa: E402
from joint_vs_marginal import (bias_bound, dev_bound, ever_fired,  # noqa: E402
                               pack, tv_hat)
from qiskit_circuits import (build_zmemory_circuit,                # noqa: E402
                             zmemory_transcript_from_pub)

XA = [0, 2]          # Xbar        = X_0 X_2, supported on the A pair
XB = [1, 3]          # Xbar * S_X  = X_1 X_3, supported on the B pair
ROUNDS = 3
BURN_IN = 2
SHOTS_FROZEN = 100000
M_FROZEN = 30
DELTA_FROZEN = 0.05 / M_FROZEN

_FAILURES = []
_CHECKS = []


def check(ok, label, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + label + (("   " + detail) if detail else ""))
    _CHECKS.append({"label": label, "ok": bool(ok), "detail": detail})
    if not ok:
        _FAILURES.append(label)
    return ok


# --------------------------------------------------------------------------- stage A
def stage_a():
    print("\nA. algebra of the two logical-X representatives")
    code = code_412_light()
    n = code.n
    zero = np.zeros(n, dtype=np.uint8)

    def op(x):
        v = np.zeros(n, dtype=np.uint8)
        v[list(x)] = 1
        return pauli_operator(v, zero, n)

    xa, xb = op(XA), op(XB)
    sx = op([0, 1, 2, 3])
    zbar = pauli_operator(zero, code.z_logical, n)

    check(np.allclose(xa @ sx, xb) or np.allclose(xa @ sx, -xb),
          "X_1X_3 = Xbar * S_X up to phase")
    check(np.array_equal(np.flatnonzero(code.x_logical()).tolist(), XA),
          "the code's own x_logical() is X_0X_2", f"{np.flatnonzero(code.x_logical()).tolist()}")
    for name, row in zip(("A = Z0Z2", "B = Z1Z3"), np.atleast_2d(code.z_stabilizers)):
        s = pauli_operator(zero, row, n)
        check(np.allclose(xb @ s, s @ xb), f"X_1X_3 commutes with {name}")
    check(np.allclose(xb @ sx, sx @ xb), "X_1X_3 commutes with S_X")
    check(np.allclose(xb @ zbar, -zbar @ xb), "X_1X_3 anticommutes with Zbar")

    ket = lambda b: np.eye(1 << n)[int(b, 2)]                                        # noqa: E731
    r0 = 0.5 * (np.outer(ket("0000"), ket("0000")) + np.outer(ket("1111"), ket("1111")))
    check(np.allclose(xa @ r0 @ xa, xb @ r0 @ xb),
          "both representatives send the prepared mixture to the SAME state")

    # And on a damped state they do not: that is what makes the control informative.
    from heterogeneous_damping import amplitude_damp_per_qubit
    sig = amplitude_damp_per_qubit(r0.astype(complex), [0.1] * n, n)
    check(not np.allclose(xa @ sig @ xa, xb @ sig @ xb),
          "on a damped state the two representatives differ")


# --------------------------------------------------------------------------- stage B
def stage_b():
    print("\nB. the two circuits cost the same")
    code = code_412_light()
    counts = {}
    for name, sup in (("X_0X_2", XA), ("X_1X_3", XB)):
        c = build_zmemory_circuit(code, ROUNDS, 1, burn_in=BURN_IN, idle_ns=60000, x_support=sup)
        ops = c.count_ops()
        counts[name] = (int(ops.get("cx", 0)), int(ops.get("x", 0)), c.depth())
        xs = sorted(q._index for inst in c.data if inst.operation.name == "x"
                    for q in inst.qubits)
        check(xs == sorted(sup), f"{name}: the label gate lands on data qubits {sup}", f"got {xs}")
    a, b = counts["X_0X_2"], counts["X_1X_3"]
    check(a[0] == b[0], "identical two-qubit gate count", f"{a[0]} vs {b[0]}")
    check(a[1] == b[1], "identical single-qubit X count", f"{a[1]} vs {b[1]}")
    check(a[2] == b[2], "identical circuit depth", f"{a[2]} vs {b[2]}")

    c0 = build_zmemory_circuit(code, ROUNDS, 0, burn_in=BURN_IN, idle_ns=60000, x_support=XB)
    check(int(c0.count_ops().get("x", 0)) == 0, "label 0 carries no logical X for either gate")


# --------------------------------------------------------------------------- stage C
def _label_gate_boundary(circ):
    """Index in circ.data just after the burn-in finishes, i.e. where the label gate goes."""
    burn_clbits = set()
    for creg in circ.cregs:
        if creg.name.startswith("burn"):
            burn_clbits.update(circ.find_bit(b).index for b in creg)
    last = -1
    for i, inst in enumerate(circ.data):
        if inst.clbits and any(circ.find_bit(b).index in burn_clbits for b in inst.clbits):
            last = i
    if last < 0:
        raise SystemExit("could not locate the burn-in measurements")
    j = last + 1
    while j < len(circ.data) and circ.data[j].operation.name == "barrier":
        j += 1
    return j


def _damping(gamma):
    from qiskit.quantum_info import Kraus
    return Kraus([np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]]),
                  np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]])])


def _controlled_damping(gamma):
    """Damping on the target at rate gamma, but only when the control data qubit is excited.

    This is the pair-crossing defect used to build world H, and it has to be one that a marginal
    can actually see.  A plain CX from a B data qubit into the A ancilla does NOT work: the A
    ancilla would read q0 ^ q2 ^ q1, whose law is uniform on both prepared mixtures, so the
    marginal stays blind and the world would be indistinguishable from the null.  What breaks
    blindness is a mechanism sensitive to the A-B CORRELATION, which the two labels differ in:
    varrho_0 has the pairs correlated and varrho_1 has them anti-correlated.  Conditioning the
    damping of an A data qubit on a B data qubit does exactly that.

    Qubit order follows Qiskit's convention that the first listed qubit is the least significant,
    so the control sits in the second kron factor.
    """
    from qiskit.quantum_info import Kraus
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]])
    k1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]])
    p0 = np.diag([1.0, 0.0])
    p1 = np.diag([0.0, 1.0])
    eye = np.eye(2)
    return Kraus([np.kron(eye, p0) + np.kron(k0, p1), np.kron(k1, p1)])


def build_world(code, bit, x_support, gamma, prep_eta=0.0, crosstalk=0.0):
    """The real circuit, with the exposure written in explicitly and one of two defects added.

    prep_eta  independent damping on the data qubits BEFORE the label gate -> world P.
    crosstalk damping of A-pair data qubit 0 conditioned on B-pair data qubit 1, inside every
              recorded round -> world H, a recording-stage mechanism that crosses the pair
              division and is blind to which logical representative was applied, because in the
              ideal description both representatives leave the same state entering those rounds.
    """
    from qiskit.circuit import QuantumCircuit

    template = build_zmemory_circuit(code, ROUNDS, bit, burn_in=BURN_IN, idle_ns=1.0,
                                     x_support=x_support)
    insert_at = _label_gate_boundary(template)
    chan = _damping(gamma)
    prep = _damping(prep_eta) if prep_eta > 0 else None
    cross = _controlled_damping(crosstalk) if crosstalk > 0 else None

    out = QuantumCircuit(*template.qregs, *template.cregs, name=template.name)
    for i, inst in enumerate(template.data):
        if i == insert_at and prep is not None:
            for q in range(code.n):
                out.append(prep, [out.qubits[q]])
        if inst.operation.name == "delay":
            out.append(chan, inst.qubits)              # the delay marks the exposure
            if cross is not None and inst.qubits[0] == out.qubits[0]:
                # first listed qubit is the least significant, which is the control slot above,
                # so this damps A-pair qubit 0 conditioned on B-pair qubit 1.
                out.append(cross, [out.qubits[1], out.qubits[0]])
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def run_cell(code, x_support, gamma, shots, seed, prep_eta=0.0, crosstalk=0.0):
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    dets = {}
    for bit in (0, 1):
        circ = build_world(code, bit, x_support, gamma, prep_eta, crosstalk)
        sampler = AerSamplerV2(options={"backend_options": {
            "method": "density_matrix", "seed_simulator": seed + 101 * bit}})
        pub = sampler.run([(circ,)], shots=shots).result()[0]
        dets[bit] = zmemory_transcript_from_pub(pub, ROUNDS, 2)["detectors"]
    return dets


def bounds(dets, checks, k, delta):
    x, y = (pack(dets[0], checks), pack(dets[1], checks)) if checks is not None \
        else (ever_fired(dets[0]), ever_fired(dets[1]))
    n = min(len(x), len(y))
    t = tv_hat(x, y, k)
    return t, max(0.0, t - bias_bound(k, n) - dev_bound(n, delta)), min(1.0, t + dev_bound(n, delta))


def classify(res, delta):
    """The decision rule frozen in CONTROL_ANALYSIS_PLAN.md section 5, applied verbatim."""
    lo_A_gA = res[("gA", "A")][1]
    lo_A_gB, hi_A_gB = res[("gB", "A")][1], res[("gB", "A")][2]
    lo_B_gB, hi_B_gB = res[("gB", "B")][1], res[("gB", "B")][2]
    if lo_B_gB > 0.0 and hi_A_gB < lo_A_gA:
        return "preparation"
    if lo_A_gB > 0.0 and hi_B_gB < lo_A_gA:
        return "hardware"
    return "inconclusive"


def stage_c(shots):
    print(f"\nC. the frozen decision rule on two worlds with a known answer ({shots} shots/label)")
    code = code_412_light()
    gamma = 1.0 - math.exp(-(5.472 + 60.0) / 237.5)          # tau = 60 us at the calibrated T1
    delta = DELTA_FROZEN
    worlds = {"P  damping eta=0.15 before the label gate": (dict(prep_eta=0.15), "preparation"),
              "H  B-conditioned damping of A at 0.7, in every recorded round":
                  (dict(crosstalk=0.7), "hardware")}

    for title, (kw, expected) in worlds.items():
        print(f"\n  world {title}")
        res = {}
        for gname, sup in (("gA", XA), ("gB", XB)):
            dets = run_cell(code, sup, gamma, shots, seed=4200 + 7 * len(gname) + sum(sup), **kw)
            for cname, checks, k in (("joint", (0, 1), 64), ("A", (0,), 8), ("B", (1,), 8)):
                res[(gname, cname)] = bounds(dets, checks, k, delta)
        print(f"    {'cell':<12}{'TV':>9}{'LCB':>9}{'UCB':>9}")
        for key in (("gA", "joint"), ("gA", "A"), ("gA", "B"),
                    ("gB", "joint"), ("gB", "A"), ("gB", "B")):
            t, lo, hi = res[key]
            print(f"    {key[0] + ' ' + key[1]:<12}{t:>9.5f}{lo:>9.5f}{hi:>9.5f}")
        got = classify(res, delta)
        check(got == expected, f"decision rule returns '{expected}'", f"got '{got}'")


# --------------------------------------------------------------------------- stage D
def stage_d():
    print("\nD. resolution at the frozen shot count and multiplicity")
    n, delta = SHOTS_FROZEN, DELTA_FROZEN
    bias8, dev = bias_bound(8, n), dev_bound(n, delta)
    print(f"  M = {M_FROZEN}, delta = {delta:.4e}, n = {n}")
    print(f"  8-outcome marginal: bias {bias8:.5f}, deviation {dev:.5f}")
    lcb_signal = 0.0627 - bias8 - dev                  # the e5c value at tau = 60 us
    ucb_null = 0.0 + dev
    print(f"  a 0.0627 separation gives LCB {lcb_signal:.5f}; a true zero gives UCB {ucb_null:.5f}")
    check(lcb_signal > 0.0, "a signal of the observed size is resolved above zero")
    check(ucb_null < lcb_signal, "the two hypotheses do not overlap",
          f"gap {lcb_signal - ucb_null:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="ABCD")
    ap.add_argument("--shots", type=int, default=60000)
    a = ap.parse_args()
    if "A" in a.stage:
        stage_a()
    if "B" in a.stage:
        stage_b()
    if "C" in a.stage:
        stage_c(a.shots)
    if "D" in a.stage:
        stage_d()

    # The submission gate reads this file, and it is mtime-checked against the circuit builder, so a
    # partial run must not leave behind a report that looks like a full pass.
    if a.stage == "ABCD":
        import json
        report = os.path.join(HERE, "validate_e6_offline.json")
        with open(report, "w", encoding="utf-8") as fh:
            json.dump({"stages": a.stage, "shots": a.shots, "checks": _CHECKS,
                       "plan": "briefs/pra/CONTROL_ANALYSIS_PLAN.md"}, fh, indent=2)
        print(f"\nwrote {report}")
    else:
        print(f"\n(stage subset '{a.stage}': no report written; the gate needs a full run)")

    print("\n" + ("REHEARSAL FAILED: " + "; ".join(_FAILURES) if _FAILURES
                  else "REHEARSAL PASSED -- the chain and the decision rule behave as designed."))
    sys.exit(1 if _FAILURES else 0)


if __name__ == "__main__":
    main()
