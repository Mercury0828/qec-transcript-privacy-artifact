#!/usr/bin/env python3
"""A certificate for the circuit we actually ran, instead of the surface-code envelope.

WHY THIS EXISTS.  Appendix C bounds the fault-location degree for a rotated surface code with an
eight-layer schedule: a detector touches at most L = 54 locations, a location's footprint is h <= 4,
so D_F <= h(L-1) = 212 and B = (11/4) D_F = 583.  Those constants are uniform in d and are the right
thing for a theorem about the family.  They are badly pessimistic for the seven-qubit circuit the
experiment actually runs, which has six detectors in total.  Since the theorem's convergence
condition is r = Bq < 1, and B enters linearly, the finite instance may satisfy it where the family
constant does not.

WHAT IS COMPUTED.  The measured circuit is rebuilt in stim, every single-location Pauli fault is
enumerated, and each one's detector support is read off an exact detector error model.  From that:

  L    = the largest number of noise locations incident on any one detector
  D_F  = h (L - 1), with h = 4, exactly the definition Appendix C uses
  N    = the number of noise locations
  D_F* = the exact maximum degree of the fault-location graph, reported alongside as a check that
         the h(L-1) envelope is not itself violated

and then the bound is evaluated at the measured relaxation, with and without the echo of
Sec. 4.2 of the consultant reply, which replaces q = gamma by q = (1 - sqrt(1 - gamma))^2.

This is our computation, not a certificate anyone has checked.  It is reported as such.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import stim

HERE = os.path.dirname(os.path.abspath(__file__))
H_FOOTPRINT = 4          # single-qubit slot, as in Appendix C
ROUNDS = 3
BURN_IN = 2
DATA = [0, 1, 2, 3]
A_ANC, B_ANC, X_ANC = 4, 5, 6
Z_CHECKS = [(A_ANC, (0, 2)), (B_ANC, (1, 3))]

T1_US = (214.9, 274.9, 204.6, 212.0)      # pinned line, calibration of 2026-09-07
ROUND_US = 5.472


def layers():
    """The noise slots, in order, as (label, qubits).  One slot per qubit per layer."""
    out = []
    for r in range(BURN_IN):
        out.append((f"burn{r}.reset", [A_ANC, B_ANC, X_ANC]))
        out.append((f"burn{r}.idle", DATA))
        out.append((f"burn{r}.cx", DATA + [A_ANC, B_ANC, X_ANC]))
        out.append((f"burn{r}.meas", [A_ANC, B_ANC, X_ANC]))
    out.append(("label", DATA))
    for t in range(ROUNDS):
        out.append((f"rec{t}.reset", [A_ANC, B_ANC]))
        out.append((f"rec{t}.idle", DATA))
        out.append((f"rec{t}.cx", DATA + [A_ANC, B_ANC]))
        out.append((f"rec{t}.meas", [A_ANC, B_ANC]))
    return out


def build(fault=None):
    """The measured circuit.  `fault` = (slot_index, qubit, pauli) injects one Pauli there."""
    c = stim.Circuit()
    slots = layers()
    idx = [0]

    def slot(name):
        """Emit the fault if it belongs in the slot about to be executed."""
        i = idx[0]
        if fault is not None and fault[0] == i:
            c.append(f"{fault[2]}_ERROR", [fault[1]], 1.0)
        idx[0] += 1
        return name

    def burn_round(r):
        slot(f"burn{r}.reset"); c.append("R", [A_ANC, B_ANC, X_ANC]); c.append("H", [X_ANC])
        slot(f"burn{r}.idle")
        slot(f"burn{r}.cx")
        for anc, ds in Z_CHECKS:
            for d in ds:
                c.append("CX", [d, anc])
        for d in DATA:
            c.append("CX", [X_ANC, d])
        c.append("H", [X_ANC])
        slot(f"burn{r}.meas"); c.append("M", [A_ANC, B_ANC, X_ANC])

    def rec_round(t):
        slot(f"rec{t}.reset"); c.append("R", [A_ANC, B_ANC])
        slot(f"rec{t}.idle")
        slot(f"rec{t}.cx")
        for anc, ds in Z_CHECKS:
            for d in ds:
                c.append("CX", [d, anc])
        slot(f"rec{t}.meas"); c.append("M", [A_ANC, B_ANC])

    c.append("R", DATA + [A_ANC, B_ANC, X_ANC])
    for r in range(BURN_IN):
        burn_round(r)
    slot("label")                      # the label gate slot; identity for label 0
    for t in range(ROUNDS):
        rec_round(t)
    # The terminal syndrome, which is part of H and not an optional extra.  Without it the
    # enumeration is wrong in a way that flatters the count: a Z fault on any data qubit commutes
    # with both recorded Z checks, so it flips no recorded detector, and a naive count discards it
    # as uncharged.  But Z_0 and Z_1 each anticommute with S_X, and Z_0 Z_1 = Zbar, so two such
    # faults compose to an undetected logical Z.  That is exactly the d_Z = 2 mechanism, and the
    # terminal S_X row is what makes single Z faults visible and forces the pair.
    c.append("R", [X_ANC])
    c.append("H", [X_ANC])
    for d in DATA:
        c.append("CX", [X_ANC, d])
    c.append("H", [X_ANC])
    c.append("M", [X_ANC])
    # Compared against the last burn-in S_X outcome, which is what fixed the sector; the label gate
    # commutes with S_X so it does not move it.  Read as a raw bit this detector would simply report
    # the random sector the burn-in landed in.
    n_meas = 3 * BURN_IN + 2 * ROUNDS + 1
    last_burn_x = -(n_meas - (3 * BURN_IN - 1))
    c.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(last_burn_x)])

    # Detectors: first recorded round raw, then consecutive differences, matching
    # zmemory_transcript_from_pub.  Recorded measurements are the 2*ROUNDS before the terminal one.
    n_rec = 2 * ROUNDS + 1
    for k in range(2):                                  # k = 0 is the A check, 1 is B
        for t in range(ROUNDS):
            here = -(n_rec - (2 * t + k))
            if t == 0:
                c.append("DETECTOR", [stim.target_rec(here)])
            else:
                prev = -(n_rec - (2 * (t - 1) + k))
                c.append("DETECTOR", [stim.target_rec(here), stim.target_rec(prev)])
    return c


def incidence():
    """{slot_index: {qubit: {pauli: frozenset(detectors)}}} for every single-location fault."""
    slots = layers()
    inc = defaultdict(dict)
    for i, (name, qubits) in enumerate(slots):
        for q in qubits:
            for p in ("X", "Z"):
                dem = build((i, q, p)).detector_error_model(decompose_errors=False,
                                                            allow_gauge_detectors=True)
                dets = set()
                for instr in dem:
                    if instr.type == "error":
                        for t in instr.targets_copy():
                            if t.is_relative_detector_id():
                                dets.add(t.val)
                inc[(i, name, q)][p] = frozenset(dets)
    return inc


def main() -> None:
    inc = incidence()

    # A "noise location" is one (slot, qubit) pair; its footprint is the union over Pauli types.
    loc_dets = {}
    for key, byp in inc.items():
        u = frozenset().union(*byp.values())
        if u:
            loc_dets[key] = u
    n_all = len(inc)

    per_det = defaultdict(set)
    for key, dets in loc_dets.items():
        for d in dets:
            per_det[d].add(key)
    L = max(len(v) for v in per_det.values())
    D_F = H_FOOTPRINT * (L - 1)

    # Exact degree of the fault-location graph, as a check on the envelope.
    deg = {}
    for key, dets in loc_dets.items():
        nb = set()
        for d in dets:
            nb |= per_det[d]
        deg[key] = len(nb) - 1
    D_exact = max(deg.values())

    print("the circuit that was actually run")
    print(f"  noise locations, all slots            N_all = {n_all}")
    print(f"  locations that touch some detector          {len(loc_dets)}")
    print(f"  detectors                                   {len(per_det)}")
    print(f"  max locations incident on one detector  L = {L}")
    print(f"  D_F = h(L-1) with h = {H_FOOTPRINT}              D_F = {D_F}")
    print(f"  exact max degree of the fault graph         {D_exact}")
    print(f"  Appendix C family constants             L = 54, D_F = 212")

    # Two settings, and the honest thing is to report both. The conservative one uses the same
    # envelope Appendix C uses, D_F = h(L-1), and counts every noise slot in the circuit. The tight
    # one uses the exact maximum degree of the fault-location graph, which is what the theorem's
    # D_F actually denotes, and counts only locations that can flip a detector at all.
    settings = [("conservative, h(L-1) envelope and every slot", H_FOOTPRINT * (L - 1), n_all),
                ("tight, exact graph degree and charged slots", D_exact, len(loc_dets))]

    # m_P for this code: d_X = d_Z = 2 and the schedule admits weight-2 representatives in one
    # noise layer, so m_X = m_Z = 2 and m_Y >= 2 by the CSS floor.
    m = {"X": 2, "Y": 2, "Z": 2}
    out_settings = []

    for label, df, nn in settings:
        B = 2.75 * df

        def S(mm, r, _B=B, _N=nn):
            return _N * (r ** mm) / (mm * _B * (1.0 - r)) if r < 1.0 else float("inf")

        def kappa(r):
            if r >= 1.0:
                return 1.0
            return min(1.0, 4.0 * (S(m["Z"], r) + S(m["X"], r) * S(m["Y"], r)))

        print(f"\n  {label}")
        print(f"    D_F = {df}, N = {nn}, B = (11/4) D_F = {B:.2f}, "
              f"convergence needs q < {1.0 / B:.3e}")
        print(f"    {'tau':>5}{'gamma':>9}{'r plain':>10}{'kZ plain':>10}"
              f"{'q echo':>11}{'r echo':>9}{'kZ echo':>10}")
        rows = []
        for tau in (0, 3, 8, 18, 35, 60):
            t = ROUND_US + tau
            g = 1.0 - math.exp(-t / min(T1_US))          # worst data qubit
            a = 1.0 - math.sqrt(1.0 - g)
            qp, qe = g, a * a
            rp, re = B * qp, B * qe
            kp, ke = kappa(rp), kappa(re)
            rows.append({"tau_us": tau, "gamma": g, "q_plain": qp, "r_plain": rp,
                         "kappa_plain": kp, "q_echo": qe, "r_echo": re, "kappa_echo": ke})
            print(f"    {tau:>5}{g:>9.4f}{rp:>10.1f}{kp:>10.4f}"
                  f"{qe:>11.3e}{re:>9.3f}{ke:>10.4f}")
        ok = [r for r in rows if r["kappa_echo"] < 1.0]
        if ok:
            b = min(ok, key=lambda r: r["kappa_echo"])
            print(f"    -> non-vacuous with the echo up to tau = {max(r['tau_us'] for r in ok)} us;"
                  f" best kappa_Z <= {b['kappa_echo']:.4f} at tau = {b['tau_us']}")
        else:
            print("    -> vacuous at every exposure even with the echo")
        print(f"    -> without the echo r = {rows[0]['r_plain']:.0f} at the shortest round, "
              f"so the series never converges")
        out_settings.append({"label": label, "D_F": df, "N": nn, "B": B, "rows": rows})

    out = {"N_all": n_all, "N_charged": len(loc_dets), "L": L,
           "D_F_envelope": H_FOOTPRINT * (L - 1), "D_F_exact": D_exact,
           "m": m, "T1_us": list(T1_US), "round_us": ROUND_US, "settings": out_settings}
    path = os.path.join(HERE, "finite_instance_certificate.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
