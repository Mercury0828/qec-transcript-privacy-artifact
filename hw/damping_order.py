# -*- coding: utf-8 -*-
"""Exact transcript laws under amplitude damping, and the measured order in gamma.

WHY THIS EXISTS.  The manuscript claims the basis-label leak has leading order gamma^{d_Z}.  Proving that
*no* term appears below order d_Z is the easy half: every Z-moment of weight < d_Z agrees on the two
codewords, so the difference cannot start earlier.  The other half -- that the coefficient at order d_Z is
actually nonzero, so the order is exact rather than merely an upper bound -- does not follow from the
algebra.  Minimum-weight charged events could fail to produce a detector response, or several of them could
cancel.  A referee was right to ask for it, so this module measures it.

WHAT IT COMPUTES.  For a small stabilizer code, the transcript law P(U | b, gamma) is built *exactly*: no
sampling.  The state is carried as a density matrix, each round applies an amplitude-damping channel of
strength gamma to every data qubit and then projectively measures every stabilizer, and the recursion
enumerates the full outcome tree, accumulating each branch's probability.  TV(P_0, P_1) is then exact to
machine precision, and

    slope(gamma) = d log TV / d log gamma

is read off a log-spaced grid.  If the leading order really is gamma^{d_Z} with a nonzero coefficient, the
slope converges to d_Z as gamma -> 0.  If the coefficient vanished, the slope would converge to something
larger, and the manuscript's claim would be wrong in a way no amount of hardware data would reveal.

SCOPE.  This is the limit Proposition 1 is stated in: fixed code, fixed T, gamma -> 0.  It is *not* the
limit the hardware length-sweep probes (fixed device, growing circuit), and the manuscript no longer
conflates the two.

Run:  python damping_order.py            (from sim/hw)
"""
from __future__ import print_function

import itertools
import json
import os

import numpy as np

try:
    from .codes import CSSCode, repetition_code, phase_flip_code, rotated_surface_code, code_412
except ImportError:
    from codes import CSSCode, repetition_code, phase_flip_code, rotated_surface_code, code_412

HERE = os.path.dirname(os.path.abspath(__file__))
PRUNE = 1e-18          # branches below this probability contribute below double precision; dropped and accounted


# ------------------------------------------------------------------------------------------------------
# single-qubit operations on an n-qubit density matrix
# ------------------------------------------------------------------------------------------------------
def _apply_1q(rho, op, q, n):
    """Apply a 2x2 operator on qubit q (little-endian) to an n-qubit operator rho, as op . rho."""
    dim = 1 << n
    axis = n - 1 - q                                      # reshape axis 0 is the most significant bit
    rho = rho.reshape([2] * n + [dim])
    rho = np.moveaxis(rho, axis, 0).reshape(2, -1)
    rho = op @ rho
    rho = rho.reshape([2] + [2] * (n - 1) + [dim])
    rho = np.moveaxis(rho, 0, axis).reshape(dim, dim)
    return rho


def amplitude_damp(rho, gamma, n):
    """One amplitude-damping channel of strength gamma on every one of the n data qubits."""
    s = np.sqrt(1.0 - gamma)
    k0 = np.array([[1.0, 0.0], [0.0, s]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    for q in range(n):
        a = _apply_1q(_apply_1q(rho, k0, q, n).conj().T, k0, q, n).conj().T
        b = _apply_1q(_apply_1q(rho, k1, q, n).conj().T, k1, q, n).conj().T
        rho = a + b
    return rho


# ------------------------------------------------------------------------------------------------------
# stabilizer projectors
# ------------------------------------------------------------------------------------------------------
def pauli_operator(x_support, z_support, n):
    """The n-qubit Pauli with X on x_support and Z on z_support, as a dense matrix."""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = 1j * X @ Z                                        # = -i X Z up to phase; phase is irrelevant here
    out = np.array([[1.0 + 0j]])
    for q in range(n):                                    # little-endian: qubit 0 is the fastest index
        xq, zq = int(x_support[q]), int(z_support[q])
        m = I if not (xq or zq) else (X if xq and not zq else (Z if zq and not xq else Y))
        out = np.kron(m, out)
    return out


def stabilizer_projectors(code):
    """[(P_plus, P_minus)] for every independent stabilizer generator of `code`."""
    n = code.n
    zero = np.zeros(n, dtype=np.uint8)
    gens = []
    if code.x_stabilizers is not None:
        for row in np.atleast_2d(code.x_stabilizers):
            if row.size == n:
                gens.append((row, zero))
    for row in np.atleast_2d(code.z_stabilizers):
        if row.size == n:
            gens.append((zero, row))
    out = []
    eye = np.eye(1 << n, dtype=complex)
    for xs, zs in gens:
        S = pauli_operator(xs, zs, n)
        out.append((0.5 * (eye + S), 0.5 * (eye - S)))
    return out


def codeword_density(code, logical_bit):
    """|b_L><b_L| as a density matrix, by projecting onto the code space and the Zbar eigenvalue."""
    n = code.n
    eye = np.eye(1 << n, dtype=complex)
    rho = eye / (1 << n)
    for p_plus, _ in stabilizer_projectors(code):
        rho = p_plus @ rho @ p_plus
    zbar = pauli_operator(np.zeros(n, dtype=np.uint8), code.z_logical, n)
    sign = 1.0 if logical_bit == 0 else -1.0
    proj = 0.5 * (eye + sign * zbar)
    rho = proj @ rho @ proj
    tr = np.trace(rho).real
    assert tr > 1e-12, "codeword projection is empty"
    return rho / tr


# ------------------------------------------------------------------------------------------------------
# the exact transcript law
# ------------------------------------------------------------------------------------------------------
def transcript_law(code, logical_bit, gamma, rounds):
    """Exact {record -> probability} over the full syndrome record of `rounds` rounds.

    The record is the concatenation of every stabilizer outcome in every round.  Detector records are a
    fixed bijection of syndrome records once the first round is fixed, so total variation is identical
    on the two representations and we use the syndrome record.
    """
    n = code.n
    projectors = stabilizer_projectors(code)
    law = {}
    dropped = [0.0]

    def recurse(rho, weight, record, rnd):
        if weight < PRUNE:
            dropped[0] += weight
            return
        if rnd == rounds:
            law[tuple(record)] = law.get(tuple(record), 0.0) + weight
            return
        rho = amplitude_damp(rho, gamma, n)
        branches = [(rho, weight, [])]
        for p_plus, p_minus in projectors:
            nxt = []
            for state, w, bits in branches:
                for proj, bit in ((p_plus, 0), (p_minus, 1)):
                    new = proj @ state @ proj
                    pr = np.trace(new).real
                    if pr > PRUNE:
                        nxt.append((new / pr, w * pr, bits + [bit]))
                    else:
                        dropped[0] += w * max(pr, 0.0)
            branches = nxt
        for state, w, bits in branches:
            recurse(state, w, record + bits, rnd + 1)

    recurse(codeword_density(code, logical_bit), 1.0, [], 0)
    return law, dropped[0]


def transcript_law_zchecks(code, logical_bit, gamma, rounds):
    """Exact law when the state is prepared in the FULL code space but only the Z checks are recorded.

    This is the transcript of a Z-basis memory that measures its X stabilisers once, at preparation, and then
    extracts only its Z checks each round.  The distinction matters on hardware: a weight-4 X check needs an
    ancilla adjacent to four data qubits, which heavy-hex connectivity cannot supply, and routing it is what
    makes the [[4,1,2]] transcript unusable there.

    The leak order is unchanged by the omission, and that is not an assumption -- d_Z is the minimum weight in
    the Zbar coset of the stabiliser group, the X generators contribute no Z-type coset elements, so d_Z is a
    property of the Z group alone.  Numerically, [[4,1,2]] under this recording gives local log-log slopes
    1.99, 1.98, 1.93 at gamma = 3e-3, 1e-2, 3e-2: still second order.
    """
    n = code.n
    eye = np.eye(1 << n, dtype=complex)
    zero = np.zeros(n, dtype=np.uint8)
    projectors = []
    for row in np.atleast_2d(code.z_stabilizers):
        S = pauli_operator(zero, row, n)
        projectors.append((0.5 * (eye + S), 0.5 * (eye - S)))

    law = {}
    dropped = [0.0]

    def recurse(rho, weight, record, rnd):
        if weight < PRUNE:
            dropped[0] += weight
            return
        if rnd == rounds:
            law[tuple(record)] = law.get(tuple(record), 0.0) + weight
            return
        rho = amplitude_damp(rho, gamma, n)
        branches = [(rho, weight, [])]
        for p_plus, p_minus in projectors:
            nxt = []
            for state, w, bits in branches:
                for proj, bit in ((p_plus, 0), (p_minus, 1)):
                    new = proj @ state @ proj
                    pr = np.trace(new).real
                    if pr > PRUNE:
                        nxt.append((new / pr, w * pr, bits + [bit]))
                    else:
                        dropped[0] += w * max(pr, 0.0)
            branches = nxt
        for state, w, bits in branches:
            recurse(state, w, record + bits, rnd + 1)

    recurse(codeword_density(code, logical_bit), 1.0, [], 0)     # prepared in the FULL code space
    return law, dropped[0]


def exact_tv_zchecks(code, gamma, rounds):
    """TV between the two codewords' Z-checks-only transcript laws, plus the pruned mass."""
    p0, d0 = transcript_law_zchecks(code, 0, gamma, rounds)
    p1, d1 = transcript_law_zchecks(code, 1, gamma, rounds)
    keys = set(p0) | set(p1)
    return 0.5 * sum(abs(p0.get(k, 0.0) - p1.get(k, 0.0)) for k in keys), d0 + d1


def transcript_law_with_jumps(code, logical_bit, gamma, rounds):
    """Exact law over (syndrome record, jump record) -- i.e. the transcript when the environment's
    which-qubit-decayed pattern is also exposed.

    Instead of applying amplitude damping as a CPTP map, this branches on the Kraus operator chosen for
    each data qubit in each round and records the choice.  K_1 = |0><1| is the jump; K_0 is no-jump.
    The jump pattern is a Z-diagonal record and lies outside an X-type stabilizer algebra, so it is
    exactly the piece Prop. (X-only) does not cover.
    """
    n = code.n
    projectors = stabilizer_projectors(code)
    sq = np.sqrt(1.0 - gamma)
    k0 = np.array([[1.0, 0.0], [0.0, sq]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    law = {}
    dropped = [0.0]

    def apply_kraus(rho, pattern):
        """Apply K_{pattern[q]} on each qubit q, unnormalised."""
        out = rho
        for q, bit in enumerate(pattern):
            op = k1 if bit else k0
            out = _apply_1q(_apply_1q(out, op, q, n).conj().T, op, q, n).conj().T
        return out

    def recurse(rho, weight, record, rnd):
        if weight < PRUNE:
            dropped[0] += weight
            return
        if rnd == rounds:
            law[tuple(record)] = law.get(tuple(record), 0.0) + weight
            return
        for pattern in itertools.product((0, 1), repeat=n):
            jumped = apply_kraus(rho, pattern)
            pr_j = np.trace(jumped).real
            if pr_j <= PRUNE:
                dropped[0] += weight * max(pr_j, 0.0)
                continue
            branches = [(jumped / pr_j, weight * pr_j, list(pattern))]
            for p_plus, p_minus in projectors:
                nxt = []
                for state, w, bits in branches:
                    for proj, bit in ((p_plus, 0), (p_minus, 1)):
                        new = proj @ state @ proj
                        pr = np.trace(new).real
                        if pr > PRUNE:
                            nxt.append((new / pr, w * pr, bits + [bit]))
                        else:
                            dropped[0] += w * max(pr, 0.0)
                branches = nxt
            for state, w, bits in branches:
                recurse(state, w, record + bits, rnd + 1)

    recurse(codeword_density(code, logical_bit), 1.0, [], 0)
    return law, dropped[0]


def exact_tv_with_jumps(code, gamma, rounds):
    """Exact TV when the jump record is exposed alongside the syndrome record."""
    p0, d0 = transcript_law_with_jumps(code, 0, gamma, rounds)
    p1, d1 = transcript_law_with_jumps(code, 1, gamma, rounds)
    keys = set(p0) | set(p1)
    tv = 0.5 * sum(abs(p0.get(k, 0.0) - p1.get(k, 0.0)) for k in keys)
    return tv, d0 + d1


def check_jump_record_breaks_blindness(gammas=(1e-1, 10 ** -1.5, 1e-2, 10 ** -2.5), rounds=1):
    """Does exposing the jump record break the X-only blindness, and if so at what order?

    This decides a scope question in the manuscript: the transcript is defined as (S, A, R, tau, J),
    and if J is a genuine environment jump record rather than a fixed function of the syndrome, then
    Prop. (X-only) does not apply to it.  Reported as a measured order so the answer is quantitative.
    """
    rows = []
    for n in (3, 4):
        code = phase_flip_code(n)
        series = []
        for g in gammas:
            tv, _ = exact_tv_with_jumps(code, g, rounds)
            series.append((g, tv))
        for i in range(1, len(series)):
            (ga, ta), (gb, tb) = series[i - 1], series[i]
            slope = ((np.log(tb) - np.log(ta)) / (np.log(gb) - np.log(ga))
                     if ta > 1e-14 and tb > 1e-14 else float("nan"))
            rows.append({"n": n, "d_Z": int(code.leak_order()), "rounds": rounds,
                         "gamma": gb, "tv": float(tb), "slope": float(slope)})
    return rows


def exact_tv(code, gamma, rounds):
    """Exact TV between the two codewords' transcript laws, plus the total pruned mass (an error bar)."""
    p0, d0 = transcript_law(code, 0, gamma, rounds)
    p1, d1 = transcript_law(code, 1, gamma, rounds)
    keys = set(p0) | set(p1)
    tv = 0.5 * sum(abs(p0.get(k, 0.0) - p1.get(k, 0.0)) for k in keys)
    return tv, d0 + d1


# ------------------------------------------------------------------------------------------------------
# the order measurement
# ------------------------------------------------------------------------------------------------------
def measure_order(code, rounds, gammas):
    """TV at each gamma, and the local log-log slope between consecutive points."""
    rows = []
    for g in gammas:
        tv, pruned = exact_tv(code, g, rounds)
        rows.append({"gamma": g, "tv": tv, "pruned": pruned})
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        if a["tv"] > 0 and b["tv"] > 0:
            rows[i]["slope"] = (np.log(b["tv"]) - np.log(a["tv"])) / (np.log(b["gamma"]) - np.log(a["gamma"]))
        else:
            rows[i]["slope"] = float("nan")
    return rows


CASES = [
    ("repetition n=3", lambda: repetition_code(3), 2),
    ("repetition n=5", lambda: repetition_code(5), 2),
    ("[[4,1,2]]", code_412, 2),
    ("phase-flip n=3", lambda: phase_flip_code(3), 2),
    ("rotated surface d=3", lambda: rotated_surface_code(3), 1),
]


# ------------------------------------------------------------------------------------------------------
# Proposition A: the repetition family attains its order, with an explicit positive coefficient
# ------------------------------------------------------------------------------------------------------
def check_repetition_closed_form(n_values=(3, 5), rounds_values=(1, 2, 3),
                                 gammas=(1e-1, 1e-2, 1e-3, 1e-4)):
    """For the bit-flip repetition code the damping-only transcript TV is available in closed form.

    |0_L> = |0...0> is a fixed point of amplitude damping, so its syndrome record is deterministically
    all-zero, and TV = 1 - Pr[record all-zero | 1_L].  Starting from |1...1>, the checks Z_i Z_{i+1} all
    read +1 exactly when every qubit agrees, i.e. when the decayed set is either empty or everything;
    since that set only grows, an all-zero record means the qubits survive intact for k rounds and then
    decay *together* within one round.  Summing over k gives the closed form

        TV = 1 - (1-g)^{nT} - g^n * sum_{k=0}^{T-1} (1-g)^{nk}   =   nT*g + O(g^2)   for n >= 2.

    The g^n term is the all-decay branch, which is silent again; dropping it is exactly the kind of slip
    this check exists to catch.  What matters for the manuscript is the leading term: an explicit positive
    coefficient c_{n,T} = nT > 0.  That is the statement the general theory does not supply, and it is what
    makes the order *exact* for this family rather than merely an upper bound.
    """
    rows = []
    for n in n_values:
        code = repetition_code(n)
        for T in rounds_values:
            for g in gammas:
                tv, _ = exact_tv(code, g, T)
                silent = (1.0 - g) ** (n * T) + g ** n * sum((1.0 - g) ** (n * k) for k in range(T))
                closed = 1.0 - silent
                rows.append({"n": n, "T": T, "gamma": g, "tv": float(tv), "closed_form": float(closed),
                             "leading_term": float(n * T * g),
                             "agrees": bool(abs(tv - closed) < 1e-12 * max(1.0, closed))})
    return rows


# ------------------------------------------------------------------------------------------------------
# Proposition B: a purely X-type measured algebra makes the damping transcript EXACTLY input-independent
# ------------------------------------------------------------------------------------------------------
def check_x_only_exactly_private(gammas=(0.05, 0.3), rounds_values=(1, 2, 3)):
    """If every measured stabilizer is X-type, TV(P_0,P_1) = 0 identically -- not merely O(gamma^{d_Z}).

    The adjoint of amplitude damping maps an X-type Pauli to a scalar multiple of itself,
    D^dag(X_A) = (1-gamma)^{|A|/2} X_A, mixing nothing new in (only Z picks up an identity component).
    Every syndrome projector of an X-only code is a combination of X-type stabilizer elements, each of
    which has expectation +-1 on *both* codewords, so every outcome probability is input-independent;
    projecting preserves the property, so the induction closes over rounds.

    Consequence for the manuscript: for such codes c_{d,T} = 0, and gamma^{d_Z} is an upper bound that is
    not attained.  The phase-flip family is the paper's counterexample, and this makes it sharper -- the
    basis label is *perfectly* private while the code has no correctability guarantee at all.
    """
    cases = [("phase-flip n=%d" % n, phase_flip_code(n)) for n in (3, 4, 5)]
    x4 = CSSCode("x4cycle", 4, np.zeros((0, 4), dtype=np.uint8), np.ones(4, dtype=np.uint8),
                 x_stabilizers=np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8))
    cases.append(("X-only 4-cycle", x4))
    rows = []
    for label, code in cases:
        assert not code.validate(), (label, code.validate())
        for T in rounds_values:
            if code.n >= 5 and T > 2:
                continue
            for g in gammas:
                tv, _ = exact_tv(code, g, T)
                rows.append({"code": label, "n": int(code.n), "d_Z": int(code.leak_order()), "T": T,
                             "gamma": g, "tv": float(tv), "is_zero": bool(tv < 1e-12)})
    return rows


def check_states_do_differ(gamma=0.1):
    """Guard against a trivial reading of Proposition B: the damped STATES are far apart even though the
    transcripts are identical.  If the codewords themselves coincided, TV=0 would say nothing."""
    rows = []
    for n in (3, 4, 5):
        code = phase_flip_code(n)
        r0 = amplitude_damp(codeword_density(code, 0), gamma, code.n)
        r1 = amplitude_damp(codeword_density(code, 1), gamma, code.n)
        trace_dist = float(np.abs(np.linalg.eigvalsh(r0 - r1)).sum())
        rows.append({"n": n, "gamma": gamma, "state_trace_distance": trace_dist})
    return rows


def main():
    gammas = [10.0 ** (-k) for k in (2.0, 2.5, 3.0, 3.5, 4.0)]
    results = {}
    print("Exact transcript TV under amplitude damping, and the measured order in gamma")
    print("(the claim under test: slope -> d_Z as gamma -> 0, which requires c_{d,T} > 0)\n")
    for label, builder, rounds in CASES:
        code = builder()
        d_z = code.leak_order()
        rows = measure_order(code, rounds, gammas)
        results[label] = {"n": code.n, "d_Z": d_z, "rounds": rounds, "rows": rows}
        print("%-22s n=%2d  d_Z=%d  T=%d" % (label, code.n, d_z, rounds))
        for r in rows:
            slope = r.get("slope")
            print("    gamma=%-9.3g  TV=%-13.6e  %s%s"
                  % (r["gamma"], r["tv"],
                     "" if slope is None or slope != slope else "slope=%.4f" % slope,
                     "   (pruned %.1e)" % r["pruned"] if r["pruned"] > 1e-14 else ""))
        final = rows[-1].get("slope", float("nan"))
        verdict = "MATCHES d_Z" if abs(final - d_z) < 0.05 else "DOES NOT MATCH d_Z"
        print("    -> limiting slope %.4f vs d_Z=%d : %s\n" % (final, d_z, verdict))

    print("-" * 100)
    print("Proposition A: the repetition family attains order d_Z=1, with c_{n,T} = nT > 0")
    rep = check_repetition_closed_form()
    bad = [r for r in rep if not r["agrees"]]
    for r in rep[:4]:
        print("    n=%d T=%d gamma=%-8g  TV=%.10e   1-(1-g)^{nT}=%.10e" %
              (r["n"], r["T"], r["gamma"], r["tv"], r["closed_form"]))
    print("    %d/%d exact-TV values match the closed form to 1e-12%s"
          % (len(rep) - len(bad), len(rep), "" if not bad else "   MISMATCHES: %s" % bad[:3]))
    assert not bad, "closed form for the repetition family does not reproduce the exact TV"

    print("\nProposition B: an X-only measured algebra is EXACTLY private (c_{d,T} = 0)")
    xo = check_x_only_exactly_private()
    nonzero = [r for r in xo if not r["is_zero"]]
    print("    %d/%d cases give TV = 0 to machine precision (max TV seen: %.2e)"
          % (len(xo) - len(nonzero), len(xo), max(r["tv"] for r in xo)))
    assert not nonzero, "an X-only code produced a nonzero transcript TV: %s" % nonzero[:3]
    for r in check_states_do_differ():
        print("    phase-flip n=%d: damped states are %.3f apart in trace distance, transcripts identical"
              % (r["n"], r["state_trace_distance"]))

    print("")
    print("Scope check: does exposing the environment JUMP record break X-only blindness?")
    jumps = check_jump_record_breaks_blindness()
    for r in jumps:
        print("    phase-flip n=%d (d_Z=%d)  gamma=%-9.4g  TV=%-12.4e  slope=%.4f"
              % (r["n"], r["d_Z"], r["gamma"], r["tv"], r["slope"]))
    for n in sorted({r["n"] for r in jumps}):
        last = [r for r in jumps if r["n"] == n][-1]
        verdict = ("blindness BROKEN, order matches d_Z" if abs(last["slope"] - last["d_Z"]) < 0.1
                   else "blindness BROKEN, order %.3f" % last["slope"] if last["tv"] > 1e-14
                   else "still exactly blind")
        print("    -> n=%d: %s" % (n, verdict))
    results["_scope_jump_record"] = jumps

    results["_proposition_A_repetition_closed_form"] = rep
    results["_proposition_B_x_only_exactly_private"] = xo
    results["_states_do_differ"] = check_states_do_differ()

    out = os.path.join(HERE, "damping_order_results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nwrote", out)
    return results


if __name__ == "__main__":
    main()
