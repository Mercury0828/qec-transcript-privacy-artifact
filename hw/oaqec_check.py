# -*- coding: utf-8 -*-
"""Is the logical Z-algebra correctable, in the operator-algebra QEC sense, for our examples?

WHY THIS EXISTS.  A referee observed -- correctly -- that correctability is not confined to full
subsystems.  Operator-algebra quantum error correction (OAQEC) handles general observable algebras, and
there is a complementarity between private and correctable subalgebras.  So the manuscript may not say
that "no correctability-based argument can express this, because correctability is a single number".
The honest question is narrower: for the commutative logical algebra

    A = span{ I_L, Zbar }                    (the computational-basis label)

does the OAQEC correctability hypothesis actually HOLD for the code families we use?  If it does not,
then the algebraic route does not reach our examples either, and we can say so with a computation
rather than a claim.

THE TEST.  Bény-Kempf-Kribs: A is correctable for a channel with Kraus operators {K_a} iff

    Pi K_a^dag K_b Pi  in  A'      for all a, b,

where A' is the commutant of A in the code-space algebra.  For one logical qubit, A = span{I_L, Zbar}
is maximal abelian, so A' = A: the condition is that every Pi K_a^dag K_b Pi has vanishing Xbar and
Ybar components.  We compute all logical Pauli components exactly and report the largest violation.

SCOPE.  This tests the hypothesis of the *physical-channel* correctability statement for A.  It is not a
proof about every algebraic complementarity theorem one could invoke; the manuscript says so.  What it
establishes is that the most direct algebraic route -- apply OAQEC correctability to the Zbar-algebra
under the physical noise -- is unavailable for exactly the family that carries our separation.

Run:  python oaqec_check.py            (from sim/hw)
"""
from __future__ import print_function

import itertools

import numpy as np

try:
    from .codes import repetition_code, phase_flip_code, rotated_surface_code
    from .damping_order import codeword_density, pauli_operator, stabilizer_projectors
except ImportError:
    from codes import repetition_code, phase_flip_code, rotated_surface_code
    from damping_order import codeword_density, pauli_operator, stabilizer_projectors


def code_projector(code):
    """Pi, the projector onto the code space (both logical states)."""
    n = code.n
    eye = np.eye(1 << n, dtype=complex)
    proj = eye.copy()
    for p_plus, _ in stabilizer_projectors(code):
        proj = p_plus @ proj @ p_plus
    # normalise to an idempotent
    vals, vecs = np.linalg.eigh(proj)
    keep = vecs[:, vals > 0.5]
    return keep @ keep.conj().T


def logical_basis(code):
    """|0_L>, |1_L> as column vectors."""
    out = []
    for b in (0, 1):
        rho = codeword_density(code, b)
        vals, vecs = np.linalg.eigh(rho)
        out.append(vecs[:, int(np.argmax(vals))])
    return out


def logical_components(op, basis):
    """Components of the code-space block of `op` in {I_L, X_L, Y_L, Z_L}."""
    z0, z1 = basis
    m = np.array([[z0.conj() @ op @ z0, z0.conj() @ op @ z1],
                  [z1.conj() @ op @ z0, z1.conj() @ op @ z1]], dtype=complex)
    I = np.eye(2); X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]]); Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {name: complex(np.trace(P.conj().T @ m) / 2.0)
            for name, P in (("I", I), ("X", X), ("Y", Y), ("Z", Z))}


def damping_kraus(n, gamma, max_jumps=None):
    """Kraus operators of n independent amplitude-damping channels, as dense matrices.

    `max_jumps` caps the number of simultaneous jumps.  A violation found within the cap already
    disproves correctability, which is the direction we need; the cap is stated wherever it is used.
    """
    s = np.sqrt(1.0 - gamma)
    k0 = np.array([[1.0, 0.0], [0.0, s]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    out = []
    for pattern in itertools.product((0, 1), repeat=n):
        if max_jumps is not None and sum(pattern) > max_jumps:
            continue
        op = np.array([[1.0 + 0j]])
        for bit in pattern:                       # little-endian, matching pauli_operator
            op = np.kron(k1 if bit else k0, op)
        out.append((pattern, op))
    return out


def algebra_correctable(code, gamma=0.1, tol=1e-10, max_jumps=1):
    """Largest |Xbar| or |Ybar| component of Pi K_a^dag K_b Pi over all Kraus pairs.

    Zero (to tolerance) means A = span{I_L, Zbar} satisfies the OAQEC correctability condition for this
    channel; nonzero means it does not.
    """
    n = code.n
    basis = logical_basis(code)
    kraus = damping_kraus(n, gamma, max_jumps=max_jumps)
    worst, witness = 0.0, None
    for (pa, ka), (pb, kb) in itertools.product(kraus, repeat=2):
        comp = logical_components(ka.conj().T @ kb, basis)
        off = max(abs(comp["X"]), abs(comp["Y"]))
        if off > worst:
            worst, witness = off, (pa, pb, comp)
    return {"worst_offdiagonal": worst, "correctable": worst <= tol, "witness": witness,
            "max_jumps": max_jumps, "n_kraus": len(kraus)}


def private_algebra_does_not_hide_the_label():
    """A two-line demonstration that "A is a private algebra" does NOT imply basis-label secrecy.

    Take the channel that outputs the Z-basis populations (complete Z-dephasing, equivalently a Z
    measurement whose outcome is published).  For A = span{I, Z} on one qubit:

      * A' = A, so the algebra is its own commutant and its centre Z(A) = A cap A' is all of A;
      * the channel's Heisenberg range lands inside A', so A is *private* by the standard definition;
      * yet the two Z-eigenstates are mapped to perfectly distinguishable outputs, TV = 1.

    The private-algebra notion hides the noncommutative information in A.  For a commutative A there is
    none, and the classical centre -- which is the basis label -- is left entirely exposed.  So the
    algebraic route cannot be used as an alternative derivation of the operational statement this paper
    makes; the two notions coincide only when A has trivial centre, which is exactly not our case.
    """
    I = np.eye(2, dtype=complex)
    kraus = [np.array([[1, 0], [0, 0]], dtype=complex),
             np.array([[0, 0], [0, 1]], dtype=complex)]

    def heisenberg(m):
        return sum(k.conj().T @ m @ k for k in kraus)

    def in_commutant(m, tol=1e-12):
        """A' for A = span{I, Z} is the diagonal algebra."""
        return abs(m[0, 1]) < tol and abs(m[1, 0]) < tol

    matrix_units = [np.array([[1, 0], [0, 0]], dtype=complex),
                    np.array([[0, 0], [0, 1]], dtype=complex),
                    np.array([[0, 1], [0, 0]], dtype=complex),
                    np.array([[0, 0], [1, 0]], dtype=complex)]
    is_private = all(in_commutant(heisenberg(m)) for m in matrix_units)

    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
    out0 = sum(k @ rho0 @ k.conj().T for k in kraus)
    out1 = sum(k @ rho1 @ k.conj().T for k in kraus)
    tv = 0.5 * float(np.abs(np.linalg.eigvalsh(out0 - out1)).sum())

    return {"A_is_private_algebra": bool(is_private), "tv_between_Z_eigenstates": tv,
            "conclusion": "private algebra does NOT imply basis-label secrecy"}


def main():
    sep = private_algebra_does_not_hide_the_label()
    print("Private algebra vs basis-label secrecy (the two are not the same notion)")
    print("  channel: publish the Z-basis populations;   A = span{I, Z},  A' = A,  Z(A) = A")
    print("  A is private by the standard definition : %s" % sep["A_is_private_algebra"])
    print("  TV between the two Z-eigenstates' outputs: %.1f" % sep["tv_between_Z_eigenstates"])
    print("  => %s\n" % sep["conclusion"])

    print("OAQEC correctability of the logical Z-algebra A = span{I_L, Zbar}")
    print("condition: Pi K_a^dag K_b Pi in A' = A, i.e. no Xbar or Ybar component\n")
    print("(Kraus patterns capped at one simultaneous jump; a violation inside the cap already decides NO)")
    print("%-24s %-6s %14s   %s" % ("code", "d_Z", "max |X|,|Y|", "A correctable?"))
    cases = ([("phase-flip n=%d" % k, phase_flip_code(k)) for k in (3, 4)]
             + [("repetition n=%d" % k, repetition_code(k)) for k in (3, 5)]
             + [("rotated surface d=3", rotated_surface_code(3))])
    rows = []
    for label, code in cases:
        r = algebra_correctable(code)
        rows.append((label, code, r))
        print("%-24s %-6d %14.3e   %s"
              % (label, code.leak_order(), r["worst_offdiagonal"],
                 "YES" if r["correctable"] else "NO"))

    pf = [r for lbl, c, r in rows if lbl.startswith("phase-flip")]
    print("")
    if pf and not any(r["correctable"] for r in pf):
        print("The phase-flip family fails this condition: a single-qubit jump K_1 = |0><1| contributes an")
        print("Xbar component, because every single-qubit X lies in the coset Xbar*S when d_X = 1.")
    print("")
    print("SCOPE.  The table asks whether the Zbar observable is recoverable on the OUTPUT side of the")
    print("physical damping channel.  That is a different cut from the syndrome-only transcript this")
    print("paper bounds -- the physical channel's environment is closer to the full jump record, and")
    print("Propositions (X-only) and (jump) show those two cuts give different answers on this very")
    print("family.  The table is therefore reported as a comparison, not as an alternative derivation")
    print("of basis-label privacy, and the manuscript says so.")
    return rows


if __name__ == "__main__":
    main()
