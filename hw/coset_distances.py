# -*- coding: utf-8 -*-
"""Exact coset distances d_X, d_Y, d_Z for the code families quoted in the paper.

The componentwise privacy lemma (Supplementary Note 11.3, 11.9) charges each logical axis the minimum
weight of *its own* coset,

    d_P = min{ wt(g) : g in Pbar * S },      P in {X, Y, Z},      d_min = min(d_X, d_Y, d_Z),

and d_min is the ordinary code distance.  Because the whole point of the paper is that d_Z and d_min can
be far apart, these three numbers must be computed rather than asserted -- an assumed d_Z that is too
large would flatter the privacy claim, which is exactly the direction an error must not go.

For a CSS code the X-type and Z-type cosets are independent affine spaces over GF(2), so

    d_Y = min over x in Xbar + rowspace(H_X), z in Zbar + rowspace(H_Z) of |supp(x) U supp(z)|,

which this module enumerates exactly (no heuristic search) via a vectorised, chunked double sweep.
Codes come from `codes.py`, so the table reports the same constructions the simulations run.

Run:  python -m hw.coset_distances     (from the `sim` directory)
"""
from __future__ import print_function

import numpy as np

try:                                                     # package import (python -m hw.coset_distances)
    from .codes import rotated_surface_code, repetition_code, phase_flip_code
except ImportError:                                      # script import, the convention used elsewhere in hw/
    from codes import rotated_surface_code, repetition_code, phase_flip_code

MAX_ENUMERATION_RANK = 24


def affine_span(gens, offset):
    """All 2^k points of `offset + span(gens)` as a (2^k, n) uint8 array, by Gray-code accumulation."""
    n = offset.size
    if not len(gens):
        return offset.reshape(1, n).copy()
    G = np.array(gens, dtype=np.uint8) % 2
    k = G.shape[0]
    if k > MAX_ENUMERATION_RANK:
        raise ValueError(
            "stabilizer rank {} exceeds the enumeration cap {}; this routine refuses to approximate, "
            "since an under-searched coset returns a distance that is too large".format(k, MAX_ENUMERATION_RANK))
    out = np.zeros((1 << k, n), dtype=np.uint8)
    out[:] = offset
    for i in range(k):
        step = 1 << i
        for start in range(step, 1 << k, 2 * step):
            out[start:start + step] ^= G[i]
    return out


def _rows(matrix):
    if matrix is None:
        return []
    M = np.atleast_2d(np.array(matrix, dtype=np.uint8) % 2)
    return [r for r in M if r.size]


def min_pair_weight(xs, zs, chunk=256):
    """min over x in `xs`, z in `zs` of the symplectic weight |supp(x) U supp(z)|."""
    best = xs.shape[1] + 1
    for i in range(0, xs.shape[0], chunk):
        block = xs[i:i + chunk]                                  # (c, n)
        union = np.bitwise_or(block[:, None, :], zs[None, :, :])  # (c, m, n)
        best = min(best, int(union.sum(axis=2).min()))
    return best


def coset_distances(code):
    """Return {'d_X', 'd_Y', 'd_Z', 'd_min'} by exact enumeration of the three logical cosets."""
    n = code.n
    zero = np.zeros(n, dtype=np.uint8)
    hx = _rows(code.x_stabilizers)
    hz = _rows(code.z_stabilizers)
    xbar = np.asarray(code.x_logical(), dtype=np.uint8).ravel()
    zbar = np.asarray(code.z_logical, dtype=np.uint8).ravel()

    x_coset, z_coset = affine_span(hx, xbar), affine_span(hz, zbar)
    x_stab, z_stab = affine_span(hx, zero), affine_span(hz, zero)

    d_x = min_pair_weight(x_coset, z_stab)
    d_z = min_pair_weight(x_stab, z_coset)
    d_y = min_pair_weight(x_coset, z_coset)
    return {"d_X": d_x, "d_Y": d_y, "d_Z": d_z, "d_min": min(d_x, d_y, d_z)}


def table():
    """The rows of Supplementary Note 11.11, computed from `codes.py`."""
    families = (
        [("rotated surface $d={}$".format(d), rotated_surface_code(d)) for d in (3, 5)]
        + [("repetition $n={}$".format(n), repetition_code(n)) for n in (3, 5, 7)]
        + [("phase-flip $n={}$".format(n), phase_flip_code(n)) for n in (3, 5, 7)]
    )
    rows = []
    for label, code in families:
        d = coset_distances(code)
        # d_Z from this routine must agree with the independent Z-only enumeration in codes.py.
        assert d["d_Z"] == code.leak_order(), (label, d, code.leak_order())
        assert not code.validate(), (label, code.validate())
        rows.append((label, code.n, d))
    return rows


def main():
    print("code                     n    d_X   d_Y   d_Z   d_min")
    for label, n, d in table():
        print("%-22s %4d %5d %5d %5d %7d"
              % (label.replace("$", "").replace("\\", ""), n, d["d_X"], d["d_Y"], d["d_Z"], d["d_min"]))
    print("\nchecks: d_Z agrees with codes.leak_order(); every code validates.")


if __name__ == "__main__":
    main()
