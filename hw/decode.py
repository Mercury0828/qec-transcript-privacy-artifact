"""
E1 decoder -- minimum-weight perfect matching on the repetition-code space-time graph.

The decoder exists here for one reason: to PRICE the E5 mitigation. Logical-frame randomization is free in gates,
but on a device with T1 asymmetry the two logical inputs do not have the same logical error rate, so averaging over
the frame moves every run to the mean. That is a real, measurable privacy-versus-performance trade, and it is the
kind of resource-constraint statement the npj editor found missing. The decoder is never given to the adversary.

DECODER NOISE MODEL. The matching weights are built from the SYMMETRIZED noise budget, i.e. the state-independent
average. This is not a convenience: a decoder configured with logical-state-dependent priors would itself be a
side channel, and no real decoder has that information. The weights are therefore deliberately blind.

Space-time graph, T rounds, distance d, detector layers t = 0..T (layer T comes from the final data readout):

    node(t, i) = t*(d-1) + i,   i = 0..d-2
    data-qubit i flipping into layer t : edge node(t,i-1) -- node(t,i),  boundary edge at i = 0 and i = d-1
    ancilla i misreporting at round t  : edge node(t,i) -- node(t+1,i)

Z_bar = Z_{D_0}, so only the left-boundary data edges carry the observable (fault id 0).
"""
from __future__ import annotations

import math

import numpy as np
import pymatching


def _weight(p):
    """Matching weight -log(p / (1-p)), clipped away from the degenerate ends."""
    p = min(max(float(p), 1e-12), 0.499999)
    return math.log((1.0 - p) / p)


def _effective_rates(noise):
    """Per-round effective (state-blind) data-flip and syndrome-misreport probabilities."""
    sym = noise.symmetrized()
    p_data = sym.p_idle_sym + 2.0 * sym.p_2q                    # idle + two gate layers touching each data qubit
    p_meas = 0.5 * (sym.p_ro_01 + sym.p_ro_10) + sym.p_reset_residual + 2.0 * sym.p_2q
    return min(p_data, 0.45), min(p_meas, 0.45)


def build_matching(distance, rounds, noise):
    """Return a pymatching.Matching for the (T+1)-layer repetition-code space-time graph."""
    d, T = int(distance), int(rounds)
    na = d - 1
    p_data, p_meas = _effective_rates(noise)
    w_data, w_meas = _weight(p_data), _weight(p_meas)

    m = pymatching.Matching()
    node = lambda t, i: t * na + i

    for t in range(T + 1):
        for i in range(d):
            if i == 0:
                m.add_boundary_edge(node(t, 0), weight=w_data, fault_ids={0}, error_probability=p_data)
            elif i == d - 1:
                m.add_boundary_edge(node(t, na - 1), weight=w_data, error_probability=p_data)
            else:
                m.add_edge(node(t, i - 1), node(t, i), weight=w_data, error_probability=p_data)

    for t in range(T):
        for i in range(na):
            m.add_edge(node(t, i), node(t + 1, i), weight=w_meas, error_probability=p_meas)

    return m


def logical_error_rate(result, noise, matching=None):
    """Decode a RepCodeMemory.sample() result and return the logical error rate with a binomial 95% CI.

    Consumes the WITHHELD arrays (final_detectors, obs_flip) -- this is the honest party's view, not the adversary's.
    """
    d, T = result["distance"], result["rounds"]
    if matching is None:
        matching = build_matching(d, T, noise)

    shots = result["detectors"].shape[0]
    syn = np.concatenate(
        [result["detectors"].reshape(shots, -1), result["final_detectors"]], axis=1
    ).astype(np.uint8)

    pred = matching.decode_batch(syn).reshape(shots).astype(np.uint8)
    err = (pred ^ result["obs_flip"]).astype(np.uint8)

    p = float(err.mean())
    se = math.sqrt(max(p * (1.0 - p), 0.0) / shots)
    return {"p_logical": p, "ci95": (max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)), "shots": shots}
