"""
E1-c -- measure the four noise parameters the backend does not report, so the E4 certificate has real inputs.

noise.DeviceNoise.from_backend() fills in T1, readout error, gate error and durations from the calibration the
provider publishes. Four quantities it needs are NOT published, and all four are on the logical-state-DEPENDENT
side of the model, which is to say they are exactly the ones that decide whether H1* survives:

    n_thermal        residual excited-state population. Sets gamma_up, hence the size of the |0_L> side of the
                     asymmetry. Reported as zero by no one; assumed as 0.01 by the presets, which is a guess.
    p_reset_residual population left in |1> after reset. A state-dependent ancilla error.
    p_exc_ancilla    extra ancilla error when its data partner is excited (static-ZZ / crosstalk). This is a
                     second, independent H1* violation channel with a different signature from T1.
    p_leak           |1> -> |2>, unreachable from |0>, therefore state dependent by construction.

Each is measured by a short circuit family here, and `fit_device_noise()` assembles the results into a DeviceNoise
that can be handed straight to the theorem's bound.

TWO HONEST LIMITS, both of which belong in the paper rather than in a footnote:

  * Preparation and readout errors are not separable by these circuits alone. P(1 | prepared |0>) mixes a readout
    misassignment with a genuine preparation failure, and this module reports the combination. That is the right
    conservative choice for a privacy claim -- both contribute to what an adversary sees -- but it means p_ro_01
    here is an upper bound on the readout term alone.
  * The leakage number is a PROXY AND AN UPPER BOUND, not a measurement of the leakage rate. With two-level
    readout, a |2> state cannot be identified directly; what the repeated-measurement circuit detects is
    anomalous 0 -> 1 transitions in excess of the thermal rate, which leakage produces but so do measurement-
    induced excitation and readout error correlations. Quote it as a bound. Do not call it p_leak in the text.
"""
from __future__ import annotations

import math

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from noise import DeviceNoise


# ------------------------------------------------------------------------------------------------ circuits
def _line_circuit(n, name):
    qr = QuantumRegister(n, "q")
    circ = QuantumCircuit(qr, name=name)
    return circ, qr


def readout_calibration_circuits(n_qubits):
    """Two circuits: all qubits prepared |0>, and all prepared |1>. Marginals give p_ro_01 and p_ro_10."""
    out = []
    for bit in (0, 1):
        circ, qr = _line_circuit(n_qubits, "rocal_b{}".format(bit))
        circ.add_register(ClassicalRegister(n_qubits, "c"))
        if bit:
            circ.x(qr)
        circ.barrier()
        circ.measure(range(n_qubits), range(n_qubits))
        out.append(("readout", bit, circ))
    return out


def t1_circuits(n_qubits, delays_ns):
    """X, wait, measure. Fitting P(1) against the delay gives T1 per qubit, a cross-check on the calibration."""
    out = []
    for delay in delays_ns:
        circ, qr = _line_circuit(n_qubits, "t1_{}ns".format(int(delay)))
        circ.add_register(ClassicalRegister(n_qubits, "c"))
        circ.x(qr)
        circ.barrier()
        if delay > 0:
            circ.delay(int(delay), qr, unit="ns")
        circ.barrier()
        circ.measure(range(n_qubits), range(n_qubits))
        out.append(("t1", float(delay), circ))
    return out


def thermal_population_circuits(n_qubits, equilibration_ns):
    """Reset, wait much longer than T1, measure. The residual P(1) is the thermal population, after correction."""
    circ, qr = _line_circuit(n_qubits, "nth_{}ns".format(int(equilibration_ns)))
    circ.add_register(ClassicalRegister(n_qubits, "c"))
    circ.reset(qr)
    circ.barrier()
    circ.delay(int(equilibration_ns), qr, unit="ns")
    circ.barrier()
    circ.measure(range(n_qubits), range(n_qubits))
    return [("thermal", float(equilibration_ns), circ)]


def reset_residual_circuits(n_qubits, n_resets=(1, 2)):
    """X, then k resets, then measure immediately. Residual P(1) is what reset leaves behind."""
    out = []
    for k in n_resets:
        circ, qr = _line_circuit(n_qubits, "reset{}".format(k))
        circ.add_register(ClassicalRegister(n_qubits, "c"))
        circ.x(qr)
        circ.barrier()
        for _ in range(k):
            circ.reset(qr)
        circ.barrier()
        circ.measure(range(n_qubits), range(n_qubits))
        out.append(("reset", int(k), circ))
    return out


def spectator_circuits(n_data_pairs, rounds=8):
    """Ancilla error rate with its data partners held in |00> versus |11>.

    Layout per unit: data - ancilla - data, i.e. the same three-qubit motif the repetition code uses. In both
    settings the ideal ancilla outcome is 0 (the parity of |00> and of |11> is even), so any difference in the
    ancilla error rate between the two is an excitation-dependent gate error and nothing else. That is exactly
    p_exc_ancilla, and it is measured per round over `rounds` repetitions to get the per-round rate.
    """
    n = 3 * n_data_pairs
    out = []
    for spectator_bit in (0, 1):
        circ, qr = _line_circuit(n, "spect_b{}".format(spectator_bit))
        cregs = [ClassicalRegister(n_data_pairs, "r{}".format(t)) for t in range(rounds)]
        for creg in cregs:
            circ.add_register(creg)
        data = [(3 * u, 3 * u + 2) for u in range(n_data_pairs)]
        anc = [3 * u + 1 for u in range(n_data_pairs)]
        if spectator_bit:
            for lo, hi in data:
                circ.x(lo)
                circ.x(hi)
        circ.barrier()
        for t in range(rounds):
            circ.reset(anc)
            for (lo, _), a in zip(data, anc):
                circ.cx(lo, a)
            circ.barrier()
            for (_, hi), a in zip(data, anc):
                circ.cx(hi, a)
            circ.barrier()
            circ.measure(anc, cregs[t])
            circ.barrier()
        out.append(("spectator", spectator_bit, circ))
    return out


def leakage_proxy_circuits(n_qubits, n_measurements=12):
    """Prepare |1>, then measure repeatedly WITHOUT reset.

    Under relaxation alone the record is monotone: once a qubit reads 0 it stays 0 up to the thermal rate and
    readout error. Excess 0 -> 1 transitions late in the record are the proxy for leakage. Upper bound only.
    """
    circ, qr = _line_circuit(n_qubits, "leakproxy")
    cregs = [ClassicalRegister(n_qubits, "m{}".format(k)) for k in range(n_measurements)]
    for creg in cregs:
        circ.add_register(creg)
    circ.x(qr)
    circ.barrier()
    for k in range(n_measurements):
        circ.measure(range(n_qubits), cregs[k])
        circ.barrier()
    return [("leakage", n_measurements, circ)]


def all_circuits(n_qubits, t1_guess_us=200.0, n_data_pairs=3):
    """The full E1-c battery. Cheap: a few tens of circuits, each a handful of QPU seconds."""
    delays = [0.0] + [t1_guess_us * 1e3 * f for f in (0.25, 0.5, 1.0, 1.5, 2.5)]
    return (readout_calibration_circuits(n_qubits)
            + t1_circuits(n_qubits, delays)
            + thermal_population_circuits(n_qubits, 5.0 * t1_guess_us * 1e3)
            + reset_residual_circuits(n_qubits)
            + spectator_circuits(n_data_pairs)
            + leakage_proxy_circuits(n_qubits))


# ------------------------------------------------------------------------------------------------ analysis
def fit_readout(bits_prep0, bits_prep1):
    """Per-qubit (p_ro_01, p_ro_10) from the two calibration circuits. Includes preparation error; see module doc."""
    p01 = np.asarray(bits_prep0).mean(axis=0)
    p10 = 1.0 - np.asarray(bits_prep1).mean(axis=0)
    return {"p_ro_01": p01.tolist(), "p_ro_10": p10.tolist(),
            "p_ro_01_worst": float(p01.max()), "p_ro_10_worst": float(p10.max())}


def fit_t1(delays_ns, bits_by_delay):
    """Per-qubit T1 from a log-linear fit of the readout-uncorrected excited-state fraction."""
    delays = np.asarray(delays_ns, dtype=float)
    fractions = np.array([np.asarray(b).mean(axis=0) for b in bits_by_delay])       # (n_delays, n_qubits)
    t1s = []
    for q in range(fractions.shape[1]):
        y = fractions[:, q]
        usable = y > 0.02
        if usable.sum() < 3:
            t1s.append(None)
            continue
        slope = np.polyfit(delays[usable], np.log(y[usable]), 1)[0]
        t1s.append(float(-1e-3 / slope) if slope < 0 else None)                     # ns -> us
    finite = [t for t in t1s if t]
    return {"T1_us": t1s, "T1_us_min": float(min(finite)) if finite else None}


def fit_thermal(bits_equilibrated, p_ro_01, p_ro_10):
    """n_thermal from the equilibrated P(1), corrected for readout misassignment."""
    observed = np.asarray(bits_equilibrated).mean(axis=0)
    p01 = np.asarray(p_ro_01)
    p10 = np.asarray(p_ro_10)
    denom = np.clip(1.0 - p01 - p10, 1e-6, None)
    corrected = np.clip((observed - p01) / denom, 0.0, 1.0)
    return {"n_thermal": corrected.tolist(), "n_thermal_worst": float(corrected.max()),
            "observed_p1": observed.tolist()}


def fit_reset_residual(bits_after_reset, p_ro_01, p_ro_10):
    """Population left in |1> after reset, readout-corrected."""
    observed = np.asarray(bits_after_reset).mean(axis=0)
    denom = np.clip(1.0 - np.asarray(p_ro_01) - np.asarray(p_ro_10), 1e-6, None)
    corrected = np.clip((observed - np.asarray(p_ro_01)) / denom, 0.0, 1.0)
    return {"p_reset_residual": corrected.tolist(), "p_reset_residual_worst": float(corrected.max())}


def fit_spectator(bits_spec0, bits_spec1, rounds):
    """p_exc_ancilla from the ancilla error-rate difference between data |00> and data |11>.

    Both settings have even data parity, so the ideal ancilla outcome is 0 in both; the excess error rate in the
    excited setting is spread over the two CNOTs of a round, hence the factor of two.
    """
    err0 = float(np.asarray(bits_spec0).mean())
    err1 = float(np.asarray(bits_spec1).mean())
    excess = max(err1 - err0, 0.0)
    return {"ancilla_error_data00": err0, "ancilla_error_data11": err1,
            "excess_per_round": excess, "p_exc_ancilla": excess / 2.0,
            "rounds": int(rounds),
            "note": "difference of two error rates measured under identical ideal outcomes; "
                    "negative differences are clipped to zero and reported as such"}


def fit_leakage_bound(records, thermal_rate):
    """Upper bound on the leakage rate from anomalous 0 -> 1 transitions in a repeated-measurement record.

    `records` is (shots, n_measurements, n_qubits). Counts transitions from 0 to 1 after the first observed 0,
    subtracts the thermal expectation, and divides by the number of opportunities. UPPER BOUND: measurement-induced
    excitation and correlated readout error also produce such transitions.
    """
    rec = np.asarray(records)
    shots, n_meas, n_qubits = rec.shape
    rises = np.zeros(n_qubits)
    chances = np.zeros(n_qubits)
    for k in range(1, n_meas):
        was_zero = rec[:, k - 1, :] == 0
        rises += ((rec[:, k, :] == 1) & was_zero).sum(axis=0)
        chances += was_zero.sum(axis=0)
    rate = np.divide(rises, np.maximum(chances, 1))
    excess = np.clip(rate - float(thermal_rate), 0.0, None)
    return {"rise_rate": rate.tolist(), "leakage_upper_bound": excess.tolist(),
            "leakage_upper_bound_worst": float(excess.max()),
            "note": "UPPER BOUND, not a leakage-rate measurement; two-level readout cannot identify |2>"}


def fit_device_noise(measured, base: DeviceNoise, name=None):
    """Assemble the E1-c results into a DeviceNoise, keeping the backend-reported timings from `base`.

    `measured` is a dict with the outputs of the fit_* functions above. Every field this fills in replaces a guess
    with a measurement; anything absent stays at the base value and should be flagged as unmeasured in the paper.
    """
    from dataclasses import replace

    updates = {"name": name or (base.name + "+E1c")}
    if "readout" in measured:
        updates["p_ro_01"] = measured["readout"]["p_ro_01_worst"]
        updates["p_ro_10"] = measured["readout"]["p_ro_10_worst"]
    if "t1" in measured and measured["t1"].get("T1_us_min"):
        updates["T1_us"] = measured["t1"]["T1_us_min"]
    if "thermal" in measured:
        updates["n_thermal"] = measured["thermal"]["n_thermal_worst"]
    if "reset" in measured:
        updates["p_reset_residual"] = measured["reset"]["p_reset_residual_worst"]
    if "spectator" in measured:
        updates["p_exc_ancilla"] = measured["spectator"]["p_exc_ancilla"]
    if "leakage" in measured:
        updates["p_leak"] = measured["leakage"]["leakage_upper_bound_worst"]

    device = replace(base, **updates)
    provenance = {
        "measured": sorted(k for k in ("readout", "t1", "thermal", "reset", "spectator", "leakage")
                           if k in measured),
        "inherited_from_backend": ["t_2q_ns", "t_meas_ns", "t_reset_ns", "p_2q"],
        "still_unmeasured": [f for f in ("p_exc_data", "p_seep") if True],
        "leakage_is_upper_bound": "leakage" in measured,
    }
    return device, provenance


def self_test():
    """Round-trip the analysis on synthetic data with known parameters, so the fits are checked before machine time."""
    rng = np.random.default_rng(0)
    n_q, shots = 5, 20000
    truth = {"p01": 0.008, "p10": 0.020, "n_th": 0.013, "reset_res": 0.004, "p_exc": 0.0012}

    prep0 = (rng.random((shots, n_q)) < truth["p01"]).astype(np.uint8)
    prep1 = (rng.random((shots, n_q)) >= truth["p10"]).astype(np.uint8)
    readout = fit_readout(prep0, prep1)

    true_p1 = truth["n_th"] * (1 - truth["p01"] - truth["p10"]) + truth["p01"]
    equil = (rng.random((shots, n_q)) < true_p1).astype(np.uint8)
    thermal = fit_thermal(equil, readout["p_ro_01"], readout["p_ro_10"])

    true_reset = truth["reset_res"] * (1 - truth["p01"] - truth["p10"]) + truth["p01"]
    after = (rng.random((shots, n_q)) < true_reset).astype(np.uint8)
    reset = fit_reset_residual(after, readout["p_ro_01"], readout["p_ro_10"])

    base_err, rounds = 0.004, 8
    s0 = (rng.random((shots, rounds, 3)) < base_err).astype(np.uint8)
    s1 = (rng.random((shots, rounds, 3)) < base_err + 2 * truth["p_exc"]).astype(np.uint8)
    spect = fit_spectator(s0, s1, rounds)

    return {
        "truth": truth,
        "recovered": {
            "p01": readout["p_ro_01_worst"], "p10": readout["p_ro_10_worst"],
            "n_th": thermal["n_thermal_worst"], "reset_res": reset["p_reset_residual_worst"],
            "p_exc": spect["p_exc_ancilla"],
        },
    }


if __name__ == "__main__":
    result = self_test()
    print("E1-c analysis self-test (worst-qubit aggregation, so recovered >= truth by construction)")
    for key, true_value in result["truth"].items():
        got = result["recovered"][key]
        print("   {:<10} truth={:<10.5f} recovered={:<10.5f} ratio={:.2f}".format(
            key, true_value, got, got / true_value if true_value else float("nan")))
    circuits = all_circuits(9)
    print("\nbattery: {} circuits".format(len(circuits)))
    for kind, param, circ in circuits:
        print("   {:<10} param={:<10} qubits={:<3} depth={:<4} clbits={}".format(
            kind, str(param)[:10], circ.num_qubits, circ.depth(), circ.num_clbits))
