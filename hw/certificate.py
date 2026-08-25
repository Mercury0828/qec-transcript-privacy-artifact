"""
E4 -- evaluate the theorem's own convergence condition on measured device rates.

WHAT THIS IS FOR. The manuscript's Theorem 1 gives TV <= C_0 poly(d,T) theta^{d/l*} with theta = a = e nu K_rod
etabar, valid when the Kotecky-Preiss smallness ea < 1 holds. Methods already concedes that "at the simulated rates
that smallness is not met". Nobody has ever put a real device's numbers into it. That is what this module does, and
the answer -- by how many multiples today's hardware misses the condition -- is a quantitative, checkable statement
about the gap between the theorem and the machine. It is more useful to a reader than a bound quoted without ever
being evaluated.

THE CHAIN, STRAIGHT OUT OF METHODS.

    eps_0   = eps_dep + eps_meas + eps_reset + eps_coh + eps_xtalk + eps_leak   local non-identity branch weights
    etabar  = exp(c_blk * eps_0) - 1
    nu      <= e * Delta                                    Delta = detector-graph degree
    a       = theta = e * nu * K_rod * etabar
    converges when  e * a < 1
    then    TV <= C_0 * poly(d,T) * theta^{d / l*}

THE CONSTANTS PROBLEM, AND HOW IT IS HANDLED HONESTLY. c_blk, K_rod and C_0 are model constants the manuscript
introduces but never assigns numbers to. Inventing values would make the certificate meaningless. Instead this
module evaluates the condition in the MOST GENEROUS admissible case -- c_blk = K_rod = 1, the smallest values the
derivation allows -- so the resulting requirement on eps_0 is an UPPER bound on what any honest choice of constants
would demand. If the device misses the condition even then, it misses it for every choice, and that conclusion is
constant-free. `sensitivity()` sweeps the constants so the reader can see how the requirement moves.

WHAT IT DOES NOT DO. It does not certify privacy. When ea >= 1 the cluster expansion is not known to converge and
the theorem says nothing -- which is not the same as the transcript leaking. The operational evidence in that regime
is the measured distinguishing advantage from E1/E2, and this module prints the two side by side rather than letting
a non-convergent bound stand in for a measurement.
"""
from __future__ import annotations

import math

from noise import DeviceNoise

E = math.e


def epsilon_components(device: DeviceNoise, coherent_angle=0.0, rounds_per_gadget=1):
    """Local non-identity branch weights per syndrome-extraction gadget, from a measured DeviceNoise.

    Amplitude damping is charged to eps_dep, where it usually dominates: it is a local non-identity branch like any
    other as far as the polymer expansion is concerned, and on a real device it is the largest single term.
    """
    eps_dep = (device.gamma_down + device.gamma_up + device.p_idle_sym + 2.0 * device.p_2q) * rounds_per_gadget
    eps_meas = (device.p_ro_01 + device.p_ro_10) * rounds_per_gadget
    eps_reset = device.p_reset_residual * rounds_per_gadget
    eps_coh = 2.0 * abs(math.sin(coherent_angle / 2.0))
    eps_xtalk = (device.p_exc_ancilla + device.p_exc_data) * rounds_per_gadget
    eps_leak = device.p_leak * rounds_per_gadget
    return {"eps_dep": eps_dep, "eps_meas": eps_meas, "eps_reset": eps_reset, "eps_coh": eps_coh,
            "eps_xtalk": eps_xtalk, "eps_leak": eps_leak,
            "eps_0": eps_dep + eps_meas + eps_reset + eps_coh + eps_xtalk + eps_leak}


def polymer_activity(eps_0, detector_degree, c_blk=1.0, k_rod=1.0):
    """(etabar, nu, a) from eps_0 and the detector-graph degree, at the given model constants."""
    etabar = math.expm1(c_blk * eps_0)
    nu = E * detector_degree
    return etabar, nu, E * nu * k_rod * etabar


def required_eps0(detector_degree, c_blk=1.0, k_rod=1.0):
    """Largest eps_0 for which the Kotecky-Preiss condition e*a < 1 can hold, at the given constants.

    Solving e * (e * nu * K_rod * (exp(c_blk eps_0) - 1)) = 1 for eps_0.
    """
    nu = E * detector_degree
    bracket = 1.0 / (E * E * nu * k_rod)
    if bracket <= -1.0:
        return 0.0
    return math.log1p(bracket) / c_blk


def evaluate(device: DeviceNoise, distance, rounds, detector_degree=12, ell_star=None,
             c_blk=1.0, k_rod=1.0, c0=1.0, coherent_angle=0.0, measured_tv_lower=None):
    """Full certificate for one device and one code point.

    `detector_degree` is the space-time degree of the detector graph; 12 is the rotated surface code's order (four
    space neighbours per check, two time neighbours, times the two check types). `ell_star` is the maximum number
    of data qubits one detecting cell covers -- Methods puts it at order the check weight times the temporal
    extent; it defaults to 4 * 3 = 12 for a weight-4 check over three rounds. Both are reported, because the
    exponent d / ell_star is where a reader's disagreement with the model would show up.
    """
    ell_star = ell_star if ell_star is not None else 12.0
    parts = epsilon_components(device, coherent_angle=coherent_angle)
    etabar, nu, a = polymer_activity(parts["eps_0"], detector_degree, c_blk=c_blk, k_rod=k_rod)
    kp = E * a
    needed = required_eps0(detector_degree, c_blk=c_blk, k_rod=k_rod)

    result = {
        "device": device.name, "distance": distance, "rounds": rounds,
        "detector_degree": detector_degree, "ell_star": ell_star,
        "constants": {"c_blk": c_blk, "K_rod": k_rod, "C_0": c0, "nu": nu},
        **parts,
        "etabar": etabar, "a": a, "kotecky_preiss_ea": kp, "converges": bool(kp < 1.0),
        "required_eps_0": needed,
        "eps_0_excess_factor": parts["eps_0"] / needed if needed > 0 else float("inf"),
    }

    if result["converges"]:
        poly = float(distance ** 2 * rounds)              # the anchor-cell count, Theta(d^3) at T = Theta(d)
        result["bound_tv"] = c0 * poly * a ** (distance / ell_star)
        result["bound_is_trivial"] = result["bound_tv"] >= 1.0
    else:
        result["bound_tv"] = None
        result["bound_is_trivial"] = None
        result["note"] = ("Kotecky-Preiss smallness fails, so the cluster expansion is not known to converge and "
                          "the theorem is silent here. That is NOT a statement that the transcript leaks; the "
                          "evidence in this regime is the measured distinguishing advantage.")

    if measured_tv_lower is not None:
        result["measured_tv_lower"] = measured_tv_lower
        if result["bound_tv"] is not None:
            result["bound_respected"] = bool(measured_tv_lower <= result["bound_tv"])
    return result


def sensitivity(device: DeviceNoise, detector_degree=12, constants=(0.5, 1.0, 2.0, 4.0)):
    """How the requirement on eps_0 moves as the model constants move, against the device's measured eps_0."""
    eps_0 = epsilon_components(device)["eps_0"]
    rows = []
    for c in constants:
        for k in constants:
            needed = required_eps0(detector_degree, c_blk=c, k_rod=k)
            rows.append({"c_blk": c, "K_rod": k, "required_eps_0": needed,
                         "measured_eps_0": eps_0,
                         "excess_factor": eps_0 / needed if needed > 0 else float("inf")})
    return rows


def bound_crossover_distance(eps_0, detector_degree=12, ell_star=12.0, c_blk=1.0, k_rod=1.0, c0=1.0,
                             max_distance=4000):
    """Smallest odd distance at which the closed bound C_0 * d^2 * T * theta^{d/l*} drops below 1, with T = d.

    A bound of 10^6 is not a privacy guarantee; TV is at most 1 by definition, so the theorem says nothing
    operational until its right-hand side crosses one. Asking WHERE it crosses is a different and more useful
    question than asking whether the expansion converges, and the two have very different answers: an error rate
    can satisfy Kotecky-Preiss comfortably and still need a distance no one is planning to build.

    Returns None when the smallness condition fails (no bound to evaluate) or when no distance below
    `max_distance` works. C_0 and l* are model choices, not measured quantities -- vary them and watch this move.
    """
    _, _, a = polymer_activity(eps_0, detector_degree, c_blk=c_blk, k_rod=k_rod)
    if E * a >= 1.0 or a <= 0.0:
        return None
    for distance in range(3, max_distance + 1, 2):
        if c0 * distance ** 3 * a ** (distance / ell_star) < 1.0:
            return distance
    return None


def error_budget_target(device: DeviceNoise, detector_degree=12, c_blk=1.0, k_rod=1.0):
    """What each noise term would have to fall to for the bound to become usable, keeping their present ratios.

    A device engineer's version of the certificate: not "you are 30x away" but "here is the per-channel budget".
    """
    parts = epsilon_components(device)
    needed = required_eps0(detector_degree, c_blk=c_blk, k_rod=k_rod)
    if parts["eps_0"] <= 0:
        return {}
    scale = needed / parts["eps_0"]
    return {"scale_factor": scale,
            "targets": {k: v * scale for k, v in parts.items() if k != "eps_0"},
            "current": {k: v for k, v in parts.items() if k != "eps_0"},
            "required_eps_0": needed, "measured_eps_0": parts["eps_0"]}


if __name__ == "__main__":
    import noise as noise_mod

    print("E4 certificate -- the theorem's convergence condition on representative device rates")
    print("Constants at their most generous admissible values (c_blk = K_rod = 1), so the requirement on eps_0")
    print("below is an UPPER bound on what any honest choice would demand.\n")

    for name in ("heron_typical", "eagle_typical"):
        device = noise_mod.PRESETS[name]
        report = evaluate(device, distance=11, rounds=11)
        print("{}  (d=11, T=11, detector degree {})".format(name, report["detector_degree"]))
        for key in ("eps_dep", "eps_meas", "eps_reset", "eps_xtalk", "eps_leak"):
            print("     {:<10} {:.4e}".format(key, report[key]))
        print("     {:<10} {:.4e}".format("eps_0", report["eps_0"]))
        print("     etabar = {:.4e}   nu = {:.2f}   a = {:.4e}   e*a = {:.3f}  -> {}".format(
            report["etabar"], report["constants"]["nu"], report["a"], report["kotecky_preiss_ea"],
            "CONVERGES" if report["converges"] else "does NOT converge"))
        print("     required eps_0 < {:.3e};  measured is {:.1f}x too large".format(
            report["required_eps_0"], report["eps_0_excess_factor"]))
        budget = error_budget_target(device)
        print("     to reach it, every channel must fall by {:.1f}x, e.g. eps_dep {:.2e} -> {:.2e}\n".format(
            1.0 / budget["scale_factor"], budget["current"]["eps_dep"], budget["targets"]["eps_dep"]))

    print("sensitivity of the requirement to the model constants (heron_typical):")
    print("   c_blk  K_rod   required eps_0   excess factor")
    for row in sensitivity(noise_mod.PRESETS["heron_typical"]):
        print("   {:<6.1f} {:<6.1f} {:<15.3e} {:.1f}x".format(
            row["c_blk"], row["K_rod"], row["required_eps_0"], row["excess_factor"]))
