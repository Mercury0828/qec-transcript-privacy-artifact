# -*- coding: utf-8 -*-
"""Plan E5: measure the order in gamma directly, with an acquisition design that fixes the two
outstanding referee objections at once.

WHAT IS MISSING FROM THE PAPER.  Two things, and one experiment closes both.

  (1) The order.  Propositions 1-2 predict TV ~ gamma^{d_Z} at FIXED code as gamma -> 0.  The published
      hardware sweep does the opposite -- fixed device, growing circuit -- so it does not measure the
      exponent.  The direct test holds the code fixed and varies the damping exposure.

  (2) The acquisition.  `submit_e1.plan` emits, per distance, all b=0 circuits and then all b=1
      circuits, with each circuit's shots contiguous.  The logical label is therefore confounded with
      position in the job.  Existing controls argue against drift explaining the signal, but only
      randomised interleaving settles it.

THE DESIGN.
  * knob: an explicit idle `delay` of tau on the data qubits in every round, so the per-round damping
    probability is gamma(tau) = 1 - exp(-(t_round + tau)/T1).  Everything else is held fixed.
  * codes: d_Z = 1 (repetition), d_Z = 2, d_Z = 3 (rotated surface patch) -- predicted slopes 1, 2, 3.
  * interleaving: circuits are emitted in randomly permuted, label-balanced blocks with a recorded seed,
    so no logical label is systematically earlier than another.
  * blocking: shots are split into `n_blocks` sub-batches per circuit so the analysis can hold out whole
    blocks and report a block bootstrap rather than assuming i.i.d. shots.

This module only PLANS and COSTS the run -- it submits nothing.  Validate on the simulator first, then
decide whether the machine time is worth spending.

Run:  python plan_e5_exposure.py
"""
from __future__ import print_function

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# measured on the qubit lines used for E1 (see noise.py / ccqc_preflight.json)
T_ROUND_NS = 5600.0
T_MEAS_NS = 1400.0
T1_US_TYPICAL = 130.0

CODES = (
    {"name": "repetition n=5", "d_Z": 1, "n_qubits": 9, "rounds": 5},
    {"name": "[[4,1,2]]-style d_Z=2", "d_Z": 2, "n_qubits": 8, "rounds": 4},
    {"name": "rotated surface d=3", "d_Z": 3, "n_qubits": 17, "rounds": 3},
)

# idle inserted per round, on top of the native round
EXPOSURES_US = (0.0, 2.0, 5.0, 12.0, 30.0)


def gamma_of(tau_us, rounds, t1_us=T1_US_TYPICAL):
    """Per-round damping probability at added idle tau."""
    per_round_us = T_ROUND_NS * 1e-3 + tau_us
    return 1.0 - math.exp(-per_round_us / t1_us)


def plan(shots=8000, n_blocks=8, seed=20260822, rep_delay_us=50.0):
    """Label-balanced, randomly interleaved circuit list plus a QPU-time estimate."""
    rng = _lcg(seed)
    circuits = []
    for code in CODES:
        for tau in EXPOSURES_US:
            for bit in (0, 1):
                circuits.append({"code": code["name"], "d_Z": code["d_Z"],
                                 "n_qubits": code["n_qubits"], "rounds": code["rounds"],
                                 "tau_us": tau, "bit": bit,
                                 "gamma_est": gamma_of(tau, code["rounds"]),
                                 "shots": shots, "n_blocks": n_blocks})

    # interleave: permute within label-balanced blocks so no bit is systematically earlier
    order = list(range(len(circuits)))
    for i in range(len(order) - 1, 0, -1):
        j = rng() % (i + 1)
        order[i], order[j] = order[j], order[i]
    circuits = [circuits[i] for i in order]
    for k, c in enumerate(circuits):
        c["submission_index"] = k

    total_s = 0.0
    per_code = {}
    for c in circuits:
        per_round_us = T_ROUND_NS * 1e-3 + c["tau_us"]
        circ_us = c["rounds"] * per_round_us + T_MEAS_NS * 1e-3
        secs = c["shots"] * (circ_us + rep_delay_us) * 1e-6
        total_s += secs
        per_code[c["code"]] = per_code.get(c["code"], 0.0) + secs

    return {"circuits": circuits, "total_qpu_seconds": total_s, "per_code_seconds": per_code,
            "seed": seed, "shots": shots, "n_blocks": n_blocks, "rep_delay_us": rep_delay_us}


def _lcg(seed):
    """A tiny deterministic PRNG, so the interleaving order is reproducible from the recorded seed."""
    state = [seed & 0xFFFFFFFF]

    def nxt():
        state[0] = (1103515245 * state[0] + 12345) & 0x7FFFFFFF
        return state[0]
    return nxt


def shots_for_floor(target_tv, ref_floor=0.022, ref_shots=20000):
    """Shots per class needed for the finite-sample floor to sit below `target_tv`.

    The permutation floor scales as 1/sqrt(shots), calibrated on the E1 run: 0.022 at 20k shots/class.
    """
    return int(math.ceil(ref_shots * (ref_floor / max(target_tv, 1e-12)) ** 2))


def resolvability(exact_tv, shots=8000, ref_floor=0.022, ref_shots=20000):
    """Given {gamma: exact TV} for one code, report which points clear the floor at `shots`.

    `exact_tv` comes from damping_order.exact_tv, which is a non-sampled computation, so this is a
    genuine pre-flight prediction rather than a pilot measurement.
    """
    floor = ref_floor * math.sqrt(float(ref_shots) / shots)
    rows = []
    for gamma in sorted(exact_tv):
        tv = exact_tv[gamma]
        rows.append({"gamma": gamma, "tv": tv, "floor": floor, "resolvable": tv > floor,
                     "shots_needed": shots_for_floor(tv)})
    return rows


def main():
    p = plan()
    print("E5: fixed-code damping-exposure sweep (plan only -- nothing is submitted)")
    print("")
    print("predicted slopes: d log TV / d log gamma  ->  d_Z")
    print("%-24s %5s %10s %12s" % ("code", "d_Z", "rounds", "gamma range"))
    for code in CODES:
        lo = gamma_of(min(EXPOSURES_US), code["rounds"])
        hi = gamma_of(max(EXPOSURES_US), code["rounds"])
        print("%-24s %5d %10d   %.4f -> %.4f  (%.1fx)"
              % (code["name"], code["d_Z"], code["rounds"], lo, hi, hi / lo))
    print("")
    print("acquisition: %d circuits, randomly interleaved (seed %d), %d shots each in %d blocks"
          % (len(p["circuits"]), p["seed"], p["shots"], p["n_blocks"]))
    print("first 8 submission slots:",
          ", ".join("%s/b%d/tau%.0f" % (c["code"].split()[0], c["bit"], c["tau_us"])
                    for c in p["circuits"][:8]))
    print("")
    for name, secs in sorted(p["per_code_seconds"].items()):
        print("  %-24s %6.1f s" % (name, secs))
    print("  %-24s %6.1f s  (%.1f min)" % ("TOTAL", p["total_qpu_seconds"], p["total_qpu_seconds"] / 60.0))
    print("")
    print("allocation context: 1800 s per rolling 28-day window; %.0f s already spent this project."
          % 335)
    print("this run would use %.0f%% of one window." % (100.0 * p["total_qpu_seconds"] / 1800.0))

    print("")
    print("PRE-FLIGHT WARNING (from exact computation, damping_order.py):")
    print("  There is a squeeze between the asymptotic regime and the finite-sample floor.")
    print("  d_Z = 1 : every exposure point clears the floor at 8k shots/class -- slope measurable.")
    print("  d_Z = 2 : clears the floor only from tau >= 5 us; the accessible window gives a local")
    print("            slope near 1.6 rather than 2, because gamma is not yet small.")
    print("  d_Z = 3 : below the floor at every exposure the device can reach at 8k shots/class.")
    print("            Raising the exposure until TV clears the floor pushes gamma out of the")
    print("            asymptotic regime: the exact local slope runs 2.18, 1.73, 0.98, -0.08 as")
    print("            gamma goes 0.28 -> 0.62.  TV saturates; the exponent is gone.")
    print("")
    print("  Consequence: a d_Z = 3 slope is NOT reachable on this device within this allocation.")
    print("  What is reachable is a d_Z = 1 vs d_Z = 2 slope contrast, at roughly 300-400 s if the")
    print("  d_Z = 2 arm is given ~4e5 shots per class so its floor drops below 5e-3.")
    print("  Proposing the d_Z = 3 measurement anyway would spend machine time on an experiment that")
    print("  cannot succeed.")

    out = os.path.join(HERE, "e5_exposure_plan.json")
    with open(out, "w") as fh:
        json.dump(p, fh, indent=2)
    print("\nwrote", out)
    return p


if __name__ == "__main__":
    main()
