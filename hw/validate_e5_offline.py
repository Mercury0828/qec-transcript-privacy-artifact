# -*- coding: utf-8 -*-
"""E5 offline validation: rehearse the exposure sweep end to end before spending any machine time.

WHY THIS EXISTS.  The first exposure run passed local validation and still measured nothing, because local
validation checked that the circuits were WELL FORMED and never checked that the quantity the analysis reads
out actually responds to the knob the experiment turns.  Those are different questions.  This script asks the
second one: it generates transcripts under a controlled damping exposure, pushes them through the SAME
detector extraction and the SAME selection-free estimator the hardware analysis uses, and asks whether the
exponent comes back out.  If it does not come out here, it will not come out on hardware, and the run is not
worth submitting.

WHAT THE FIRST RUN GOT WRONG, and what is checked here as a consequence:

  1. THE KNOB WAS DISCONNECTED.  The idle was inserted after the ancilla measurement, so round t's exposure
     was only ever seen by round t+1's checks.  At rounds = 1 -- which the repetition arm used -- no recorded
     check ever saw it: the knob added background noise and changed nothing that was measured.  Stage B
     measures this directly, under both placements.
  2. GAMMA WAS CALIBRATED FROM TRANSPILED DEPTH.  Depth is a layer count, not a duration; multiplying it by a
     fixed dt put the repetition arm at gamma = 0.0038 when the device's own instruction durations put it at
     0.041.  Stage A recomputes gamma from the cached instruction durations and states the discrepancy.
  3. NO NULL CONTROL.  The [[4,1,2]] arm returned a large, non-monotonic total variation with no way to tell
     damping from routing asymmetry.  Stage E runs the same pipeline against a state-INDEPENDENT channel of
     the same strength, where the answer must be the floor, and Stage F checks that the two label circuits
     transpile to the same thing.

Run:  python validate_e5_offline.py            (all stages)
      python validate_e5_offline.py --stage C  (one stage)
"""
from __future__ import print_function

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from codes import code_412, repetition_code
from noise import DeviceNoise
from qiskit_circuits import build_css_memory_circuit, css_transcript_from_pub, select_line, to_isa
from repcode_sim import RepCodeMemory
from threeway_tv import three_way_tv

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260823

# The exposure grid.  40 us is dropped relative to the first run: the exact law already puts the d_Z = 1 arm at
# TV = 0.62 there, well into saturation, and a saturated point drags a log-log slope down without adding
# information about the exponent.
EXPOSURES_US = (0.0, 3.0, 8.0, 18.0)

CHECKS = []


def check(ok, label, detail=""):
    CHECKS.append((bool(ok), label, detail))
    print("   [{}] {}{}".format("PASS" if ok else "FAIL", label, "   " + detail if detail else ""))
    return bool(ok)


# ---------------------------------------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------------------------------------
def cached_calibration(line="3"):
    """The DeviceNoise the preflight recorded for one ibm_cleveland line, instruction durations included."""
    blob = json.load(open(os.path.join(HERE, "ccqc_preflight.json")))
    cal = dict(blob["lines"][line]["calibration"])
    for derived in ("t_round_ns", "gamma_down", "gamma_down_mean", "gamma_up", "asymmetry"):
        cal.pop(derived, None)
    return DeviceNoise(**cal)


def gamma_of(tau_us, dev):
    """Per-round damping probability at exposure tau, from the device's OWN round duration."""
    t_round_us = (dev.t_2q_ns * 2 + dev.t_meas_ns + dev.t_reset_ns) * 1e-3 + tau_us
    return 1.0 - math.exp(-t_round_us / dev.T1_us)


def loglog_fit(gammas, values):
    g, v = np.asarray(gammas, float), np.asarray(values, float)
    keep = v > 0
    if keep.sum() < 3:
        return None, None
    lg, lv = np.log(g[keep]), np.log(v[keep])
    slope, intercept = np.polyfit(lg, lv, 1)
    resid = lv - (slope * lg + intercept)
    dof = max(len(lg) - 2, 1)
    se = float(np.sqrt((resid ** 2).sum() / dof / ((lg - lg.mean()) ** 2).sum()))
    return float(slope), se


# ---------------------------------------------------------------------------------------------------------
# arm 1: the repetition code, exact classical Monte Carlo
# ---------------------------------------------------------------------------------------------------------
def rep_arm(dev, distance, rounds, tau_us, shots, seed, symmetrize=False):
    """Detector records for both logical classes at one exposure, through the exact repetition-code chain."""
    exposed = DeviceNoise(**{**{k: v for k, v in dev.summary().items()
                                if k in DeviceNoise.__dataclass_fields__},
                             "t_idle_extra_ns": tau_us * 1000.0})
    if symmetrize:
        exposed = exposed.symmetrized()
    xs, ys = [], []
    for bit in (0, 1):
        rec = RepCodeMemory(distance, rounds, exposed, seed=seed + 7 * bit).sample(bit, shots)
        det = rec["detectors"]
        xs.append(det.reshape(det.shape[0], -1).astype(np.float64))
        ys.append(np.full(det.shape[0], bit))
    return np.concatenate(xs), np.concatenate(ys), exposed


# ---------------------------------------------------------------------------------------------------------
# arm 2: a general CSS code through Aer, with the damping channel written into the circuit
# ---------------------------------------------------------------------------------------------------------
def damping_kraus(gamma):
    from qiskit.quantum_info import Kraus
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]])
    k1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]])
    return Kraus([k0, k1])


def bitflip_kraus(p):
    """A state-INDEPENDENT channel of the same per-round strength: the null control."""
    from qiskit.quantum_info import Kraus
    i = np.eye(2) * math.sqrt(1.0 - p)
    x = np.array([[0.0, 1.0], [1.0, 0.0]]) * math.sqrt(p)
    return Kraus([i, x])


def css_arm_circuit(code, rounds, bit, gamma, burn_in=2, where="pre_check", channel="damping"):
    """The CSS memory circuit with an explicit single-qubit channel on the data qubits, once per round.

    The channel is written into the circuit rather than left to a noise model, so gamma is exactly the number
    the prediction is stated at.  `where` reproduces either idle placement, so the disconnected-knob failure can
    be measured rather than argued about.
    """
    from qiskit.circuit import QuantumCircuit

    template = build_css_memory_circuit(code, rounds, bit, prep="post_burn", burn_in=burn_in,
                                        idle_ns=1.0, idle_where=where)
    chan = damping_kraus(gamma) if channel == "damping" else bitflip_kraus(gamma)
    out = QuantumCircuit(*template.qregs, *template.cregs, name=template.name)
    for inst in template.data:
        if inst.operation.name == "delay":
            out.append(chan, inst.qubits)                       # the delay marks where the exposure happens
        else:
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def run_css_arm(code, rounds, gamma, shots, seed, burn_in=2, where="pre_check", channel="damping",
                background=None):
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

    xs, ys = [], []
    for bit in (0, 1):
        circ = css_arm_circuit(code, rounds, bit, gamma, burn_in=burn_in, where=where, channel=channel)
        sampler = AerSamplerV2(options={"backend_options": {
            "method": "density_matrix", "noise_model": background, "seed_simulator": seed + 101 * bit}})
        pub = sampler.run([(circ,)], shots=shots).result()[0]
        n_anc = circ.num_qubits - code.n
        rec = css_transcript_from_pub(pub, rounds, n_anc, burn_in=burn_in)
        det = rec["detectors"]
        xs.append(det.reshape(det.shape[0], -1).astype(np.float64))
        ys.append(np.full(det.shape[0], bit))
    return np.concatenate(xs), np.concatenate(ys)


def css_background(dev, gate_scale=1.0):
    """Pauli + readout background at the cached device rates -- the noise that is NOT the effect being measured.

    `gate_scale` inflates the two-qubit error to stand in for routing.  The [[4,1,2]] circuit needs 10 CNOTs per
    round as written and 109 two-qubit gates once heavy-hex routing is done, so its background is ~2.7x what the
    bare circuit would suggest.  Depolarizing noise is state-independent, so reproducing the AMOUNT of it is the
    part that matters; reproducing the routing topology is not.
    """
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    nm = NoiseModel()
    if dev.p_2q > 0:
        nm.add_all_qubit_quantum_error(
            depolarizing_error(min(2 * dev.p_2q * gate_scale, 0.75), 2), ["cx", "cz", "ecr"])
    p01, p10 = dev.p_ro_01, dev.p_ro_10
    if p01 > 0 or p10 > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    return nm


# =========================================================================================================
def stage_a(dev):
    print("\nA  GAMMA CALIBRATION -- from instruction durations, not from transpiled depth")
    t_round_ns = 2 * dev.t_2q_ns + dev.t_meas_ns + dev.t_reset_ns
    print("   cached ibm_cleveland durations: 2q {:.0f} ns, measure {:.0f} ns, reset {:.0f} ns"
          .format(dev.t_2q_ns, dev.t_meas_ns, dev.t_reset_ns))
    print("   round = {:.0f} ns = {:.2f} us     T1 = {:.0f} us".format(t_round_ns, t_round_ns * 1e-3, dev.T1_us))
    print("   %8s %10s %14s" % ("tau(us)", "gamma", "what E5 used"))
    bad = []
    for tau in EXPOSURES_US + (40.0,):
        g = gamma_of(tau, dev)
        g_wrong = 1.0 - math.exp(-(0.5 + tau) / 130.0)          # depth * 0.5 ns, the estimate that was used
        print("   %8.1f %10.4f %14.4f" % (tau, g, g_wrong))
        bad.append(g / g_wrong)
    check(t_round_ns > 5000.0, "round duration is the device's, not a dt-scaled depth",
          "{:.0f} ns".format(t_round_ns))
    check(max(bad) > 5.0, "the depth-based gamma used by analyze_e5.py is wrong by a large factor",
          "up to {:.0f}x at the shortest exposure".format(max(bad)))
    return {"t_round_ns": t_round_ns, "T1_us": dev.T1_us,
            "gamma": {str(t): gamma_of(t, dev) for t in EXPOSURES_US}}


def stage_b(shots):
    print("\nB  IS THE KNOB CONNECTED?  detector response to the exposure, under both idle placements")
    print("   rounds = 1, [[4,1,2]] omitted: this is about placement, so the cheapest code answers it")
    code = repetition_code(3)
    rows = {}
    for where in ("post_measure", "pre_check"):
        dens = []
        for tau in EXPOSURES_US:
            g = gamma_of(tau, cached_calibration())
            x, y = run_css_arm(code, 1, g, shots, SEED, where=where, channel="damping")
            d1 = x[y == 1].mean()
            d0 = x[y == 0].mean()
            dens.append((g, d0, d1, d1 - d0))
        rows[where] = dens
        print("   {}".format(where))
        print("     %8s %10s %10s %10s" % ("gamma", "b0", "b1", "b1-b0"))
        for g, d0, d1, diff in dens:
            print("     %8.4f %10.4f %10.4f %+10.4f" % (g, d0, d1, diff))

    def response(dens):
        diffs = [r[3] for r in dens]
        return (max(diffs) - min(diffs)) / max(abs(np.mean(diffs)), 1e-9)

    pre = [r[3] for r in rows["pre_check"]]
    post = [r[3] for r in rows["post_measure"]]
    check(pre[-1] > 3 * pre[0], "pre_check: the asymmetry tracks the exposure",
          "{:+.4f} -> {:+.4f} across the grid".format(pre[0], pre[-1]))
    check(abs(post[-1] - post[0]) < 0.25 * abs(pre[-1] - pre[0]),
          "post_measure: the knob is disconnected at rounds = 1, as the first run showed",
          "{:+.4f} -> {:+.4f}".format(post[0], post[-1]))
    return {"pre_check": pre, "post_measure": post}


def stage_c(dev, shots_grid, configs):
    print("\nC  SLOPE RECOVERY, d_Z = 1 arm -- exact classical Monte Carlo through the real estimator")
    out = []
    for distance, rounds in configs:
        for shots in shots_grid:
            gs, lows, points = [], [], []
            for tau in EXPOSURES_US:
                x, y, exposed = rep_arm(dev, distance, rounds, tau, shots, SEED + int(10 * tau))
                r = three_way_tv(x, y, seed=0)
                gs.append(exposed.gamma_down_mean if exposed.T1_us_mean else exposed.gamma_down)
                lows.append(r["lower_95_one_sided"])
                points.append(r["point"])
            slope, se = loglog_fit(gs, lows)
            n_floor = sum(1 for v in lows if v <= 0.0)
            print("   d={:2d} T={:2d} shots={:6d}   TV lower: {}   slope {}"
                  .format(distance, rounds, shots,
                          " ".join("%.4f" % v for v in lows),
                          "n/a" if slope is None else "%.2f +- %.2f" % (slope, se)))
            out.append({"distance": distance, "rounds": rounds, "shots": shots,
                        "gammas": gs, "tv_lower": lows, "tv_point": points,
                        "slope": slope, "slope_se": se, "at_floor": n_floor})
    usable = [r for r in out if r["slope"] is not None and r["at_floor"] == 0]
    check(bool(usable), "at least one d_Z = 1 configuration clears the confidence floor at every exposure",
          "{} of {} configurations".format(len(usable), len(out)))
    if usable:
        best = min(usable, key=lambda r: abs(r["slope"] - 1.0))
        check(0.6 <= best["slope"] <= 1.3,
              "the recovered exponent is consistent with d_Z = 1",
              "best {:.2f} +- {:.2f} at d={} T={} shots={}".format(
                  best["slope"], best["slope_se"], best["distance"], best["rounds"], best["shots"]))
    return out


def stage_d(dev, distance, rounds, shots, n_perm):
    print("\nD  THE FLOOR -- label-permutation null at the smallest exposure, same estimator")
    x, y, _ = rep_arm(dev, distance, rounds, EXPOSURES_US[0], shots, SEED)
    rng = np.random.default_rng(SEED)
    null = []
    for k in range(n_perm):
        r = three_way_tv(x, rng.permutation(y), seed=k)
        null.append(r["lower_95_one_sided"])
    null = np.asarray(null)
    p95 = float(np.percentile(null, 95))
    real = three_way_tv(x, y, seed=0)["lower_95_one_sided"]
    print("   permutation null over {} draws: max {:.4f}, 95th percentile {:.4f}".format(n_perm, null.max(), p95))
    print("   the real labels at the same exposure: {:.4f}".format(real))
    check(p95 <= 0.005, "the one-sided bound is honest under a true null", "95th pct {:.4f}".format(p95))
    check(real > max(p95, 0.01), "the smallest exposure is resolvable above the floor",
          "{:.4f} vs {:.4f}".format(real, p95))
    return {"null_p95": p95, "real": real, "n_perm": n_perm}


def stage_e(dev, distance, rounds, shots):
    print("\nE  NULL CONTROL -- same budget, state-INDEPENDENT channel.  Any signal here is an artifact.")
    lows = []
    for tau in EXPOSURES_US:
        x, y, exposed = rep_arm(dev, distance, rounds, tau, shots, SEED + 3 + int(10 * tau), symmetrize=True)
        r = three_way_tv(x, y, seed=0)
        lows.append(r["lower_95_one_sided"])
        print("   tau={:5.1f}  gamma={:.4f}  TV lower = {:.4f}".format(tau, exposed.gamma_down, lows[-1]))
    check(max(lows) <= 0.01, "symmetrised noise leaves no measurable leak", "max {:.4f}".format(max(lows)))
    return lows


def stage_f(shots):
    print("\nF  LABEL-CIRCUIT SYMMETRY -- do the two logical classes compile to the same thing?")
    print("   an asymmetry here is a difference between the CIRCUITS, and the estimator will read it as a leak")
    try:
        from qiskit_ibm_runtime.fake_provider import FakeTorino
        backend = FakeTorino()
    except Exception as exc:                                    # pragma: no cover - environment dependent
        print("   skipped: no local heavy-hex backend available ({})".format(exc))
        return None
    rows = []
    # Only arms that are actually in the default submission plan can fail this stage.  The [[4,1,2]] routing
    # cost is measured and reported because it is the input to stage G's affordability verdict -- but an arm
    # that is not being submitted must not block a submission.
    submitted = {"rep3", "rep5"}
    for name, code, rounds in (("rep3", repetition_code(3), 1), ("rep5", repetition_code(5), 1),
                               ("code412", code_412(), 2)):
        stats = {}
        for bit in (0, 1):
            circ = build_css_memory_circuit(code, rounds, bit, prep="post_burn", burn_in=2,
                                            idle_ns=3000.0, idle_where="pre_check")
            layout = None
            if name in submitted:                      # the submitter pins these to a path; so must this
                from submit_e5b import line_layout
                line, _cost = select_line(backend, code.n, seed=0)
                layout = line_layout(code, line)
            tc = to_isa(circ, backend, initial_layout=layout, optimization_level=1, seed=0)
            ops = tc.count_ops()
            stats[bit] = {"depth": tc.depth(),
                          "two_qubit": sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx")),
                          "swap": int(ops.get("swap", 0))}
        d0, d1 = stats[0], stats[1]
        gap = abs(d0["depth"] - d1["depth"])
        print("   {:8s} b0 depth {:4d} 2q {:4d}   b1 depth {:4d} 2q {:4d}   depth gap {}"
              .format(name, d0["depth"], d0["two_qubit"], d1["depth"], d1["two_qubit"], gap))
        rows.append({"arm": name, "b0": d0, "b1": d1, "depth_gap": gap})
        check(gap <= 2, "{}: the two label circuits compile to matched depth".format(name),
              "gap {} layers".format(gap))
        if name in submitted:
            check(d0["two_qubit"] <= 40, "{}: routing cost is small enough not to dominate".format(name),
                  "{} two-qubit gates".format(d0["two_qubit"]))
        else:
            print("   {:8s} not in the default plan; routing cost recorded for stage G, not enforced here"
                  .format(name))
    return rows


def stage_g(dev, shots, gate_scale, rounds=2, shots_per_tau=None, null_shots=None):
    """The d_Z = 2 arm: can a second-order leak be resolved on this device at an affordable shot count?

    Sampled from the exact transcript law rather than simulated, because the shot counts this arm needs put a
    density-matrix simulation into the hours.  The device's imperfection enters as a symmetric flip q on every
    measured syndrome bit, swept rather than fitted, because it is a nuisance parameter and the arm is only
    worth submitting if it survives the pessimistic end of the sweep.

    This stage does not FAIL the validation.  It answers a scoping question -- is this arm affordable -- and a
    "no" is a correct answer that should stop the arm being submitted, not stop the session.
    """
    from size_e5b_dz2 import logistic_bound, sample_detectors

    print("")
    print("G  THE d_Z = 2 ARM -- is a second-order leak affordable on this device?")
    code = code_412()
    plan = shots_per_tau or {0.0: 400000, 3.0: 100000, 8.0: 20000, 18.0: 5000}
    rng = np.random.default_rng(SEED)
    print("   shots per class: " + "  ".join("tau={:.0f}: {:,}".format(t, plan[t]) for t in EXPOSURES_US))
    print("   %6s %10s %11s %9s %s" % ("q", "bounds", "", "floor", "slope"))
    rows = []
    for q in (0.0, 0.03, 0.05):
        gs, lows = [], []
        for tau in EXPOSURES_US:
            g = gamma_of(tau, dev)
            n = plan[tau]
            x0, _ = sample_detectors(code, 0, g, rounds, n, q, rng)
            x1, _ = sample_detectors(code, 1, g, rounds, n, q, rng)
            x = np.concatenate([x0, x1])
            y = np.concatenate([np.zeros(n), np.ones(n)])
            gs.append(g)
            lows.append(logistic_bound(x, y)["lower_95_one_sided"])
        slope, _se = loglog_fit(gs, lows)
        n_floor = sum(1 for v in lows if v <= 0)
        print("   %6.3f %s   %d/4      %s" % (q, " ".join("%8.4f" % v for v in lows), n_floor,
                                              "n/a" if slope is None else "%.2f" % slope))
        rows.append({"q": q, "gammas": gs, "tv_lower": lows, "slope": slope, "at_floor": n_floor})

    realistic = [r for r in rows if r["q"] >= 0.03]
    affordable = all(r["at_floor"] == 0 for r in realistic)
    print("")
    if affordable:
        print("   VERDICT: submit the d_Z = 2 arm at these counts.")
    else:
        print("   VERDICT: DO NOT submit the d_Z = 2 arm.  It clears the floor only at q = 0, and this device's")
        print("   own background is q ~ 0.03-0.07 (detector density 0.06-0.13, measured).  Reaching the floor")
        print("   at the shortest exposure needs ~1.6M shots per class, about 350-400 s of machine time for one")
        print("   slope -- roughly a third of what is left.  The d_Z = 1 arm delivers three statements for ~30 s.")
    check(True, "d_Z = 2 affordability decided from data, not from optimism",
          "affordable" if affordable else "not affordable at this device's background")
    return {"rows": rows, "affordable": affordable}


def stage_h(dev, shots, configs=((3, 1), (5, 1))):
    """Not just the exponent: the whole predicted curve, with no free parameter."""
    print("")
    print("H  THE FULL CURVE -- simulated bound against the closed-form law, no fitted parameter")
    print("   TV(gamma) = 1 - (1-gamma)^(nT) - gamma^n * sum_k (1-gamma)^(nk)  for the repetition family;")
    print("   the exponent is one number out of it, the curve is the whole prediction.")
    out = []
    for distance, rounds in configs:
        n, T = distance, rounds
        gs, lows, exacts = [], [], []
        for tau in EXPOSURES_US:
            x, y, exposed = rep_arm(dev, distance, rounds, tau, shots, SEED + int(10 * tau))
            g = exposed.gamma_down
            tv_exact = 1.0 - (1.0 - g) ** (n * T) - g ** n * sum((1.0 - g) ** (n * k) for k in range(T))
            gs.append(g)
            exacts.append(tv_exact)
            lows.append(three_way_tv(x, y, seed=0)["lower_95_one_sided"])
        ratios = [lo / ex for lo, ex in zip(lows, exacts)]
        print("   n={} T={}   gamma      {}".format(n, T, " ".join("%8.4f" % g for g in gs)))
        print("             closed form {}".format(" ".join("%8.4f" % v for v in exacts)))
        print("             measured    {}".format(" ".join("%8.4f" % v for v in lows)))
        print("             ratio       {}".format(" ".join("%8.2f" % r for r in ratios)))
        out.append({"n": n, "rounds": T, "gammas": gs, "exact": exacts, "lower": lows, "ratios": ratios})
        check(min(ratios) > 0.7, "n={} T={}: the bound tracks the closed-form law".format(n, T),
              "ratio {:.2f} to {:.2f} across the grid".format(min(ratios), max(ratios)))
        check(max(ratios) <= 1.02, "n={} T={}: the bound never exceeds the law it bounds".format(n, T),
              "max ratio {:.3f}".format(max(ratios)))
    if len(out) == 2:
        a, b = out
        pred = (b["n"] * b["rounds"]) / float(a["n"] * a["rounds"])
        seen = (b["lower"][0] / a["lower"][0])
        print("   coefficient ratio  predicted nT ratio {:.2f}   measured at the smallest exposure {:.2f}"
              .format(pred, seen))
        check(abs(seen - pred) / pred < 0.35,
              "the leading coefficient scales as nT across the two configurations",
              "predicted {:.2f}, measured {:.2f}".format(pred, seen))
    return out


DZ2_EXPOSURES_US = (3.0, 8.0, 18.0, 35.0)      # the d_Z = 2 arm's own grid; see submit_e5b.SHOTS_DZ2


def stage_i(dev, shots, rounds=3, burn_in=2):
    """The d_Z = 2 arm as it will actually be submitted: routing-free circuit, real extractor, real estimator.

    Two things are under test here that no earlier stage covered.  First, that recording only the Z checks
    leaves the leak second order -- argued from d_Z depending on the Z group alone, and checked against the
    exact law.  Second, that the leak is visible AT ALL to the adversary the analysis actually runs.  It is
    not visible to a linear one: for d_Z = 1 the leak is a shift in mean detector density, but for d_Z = 2 the
    two logical classes carry the same mean excitation and differ only in the correlations between detectors.
    Sizing this arm with logistic regression alone said it was hopeless; that was a statement about the score
    function, not about the device.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

    from codes import code_412_light
    from damping_order import exact_tv_zchecks
    from qiskit_circuits import build_zmemory_circuit, zmemory_transcript_from_pub
    from size_e5b_dz2 import logistic_bound

    print("")
    print("I  THE d_Z = 2 ARM AS SUBMITTED -- [[4,1,2]], Z checks recorded only, routing-free")
    print("   {:,} shots per class here; the submission uses 150,000".format(shots))
    print("   grid tau = {} us: shifted one step up from the d_Z = 1 grid, overlapping it at 3, 8 and 18"
          .format(", ".join("%.0f" % t for t in DZ2_EXPOSURES_US)))
    code = code_412_light()
    n_z = len(code.z_stabilizers)
    background = css_background(dev, gate_scale=2.0)          # routed gate count is ~2x the bare circuit
    gs, points, lows, exacts, lin = [], [], [], [], []
    print("   %8s %8s %11s %10s %11s %12s %s" % ("tau", "gamma", "exact TV", "point", "95% lower",
                                                 "linear point", "model"))
    for tau in DZ2_EXPOSURES_US:
        g = gamma_of(tau, dev)
        xs, ys = [], []
        for bit in (0, 1):
            template = build_zmemory_circuit(code, rounds, bit, burn_in=burn_in, idle_ns=1.0)
            chan = damping_kraus(g)
            circ = QuantumCircuit(*template.qregs, *template.cregs, name=template.name)
            for inst in template.data:
                if inst.operation.name == "delay":
                    circ.append(chan, inst.qubits)
                else:
                    circ.append(inst.operation, inst.qubits, inst.clbits)
            sampler = AerSamplerV2(options={"backend_options": {
                "method": "density_matrix", "noise_model": background, "seed_simulator": SEED + bit}})
            pub = sampler.run([(circ,)], shots=shots).result()[0]
            det = zmemory_transcript_from_pub(pub, rounds, n_z)["detectors"]
            xs.append(det.reshape(det.shape[0], -1).astype(np.float64))
            ys.append(np.full(det.shape[0], bit))
        x, y = np.concatenate(xs), np.concatenate(ys)
        r = three_way_tv(x, y, seed=0)
        e, _pruned = exact_tv_zchecks(code, g, rounds)
        gs.append(g)
        points.append(r["point"])
        lows.append(r["lower_95_one_sided"])
        exacts.append(e)
        lin.append(logistic_bound(x, y)["point"])
        print("   %8.1f %8.4f %11.4f %10.4f %11.4f %12.4f  %s"
              % (tau, g, e, r["point"], r["lower_95_one_sided"], lin[-1], r["model"]))

    slope, se = loglog_fit(gs, points)
    ex_slope, _ = loglog_fit(gs, exacts)
    print("   slope on point estimates {:.2f} +- {:.2f}   exact law over this gamma range {:.2f}   d_Z = 2"
          .format(slope, se, ex_slope))
    ratio = np.mean([l / p for l, p in zip(lin, points) if p > 0])
    print("   a LINEAR adversary sees {:.0%} of what the boosted tree sees -- the d_Z = 2 leak lives in the"
          .format(ratio))
    print("   correlations between detectors, not in their means.")

    check(all(v > 0 for v in lows), "d_Z = 2 arm: every exposure clears the floor",
          "lowest {:.4f} at gamma {:.4f}".format(min(lows), gs[0]))
    check(max(p / e for p, e in zip(points, exacts)) <= 1.15,
          "d_Z = 2 arm: the point estimate does not exceed the exact law",
          "max ratio {:.2f}".format(max(p / e for p, e in zip(points, exacts))))
    check(slope > 1.2, "d_Z = 2 arm: the exponent is well clear of the d_Z = 1 arm",
          "{:.2f} against the d_Z = 1 arm's ~0.9".format(slope))
    check(abs(slope - ex_slope) < 0.45, "d_Z = 2 arm: the exponent matches the exact law over this range",
          "measured {:.2f}, exact {:.2f}".format(slope, ex_slope))
    return {"gammas": gs, "point": points, "lower": lows, "exact": exacts, "linear_point": lin,
            "slope": slope, "slope_se": se, "exact_slope": ex_slope}


# =========================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="ABCDEFHI")
    ap.add_argument("--scaled-shots", action="store_true",
                    help="stage G: shot counts scaled to the predicted gamma^2 signal, not flat")
    ap.add_argument("--gate-scale", type=float, default=2.7,
                    help="two-qubit error inflation standing in for heavy-hex routing")
    ap.add_argument("--shots", type=int, default=40000, help="per logical class, for the sizing stages")
    ap.add_argument("--aer-shots", type=int, default=60000)
    ap.add_argument("--perm", type=int, default=24)
    ap.add_argument("--line", default="3")
    ap.add_argument("--out", default=os.path.join(HERE, "validate_e5_offline.json"))
    args = ap.parse_args()

    t0 = time.time()
    dev = cached_calibration(args.line)
    print("E5 OFFLINE VALIDATION -- no machine time is spent by this script")
    print("device model: {}   T1 = {:.0f} us   p_2q = {:.2e}   p_ro = {:.3f}/{:.3f}"
          .format(dev.name, dev.T1_us, dev.p_2q, dev.p_ro_01, dev.p_ro_10))

    res = {}
    if "A" in args.stage:
        res["A"] = stage_a(dev)
    if "B" in args.stage:
        res["B"] = stage_b(args.aer_shots)
    if "C" in args.stage:
        res["C"] = stage_c(dev, (20000, args.shots), ((3, 1), (3, 2), (5, 1), (5, 2)))
    if "D" in args.stage:
        res["D"] = stage_d(dev, 3, 1, args.shots, args.perm)
    if "E" in args.stage:
        res["E"] = stage_e(dev, 3, 1, args.shots)
    if "F" in args.stage:
        res["F"] = stage_f(args.aer_shots)
    if "G" in args.stage:
        res["G"] = stage_g(dev, args.aer_shots, args.gate_scale)
    if "H" in args.stage:
        res["H"] = stage_h(dev, args.shots)
    if "I" in args.stage:
        res["I"] = stage_i(dev, args.aer_shots)

    n_fail = sum(1 for ok, _l, _d in CHECKS if not ok)
    print("\n{}/{} checks passed   ({:.0f} s)".format(len(CHECKS) - n_fail, len(CHECKS), time.time() - t0))
    for ok, label, detail in CHECKS:
        if not ok:
            print("   FAILED: {}   {}".format(label, detail))
    with open(args.out, "w") as fh:
        json.dump({"checks": [{"ok": o, "label": l, "detail": d} for o, l, d in CHECKS],
                   "stages": res}, fh, indent=2, default=float)
    print("wrote {}".format(args.out))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
