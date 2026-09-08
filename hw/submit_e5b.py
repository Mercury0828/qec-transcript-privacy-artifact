# -*- coding: utf-8 -*-
"""E5b: the order in gamma at fixed code -- the exposure sweep, rebuilt after the first one measured nothing.

WHAT CHANGED FROM submit_e5.py, and why each change was necessary.

  1. THE EXPOSURE KNOB IS NOW CONNECTED.  The idle used to sit after the ancilla measurement, so round t's
     exposure was only ever seen by round t+1's checks; at rounds = 1 no recorded check saw it at all.  The
     idle now sits immediately before the CNOT layers that imprint the data state on the ancillas
     (`idle_where="pre_check"`).  validate_e5_offline.py stage B measures both placements side by side: the
     old one gives a detector asymmetry of 0.0000 at every exposure, the new one gives 0.021 -> 0.082.

  2. GAMMA IS CALIBRATED FROM INSTRUCTION DURATIONS.  The session records the backend's own two-qubit,
     measurement and reset durations per arm, so the analysis never has to guess a round time.  The first run
     was analysed against a gamma axis reconstructed from transpiled DEPTH times a fixed dt, which is a layer
     count times a number, and it was wrong by a factor of six.

  3. THE REPETITION ARMS ARE PINNED TO A LINE.  A repetition code's Tanner graph IS a path, so with an
     explicit layout it needs no routing at all.  Left to the transpiler's own devices the first run put it
     wherever it liked, on qubits whose T1 was never recorded -- which is the same as not knowing gamma.

  4. THE d_Z = 2 ARM IS BUILT DIFFERENTLY, because as first designed it could not have worked.  Two things
     were wrong and both are fixed here.

     The circuit.  The [[4,1,2]] code's weight-4 X check needs an ancilla adjacent to four data qubits, which
     heavy-hex hardware cannot provide, so it routed to 109 two-qubit gates and a detector background of 0.19
     -- against a second-order signal of 0.004.  But d_Z depends only on the Z stabiliser group, and that
     group has a generating set of two DISJOINT weight-2 checks.  build_zmemory_circuit measures the X check
     during burn-in, where it does its real job of projecting into the code space, and records only the two
     weight-2 Z checks.  The exact transcript law under that recording still has order gamma^2 (local slopes
     1.99, 1.98, 1.93 at gamma = 3e-3, 1e-2, 3e-2), and the circuit routes to 58 gates instead of 109.

     The adversary.  Sizing that used logistic regression alone concluded the arm was hopeless.  It is not
     hopeless; logistic regression is BLIND to it.  For d_Z = 1 the leak is a shift in detector density, which
     a linear score function sees.  For d_Z = 2 the two logical classes have the same mean excitation and
     differ in the CORRELATIONS between detectors, and a linear model reads 0.02-0.10 where the exact law says
     0.07-0.47.  Gradient boosting recovers 88-100% of it.  This belongs in the paper: at higher d_Z the model
     class the adversary is given is not a free choice.

  5. THERE IS AN ON-DEVICE NULL.  One cell acquires the SAME logical class twice, under two different labels,
     interleaved with everything else.  Any total variation found there is drift or acquisition artifact, and
     it bounds how much of the real cells' signal could be the same thing.

Nothing here should be submitted until `python validate_e5_offline.py` passes.  That script rehearses this
whole design against simulated transcripts and costs no machine time; the first run's failure would have been
caught by its stage B in one second.

Run:  python submit_e5b.py --fake --dry-run           # rehearse the plan with no credentials
      python submit_e5b.py --backend ibm_cleveland --interleave-seed 20260823 --dry-run
      python submit_e5b.py --backend ibm_cleveland --interleave-seed 20260823
"""
from __future__ import print_function

import argparse
import json
import re
import math
import os
import time

import numpy as np

from codes import code_412_light, repetition_code
from qiskit_circuits import (build_css_memory_circuit, build_zmemory_circuit,
                             css_transcript_from_pub, select_line, to_isa,
                             zmemory_transcript_from_pub)
from submit_e1 import interleave

HERE = os.path.dirname(os.path.abspath(__file__))

EXPOSURES_US = (0.0, 3.0, 8.0, 18.0, 35.0, 60.0)   # the union; each arm uses its own subset
BURN_IN = 2

# Shot counts per logical class.  For the d_Z = 1 arms a flat count is right: the signal is first order and is
# comfortably above the floor at every exposure (validated at 0.049 -> 0.227).  For the d_Z = 2 arm it is not:
# the signal falls as gamma^2 and the required count with it, as gamma^-4.
# 40k, not the 20k the rehearsal used, and one exposure further out.  select_line minimises a cost that
# includes a T1 penalty, so it picks the LONGEST-lived qubits available -- and this experiment's variable
# is gamma = 1 - exp(-t_round/T1), so a good line is a small gamma.  The chosen line has T1 = 370 us
# against the 248 us the offline rehearsal assumed, which scales every signal down by about 1.5x.
# Doubling the shots and extending the grid to 35 us restores the margin; both changes are monotone
# improvements on what was validated, so neither invalidates the rehearsal.
# Not flat.  In e5b-20260822 the two shortest exposures recovered only 29% and 50% of the closed-form
# curve while tau >= 8 recovered 90-105%.  That shortfall is not the device: TPR - FPR at a fixed
# threshold is unbiased for the separation THIS classifier achieves, and where the signal is small a
# classifier trained on half of 40k shots finds a worse direction than one trained on half of 150k.
# The shortfall shrinks as the signal grows, which a log-log fit reads as extra slope -- it is what
# pushed the full-grid exponent to 1.54 when the clean cells gave 1.03.  More shots where the signal
# is smallest is the direct fix.
SHOTS_DZ1 = {0.0: 150000, 3.0: 150000, 8.0: 60000, 18.0: 40000, 35.0: 40000}

# Flat, not scaled as gamma^-4.  The exponent is fitted on point estimates, which is what makes a varying
# count safe -- but a flat count also keeps the ADVERSARY's capacity matched across the grid, and at d_Z = 2
# the adversary is a boosted tree whose effective capacity does depend on how much data it is given.  The
# higher count at the two shortest exposures covers the routed circuit's larger background at the point where
# the signal is smallest; offline the binding cell (tau = 0) cleared the floor at 0.0072 with 150k.
# The d_Z = 2 arm is on its own grid, shifted one step up and overlapping the d_Z = 1 grid at 3, 8 and 18 us.
# A second-order leak at the shortest exposure is 0.015, and buying a confidence bound on 0.015 costs about
# 80 s of machine time for one point; the same 80 s spent at tau = 35, where the leak is 0.33, buys a point
# that is not near the floor at all.  The exponent is fitted per arm against that arm's own exact law, so the
# grids do not have to coincide -- and the three overlapping exposures still give a direct matched-gamma
# comparison, which is the thing the two-rung ladder actually needs.
SHOTS_DZ2 = {3.0: 150000, 8.0: 150000, 18.0: 150000, 35.0: 150000, 60.0: 100000}

# kind: "css" -> build_css_memory_circuit, "zmem" -> build_zmemory_circuit (Z checks recorded only)
ARMS = (
    # (label, code factory, rounds, d_Z, shot plan, pin to a line, kind)
    ("rep3", lambda: repetition_code(3), 1, 1, SHOTS_DZ1, True, "css"),
    ("rep5", lambda: repetition_code(5), 1, 1, SHOTS_DZ1, True, "css"),
    ("code412", code_412_light, 3, 2, SHOTS_DZ2, True, "zmem"),
)

# The d_Z = 2 discriminator.  e5c put the [[4,1,2]] transcript ABOVE its own damping-only law at the two
# shortest exposures -- far enough that the 95% LOWER bound exceeded the law, which cannot happen if damping
# is the whole leak -- and below it at the longest.  diagnose_dz2_crossing.py rules out a gamma-axis error
# (residual 0.52) and a flat attenuation (0.57) as explanations, and fits an additive floor of 0.023 plus a
# soft ceiling at 0.0096.  This measures where that additive term comes from, by holding the exposure fixed
# and varying the number of RECORDED rounds: a per-round origin accumulates with rounds, a preparation origin
# does not.  validate_dz2_discriminator.py shows the two predict 0.0096 and 0.0246 at one round, against a
# confidence half-width of 0.0059 -- so the measurement can actually tell them apart.
#
# The tau = 0 cell is separate: the damping law is smallest there, so an additive term is the largest share of
# what is measured, and e5c never took that point for this arm.
DISCRIMINATOR_ARMS = (
    ("dz2r1", code_412_light, 1, 2, {3.0: 150000}, True, "zmem"),
    ("dz2r2", code_412_light, 2, 2, {3.0: 150000}, True, "zmem"),
    ("dz2r3", code_412_light, 3, 2, {3.0: 150000}, True, "zmem"),
    ("dz2t0", code_412_light, 3, 2, {0.0: 150000}, True, "zmem"),
)

# The null for THIS layout.  e5c's null ran on the repetition line, which bounds acquisition artifact there
# and says nothing about the seven qubits the [[4,1,2]] arm uses.  An additive term that turns out to be
# acquisition rather than physics would show up here.
DZ2_NULL_ARM = ("nulldz2", code_412_light, 3, 0, {3.0: 60000}, True, "zmem")

# The label-gate-support control (e6).  Xbar*S_X = X_1X_3, so the logical-X coset holds a representative
# supported on the B pair, and on the prepared mixture the two representatives give the SAME state:
# X_0X_2 varrho_0 X_0X_2 = X_1X_3 varrho_0 X_1X_3 exactly.  On a state that has already picked up local
# noise they do not, and the induced local difference mirrors: delta_A = eta, delta_B = 0 for X_0X_2 and
# delta_A = 0, delta_B = eta for X_1X_3.  So the excess follows the gate if it is a preparation-stage
# effect and stays on A if it is attached to the A-pair hardware.  Both gates are transversal single-qubit
# X on the pinned line, so the two arms have identical depth and two-qubit count -- checked in stage B of
# validate_e6_offline.py, not assumed here.  Design frozen in briefs/pra/CONTROL_ANALYSIS_PLAN.md.
CONTROL_X_SUPPORT = {"gA": (0, 2), "gB": (1, 3)}

# The echo run (e7).  Splitting each exposure and flipping the data qubits in the middle and again
# at the end leaves the total idle, the relaxation and the Pauli frame alone, and changes only how
# far the idle channel sits from a Pauli channel: a^2 per half-exposure instead of
# gamma = 1 - (1-a)^2 for the whole.  That quantity is the one the record bound is stated in, so if
# the bound's mechanism is the operative one the record's label dependence should collapse at fixed
# exposure.  tau = 8 us is where the finite-instance certificate and the measurement resolution
# meet.  Design frozen in briefs/pra/ECHO_ANALYSIS_PLAN.md.
ECHO_ARMS_SET = {"ec", "nulle"}
ECHO_ARMS = (
    ("pl", code_412_light, 3, 2, {8.0: 200000, 18.0: 200000}, True, "zmem"),
    ("ec", code_412_light, 3, 2, {8.0: 200000, 18.0: 200000}, True, "zmem"),
)
ECHO_NULL_ARM = ("nulle", code_412_light, 3, 0, {18.0: 20000}, True, "zmem")
CONTROL_ARMS = (
    ("gA", code_412_light, 3, 2, {35.0: 100000, 60.0: 100000}, True, "zmem"),
    ("gB", code_412_light, 3, 2, {35.0: 100000, 60.0: 100000}, True, "zmem"),
)
# The null for the control, on the same layout and at the primary exposure.
CONTROL_NULL_ARM = ("nullg", code_412_light, 3, 0, {60.0: 20000}, True, "zmem")

# The on-device null: the same logical class acquired twice under two labels.  `bit_override` is what is
# actually prepared; `bit` is only the label the estimator is given.
# Two null cells, not one: the same logical class under two labels at the shortest AND the longest
# repetition exposure.  A null at tau = 0 bounds acquisition artifact on a short circuit; the
# claims that matter most sit on the long ones.
NULL_ARM = ("null", lambda: repetition_code(3), 1, 0, {0.0: 20000, 35.0: 20000}, True, "css")


def line_layout(code, line):
    """Map the CSS circuit's virtual qubits onto an ordered physical path, data and ancilla alternating.

    build_css_memory_circuit numbers data 0..n-1 then ancillas; a repetition code's ancilla k measures data k
    and k+1, so the path D0 A0 D1 A1 ... places every check on a physical edge and no routing is needed.
    """
    n = code.n
    n_anc = (0 if code.z_stabilizers is None else len(code.z_stabilizers)) + \
            (0 if code.x_stabilizers is None else len(code.x_stabilizers))
    if len(line) < 2 * n - 1:
        raise ValueError("line too short")
    layout = [line[2 * i] for i in range(n)] + [line[2 * k + 1] for k in range(n_anc)]
    if len(set(layout)) != len(layout):
        raise ValueError("line layout is not injective")
    return layout


def resolve_instance(name):
    """Look up an instance CRN by its human-readable name, so the CRN never has to be typed or stored.

    A CRN identifies the allocation and belongs outside the repository, like the API key.  Passing one on the
    command line would put it into this run's metadata, which is committed and published; resolving it from a
    name at run time keeps it out.  redact_config() strips it from the recorded arguments as a second line of
    defence, because a default that leaks only when someone uses the other flag is not a safe default.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService

    want = (name or "").strip().upper().replace(" ", "")
    for inst in QiskitRuntimeService().instances():
        got = (inst.get("name") or "").strip().upper().replace(" ", "")
        if got == want:
            return inst.get("crn") or inst.get("instance")
    raise SystemExit("no instance named {!r} on this account".format(name))


_CRN = re.compile(r"crn:v1[^\s\"']*")


def redact_config(cfg):
    """Never record an account identifier in a file that goes into the repository."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, str) and _CRN.search(v):
            out[k] = "crn:REDACTED"
        elif k in ("instance",) and v:
            out[k] = "REDACTED"
        else:
            out[k] = v
    return out


def qubit_snapshot(backend, qubits):
    """T1, T2 and readout error for each qubit, individually.

    A MEDIAN IS NOT ENOUGH, and this is not a style preference.  A leak of order gamma^{d_Z} is dominated at
    small exposure by whichever qubit decays fastest, so the exact law evaluated at a single gamma is not the
    prediction for a line whose qubits differ -- and it differs in the direction that looks like an extra leak
    mechanism.  The e5c [[4,1,2]] arm sat 1.58x above its median-gamma law at the shortest exposure, far
    enough that the 95% lower bound exceeded it; recomputing the law with per-qubit rates removed the excess
    entirely (ratio 0.97) and both lower-bound violations with it.  That reanalysis was only possible because
    the qubits could be re-read afterwards, one calibration later than the run -- which is not the calibration
    that applied.  Recording the vector at submission removes the guesswork.

    It is snapshotted again after the job, because T1 on this device moves: the same four data qubits read
    234-250 us at submission and 180, 278, 100, 260 us one calibration later.  The two snapshots bracket what
    actually applied.
    """
    import numpy as np

    target = backend.target
    out = {}
    for q in [int(v) for v in qubits]:
        rec = {}
        try:
            props = target.qubit_properties[q]
            for key in ("t1", "t2"):
                v = getattr(props, key, None)
                rec[key + "_us"] = float(v) * 1e6 if v and np.isfinite(v) else None
        except Exception:
            rec["t1_us"] = rec["t2_us"] = None
        try:
            e = target["measure"][(q,)].error
            rec["readout_err"] = float(e) if e is not None and np.isfinite(e) else None
        except Exception:
            rec["readout_err"] = None
        out[str(q)] = rec
    return out


def zmem_line_layout(line):
    """Place the [[4,1,2]] Z-memory on a 7-qubit path so both recorded checks sit on physical edges.

        p0    p1    p2    p3    p4    p5    p6
        D0    A0    D2    Ax    D1    A1    D3

    A0 measures Z0Z2 and is adjacent to D0 and D2; A1 measures Z1Z3 and is adjacent to D1 and D3.  The
    recorded rounds therefore need no routing at all.  Ax carries the weight-4 X check, which no heavy-hex
    ancilla can reach in one hop; it is two hops from D0 and D3 and it runs only during burn-in, where its
    job is to project into the code space and its outcomes are not part of the transcript.

    Returned in the circuit's own qubit order: data 0..3, then the two Z ancillas, then the X ancilla.
    """
    if len(line) < 7:
        raise ValueError("need a 7-qubit path")
    p = list(line[:7])
    layout = [p[0], p[4], p[2], p[6], p[1], p[5], p[3]]
    if len(set(layout)) != 7:
        raise ValueError("layout is not injective")
    return layout


def uniform_t1_line(backend, length=7, candidates=60, seed=0):
    """A path chosen for how EVENLY its qubits decay, not for how slowly.

    select_line minimises a cost with a T1 penalty, so it returns the longest-lived qubits it can find.  For
    a decoherence experiment that is the wrong objective twice over.  The variable under study is
    gamma = 1 - exp(-t_round / T1), so long-lived qubits mean a small gamma and a weak signal; and the exact
    law that the measurement is compared against is stated at a SINGLE gamma, so a line whose qubits differ
    in T1 is not described by it at all.  The [[4,1,2]] arm in e5b-20260822 was left unpinned and landed on
    T1 = 450, 209, 247, 129 us -- a 3.5-fold spread -- and its recovery of the reference curve fell from 82%
    to 51% across the exposure grid, which is what that spread looks like.

    This picks among candidate paths by spread on the DATA positions, with readout error as a tie-break.
    """
    import numpy as np

    target = backend.target

    def t1_us(q):
        try:
            v = target.qubit_properties[q].t1
            return float(v) * 1e6 if v and np.isfinite(v) else float("nan")
        except Exception:
            return float("nan")

    def ro_err(q):
        try:
            props = target["measure"][(q,)]
            e = getattr(props, "error", None)
            return float(e) if e is not None and np.isfinite(e) else 1.0
        except Exception:
            return 1.0

    edges = {}
    for pair in backend.coupling_map:
        a, b = int(pair[0]), int(pair[1])
        edges.setdefault(a, set()).add(b)
        edges.setdefault(b, set()).add(a)

    paths = []
    for start in sorted(edges):
        stack = [[start]]
        while stack:
            path = stack.pop()
            if len(path) == length:
                paths.append(path)
                if len(paths) >= candidates * 40:
                    stack = []
                continue
            for nxt in sorted(edges.get(path[-1], ())):
                if nxt not in path:
                    stack.append(path + [nxt])
    if not paths:
        raise RuntimeError("no induced path of length {} on {}".format(length, backend.name))

    def score(path):
        data = [path[0], path[4], path[2], path[6]]
        t1s = [t1_us(q) for q in data]
        if any(not np.isfinite(v) for v in t1s):
            return (1e9, 1e9)
        spread = max(t1s) / max(min(t1s), 1e-9)
        return (spread, float(np.mean([ro_err(q) for q in path])))

    best = min(paths, key=score)
    return _line_stats(best, length, len(paths), t1_us, ro_err)


def pinned_zmem_line(backend, line):
    """Stats for an EXPLICIT path, so a control can be acquired on the same qubits as an earlier run.

    Re-selecting by today's calibration is right for a fresh measurement and wrong for a control: the
    comparison being made is between two arms on the SAME hardware, and tying it to the line the original
    result was taken on is what lets the two be read together.  The edges are checked here rather than
    trusted, because a path that was adjacent last month need not be in today's coupling map.
    """
    import numpy as np

    target = backend.target

    def t1_us(q):
        try:
            v = target.qubit_properties[q].t1
            return float(v) * 1e6 if v and np.isfinite(v) else float("nan")
        except Exception:
            return float("nan")

    def ro_err(q):
        try:
            e = getattr(target["measure"][(q,)], "error", None)
            return float(e) if e is not None and np.isfinite(e) else 1.0
        except Exception:
            return 1.0

    line = [int(q) for q in line]
    if len(line) != 7 or len(set(line)) != 7:
        raise SystemExit("--zmem-line needs seven distinct qubits")
    edges = {frozenset(e) for e in backend.coupling_map.get_edges()}
    layout = zmem_line_layout(line)
    needed = [(layout[0], layout[4]), (layout[2], layout[4]),
              (layout[1], layout[5]), (layout[3], layout[5])]
    missing = [f"{a}-{b}" for a, b in needed if frozenset((a, b)) not in edges]
    if missing:
        raise SystemExit("pinned line lacks the recorded checks' edges: " + ", ".join(missing))
    st = _line_stats(line, 7, 0, t1_us, ro_err)[1]
    st["pinned"] = True
    return line, st


def _line_stats(best, length, n_paths, t1_us, ro_err):
    import numpy as np
    data = [best[0], best[4], best[2], best[6]]
    t1s = [t1_us(q) for q in data]
    stats = {"length": length, "physical_qubits": list(best), "data_qubits": data,
             "t1_us_min": float(min(t1s)), "t1_us_max": float(max(t1s)),
             "t1_us_median": float(sorted(t1s)[len(t1s) // 2]),
             "t1_spread": float(max(t1s) / min(t1s)),
             "readout_err_max": float(max(ro_err(q) for q in best)),
             "n_paths_considered": n_paths}
    return list(best), stats


def round_durations(backend):
    """The backend's own instruction durations, in nanoseconds.  This is the gamma axis; nothing else is."""
    target = backend.target

    def median_duration(names, default):
        vals = []
        for name in names:
            if name not in target.operation_names:
                continue
            for props in target[name].values():
                d = getattr(props, "duration", None)
                if d is not None and np.isfinite(d) and d > 0:
                    vals.append(float(d))
        return float(np.median(vals)) * 1e9 if vals else float(default)

    return {"t_2q_ns": median_duration(("cz", "ecr", "cx"), 68.0),
            "t_meas_ns": median_duration(("measure",), 2652.0),
            "t_reset_ns": median_duration(("reset",), 2684.0)}


def round_ns(dur, tau_us):
    return 2 * dur["t_2q_ns"] + dur["t_meas_ns"] + dur["t_reset_ns"] + tau_us * 1000.0


def plan(interleave_seed=None, include_null=True, arms=ARMS):
    jobs = []
    for label, factory, rounds, d_z, shots_plan, pin, kind in arms:
        is_null = label.startswith("null")            # a null arm prepares ONE class under both labels
        for tau in sorted(shots_plan):
            for bit in (0, 1):
                jobs.append({"arm": label, "rounds": rounds, "d_Z": d_z, "tau_us": tau,
                             "bit": bit, "prepared_bit": 0 if is_null else bit,
                             "shots": shots_plan[tau], "pin_line": pin, "kind": kind})
    if include_null:
        label, factory, rounds, d_z, shots_plan, pin, kind = NULL_ARM
        for tau, shots in shots_plan.items():
            for bit in (0, 1):
                jobs.append({"arm": label, "rounds": rounds, "d_Z": d_z, "tau_us": tau,
                             "bit": bit, "prepared_bit": 0, "shots": shots,
                             "pin_line": pin, "kind": kind})
    if interleave_seed is not None:
        jobs = interleave(jobs, interleave_seed)
    return jobs


def factory_for(label):
    for lab, factory, _r, _d, _s, _p, _k in (ARMS + DISCRIMINATOR_ARMS + CONTROL_ARMS + ECHO_ARMS
                                             + (DZ2_NULL_ARM, CONTROL_NULL_ARM, ECHO_NULL_ARM,
                                                NULL_ARM)):
        if lab == label:
            return factory
    raise KeyError(label)


def estimate_seconds(jobs, dur, rep_delay_us):
    total, per_arm = 0.0, {}
    for j in jobs:
        # burn-in rounds carry no added idle; only the recorded rounds do
        circ_ns = BURN_IN * round_ns(dur, 0.0) + j["rounds"] * round_ns(dur, j["tau_us"])
        secs = j["shots"] * (circ_ns * 1e-3 + rep_delay_us) * 1e-6
        total += secs
        per_arm[j["arm"]] = per_arm.get(j["arm"], 0.0) + secs
    return total, per_arm


def balance(jobs):
    """Fraction of the first half of the acquisition that carries label 1.  0.50 is the target."""
    bits = [j["bit"] for j in jobs]
    half = bits[:len(bits) // 2]
    return sum(half) / float(max(len(half), 1))


def balanced_seed(base_seed, arms, include_null, window=1000, tolerance=0.06):
    """The first seed at or after `base_seed` whose permutation is label-balanced across the run.

    A uniform permutation is unbiased in expectation and can still be badly unbalanced in the one realisation
    that is actually run: at 18 circuits, seed 20260823 puts 78% of the b=1 circuits in the first half, which
    is precisely the label-versus-time confound the interleaving exists to remove.  Scanning forward from a
    declared base seed for the first balanced permutation is deterministic, recorded, and decided before any
    data exists -- it is a property of the schedule, not of the outcome.
    """
    # The granularity of the achievable balance is set by how many circuits there are: with 10 circuits the
    # first half holds 5, so the b=1 fraction can only be a multiple of 0.2 and no seed can land within 0.06
    # of 0.5.  Demanding a fixed tolerance therefore fails on small plans for a reason that has nothing to do
    # with the schedule being bad.  Take the best achievable, and say so when it is coarse.
    best = None
    for offset in range(window):
        seed = base_seed + offset
        jobs = plan(interleave_seed=seed, include_null=include_null, arms=arms)
        bal = balance(jobs)
        if best is None or abs(bal - 0.5) < abs(best[1] - 0.5):
            best = (seed, bal, offset)
        if abs(bal - 0.5) <= tolerance:
            return seed, bal, offset
    n_half = max(len(plan(interleave_seed=base_seed, include_null=include_null, arms=arms)) // 2, 1)
    print("   note: {} circuits in the first half, so the balance can only move in steps of {:.2f}; "
          "best achievable is {:.2f}".format(n_half, 1.0 / n_half, best[1]))
    return best


def require_offline_validation(force=False, extra_reports=()):
    """Refuse to submit unless the offline rehearsal has passed against the CURRENT circuit builder.

    This is the discipline the first exposure run lacked.  Local validation checked that the circuits were
    well formed; nothing checked that the statistic the analysis reads out responds to the knob the
    experiment turns.  It did not, and 236 seconds of an 1800 second allocation bought nothing.  The gate is
    mtime-based on purpose: editing qiskit_circuits.py invalidates the rehearsal, because the rehearsal is a
    statement about a specific circuit and not about the idea of one.
    """
    reports = [("validate_e5_offline.json", "validate_e5_offline.py")] + list(extra_reports)
    deps = [os.path.join(HERE, f) for f in ("qiskit_circuits.py", "threeway_tv.py", "repcode_sim.py")]
    problems = []
    for report_name, runner in reports:
        report = os.path.join(HERE, report_name)
        if not os.path.exists(report):
            problems.append("no offline validation report {}: run  python {}".format(report_name, runner))
            continue
        blob = json.load(open(report))
        failed = [c["label"] for c in blob.get("checks", []) if not c["ok"]]
        if failed:
            problems.append("{} has failing checks: {}".format(report_name, "; ".join(failed)))
        stale = [os.path.basename(d) for d in deps + [os.path.join(HERE, runner)]
                 if os.path.exists(d) and os.path.getmtime(d) > os.path.getmtime(report)]
        if stale:
            problems.append("{} is older than {}; re-run it".format(report_name, ", ".join(stale)))
    if not problems:
        print("offline validation: current and passing")
        return
    print("")
    for p in problems:
        print("  BLOCKED: {}".format(p))
    if not force:
        raise SystemExit("refusing to spend machine time on an unvalidated design (--force to override)")
    print("  --force given: submitting anyway.  This is how the last run was lost.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_cleveland")
    ap.add_argument("--fake", action="store_true", help="rehearse against a local heavy-hex backend")
    ap.add_argument("--instance", default=None, help="CRN; prefer --instance-name")
    ap.add_argument("--instance-name", default=None,
                    help="instance name, e.g. QTM161; resolved to a CRN at run time so the "
                         "CRN is never typed or written to a file")
    ap.add_argument("--rep-delay-us", type=float, default=50.0)
    ap.add_argument("--interleave-seed", type=int, default=None)
    ap.add_argument("--optimization-level", type=int, default=1)
    ap.add_argument("--max-shots", type=int, default=100000, help="split a cell across pubs above this")
    ap.add_argument("--no-null", action="store_true")
    ap.add_argument("--no-dz2", action="store_true", help="drop the [[4,1,2]] d_Z=2 arm")
    ap.add_argument("--mode", default="sweep", choices=("sweep", "discriminator", "control", "echo"),
                    help="sweep: the exposure sweep. discriminator: the d_Z=2 rounds sweep "
                         "that locates the additive leak seen in e5c. control: the "
                         "label-gate-support control, X_0X_2 against X_1X_3")
    ap.add_argument("--zmem-line", default=None,
                    help="pin the seven-qubit zmem path, e.g. 58,71,70,69,78,89,90; without it the "
                         "path is re-selected from today's calibration, which is wrong for a control")
    ap.add_argument("--outdir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--tag", default="e5b-" + time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="submit even if the offline validation is missing, stale or failing")
    args = ap.parse_args()

    if not args.dry_run:
        extra = ()
        if args.mode == "discriminator":
            extra = (("validate_dz2_discriminator.json", "validate_dz2_discriminator.py"),)
        elif args.mode == "control":
            extra = (("validate_e6_offline.json", "validate_e6_offline.py"),)
        elif args.mode == "echo":
            extra = (("validate_e7_offline.json", "validate_e7_offline.py"),)
        require_offline_validation(args.force, extra_reports=extra)

    meta_usage = None
    if args.fake:
        from qiskit_ibm_runtime.fake_provider import FakeTorino
        backend = FakeTorino()
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService

        crn = resolve_instance(args.instance_name) if args.instance_name else args.instance
        service = QiskitRuntimeService(instance=crn) if crn else QiskitRuntimeService()
        backend = service.backend(args.backend)
        try:
            u = service.usage()
            left = (u.get("usage_limit_seconds") or 0) - (u.get("usage_consumed_seconds") or 0)
            print("instance {}: {} / {} s consumed, {} s left   (rolling window {} -> {})"
                  .format(args.instance_name or "default", u.get("usage_consumed_seconds"),
                          u.get("usage_limit_seconds"), left,
                          u["usage_period"]["start_time"][:10], u["usage_period"]["end_time"][:10]))
            meta_usage = {"consumed_s": u.get("usage_consumed_seconds"),
                          "limit_s": u.get("usage_limit_seconds"), "left_s": left}
        except Exception as exc:
            print("  WARNING: could not read the allocation meter ({})".format(exc))
            meta_usage = None
    print("backend {}  ({} qubits){}".format(backend.name, backend.num_qubits, "   [REHEARSAL]" if args.fake else ""))

    dur = round_durations(backend)
    print("durations: 2q {t_2q_ns:.0f} ns, measure {t_meas_ns:.0f} ns, reset {t_reset_ns:.0f} ns".format(**dur))
    print("round at tau=0: {:.0f} ns = {:.2f} us".format(round_ns(dur, 0.0), round_ns(dur, 0.0) * 1e-3))

    if args.mode == "discriminator":
        arms = DISCRIMINATOR_ARMS + (DZ2_NULL_ARM,)
        args.no_null = True                           # the discriminator brings its own, on the right layout
    elif args.mode == "control":
        arms = CONTROL_ARMS + (CONTROL_NULL_ARM,)
        args.no_null = True                           # likewise: the control's null is on its own layout
    elif args.mode == "echo":
        arms = ECHO_ARMS + (ECHO_NULL_ARM,)
        args.no_null = True
    else:
        arms = tuple(a for a in ARMS if not (args.no_dz2 and a[6] == "zmem"))
    seed_used = args.interleave_seed
    if seed_used is None:
        print("WARNING: grouped order; the logical label will be confounded with position in the job.")
        jobs = plan(interleave_seed=None, include_null=not args.no_null, arms=arms)
    else:
        seed_used, bal, offset = balanced_seed(args.interleave_seed, arms, not args.no_null)
        jobs = plan(interleave_seed=seed_used, include_null=not args.no_null, arms=arms)
        bits = "".join(str(j["bit"]) for j in jobs)
        print("interleaved seed {}{}: {}".format(
            seed_used, "" if offset == 0 else " (base {} + {}, first balanced)".format(args.interleave_seed, offset),
            bits))
        print("   b=1 fraction, first half: {:.2f}   target 0.50".format(bal))

    # ---- lines, layouts, compilation -------------------------------------------------------------------
    lines, stats = {}, {}
    zmem_path = None                                  # every zmem arm shares one path, hence one gamma axis
    for label, factory, _r, _d, _s, pin, kind in arms + ((NULL_ARM,) if not args.no_null else ()):
        if not pin or label in lines:
            continue
        code = factory()
        if kind == "zmem":
            if zmem_path is None:
                zmem_path = (pinned_zmem_line(backend, args.zmem_line.split(",")) if args.zmem_line
                             else uniform_t1_line(backend, length=7, seed=0))
            line, st = zmem_path
            print("   {:8s} path {}  data T1 {:.0f}-{:.0f} us  spread {:.2f}x  ({} paths considered)"
                  .format(label, line, st["t1_us_min"], st["t1_us_max"], st["t1_spread"],
                          st["n_paths_considered"]))
        else:
            line, _cost, st = select_line(backend, code.n, seed=0, return_stats=True,
                                          t_round_ns=round_ns(dur, 0.0))
            print("   {:8s} line {}  T1 min {:.0f} us / median {:.0f} us"
                  .format(label, line, st["t1_us_min"] or float("nan"), st["t1_us_median"] or float("nan")))
        st = dict(st)
        st["qubit_calibration_at_submission"] = qubit_snapshot(backend, line)
        lines[label], stats[label] = line, st

    compiled, depths = [], {}
    for j in jobs:
        code = factory_for(j["arm"])()
        if j["kind"] == "zmem":
            circ = build_zmemory_circuit(code, j["rounds"], j["prepared_bit"], burn_in=BURN_IN,
                                         idle_ns=j["tau_us"] * 1000.0,
                                         x_support=CONTROL_X_SUPPORT.get(j["arm"]),
                                         echo=j["arm"] in ECHO_ARMS_SET)
            j["x_support"] = list(CONTROL_X_SUPPORT.get(j["arm"], ()))
            j["echo"] = j["arm"] in ECHO_ARMS_SET
        else:
            circ = build_css_memory_circuit(code, j["rounds"], j["prepared_bit"], prep="post_burn",
                                            burn_in=BURN_IN, idle_ns=j["tau_us"] * 1000.0,
                                            idle_where="pre_check")
        if not j["pin_line"]:
            layout = None
        elif j["kind"] == "zmem":
            layout = zmem_line_layout(lines[j["arm"]])
        else:
            layout = line_layout(code, lines[j["arm"]])
        tcirc = to_isa(circ, backend, initial_layout=layout,
                       optimization_level=args.optimization_level, seed=0)
        ops = tcirc.count_ops()
        j["n_ancilla"] = circ.num_qubits - code.n
        j["n_z"] = int(len(code.z_stabilizers))
        j["code_n"] = code.n
        j["two_qubit"] = int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx")))
        j["depth"] = int(tcirc.depth())
        j["round_ns"] = round_ns(dur, j["tau_us"])
        depths.setdefault(j["arm"], []).append((j["depth"], j["two_qubit"]))
        compiled.append((j, tcirc))

    print("")
    for arm in sorted(depths):
        ds = [d for d, _q in depths[arm]]
        qs = [q for _d, q in depths[arm]]
        print("   {:8s} depth {}-{}   two-qubit gates {}-{}".format(arm, min(ds), max(ds), min(qs), max(qs)))

    # label-circuit symmetry: an asymmetry here is read by the estimator as a leak
    bad = []
    for arm in sorted(depths):
        by_bit = {}
        for j, _tc in compiled:
            if j["arm"] == arm:
                by_bit.setdefault((j["tau_us"], j["bit"]), (j["depth"], j["two_qubit"]))
        for tau in EXPOSURES_US:
            a, b = by_bit.get((tau, 0)), by_bit.get((tau, 1))
            if a and b and a != b:
                bad.append((arm, tau, a, b))
    if bad:
        print("   WARNING: the two label circuits do not compile identically:")
        for arm, tau, a, b in bad:
            print("      {} tau={:.0f}: b0 {} vs b1 {}".format(arm, tau, a, b))
    else:
        print("   label-circuit symmetry: every (arm, exposure) compiles identically for both labels")

    total_s, per_arm = estimate_seconds(jobs, dur, args.rep_delay_us)
    print("")
    print("{} circuits".format(len(jobs)))
    for k, v in sorted(per_arm.items()):
        print("   {:8s} {:7.1f} s".format(k, v))
    print("   TOTAL: {:.1f} s = {:.1f} min".format(total_s, total_s / 60.0))

    meta = {"tag": args.tag, "backend": backend.name, "rehearsal": bool(args.fake),
            "interleave_seed": seed_used, "interleave_seed_base": args.interleave_seed,
            "label_balance_first_half": balance(jobs) if seed_used is not None else None,
            "config": redact_config(vars(args)), "allocation_at_submission": meta_usage,
            "exposures_us": list(EXPOSURES_US), "burn_in": BURN_IN, "idle_where": "pre_check",
            "calibration": dur,
            "arms": [{"arm": a, "rounds": r, "d_Z": d, "shots": s, "pinned": p, "kind": k,
                      "exposures_us": sorted(s), "code_n": _f().n, "burn_in": BURN_IN,
                      "round_ns": round_ns(dur, 0.0)}
                     for a, _f, r, d, s, p, k in arms + ((NULL_ARM,) if not args.no_null else ())],
            "lines": {k: list(map(int, v)) for k, v in lines.items()},
            "line_stats": stats,
            "gamma_note": "gamma(tau) = 1 - exp(-round_ns(tau)/T1); round_ns from calibration above",
            "estimated_qpu_seconds": total_s, "n_circuits": len(jobs),
            "label_circuit_asymmetries": bad,
            "submission_order": [{"index": j.get("submission_index"), "arm": j["arm"],
                                  "tau_us": j["tau_us"], "bit": j["bit"],
                                  "prepared_bit": j["prepared_bit"], "shots": j["shots"]} for j in jobs]}

    os.makedirs(args.outdir, exist_ok=True)
    if args.dry_run:
        path = os.path.join(args.outdir, "meta_{}_DRYRUN.json".format(args.tag))
        with open(path, "w") as fh:
            json.dump(meta, fh, indent=2, default=float)
        print("")
        print("DRY RUN -- nothing submitted. plan frozen -> {}".format(path))
        return

    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    try:
        sampler.options.execution.rep_delay = args.rep_delay_us * 1e-6
        sampler.options.execution.init_qubits = True
        meta["rep_delay_s"] = args.rep_delay_us * 1e-6
    except Exception as exc:
        print("  WARNING: could not set rep_delay ({}); the estimate above may be wrong".format(exc))

    # one pub per cell, split when a cell asks for more shots than a pub may carry
    pubs = []
    for j, tc in compiled:
        left, part = j["shots"], 0
        while left > 0:
            n = min(left, args.max_shots)
            pubs.append((j, part, (tc, None, n)))
            left -= n
            part += 1
    max_batch = getattr(backend, "max_circuits", None) or 300
    batches = [pubs[i:i + max_batch] for i in range(0, len(pubs), max_batch)]
    print("\nsubmitting {} pubs in {} job(s)".format(len(pubs), len(batches)))

    for bi, batch in enumerate(batches):
        job = sampler.run([p for _j, _k, p in batch])
        print("  job {}/{} id={}".format(bi + 1, len(batches), job.job_id()))
        meta.setdefault("job_ids", []).append(job.job_id())
        result = job.result()
        for (j, part, _p), pub in zip(batch, result):
            if j["kind"] == "zmem":
                rec = zmemory_transcript_from_pub(pub, j["rounds"], j["n_z"])
            else:
                rec = css_transcript_from_pub(pub, j["rounds"], j["n_ancilla"], burn_in=BURN_IN)
            name = "{}_tau{:.0f}_b{}_p{}".format(j["arm"], j["tau_us"], j["bit"], part)
            out = os.path.join(args.outdir, "{}_{}.npz".format(args.tag, name))
            np.savez_compressed(out, detectors=rec["detectors"],
                                meta=json.dumps({k: v for k, v in j.items()}))
            print("    {}  shots={}".format(name, rec["detectors"].shape[0]))

    try:
        meta["qubit_calibration_after_run"] = {
            arm: qubit_snapshot(backend, line) for arm, line in lines.items()}
        drift = []
        for arm, line in lines.items():
            before = stats[arm].get("qubit_calibration_at_submission", {})
            after = meta["qubit_calibration_after_run"][arm]
            for q in before:
                a, b = before[q].get("t1_us"), after.get(q, {}).get("t1_us")
                if a and b:
                    drift.append(max(a, b) / min(a, b))
        if drift:
            print("T1 drift across the job: worst {:.2f}x, median {:.2f}x"
                  .format(max(drift), sorted(drift)[len(drift) // 2]))
            if max(drift) > 1.3:
                print("  NOTE: a qubit moved by more than 30% during this job. The gamma axis for that arm is")
                print("  a range, not a number, and the analysis should use the per-qubit vectors recorded here.")
    except Exception as exc:
        print("  WARNING: could not snapshot calibration after the run ({})".format(exc))

    path = os.path.join(args.outdir, "meta_{}.json".format(args.tag))
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("\ndone. metadata -> {}".format(path))


if __name__ == "__main__":
    main()
