# -*- coding: utf-8 -*-
"""E5 analysis: the measured order in gamma, at fixed code.

The exposure knob is an explicit idle tau inserted on the data qubits each round, so the per-round
damping probability is

    gamma(tau) = 1 - exp(-(t_round^eff + tau) / T1),

where t_round^eff is the ARM'S OWN round duration.

WHERE t_round COMES FROM, and where it must not come from.  An earlier version of this file estimated it as
transpiled depth times a fixed dt.  That is wrong, and not by a little: depth is a LAYER COUNT, and a layer
holding a measurement (about 2.7 us on this device) counts the same as a layer holding a CZ (68 ns).  The
estimate put the repetition arm at gamma = 0.004 when the device's own instruction durations put it at 0.022,
and every slope read off that axis was meaningless.  The duration is now taken from the scheduled circuit
recorded at submission, or failing that from the backend's instruction durations; there is no depth fallback,
because a wrong axis is worse than a missing one.

The statistic per (arm, tau) is the same selection-free TV lower bound used throughout: fit on half the
shots, choose model and threshold on a quarter, evaluate at fixed threshold on the last quarter, with an
exact one-sided Clopper-Pearson bound.

Run:  python analyze_e5.py --tag e5-20260822
"""
from __future__ import print_function

import argparse
import glob
import json
import math
import os

import numpy as np

try:
    from .threeway_tv import three_way_tv
except ImportError:
    from threeway_tv import three_way_tv

HERE = os.path.dirname(os.path.abspath(__file__))
T1_US = 130.0
T_MEAS_US = 1.4
T1_US_DEFAULT = 130.0  # only used when the session recorded no per-line T1


def load(tag, arm, tau, datadir):
    out = []
    for bit in (0, 1):
        path = os.path.join(datadir, "{}_{}_tau{:.0f}_b{}.npz".format(tag, arm, tau, bit))
        if not os.path.exists(path):
            return None, None
        det = np.asarray(np.load(path, allow_pickle=False)["detectors"])
        out.append(det.reshape(det.shape[0], -1).astype(np.float64))
    x = np.concatenate(out, axis=0)
    y = np.concatenate([np.zeros(out[0].shape[0]), np.ones(out[1].shape[0])])
    return x, y


def round_us_from_meta(meta, arm):
    """The arm's own round duration, in microseconds, from what the submission actually recorded.

    Preference order, and each step is a real measurement rather than an estimate:
      1. `round_ns` written per arm by the submitter after scheduling the circuit on the backend;
      2. the instruction durations recorded in the session calibration (2 x two-qubit + measure + reset).
    If neither is present the analysis refuses to produce a gamma axis at all.
    """
    arms = {a["arm"]: a for a in meta.get("arms", [])}
    spec = arms.get(arm, {})
    if spec.get("round_ns"):
        return float(spec["round_ns"]) * 1e-3
    cal = (meta.get("calibration") or {}).get(arm) or meta.get("calibration") or {}
    need = ("t_2q_ns", "t_meas_ns", "t_reset_ns")
    if all(k in cal for k in need):
        return (2 * cal["t_2q_ns"] + cal["t_meas_ns"] + cal["t_reset_ns"]) * 1e-3
    raise SystemExit(
        "REFUSING to build a gamma axis for arm '{}': the session recorded no round duration and no "
        "instruction durations. Re-run the submitter, which now records both. Estimating the duration from "
        "transpiled depth is what invalidated the first exposure run and is not offered as a fallback."
        .format(arm))


def gamma_of(tau_us, t_round_us):
    return 1.0 - math.exp(-(t_round_us + tau_us) / T1_US)


def slopes(gammas, tvs):
    gl, tl = np.log(np.asarray(gammas)), np.log(np.asarray(tvs))
    local = [(tl[i] - tl[i - 1]) / (gl[i] - gl[i - 1]) for i in range(1, len(gl))]
    fit = float(np.polyfit(gl, tl, 1)[0])
    return local, fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e5-20260822")
    ap.add_argument("--datadir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--out", default=os.path.join(HERE, "e5_slopes.json"))
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.datadir, "meta_{}.json".format(args.tag))))
    exposures = meta["exposures_us"]
    burn_in = meta["burn_in"]
    arms = {a["arm"]: a for a in meta["arms"]}
    depths = meta["depths"]

    results = {}
    print("E5: measured order in gamma at fixed code   (tag {})".format(args.tag))
    for arm in ("rep3", "code412"):
        spec = arms[arm]
        d_z, rounds = spec["d_Z"], spec["rounds"]
        depth = depths[arm]["max"]
        t_round = round_us_from_meta(meta, arm)
        rows = []
        for tau in exposures:
            x, y = load(args.tag, arm, tau, args.datadir)
            if x is None:
                continue
            r = three_way_tv(x, y, seed=0)
            rows.append({"tau_us": tau, "t_round_us": t_round,
                         "gamma": gamma_of(tau, t_round),
                         "tv_point": r["point"], "tv_lower": r["lower_95_one_sided"],
                         "model": r["model"]})
        # The slope is fitted on the point estimate, not on the confidence bound: the bound carries a
        # finite-sample penalty that varies with the shot count, and reading that penalty as curvature in
        # gamma is a real way to get the exponent wrong.  See the note in analyze_e5b.py.
        good = [r for r in rows if r["tv_point"] > 0]
        print("")
        print("  {} (d_Z = {}, rounds = {}, transpiled depth {}, round {:.2f} us)"
              .format(arm, d_z, rounds, depth, t_round))
        print("  %8s %8s %10s %11s  %s" % ("tau(us)", "gamma", "TV point", "95% lower", "model"))
        for r in rows:
            print("  %8.1f %8.4f %10.4f %11.4f  %s"
                  % (r["tau_us"], r["gamma"], r["tv_point"], r["tv_lower"], r["model"]))
        if len(good) >= 3:
            local, fit = slopes([r["gamma"] for r in good], [r["tv_point"] for r in good])
            print("  local slopes: %s" % " ".join("%.2f" % s for s in local))
            print("  log-log fit : %.3f      (d_Z = %d)" % (fit, d_z))
            results[arm] = {"d_Z": d_z, "rows": rows, "local_slopes": local, "fit": fit}
        else:
            print("  too few points above the floor to fit a slope")
            results[arm] = {"d_Z": d_z, "rows": rows, "local_slopes": None, "fit": None}

    a, b = results.get("rep3"), results.get("code412")
    if a and b and a["fit"] and b["fit"]:
        print("")
        print("  CONTRAST: d_Z=1 fit %.3f   vs   d_Z=2 fit %.3f   ratio %.2f"
              % (a["fit"], b["fit"], b["fit"] / a["fit"]))
        print("  prediction from exact computation: 0.85 and 1.54, ratio 1.81")

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nwrote {}".format(args.out))
    return results


if __name__ == "__main__":
    main()
