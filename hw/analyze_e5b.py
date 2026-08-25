# -*- coding: utf-8 -*-
"""E5b analysis: the measured order in gamma at fixed code, and the curve it is one number out of.

THREE STATEMENTS, in increasing strength.

  (i)   the exponent.  d log TV / d log gamma over the exposure grid, against the code's own d_Z.
  (ii)  the coefficient.  For the repetition family the closed-form leading term is nT*gamma, so two
        configurations with different nT must sit in that ratio.  A single arm cannot test this.
  (iii) the curve.  The whole exposure dependence is predicted with no free parameter:

            TV(gamma) = 1 - (1-gamma)^{nT} - gamma^n * sum_{k<T} (1-gamma)^{nk},

        of which the exponent is the small-gamma limit.  A lower bound on a hardware transcript must sit
        BELOW this curve and, if the mechanism is the one claimed, track its shape.

The gamma axis comes from the backend's own instruction durations, recorded at submission.  There is no
depth-based fallback: reconstructing a duration from a layer count is what invalidated the first exposure run.

The null arm is not decoration.  It acquires one logical class twice under two labels, interleaved with
everything else, so whatever total variation the estimator finds there is drift or acquisition artifact.  It is
subtracted from nothing -- it is reported alongside, as the scale below which no claim is made.

Run:  python analyze_e5b.py --tag e5b-<stamp>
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


def load_cell(datadir, tag, arm, tau):
    """All parts of one (arm, exposure) cell, both labels, concatenated in file order."""
    xs, ys = [], []
    for bit in (0, 1):
        pattern = os.path.join(datadir, "{}_{}_tau{:.0f}_b{}_p*.npz".format(tag, arm, tau, bit))
        parts = sorted(glob.glob(pattern))
        if not parts:
            return None, None
        chunks = []
        for path in parts:
            det = np.asarray(np.load(path, allow_pickle=False)["detectors"])
            chunks.append(det.reshape(det.shape[0], -1))
        arr = np.concatenate(chunks, axis=0)
        xs.append(arr.astype(np.float64))
        ys.append(np.full(arr.shape[0], bit))
    return np.concatenate(xs), np.concatenate(ys)


def gamma_of(tau_us, cal, t1_us):
    t_round_us = (2 * cal["t_2q_ns"] + cal["t_meas_ns"] + cal["t_reset_ns"]) * 1e-3 + tau_us
    return 1.0 - math.exp(-t_round_us / t1_us)


def closed_form_tv(n, rounds, gamma):
    """Exact damping-only transcript TV for the bit-flip repetition family; no free parameter."""
    return 1.0 - (1.0 - gamma) ** (n * rounds) - gamma ** n * sum(
        (1.0 - gamma) ** (n * k) for k in range(rounds))


_ZMEM_CACHE = {}


def zmem_reference(gamma, rounds):
    """Exact transcript TV for the [[4,1,2]] Z-checks-only memory: the d_Z = 2 arm's parameter-free curve.

    CAVEAT, and it is not small.  The exact law is computed at a single gamma, i.e. it assumes every data
    qubit decays at the same rate.  The four qubits this arm landed on have T1 = 450, 209, 247 and 129 us --
    a 3.5-fold spread -- because the arm was not pinned to a chosen line and the transpiler had no reason to
    care.  Evaluating the curve at the median is therefore an approximation, and the repetition arms, which
    WERE pinned, do not carry it.  Any future run of this arm should pin it.
    """
    key = (round(float(gamma), 6), int(rounds))
    if key not in _ZMEM_CACHE:
        from codes import code_412_light
        from damping_order import exact_tv_zchecks
        _ZMEM_CACHE[key] = exact_tv_zchecks(code_412_light(), gamma, rounds)[0]
    return _ZMEM_CACHE[key]


def loglog_fit(gammas, values):
    g, v = np.asarray(gammas, float), np.asarray(values, float)
    keep = v > 0
    if keep.sum() < 3:
        return None, None
    lg, lv = np.log(g[keep]), np.log(v[keep])
    slope, intercept = np.polyfit(lg, lv, 1)
    resid = lv - (slope * lg + intercept)
    se = float(np.sqrt((resid ** 2).sum() / max(len(lg) - 2, 1) / ((lg - lg.mean()) ** 2).sum()))
    return float(slope), se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--datadir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.datadir, "meta_{}.json".format(args.tag))))
    cal = meta["calibration"]
    exposures = meta["exposures_us"]
    arms = {a["arm"]: a for a in meta["arms"]}
    line_stats = meta.get("line_stats", {})

    print("E5b: the order in gamma at fixed code   (tag {}, backend {})".format(args.tag, meta["backend"]))
    print("round at tau=0: {:.2f} us   idle placement: {}".format(
        (2 * cal["t_2q_ns"] + cal["t_meas_ns"] + cal["t_reset_ns"]) * 1e-3, meta.get("idle_where")))

    results, null_level = {}, None
    for arm, spec in arms.items():
        t1 = (line_stats.get(arm) or {}).get("t1_us_median") or 130.0
        rows = []
        for tau in exposures:
            x, y = load_cell(args.datadir, args.tag, arm, tau)
            if x is None:
                continue
            r = three_way_tv(x, y, seed=0)
            g = gamma_of(tau, cal, t1)
            row = {"tau_us": tau, "gamma": g, "tv_point": r["point"],
                   "tv_lower": r["lower_95_one_sided"], "model": r["model"],
                   "n_shots": int(len(y) // 2),
                   "density_b0": float(x[y == 0].mean()), "density_b1": float(x[y == 1].mean())}
            if arm.startswith("rep"):
                row["closed_form"] = closed_form_tv(spec.get("code_n", int(arm[3:])), spec["rounds"], g)
            elif spec.get("kind") == "zmem":
                row["closed_form"] = zmem_reference(g, spec["rounds"])
            rows.append(row)
        if not rows:
            continue
        print("")
        print("  {}  (d_Z = {}, rounds = {}, T1 median {:.0f} us)".format(arm, spec["d_Z"], spec["rounds"], t1))
        header = "  %8s %8s %9s %11s %11s %10s" % ("tau(us)", "gamma", "TV point", "95% lower", "closed form",
                                                   "shots")
        print(header)
        for r in rows:
            print("  %8.1f %8.4f %9.4f %11.4f %11s %10d"
                  % (r["tau_us"], r["gamma"], r["tv_point"], r["tv_lower"],
                     "%.4f" % r["closed_form"] if "closed_form" in r else "-", r["n_shots"]))

        if arm.startswith("null"):
            null_level = max(r["tv_lower"] for r in rows)
            print("  ON-DEVICE NULL: the same logical class under two labels -> {:.4f}".format(null_level))
            print("  No claim below this level is supported by this session.")
            results[arm] = {"rows": rows, "null_level": null_level}
            continue

        # FIT ON THE POINT ESTIMATE, NOT ON THE BOUND.  With tau* fixed on the validation split before the
        # test split is touched, TPR - FPR on the test split is unbiased for the population value; the
        # Clopper-Pearson bound is that quantity minus a finite-sample penalty that shrinks as 1/sqrt(n).
        # When the shot count varies across the exposure grid -- which it does, because the required count
        # scales as gamma^{-2 d_Z} -- that penalty varies too, and fitting a log-log slope through the
        # BOUNDS reads the varying penalty as curvature in gamma.  On the offline rehearsal that turned a
        # true slope of 1.45 into 1.61.  The bound is the error bar; the point estimate is the measurement.
        good = [r for r in rows if r["tv_point"] > 0]
        slope, se = loglog_fit([r["gamma"] for r in good], [r["tv_point"] for r in good])
        counts = {r["n_shots"] for r in rows}
        if len(counts) > 1:
            print("  note: shot counts vary across this arm ({}); the slope is fitted on point estimates, "
                  "which is why that is safe".format(", ".join("{:,}".format(c) for c in sorted(counts))))
        if slope is None:
            print("  too few points above the floor to fit an exponent")
        else:
            print("  exponent  d log TV / d log gamma = {:.2f} +- {:.2f}      d_Z = {}"
                  .format(slope, se, spec["d_Z"]))
            if any("closed_form" in r for r in rows):
                with_ref = [r for r in rows if r.get("closed_form", 0) > 0]
                ex_slope, _ = loglog_fit([r["gamma"] for r in with_ref], [r["closed_form"] for r in with_ref])
                if ex_slope is not None:
                    print("  the exact law over THIS gamma range predicts {:.2f}, not {} -- the integer is the"
                          .format(ex_slope, spec["d_Z"]))
                    print("  gamma -> 0 limit, and this device cannot reach it. The prediction under test is "
                          "the curve.")
                # THE EXPONENT IS ONLY WORTH FITTING WHERE THE ESTIMATOR IS EFFICIENT.  TPR - FPR at a fixed
                # threshold is unbiased for the separation THIS classifier achieves, not for the population
                # TV: where the signal is small the classifier trained on half the shots finds a worse
                # direction, and the point estimate falls below the law by more than sampling noise.  That
                # shortfall shrinks as the signal grows, which a log-log fit reads as extra slope.  So the
                # exponent is also reported over the cells that recover at least 80% of the reference curve,
                # and the two numbers are printed side by side rather than one of them being chosen.
                eff = [r for r in with_ref if r["tv_point"] / r["closed_form"] >= 0.80]
                if len(eff) >= 3:
                    s_eff, se_eff = loglog_fit([r["gamma"] for r in eff], [r["tv_point"] for r in eff])
                    s_ref, _ = loglog_fit([r["gamma"] for r in eff], [r["closed_form"] for r in eff])
                    print("  over the {} cells recovering >=80% of the curve (tau >= {:.0f} us): {:.2f} +- {:.2f}"
                          "   against the law's {:.2f}".format(len(eff), min(r["tau_us"] for r in eff),
                                                               s_eff, se_eff, s_ref))
                else:
                    print("  fewer than three cells recover 80% of the curve; the full-grid exponent above is "
                          "inflated by the low-signal cells and should not be quoted on its own")
        if any("closed_form" in r for r in rows):
            ratios = [r["tv_point"] / r["closed_form"] for r in rows if r.get("closed_form", 0) > 0]
            if ratios:
                print("  point / closed form: {:.2f} to {:.2f}   (sampling noise aside, must not exceed 1.00)"
                      .format(min(ratios), max(ratios)))
                over = [r for r in rows if r.get("closed_form", 0) > 0 and r["tv_lower"] > r["closed_form"]]
                if over:
                    print("  WARNING: at tau = {} the 95% LOWER bound exceeds the damping-only law. A lower "
                          "bound".format(", ".join("%.0f" % r["tau_us"] for r in over)))
                    print("  cannot do that if damping is the whole leak, so either the gamma axis is wrong "
                          "or the")
                    print("  transcript carries distinguishability the damping calculation does not contain.")
                elif max(ratios) > 1.10:
                    print("  note: the POINT estimate sits {:.0%} above the law at its worst cell. The lower "
                          "bound does not, so this is within what sampling noise can do.".format(
                              max(ratios) - 1.0))
        results[arm] = {"d_Z": spec["d_Z"], "rounds": spec["rounds"], "rows": rows,
                        "slope": slope, "slope_se": se}

    # (ii) the coefficient, across the two d_Z = 1 configurations
    reps = sorted(k for k in results if k.startswith("rep"))
    if len(reps) == 2:
        a, b = (results[reps[0]], results[reps[1]])
        na, nb = int(reps[0][3:]), int(reps[1][3:])
        pred = (nb * b["rounds"]) / float(na * a["rounds"])
        # Read the ratio off the CLEANEST shared cell, not the smallest exposure.  The smallest exposure is
        # exactly where the classifier recovers least of the curve, and it recovers a different fraction for
        # the two configurations, so a ratio taken there measures the estimator as much as the coefficient.
        def best_cell(rows):
            usable = [r for r in rows if r.get("closed_form", 0) > 0 and r["tv_point"] > 0]
            return max(usable, key=lambda r: r["tv_point"] / r["closed_form"]) if usable else None
        ca, cb = best_cell(a["rows"]), best_cell(b["rows"])
        print("")
        if ca and cb:
            shared = [(ra, rb) for ra in a["rows"] for rb in b["rows"]
                      if abs(ra["tau_us"] - rb["tau_us"]) < 1e-9
                      and ra.get("closed_form", 0) > 0 and rb.get("closed_form", 0) > 0]
            clean = [(ra, rb) for ra, rb in shared
                     if min(ra["tv_point"] / ra["closed_form"], rb["tv_point"] / rb["closed_form"]) >= 0.80]
            use = clean[0] if clean else shared[-1]
            seen = use[1]["tv_point"] / max(use[0]["tv_point"], 1e-12)
            print("  COEFFICIENT: nT ratio predicted {:.2f}, measured {:.2f} at tau = {:.0f} us"
                  .format(pred, seen, use[0]["tau_us"]))
            if not clean:
                print("               (no cell recovers 80% of the curve for both arms; treat this as indicative)")

    if null_level is not None:
        real = [r["tv_lower"] for k, v in results.items() if k != "null" for r in v["rows"]]
        if real:
            print("  smallest real-cell bound {:.4f} against an on-device null of {:.4f}"
                  .format(min(real), null_level))

    out = args.out or os.path.join(HERE, "e5b_results_{}.json".format(args.tag))
    with open(out, "w") as fh:
        json.dump({"tag": args.tag, "backend": meta["backend"], "calibration": cal,
                   "results": results}, fh, indent=2, default=float)
    print("\nwrote {}".format(out))
    return results


if __name__ == "__main__":
    main()
