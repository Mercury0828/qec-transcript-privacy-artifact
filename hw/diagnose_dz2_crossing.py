# -*- coding: utf-8 -*-
"""Why does the d_Z = 2 measured curve cross its own damping-only prediction?

THE OBSERVATION.  In e5c-20260823 the [[4,1,2]] Z-memory sits ABOVE the exact damping-only law at the two
shortest exposures -- far enough that even the 95% lower bound exceeds it, which a lower bound on a quantity
cannot do if that quantity is the whole story -- and BELOW it at the two longest.  The repetition arms, on the
same device in the same job, sit below their own law at every exposure and track it to 6%.

THREE CANDIDATE EXPLANATIONS, and they are not equally plausible.

  (B) gamma axis.  If T1 for this arm's data qubits is overestimated, every gamma is too small and the law is
      evaluated in the wrong place.  This is the cheapest explanation and it is testable WITHOUT more machine
      time: rescaling gamma slides the curve along the axis, and over a range where the law is close to a
      power law that mostly changes the intercept, not the slope.  The measurement's slope is 0.90 against the
      law's 1.39.  If no scale factor reproduces that, the gamma axis is not the explanation.

  (A) an additive state-dependent leak that is NOT damping.  The two logical classes here are
      (|0000> + |1111>)/sqrt2 and (|1010> + |0101>)/sqrt2: same mean excitation, different excitation PATTERN.
      Anything sensitive to the pattern rather than the count -- ZZ crosstalk between neighbouring data
      qubits, excitation-dependent readout -- distinguishes them at an order the damping calculation does not
      contain.  At d_Z = 1 the damping signal is first order and swamps such a term; at d_Z = 2 it is second
      order and does not.

  (C) attenuation at the long end.  The tau = 60 circuit runs 196 us against T1 = 248 us.  The law assumes a
      perfectly prepared codeword and unlimited estimator capacity; neither survives that.

This script fits each as a one- or two-parameter deformation of the exact law and reports which survive.  It
costs no machine time, and it decides what the next hardware cells should be -- rather than guessing.

Run:  python diagnose_dz2_crossing.py --tag e5c-20260823
"""
from __future__ import print_function

import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_arm(tag, arm):
    path = os.path.join(HERE, "e5b_results_{}.json".format(tag))
    blob = json.load(open(path))
    res = blob["results"][arm]
    rows = res["rows"]
    return (np.array([r["gamma"] for r in rows]),
            np.array([r["tv_point"] for r in rows]),
            np.array([r["tv_lower"] for r in rows]),
            np.array([r["closed_form"] for r in rows]),
            np.array([r["tau_us"] for r in rows]),
            res)


def law_at(gammas, rounds):
    from codes import code_412_light
    from damping_order import exact_tv_zchecks
    code = code_412_light()
    return np.array([exact_tv_zchecks(code, float(g), rounds)[0] for g in gammas])


def rss(pred, obs):
    return float(np.sum((np.log(np.maximum(pred, 1e-9)) - np.log(np.maximum(obs, 1e-9))) ** 2))


def fit_scale_gamma(gammas, obs, rounds):
    """(B) gamma -> c * gamma.  One parameter."""
    best = None
    for c in np.linspace(0.3, 4.0, 200):
        pred = law_at(np.clip(gammas * c, 1e-6, 0.95), rounds)
        r = rss(pred, obs)
        if best is None or r < best[1]:
            best = (float(c), r, pred)
    return best


def fit_additive(gammas, obs, rounds, law):
    """(A) law + b.  One parameter."""
    best = None
    for b in np.linspace(0.0, 0.08, 200):
        pred = law + b
        r = rss(pred, obs)
        if best is None or r < best[1]:
            best = (float(b), r, pred)
    return best


def fit_efficiency(gammas, obs, rounds, law):
    """(C) a * law.  One parameter: a flat loss of estimator efficiency or preparation quality."""
    best = None
    for a in np.linspace(0.2, 1.5, 200):
        pred = a * law
        r = rss(pred, obs)
        if best is None or r < best[1]:
            best = (float(a), r, pred)
    return best


def fit_additive_plus_saturation(gammas, obs, rounds, law):
    """(A)+(C): b + law * a / (1 + law / s).  Two parameters: an additive floor and a soft ceiling."""
    best = None
    for b in np.linspace(0.0, 0.06, 60):
        for s in np.linspace(0.1, 3.0, 60):
            pred = b + law / (1.0 + law / s)
            r = rss(pred, obs)
            if best is None or r < best[1]:
                best = ((float(b), float(s)), r, pred)
    return best


def local_slopes(x, y):
    return [(math.log(y[i] / y[i - 1]) / math.log(x[i] / x[i - 1])) for i in range(1, len(x))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e5c-20260823")
    ap.add_argument("--arm", default="code412")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    g, point, lower, law, tau, res = load_arm(args.tag, args.arm)
    rounds = res["rounds"]
    print("d_Z = 2 crossing diagnosis   ({}, arm {}, rounds {})".format(args.tag, args.arm, rounds))
    print("%8s %9s %10s %11s %11s %9s" % ("tau(us)", "gamma", "measured", "95% lower", "law", "meas/law"))
    for i in range(len(g)):
        print("%8.1f %9.4f %10.4f %11.4f %11.4f %9.2f"
              % (tau[i], g[i], point[i], lower[i], law[i], point[i] / law[i]))
    print("   local slopes  measured {}".format(" ".join("%.2f" % s for s in local_slopes(g, point))))
    print("   local slopes  law      {}".format(" ".join("%.2f" % s for s in local_slopes(g, law))))

    print("")
    print("FITS  (residual is sum of squared log differences; lower is better)")
    c, r_b, pred_b = fit_scale_gamma(g, point, rounds)
    b, r_a, pred_a = fit_additive(g, point, rounds, law)
    a, r_c, pred_c = fit_efficiency(g, point, rounds, law)
    (b2, s2), r_ac, pred_ac = fit_additive_plus_saturation(g, point, rounds, law)
    print("  (B) gamma -> {:.2f} x gamma            residual {:.4f}".format(c, r_b))
    print("  (A) law + {:.4f}                     residual {:.4f}".format(b, r_a))
    print("  (C) {:.2f} x law                       residual {:.4f}".format(a, r_c))
    print("  (A+C) {:.4f} + law/(1 + law/{:.2f})   residual {:.4f}".format(b2, s2, r_ac))

    print("")
    print("WHAT EACH FIT PREDICTS, against what was measured")
    print("%8s %10s %9s %9s %9s %9s" % ("tau", "measured", "(B)", "(A)", "(C)", "(A+C)"))
    for i in range(len(g)):
        print("%8.1f %10.4f %9.4f %9.4f %9.4f %9.4f"
              % (tau[i], point[i], pred_b[i], pred_a[i], pred_c[i], pred_ac[i]))

    print("")
    ranked = sorted([("B: gamma axis", r_b, 1), ("A: additive non-damping leak", r_a, 1),
                     ("C: flat attenuation", r_c, 1), ("A+C: additive floor + soft ceiling", r_ac, 2)],
                    key=lambda t: t[1])
    for name, r, k in ranked:
        print("   {:<38s} residual {:.4f}   ({} parameter{})".format(name, r, k, "" if k == 1 else "s"))

    # The decisive structural point, which needs no fitting at all.
    print("")
    lo_over = [(tau[i], lower[i], law[i]) for i in range(len(g)) if lower[i] > law[i]]
    if lo_over:
        print("STRUCTURAL: at tau = {} the 95% LOWER bound exceeds the damping-only law."
              .format(", ".join("%.0f" % t for t, _l, _w in lo_over)))
        print("   A lower confidence bound on the transcript's total variation cannot exceed the true total")
        print("   variation except by the 5% the confidence level allows, and it happens at {} of {} cells."
              .format(len(lo_over), len(g)))
        print("   So the transcript carries distinguishability that amplitude damping alone does not account")
        print("   for.  That rules out (C) as a complete explanation -- attenuation only ever pushes the")
        print("   measurement DOWN -- and it is not what a wrong gamma axis looks like either, unless the")
        print("   axis error also reproduces the slope, which is what fit (B) above tests.")

    out = args.out or os.path.join(HERE, "dz2_crossing_diagnosis_{}.json".format(args.tag))
    with open(out, "w") as fh:
        json.dump({"tag": args.tag, "arm": args.arm, "rounds": rounds,
                   "gamma": g.tolist(), "measured": point.tolist(), "lower": lower.tolist(),
                   "law": law.tolist(), "tau_us": tau.tolist(),
                   "fits": {"scale_gamma": {"c": c, "residual": r_b},
                            "additive": {"b": b, "residual": r_a},
                            "efficiency": {"a": a, "residual": r_c},
                            "additive_saturation": {"b": b2, "s": s2, "residual": r_ac}}},
                  fh, indent=2)
    print("\nwrote {}".format(out))


if __name__ == "__main__":
    main()
