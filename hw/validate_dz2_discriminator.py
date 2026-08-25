# -*- coding: utf-8 -*-
"""Offline rehearsal of the measurement that would identify the d_Z = 2 additive leak.

WHERE THIS STARTS.  diagnose_dz2_crossing.py fits the e5c measurement as deformations of the exact
damping-only law and finds that a gamma-axis error (residual 0.52) and a flat attenuation (0.57) both fail,
while an additive floor of about 0.023 plus a soft ceiling fits at 0.0096.  Two of five cells have a 95%
LOWER bound above the law, which attenuation can never produce.  So there is distinguishability in this
transcript that amplitude damping does not account for, and the question is what it is.

THE MEASUREMENT.  Hold the exposure fixed and vary the number of RECORDED rounds.  The damping law grows with
rounds in a way the exact calculation gives exactly.  An additive term does not grow the same way, and how it
grows says where it comes from:

    per-round origin   (readout or measurement crosstalk, sensitive to the data qubits' excitation pattern)
                       -> the extra distinguishability accumulates with every recorded round
    preparation origin (the X_bar application, or the last burn-in round)
                       -> the extra distinguishability is there at one round and does not grow

WHAT THIS SCRIPT CHECKS, and it is the point of running it.  Not "is the pipeline correct" -- that was
established for this arm already.  It is whether the proposed cells can TELL THE TWO HYPOTHESES APART at an
affordable shot count.  A discriminator that cannot discriminate is worth no machine time, and the only way to
know before spending it is to simulate both hypotheses and check the answers differ by more than the error
bars.

Run:  python validate_dz2_discriminator.py
"""
from __future__ import print_function

import argparse
import json
import math
import os

import numpy as np

from codes import code_412_light
from damping_order import transcript_law_zchecks
from threeway_tv import three_way_tv
from validate_e5_offline import cached_calibration, gamma_of

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260823
ROUNDS_SWEEP = (1, 2, 3)
TAU_FIXED_US = 3.0
TAU_ZERO_US = 0.0

CHECKS = []


def check(ok, label, detail=""):
    CHECKS.append((bool(ok), label, detail))
    print("   [{}] {}{}".format("PASS" if ok else "FAIL", label, "   " + detail if detail else ""))
    return bool(ok)


def sample_records(code, bit, gamma, rounds, shots, rng, q_common=0.0,
                   q_extra_per_round=0.0, q_extra_prep=0.0):
    """Draw transcripts from the exact Z-checks-only law, then corrupt the recorded syndrome bits.

    `q_common` is a class-INDEPENDENT flip on every recorded bit: ordinary readout and gate error, which adds
    noise and no distinguishability.  The two `q_extra` terms are applied to the b = 1 class only, and they
    are the two hypotheses being told apart -- one acting in every recorded round, one only in the first.
    Injecting them on one class is a caricature of a state-dependent channel, but it is the right caricature:
    what the discriminator has to resolve is HOW the extra distinguishability scales with rounds, and that is
    controlled by where it is applied, not by its microscopic form.
    """
    law, _pruned = transcript_law_zchecks(code, bit, gamma, rounds)
    keys = list(law)
    probs = np.array([law[k] for k in keys], float)
    probs /= probs.sum()
    table = np.array(keys, dtype=np.uint8)
    syn = table[rng.choice(len(keys), size=shots, p=probs)]
    n_z = syn.shape[1] // rounds
    syn = syn.reshape(shots, rounds, n_z)

    if q_common:
        syn = syn ^ (rng.random(syn.shape) < q_common).astype(np.uint8)
    if bit == 1:
        if q_extra_per_round:
            syn = syn ^ (rng.random(syn.shape) < q_extra_per_round).astype(np.uint8)
        if q_extra_prep:
            first = syn[:, :1, :]
            syn[:, :1, :] = first ^ (rng.random(first.shape) < q_extra_prep).astype(np.uint8)

    det = syn.copy()
    det[:, 1:, :] ^= syn[:, :-1, :]
    return det.reshape(shots, -1).astype(np.float64)


def measure(code, gamma, rounds, shots, rng, **kw):
    x0 = sample_records(code, 0, gamma, rounds, shots, rng, **kw)
    x1 = sample_records(code, 1, gamma, rounds, shots, rng, **kw)
    x = np.concatenate([x0, x1])
    y = np.concatenate([np.zeros(shots), np.ones(shots)])
    return three_way_tv(x, y, seed=0)


def damping_only_law(code, gamma, rounds):
    from damping_order import exact_tv_zchecks
    return exact_tv_zchecks(code, gamma, rounds)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=150000)
    ap.add_argument("--q-common", type=float, default=0.01)
    ap.add_argument("--out", default=os.path.join(HERE, "validate_dz2_discriminator.json"))
    args = ap.parse_args()

    dev = cached_calibration()
    code = code_412_light()
    rng = np.random.default_rng(SEED)
    g_fixed = gamma_of(TAU_FIXED_US, dev)
    g_zero = gamma_of(TAU_ZERO_US, dev)

    print("d_Z = 2 DISCRIMINATOR -- offline rehearsal, no machine time")
    print("exposure held at tau = {:.0f} us (gamma = {:.4f}); rounds swept over {}"
          .format(TAU_FIXED_US, g_fixed, ROUNDS_SWEEP))
    print("class-independent background q = {:.3f} on every recorded syndrome bit".format(args.q_common))

    # ---- the prediction the two hypotheses have to be separated against -------------------------------
    print("")
    print("1  THE DAMPING-ONLY LAW, which both hypotheses sit on top of")
    print("   %8s %12s" % ("rounds", "exact TV"))
    base = {}
    for r in ROUNDS_SWEEP:
        base[r] = damping_only_law(code, g_fixed, r)
        print("   %8d %12.4f" % (r, base[r]))
    growth = base[3] / base[1]
    print("   the law itself grows {:.2f}x from 1 round to 3".format(growth))

    # ---- calibrate each hypothesis to the SAME observed excess at rounds = 3 --------------------------
    # e5c measured 0.0523 at tau = 3, rounds = 3, against a law of 0.0331: an excess of about 0.019.
    target_excess = 0.019
    print("")
    print("2  CALIBRATING BOTH HYPOTHESES to the excess actually observed at rounds = 3 (+{:.3f})"
          .format(target_excess))
    calib = {}
    for name, kwarg in (("per_round", "q_extra_per_round"), ("prep_only", "q_extra_prep")):
        best = None
        for q in np.linspace(0.0, 0.06, 25):
            r = measure(code, g_fixed, 3, 40000, np.random.default_rng(SEED + 1), q_common=args.q_common,
                        **{kwarg: float(q)})
            excess = r["point"] - base[3]
            if best is None or abs(excess - target_excess) < abs(best[1] - target_excess):
                best = (float(q), excess)
        calib[name] = best[0]
        print("   {:<10s} q = {:.4f}  gives excess {:+.4f} at rounds = 3".format(name, best[0], best[1]))

    # ---- the actual discriminator ---------------------------------------------------------------------
    print("")
    print("3  DOES THE ROUNDS SWEEP SEPARATE THEM?  {:,} shots per class per cell".format(args.shots))
    print("   %8s %11s %11s %11s %11s %11s"
          % ("rounds", "law", "per_round", "  (lower)", "prep_only", "  (lower)"))
    curves = {"per_round": [], "prep_only": []}
    lowers = {"per_round": [], "prep_only": []}
    for r in ROUNDS_SWEEP:
        row = {}
        for name, kwarg in (("per_round", "q_extra_per_round"), ("prep_only", "q_extra_prep")):
            res = measure(code, g_fixed, r, args.shots, np.random.default_rng(SEED + 7 * r),
                          q_common=args.q_common, **{kwarg: calib[name]})
            row[name] = res
            curves[name].append(res["point"])
            lowers[name].append(res["lower_95_one_sided"])
        print("   %8d %11.4f %11.4f %11.4f %11.4f %11.4f"
              % (r, base[r], row["per_round"]["point"], row["per_round"]["lower_95_one_sided"],
                 row["prep_only"]["point"], row["prep_only"]["lower_95_one_sided"]))

    ex_pr = [curves["per_round"][i] - base[r] for i, r in enumerate(ROUNDS_SWEEP)]
    ex_po = [curves["prep_only"][i] - base[r] for i, r in enumerate(ROUNDS_SWEEP)]
    print("")
    print("   excess over the law:  per_round {}".format(" ".join("%+.4f" % v for v in ex_pr)))
    print("                         prep_only {}".format(" ".join("%+.4f" % v for v in ex_po)))
    print("   excess ratio 3 rounds / 1 round:  per_round {:.2f}   prep_only {:.2f}"
          .format(ex_pr[2] / max(ex_pr[0], 1e-9), ex_po[2] / max(ex_po[0], 1e-9)))

    # the separation that matters is at rounds = 1, where the two hypotheses disagree most
    gap = abs(curves["per_round"][0] - curves["prep_only"][0])
    err = max(curves["per_round"][0] - lowers["per_round"][0],
              curves["prep_only"][0] - lowers["prep_only"][0])
    print("")
    print("   at rounds = 1 the two hypotheses predict {:.4f} and {:.4f}: a gap of {:.4f},"
          .format(curves["per_round"][0], curves["prep_only"][0], gap))
    print("   against a one-sided confidence half-width of {:.4f} at {:,} shots.".format(err, args.shots))

    check(gap > 2 * err,
          "the rounds sweep separates a per-round leak from a preparation-only leak",
          "gap {:.4f} against {:.4f} of confidence half-width".format(gap, err))
    check(ex_pr[2] / max(ex_pr[0], 1e-9) > 1.5,
          "a per-round leak visibly accumulates with rounds",
          "excess grows {:.2f}x".format(ex_pr[2] / max(ex_pr[0], 1e-9)))
    check(ex_po[2] / max(ex_po[0], 1e-9) < 1.5,
          "a preparation-only leak visibly does not",
          "excess grows {:.2f}x".format(ex_po[2] / max(ex_po[0], 1e-9)))
    check(min(lowers["per_round"] + lowers["prep_only"]) > 0,
          "every cell in the sweep clears the confidence floor",
          "lowest {:.4f}".format(min(lowers["per_round"] + lowers["prep_only"])))

    # ---- the tau = 0 cell, where the additive term is the largest share of the signal -----------------
    print("")
    print("4  THE tau = 0 CELL -- the damping law is smallest there, so an additive term shows most clearly")
    law0 = damping_only_law(code, g_zero, 3)
    r0 = measure(code, g_zero, 3, args.shots, np.random.default_rng(SEED + 99),
                 q_common=args.q_common, q_extra_per_round=calib["per_round"])
    print("   gamma {:.4f}   law {:.4f}   with a per-round leak {:.4f} (lower {:.4f})   ratio {:.2f}"
          .format(g_zero, law0, r0["point"], r0["lower_95_one_sided"], r0["point"] / law0))
    check(r0["lower_95_one_sided"] > 0,
          "the tau = 0 cell clears the floor at {:,} shots".format(args.shots),
          "lower {:.4f}".format(r0["lower_95_one_sided"]))

    n_fail = sum(1 for ok, _l, _d in CHECKS if not ok)
    print("")
    print("{}/{} checks passed".format(len(CHECKS) - n_fail, len(CHECKS)))
    for ok, label, detail in CHECKS:
        if not ok:
            print("   FAILED: {}   {}".format(label, detail))
    if n_fail == 0:
        print("VERDICT: the rounds sweep is worth submitting; it can tell the two origins apart.")
    else:
        print("VERDICT: this design does not discriminate. Do not spend machine time on it as it stands.")

    with open(args.out, "w") as fh:
        json.dump({"checks": [{"ok": o, "label": l, "detail": d} for o, l, d in CHECKS],
                   "gamma_fixed": g_fixed, "gamma_zero": g_zero, "law": base,
                   "calibration": calib, "curves": curves, "lowers": lowers,
                   "tau0": {"law": law0, "point": r0["point"], "lower": r0["lower_95_one_sided"]}},
                  fh, indent=2, default=float)
    print("wrote {}".format(args.out))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
