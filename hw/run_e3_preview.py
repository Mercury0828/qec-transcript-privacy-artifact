"""
E3 PREVIEW -- the converse arm: a charged calibrated record, and what actually makes it reliable.

The manuscript's converse says a transcript containing a record calibrated to a logical operator leaks the logical
input almost perfectly, at a rate set by the code distance. merge_sim.py implements that record on a line -- a
repetition-code lattice-surgery merge whose seam stabilizer, combined with patch A's chain, IS the joint logical
parity Zbar_A Zbar_B.

Building it surfaced a structural limit that this script is organised around rather than hiding. A 1D merge has a
seam exactly ONE stabilizer long at every distance, where a surface-code merge has a seam of length d. So the line
version cannot show the converse's SPATIAL scaling, and measuring p_LS against d gives a curve that rises. What it
can show, and what is genuinely the converse's mechanism, is the TIME direction: repeating the charged record m
times makes it exponentially reliable.

  ARM A  p_LS versus merge rounds m, at fixed d.  PREDICTION: exponential decay in m while the data still holds,
         then a turn-up as relaxation destroys the parity being measured. The minimum is the optimal merge
         duration -- a resource-constraint number, not a curiosity.
  ARM B  p_LS versus d, at fixed m.  PREDICTION: NO improvement, and probably degradation, because the per-round
         parity report XORs d stabilizer outcomes. Reported so the paper states the limitation instead of letting
         a repetition-code curve stand in for a surface-code claim.
  ARM C  the adversary, with and without the merge records.  PREDICTION: with them, near-perfect reading of the
         logical parity; without them, the honest-memory level. This is the dichotomy on one device, one line,
         one analysis chain -- the same engine running in both directions.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from dataclasses import replace

import noise as noise_mod
from adversary import run_adversary
from merge_sim import MergeSplitMemory, merged_parity_error, paired_converse

SEED = 20260820
HERE = os.path.dirname(os.path.abspath(__file__))


def fit_decay(ms, ps):
    """Fit log p_LS against m over the decaying prefix only; returns the per-round suppression factor."""
    ms = np.asarray(ms, float)
    ps = np.asarray(ps, float)
    usable = ps > 0
    if usable.sum() < 3:
        return {"per_round_factor": None, "reason": "not enough non-zero points"}
    best_index = int(np.argmin(ps[usable]))
    optimum = {"optimal_m": float(ms[usable][best_index]), "p_ls_at_optimum": float(ps[usable][best_index])}
    prefix = np.flatnonzero(usable)[: best_index + 1]
    if len(prefix) < 3:
        return {"per_round_factor": None, "n_points": len(prefix), **optimum,
                "reason": "the minimum arrives before three points: relaxation cuts the decaying regime off "
                          "before repetition can suppress the readout error"}
    slope = np.polyfit(ms[prefix], np.log(ps[prefix]), 1)[0]
    return {"per_round_factor": float(np.exp(slope)), "n_points": len(prefix),
            "window_m": [float(m) for m in ms[prefix]], **optimum}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="heron_typical", choices=sorted(noise_mod.PRESETS))
    ap.add_argument("--distance-fixed", type=int, default=5, help="distance used for the merge-round sweep")
    ap.add_argument("--merge-rounds", type=int, nargs="+", default=[1, 3, 5, 7, 9, 13, 17, 23, 31])
    ap.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7, 9, 11])
    ap.add_argument("--merge-fixed", type=int, default=9, help="merge rounds used for the distance sweep")
    ap.add_argument("--t1-factors", type=float, nargs="+", default=[1.0, 4.0, 20.0],
                    help="scale T1 to expose the exponential-in-m regime that today's relaxation hides")
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--adversary-shots", type=int, default=16000)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "e3_preview_results.json"))
    args = ap.parse_args()

    device = noise_mod.PRESETS[args.device]
    fast = not args.full
    results = {"seed": SEED, "config": vars(args), "device_preset": device.summary(),
               "arm_a_merge_rounds": [], "arm_b_distance": [], "arm_c_adversary": []}

    print("E3 preview -- device '{}', gamma_down/round = {:.3e}".format(device.name, device.gamma_down))

    print("\narm A: p_LS versus merge rounds at d = {}, for several relaxation rates".format(args.distance_fixed))
    print("       repetition suppresses READOUT error exponentially in m, while relaxation destroys the parity")
    print("       being measured and grows with m. Where the two cross is the optimal merge duration.")
    results["arm_a_fits"] = {}
    for factor in args.t1_factors:
        variant = replace(device, name="{}_T1x{:g}".format(device.name, factor), T1_us=device.T1_us * factor)
        print("  T1 x {:g}   gamma_down/round = {:.3e}".format(factor, variant.gamma_down))
        rows = []
        for m in args.merge_rounds:
            row = merged_parity_error(args.distance_fixed, variant, pre_rounds=args.distance_fixed,
                                      merge_rounds=m, post_rounds=args.distance_fixed,
                                      shots=args.shots, seed=SEED)
            row["t1_factor"] = float(factor)
            row["gamma_down"] = variant.gamma_down
            rows.append(row)
            print("     m={:2d}  p_LS={:.5f} [{:.5f},{:.5f}]   1-2p = {:.4f}".format(
                m, row["p_ls"], row["ci95"][0], row["ci95"][1], row["converse_bound"]))
        results["arm_a_merge_rounds"].extend(rows)
        fit = fit_decay([r["merge_rounds"] for r in rows], [r["p_ls"] for r in rows])
        results["arm_a_fits"][str(factor)] = fit
        print("     fit: per-round suppression = {}   optimal m = {}   p_LS there = {}   {}".format(
            "n/a" if fit["per_round_factor"] is None else "{:.3f}".format(fit["per_round_factor"]),
            fit.get("optimal_m", "n/a"),
            "n/a" if "p_ls_at_optimum" not in fit else "{:.5f}".format(fit["p_ls_at_optimum"]),
            fit.get("reason", "")))

    print("\narm B: p_LS versus distance, at m = {}  (expected: no spatial protection on a line)".format(
        args.merge_fixed))
    for d in args.distances:
        row = merged_parity_error(d, device, pre_rounds=d, merge_rounds=args.merge_fixed, post_rounds=d,
                                  shots=args.shots, seed=SEED)
        results["arm_b_distance"].append(row)
        print("  d={:2d}  p_LS={:.5f} [{:.5f},{:.5f}]   converse bound 1-2p = {:.4f}".format(
            d, row["p_ls"], row["ci95"][0], row["ci95"][1], row["converse_bound"]))
    ps = [r["p_ls"] for r in results["arm_b_distance"]]
    results["arm_b_verdict"] = ("p_LS does not improve with distance on a line, as expected from the "
                               "one-stabilizer seam" if ps[-1] >= ps[0] else
                               "p_LS improves with distance -- unexpected for a one-stabilizer seam, investigate")
    print("     verdict: {}".format(results["arm_b_verdict"]))

    print("\narm C: adversary reading the logical PARITY, with and without the merge records")
    for d in args.distances[:3]:
        for include, label in ((False, "honest only"), (True, "with merge records")):
            x, y = paired_converse(d, device, args.adversary_shots, SEED + d,
                                   include_merge=include, merge_rounds=args.merge_fixed)
            best = run_adversary(x, y, seed=SEED, n_boot=200, fast=fast, n_perm=1000)["best"]
            results["arm_c_adversary"].append({"distance": d, "include_merge": include,
                                               "merge_rounds": args.merge_fixed, **best})
            print("  d={:2d} {:<20} TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  AUC={:.4f} -> {}".format(
                d, label, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
                best["tv_null_floor_95"], best["auc"],
                "LEAK" if best["clears_null_floor"] else "null"))

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print("\nfrozen -> {}".format(args.out))


if __name__ == "__main__":
    main()
