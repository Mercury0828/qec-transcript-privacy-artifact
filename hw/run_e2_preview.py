"""
E2 PREVIEW -- the amplitude-damping transcript leak has order d_Z, the code's Z-distance.

codes.py derives, from the stabilizer algebra alone, that the lowest excitation-pattern moment able to distinguish
|0_L> from |1_L> has weight d_Z, so the transcript should separate at order gamma^{d_Z}. This script tests that
claim, and -- equally important -- establishes which parts of it a simulation can test at all.

  ARM 0  MOMENT CHECK (exact, no sampling noise). At gamma = 0 with a shared seed both classes sit in the same
         syndrome sector and differ by exactly X_bar, so their moments can be compared exactly. PREDICTION: the
         first weight at which any moment differs equals d_Z, and the multiplicity there equals the number of
         minimum-weight logical-Z representatives counted by the GF(2) algebra. Two independent computations must
         agree or one is wrong. THIS is the primary verification of the criterion; it has no error bars to argue
         about and it holds at every distance the algebra can reach.

  ARM 1  SCALING, where it is feasible. Sweep gamma inside the perturbative window and fit the log-log slope of
         |rho_1 - rho_0|. PREDICTION: slope = d_Z. Feasible for d_Z = 1 and NOT feasible above it -- see below.

  ARM 2  CONTRAST at matched gamma: repetition versus surface, same damping, rounds, shots, adversary.
         PREDICTION: repetition leaks, surface at the floor. This is E1's referee objection answered -- the
         repetition code is not "trivially leaky", it is the d_Z = 1 end of a law.

  ARM 3  PREPARATION TRANSIENT. |1_L> prepared as X_bar|0...0> starts a round with d more excitations than
         |0...0>; prepared by applying X_bar to an established code state, it does not. Separates a preparation
         side channel from the steady-state effect the theorem is about.

WHY ARM 1 STOPS AT d_Z = 1, AND WHY MORE SHOTS DO NOT FIX IT. Two constraints multiply, and the second one is the
one that actually closes the door.

  1. PERTURBATIVITY. The exponent describes only the regime where the expected damping events per shot,
     gamma * n * (rounds + burn_in), stay well below one. That caps gamma at gamma_max = cap / (n * T) -- 0.012
     for n = 3, 0.009 for n = 4, 0.004 for n = 9. The cap tightens as the code grows, which is the opposite of
     what one would want.
  2. LEVER ARM. Fitting a slope k needs the BOTTOM of the fitting window to clear the resolution floor as well as
     the top, and delta_rho at the bottom is smaller by L^k for a window spanning L. The floor is essentially
     gamma-independent, so the shots required scale as L^{2k} beyond bare detection: 9x for k = 1, 81x for k = 2,
     729x for k = 3 at L = 3.

Measured consequence, from `feasibility_table()` using each code's own prefactor and its own achieved floor:

    code                  gamma_max   shots to detect   shots for an identifiable slope
    repetition d=3          0.0119            2.4e+01                          2.2e+02   measured: 0.97
    repetition d=5          0.0071            1.8e+01                          1.6e+02   measured: 0.98
    [[4,1,2]]  d_Z=2        0.0089            1.1e+06                          8.9e+07   not measurable
    surface d=3, d_Z=3      0.0040            1.3e+11                          9.6e+13   not measurable

The d_Z = 2 case was actually attempted at 2 million shots per class, which is enough to DETECT the leak at two
gammas and nowhere near enough to measure its slope: the admitted points spanned a factor of 2.2 where at least 3
is needed. Reducing the round count to widen gamma_max does not rescue it either -- fewer rounds means fewer
detectors per shot, so the floor rises roughly as fast as the window opens.

Two earlier drafts of this script DID report exponents for d_Z = 2 and 3, by choosing gamma windows far outside
the perturbative regime; one returned a confident 0.99, r^2 = 0.93 for a code whose exponent is 2. The suppression
that makes the privacy claim strong is exactly what makes the exponent unmeasurable by brute force. So the claim
rests on ARM 0 (exact, at every d_Z) and ARM 2 (an operational bound), and this script refuses to fit a slope it
cannot identify.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import math

import numpy as np

from adversary import run_adversary
from codes import code_412, leak_order_table, repetition_code, rotated_surface_code
from stabsim import density_stream, moment_check, paired

SEED = 20260820
HERE = os.path.dirname(os.path.abspath(__file__))

# Gamma windows inside each code's perturbative cap gamma * n * (rounds + burn_in) <
# PERTURBATIVITY_CAP. The burn-in rounds count: the recorded detectors depend on the state those
# rounds produced, so the expansion has to converge over the whole history, not just the recorded part.
GAMMA_WINDOWS = {
    1: (0.0010, 0.0018, 0.0032, 0.0056, 0.0100, 0.0135),
    2: (0.0018, 0.0030, 0.0048, 0.0070, 0.0090, 0.0105),
    3: (0.0012, 0.0018, 0.0026, 0.0035, 0.0043, 0.0050),
}
# d_Z = 3 gets few shots on purpose: the feasibility table shows the exponent is unresolvable there by
# ~10 orders of magnitude, so spending statevector time on it buys nothing but a slower 'below floor'.
DENSITY_SHOTS = {1: 400_000, 2: 400_000, 3: 40_000}
PERTURBATIVITY_CAP = 0.5


def code_zoo():
    """The ladder. Two d_Z = 1 codes of different size, so a slope of 1 cannot be blamed on n."""
    return [repetition_code(3), repetition_code(5), code_412(), rotated_surface_code(3)]


# ------------------------------------------------------------------------------------------------ statistics
def density_difference(a, b, exact_null=False, n_perm=1000, seed=0):
    """|mean(b) - mean(a)| with a confidence interval, a null floor, and a p-value.

    ANALYTIC BY DEFAULT, AND THAT IS A CONSIDERED CHOICE. The classifier statistic elsewhere in this package needs
    permutation nulls because it is a maximum over thresholds -- positively biased, and nowhere near normal. This
    statistic is a difference of two means over hundreds of thousands of independent shots, where the central limit
    theorem is not an approximation worth arguing about, and where 1000 permutations of an 800k-element array cost
    more wall clock than the physics simulation that produced it. So the null is
    N(0, s^2) with s^2 = pooled variance * (1/n_a + 1/n_b), the floor is its 97.5th percentile, and the p-value is
    the two-sided normal tail.

    `exact_null=True` runs the permutation version instead. Use it to spot-check the analytic floor at a small shot
    count; `_selftest_null()` does exactly that and is part of the validation suite.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n_a, n_b = a.size, b.size
    observed = abs(float(b.mean() - a.mean()))

    se = math.sqrt(a.var(ddof=1) / n_a + b.var(ddof=1) / n_b)
    pooled_var = np.concatenate([a, b]).var(ddof=1)
    null_se = math.sqrt(pooled_var * (1.0 / n_a + 1.0 / n_b))

    if exact_null:
        rng = np.random.default_rng(seed)
        pooled = np.concatenate([a, b])
        null = np.array([abs(s[n_a:].mean() - s[:n_a].mean())
                         for s in (rng.permutation(pooled) for _ in range(n_perm))])
        floor = float(np.quantile(null, 0.95))
        p_value = float((1 + (null >= observed).sum()) / (1 + n_perm))
        method = "permutation"
    else:
        floor = 1.96 * null_se
        p_value = float(math.erfc(observed / (null_se * math.sqrt(2.0)))) if null_se > 0 else 0.0
        method = "analytic-normal"

    return {"delta_rho": observed, "ci95": [observed - 1.96 * se, observed + 1.96 * se],
            "null_floor_95": floor, "perm_p": p_value, "null_method": method,
            "rho_0": float(a.mean()), "rho_1": float(b.mean()),
            "density_shots_per_class": int(n_a)}


def _selftest_null(seed=0, n=4000):
    """Check the analytic null floor against the permutation floor on data drawn from a true null."""
    rng = np.random.default_rng(seed)
    a = (rng.random((n, 30)) < 0.05).mean(axis=1)
    b = (rng.random((n, 30)) < 0.05).mean(axis=1)
    analytic = density_difference(a, b, exact_null=False)
    permuted = density_difference(a, b, exact_null=True, n_perm=600, seed=seed)
    return {"analytic_floor": analytic["null_floor_95"], "permutation_floor": permuted["null_floor_95"],
            "ratio": analytic["null_floor_95"] / permuted["null_floor_95"],
            "analytic_p": analytic["perm_p"], "permutation_p": permuted["perm_p"]}


MIN_LEVER_ARM = 3.0       # admitted gammas must span at least this factor for a slope to be identifiable


def fit_exponent(rows, tv_ceiling=0.40, density_ceiling=0.25, perturbativity_cap=PERTURBATIVITY_CAP,
                 min_lever_arm=MIN_LEVER_ARM):
    """Fit d log(delta_rho) / d log(gamma), admitting only points that satisfy all four criteria.

      (i)   clears its permutation floor with p < 0.01, so the separation is real;
      (ii)  the adversary's TV lower bound is below `tv_ceiling`, so the leak is still small;
      (iii) the detector density is below `density_ceiling`, so delta_rho is not compressed toward zero;
      (iv)  gamma * n * rounds is below `perturbativity_cap`, so the leading-order expansion applies.

    And then one condition on the admitted SET rather than on individual points:

      (v)   the admitted gammas span at least `min_lever_arm` in ratio.

    Criterion (v) exists because criteria (i)-(iv) can all pass on a window too short to identify anything. On the
    d_Z = 2 code at 2M shots per class, three points cleared every per-point test but spanned only a factor 2.2 in
    gamma, where separating slope 1 from slope 2 needs about 10% precision on delta_rho and the data has 25%. A
    slope fitted there is a number, not a measurement. This is the second time a plausible-looking exponent had to
    be refused: the first was a window outside the perturbative regime, this one is a window too short.
    """
    usable = [r for r in rows
              if r["delta_rho"] > r["null_floor_95"] and r["perm_p"] < 0.01
              and r["tv_lower"] < tv_ceiling
              and max(r["rho_0"], r["rho_1"]) < density_ceiling
              and r["damping_events_per_shot"] < perturbativity_cap]

    if len(usable) >= 3:
        span = max(r["gamma"] for r in usable) / min(r["gamma"] for r in usable)
        if span < min_lever_arm:
            return {"slope": None, "n_points": len(usable),
                    "window": [r["gamma"] for r in usable], "lever_arm": span,
                    "reason": "the {} admitted points span only {:.1f}x in gamma; {:.1f}x is required for the "
                              "slope to be identifiable".format(len(usable), span, min_lever_arm)}

    if len(usable) < 3:
        blocked = {}
        for r in rows:
            if r["damping_events_per_shot"] >= perturbativity_cap:
                blocked[str(r["gamma"])] = "outside the perturbative window"
            elif r["delta_rho"] <= r["null_floor_95"] or r["perm_p"] >= 0.01:
                blocked[str(r["gamma"])] = "below the resolution floor"
            elif max(r["rho_0"], r["rho_1"]) >= density_ceiling:
                blocked[str(r["gamma"])] = "detector density saturated"
            elif r["tv_lower"] >= tv_ceiling:
                blocked[str(r["gamma"])] = "leak too large for leading order"
        return {"slope": None, "n_points": len(usable), "window": [r["gamma"] for r in usable],
                "rejected": blocked,
                "reason": "fewer than 3 points survive all four criteria; no exponent fitted"}

    xs = np.log([r["gamma"] for r in usable])
    ys = np.log([r["delta_rho"] for r in usable])
    slope, intercept = np.polyfit(xs, ys, 1)
    residual = ys - np.polyval([slope, intercept], xs)
    ss_tot = ((ys - ys.mean()) ** 2).sum()
    return {"slope": float(slope), "intercept": float(intercept),
            "r_squared": float(1.0 - (residual ** 2).sum() / ss_tot) if ss_tot > 0 else None,
            "n_points": len(usable), "window": [r["gamma"] for r in usable],
            "lever_arm": max(r["gamma"] for r in usable) / min(r["gamma"] for r in usable)}


Z_ADMIT = 2.5758      # two-sided normal quantile for the p < 0.01 admission rule used by fit_exponent


def feasibility_table(sweeps, reference_rows, codes, rounds, burn_in=2, cap=PERTURBATIVITY_CAP):
    """Shots needed to ADMIT a point at the top of each code's perturbative window.

    Calibrated on measured data, not on assumptions. Each code's own sweep supplies its per-shot density spread
    sigma (backed out of the floor it actually achieved at the shots it actually ran) and, where it has a resolved
    point, its own prefactor C = delta_rho / gamma^{d_Z}. Codes with nothing resolved fall back to the reference
    prefactor. The requirement is the one `fit_exponent` enforces -- p < 0.01, i.e. |delta| > Z_ADMIT * null_se --
    not merely clearing the 95% floor, because a table calibrated to the weaker rule understates the cost by ~1.7x
    and would have said the d_Z = 2 exponent was comfortably in reach when 400k shots left it one point short.

    Order-of-magnitude by design: realized delta_rho fluctuates around C * gamma^{d_Z}, so treat these as the shot
    count to plan for, not a guarantee.
    """
    resolved_ref = [r for r in reference_rows if r["delta_rho"] > r["null_floor_95"]]
    if not resolved_ref:
        return []
    ref = resolved_ref[-1]
    fallback_prefactor = ref["delta_rho"] / ref["gamma"] ** ref["d_z"]

    table = []
    for code in codes:
        d_z = code.leak_order()
        gamma_max = cap / (code.n * (rounds + burn_in))
        rows = sweeps.get(code.name, [])
        if not rows:
            continue

        # sigma from this code's own achieved floor: floor_95 = 1.96 * sigma * sqrt(2 / N)
        anchor = min(rows, key=lambda r: abs(r["gamma"] - gamma_max))
        sigma = anchor["null_floor_95"] * math.sqrt(anchor["density_shots_per_class"] / 2.0) / 1.96

        own = [r for r in rows if r["delta_rho"] > r["null_floor_95"] and r["perm_p"] < 0.05]
        prefactor = (max(own, key=lambda r: r["gamma"])["delta_rho"]
                     / max(own, key=lambda r: r["gamma"])["gamma"] ** d_z) if own else fallback_prefactor
        predicted = prefactor * gamma_max ** d_z

        needed = (Z_ADMIT * sigma * (2 ** 0.5) / predicted) ** 2 if predicted > 0 else float("inf")

        # Detecting the leak at one gamma is not the same as measuring its exponent. Fitting a slope k over a
        # lever arm L needs the BOTTOM of the window to clear the floor too, and delta_rho there is smaller by
        # L^k while the floor is essentially gamma-independent. So the shot count for an identifiable slope is
        # L^{2k} times the shot count for bare detection: 9x for k=1, 81x for k=2, 729x for k=3 at L=3. That
        # factor, not raw sensitivity, is what puts every exponent above d_Z = 1 out of reach -- and no amount of
        # shots fixes it for d_Z = 3, because the perturbative window caps gamma_max independently.
        identifiable = needed * MIN_LEVER_ARM ** (2 * d_z) if needed < float("inf") else float("inf")

        table.append({"code": code.name, "d_z": d_z, "n_qubits": code.n,
                      "gamma_max_perturbative": gamma_max,
                      "prefactor_source": "own" if own else "reference",
                      "prefactor": prefactor,
                      "predicted_delta_rho": predicted,
                      "shots_per_class_to_detect": needed,
                      "shots_per_class_for_identifiable_slope": identifiable,
                      "lever_arm_assumed": MIN_LEVER_ARM,
                      "shots_run": anchor["density_shots_per_class"],
                      "slope_feasible_at_1e7_shots": bool(identifiable <= 1e7)})
    return table


# ------------------------------------------------------------------------------------------------ arms
def sweep_code(code, rounds, burn_in, shots, seed, fast=True):
    """One code's gamma sweep: high-statistics density probe plus a smaller adversary run at each gamma."""
    d_z = code.leak_order()
    density_shots = DENSITY_SHOTS[d_z]
    rows = []
    for gamma in GAMMA_WINDOWS[d_z]:
        t0 = time.time()
        a, b = density_stream(code, rounds, gamma, density_shots, seed + int(1e6 * gamma), burn_in=burn_in)
        entry = {"code": code.name, "d_z": d_z, "gamma": float(gamma), "rounds": rounds, "burn_in": burn_in,
                 "n_qubits": code.n, "damping_events_per_shot": float(gamma * code.n * (rounds + burn_in)),
                 **density_difference(a, b, seed=seed)}

        x, y, _ = paired(code, rounds, gamma, shots, seed + int(1e5 * gamma), prep="post_burn", burn_in=burn_in)
        best = run_adversary(x, y, seed=seed, n_boot=200, fast=fast, n_perm=1000)["best"]
        entry.update(tv_lower=best["tv_lower"], tv_lower_ci95=list(best["tv_lower_ci95"]),
                     tv_null_floor_95=best["tv_null_floor_95"], tv_perm_p=best["tv_perm_p"],
                     clears_null_floor=best["clears_null_floor"], auc=best["auc"],
                     adversary_shots_per_class=shots, best_model=best["model"],
                     wall_s=round(time.time() - t0, 1))
        rows.append(entry)
        print("  {:<19} d_Z={} g={:.4f}  n*T*g={:.2f}  d_rho={:.2e} (floor {:.2e}, p={:.4f})  TV_lb={:.4f}".format(
            code.name, d_z, gamma, entry["damping_events_per_shot"], entry["delta_rho"],
            entry["null_floor_95"], entry["perm_p"], entry["tv_lower"]))
    return rows, fit_exponent(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--burn-in", type=int, default=2)
    ap.add_argument("--shots", type=int, default=20000, help="adversary shots per logical class")
    ap.add_argument("--contrast-gamma", type=float, default=0.03,
                    help="matched rate for arm 2; chosen where the d_Z=1 code leaks strongly")
    ap.add_argument("--contrast-shots", type=int, default=20000)
    ap.add_argument("--full", action="store_true", help="add the MLP adversary")
    ap.add_argument("--out", default=os.path.join(HERE, "e2_preview_results.json"))
    args = ap.parse_args()

    fast = not args.full
    results = {"seed": SEED, "config": vars(args), "algebra": leak_order_table(),
               "gamma_windows": {str(k): list(v) for k, v in GAMMA_WINDOWS.items()},
               "perturbativity_cap": PERTURBATIVITY_CAP,
               "moments": [], "sweeps": {}, "fits": {}, "contrast": [], "transient": []}

    print("E2 preview -- leak order predicted by the algebra:")
    for row in results["algebra"]:
        if row["d_z"] is not None:
            print("   {:<20} n={:<3} d_Z={}  {}  ({} minimum-weight logical reps)".format(
                row["name"], row["n_qubits"], row["d_z"], row["predicted_leak_order"],
                row["n_minimum_weight_logicals"]))

    print("\narm 0: exact moment check -- GF(2) algebra vs statevectors, no sampling noise")
    for code in code_zoo():
        check = moment_check(code, max_weight=min(code.n, 4))
        expected = len(code.charged_supports())
        at_dz = check["per_weight"].get(check["d_z"], {}).get("n_differing")
        check.update(n_min_weight_logicals_algebra=expected,
                     multiplicity_matches=(at_dz == expected),
                     order_matches=(check["first_differing_weight"] == check["d_z"]))
        results["moments"].append(check)
        print("  {:<19} d_Z={}  first differing weight={}  multiplicity {} vs algebra {}  -> {}".format(
            code.name, check["d_z"], check["first_differing_weight"], at_dz, expected,
            "MATCH" if check["order_matches"] and check["multiplicity_matches"] else "MISMATCH"))

    print("\narm 1: gamma sweep inside each code's perturbative window (burn_in={}, rounds={})".format(
        args.burn_in, args.rounds))
    for code in code_zoo():
        rows, fit = sweep_code(code, args.rounds, args.burn_in, args.shots, SEED, fast=fast)
        results["sweeps"][code.name] = rows
        results["fits"][code.name] = {"d_z": code.leak_order(), **fit}
        print("     fit: slope = {}   predicted d_Z = {}   r2 = {}   on {} points   {}\n".format(
            "n/a" if fit["slope"] is None else "{:.2f}".format(fit["slope"]),
            code.leak_order(),
            "n/a" if fit.get("r_squared") is None else "{:.3f}".format(fit["r_squared"]),
            fit["n_points"], fit.get("reason", "")))

    reference = results["sweeps"].get("repetition_d3", [])
    results["feasibility"] = feasibility_table(results["sweeps"], reference, code_zoo(),
                                              args.rounds, args.burn_in)
    print("feasibility of the exponent fit, calibrated on measured prefactors and floors:")
    print("   {:<19} {:>10} {:>12} {:>12} {:>14}  {}".format(
        "code", "gamma_max", "pred d_rho", "shots:detect", "shots:slope", "verdict"))
    for row in results["feasibility"]:
        print("   {:<19} {:>10.4f} {:>12.2e} {:>12.1e} {:>14.1e}  {}".format(
            row["code"], row["gamma_max_perturbative"], row["predicted_delta_rho"],
            row["shots_per_class_to_detect"], row["shots_per_class_for_identifiable_slope"],
            "slope measurable" if row["slope_feasible_at_1e7_shots"] else "slope NOT measurable"))

    print("\narm 2: contrast at matched gamma = {}".format(args.contrast_gamma))
    for code in (repetition_code(3), rotated_surface_code(3)):
        x, y, _ = paired(code, args.rounds, args.contrast_gamma, args.contrast_shots, SEED + 77,
                         prep="post_burn", burn_in=args.burn_in)
        best = run_adversary(x, y, seed=SEED, n_boot=300, fast=fast, n_perm=1000)["best"]
        results["contrast"].append({"code": code.name, "d_z": code.leak_order(),
                                    "gamma": args.contrast_gamma, "shots_per_class": args.contrast_shots, **best})
        print("  {:<19} d_Z={}  TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  p={:.4f} -> {}".format(
            code.name, code.leak_order(), best["tv_lower"], best["tv_lower_ci95"][0],
            best["tv_lower_ci95"][1], best["tv_null_floor_95"], best["tv_perm_p"],
            "LEAK" if best["clears_null_floor"] else "null"))

    print("\narm 3: preparation transient (surface code, gamma = {})".format(args.contrast_gamma))
    code = rotated_surface_code(3)
    for prep, burn in (("direct", 0), ("post_burn", args.burn_in)):
        x, y, _ = paired(code, args.rounds, args.contrast_gamma, args.contrast_shots, SEED + 88,
                         prep=prep, burn_in=burn)
        best = run_adversary(x, y, seed=SEED, n_boot=300, fast=fast, n_perm=1000)["best"]
        results["transient"].append({"code": code.name, "prep": prep, "burn_in": burn,
                                     "gamma": args.contrast_gamma, **best})
        print("  prep={:<10} burn_in={}  TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  p={:.4f} -> {}".format(
            prep, burn, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
            best["tv_null_floor_95"], best["tv_perm_p"],
            "LEAK" if best["clears_null_floor"] else "null"))

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print("\nfrozen -> {}".format(args.out))


if __name__ == "__main__":
    main()
