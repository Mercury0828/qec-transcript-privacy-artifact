"""
Re-run ONE code's gamma sweep at higher statistics and merge the result into an existing E2 preview JSON.

WHY THIS EXISTS. The first full E2 run left the d_Z = 2 exponent one point short of admissible: at 400k shots per
class the top of the perturbative window reached p = 0.029, and `fit_exponent` requires p < 0.01, so only one point
survived and no slope was fitted. The corrected feasibility table says a few times more statistics should clear it.
Re-running the whole preview to fix that would spend most of its time on the d_Z = 3 surface-code arm, which the
same table shows is short by ~10 orders of magnitude and will stay "below floor" no matter how long it runs.

So: re-run one code, merge, and leave every other frozen number byte-identical. The merged JSON records which
codes were refined and at what shot count, so nothing silently changes provenance.

    python refine_e2_sweep.py --code code_412 --density-shots 2000000

`--dry-run` prints the plan and the estimated wall clock without simulating anything.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from codes import code_412, repetition_code, rotated_surface_code
from run_e2_preview import (GAMMA_WINDOWS, SEED, density_difference, feasibility_table, fit_exponent)
from stabsim import density_stream, paired
from adversary import run_adversary

HERE = os.path.dirname(os.path.abspath(__file__))

CODES = {"repetition_d3": lambda: repetition_code(3), "repetition_d5": lambda: repetition_code(5),
         "code_412": code_412, "rotated_surface_d3": lambda: rotated_surface_code(3)}


def sweep(code, rounds, burn_in, density_shots, adversary_shots, seed, fast=True, gammas=None):
    d_z = code.leak_order()
    rows = []
    for gamma in (gammas if gammas is not None else GAMMA_WINDOWS[d_z]):
        t0 = time.time()
        a, b = density_stream(code, rounds, gamma, density_shots, seed + int(1e6 * gamma), burn_in=burn_in)
        entry = {"code": code.name, "d_z": d_z, "gamma": float(gamma), "rounds": rounds, "burn_in": burn_in,
                 "n_qubits": code.n, "damping_events_per_shot": float(gamma * code.n * (rounds + burn_in)),
                 **density_difference(a, b, seed=seed)}

        x, y, _ = paired(code, rounds, gamma, adversary_shots, seed + int(1e5 * gamma),
                         prep="post_burn", burn_in=burn_in)
        best = run_adversary(x, y, seed=seed, n_boot=200, fast=fast, n_perm=1000)["best"]
        entry.update(tv_lower=best["tv_lower"], tv_lower_ci95=list(best["tv_lower_ci95"]),
                     tv_null_floor_95=best["tv_null_floor_95"], tv_perm_p=best["tv_perm_p"],
                     clears_null_floor=best["clears_null_floor"], auc=best["auc"],
                     adversary_shots_per_class=adversary_shots, best_model=best["model"],
                     wall_s=round(time.time() - t0, 1))
        rows.append(entry)
        print("  {:<19} d_Z={} g={:.4f}  n*T*g={:.2f}  d_rho={:.3e} (floor {:.3e}, p={:.4f})  TV_lb={:.4f}".format(
            code.name, d_z, gamma, entry["damping_events_per_shot"], entry["delta_rho"],
            entry["null_floor_95"], entry["perm_p"], entry["tv_lower"]))
    return rows, fit_exponent(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=sorted(CODES))
    ap.add_argument("--density-shots", type=int, required=True)
    ap.add_argument("--gammas", type=float, nargs="+", default=None,
                    help="re-run only these gamma values; the rest keep the statistics they already "
                         "have. Use it to spend shots only on the points that can enter the fit.")
    ap.add_argument("--adversary-shots", type=int, default=20000)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--burn-in", type=int, default=2)
    ap.add_argument("--results", default=os.path.join(HERE, "e2_preview_results.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    code = CODES[args.code]()
    with open(args.results) as fh:
        results = json.load(fh)

    previous = results["sweeps"].get(code.name, [])
    ran_before = previous[0]["density_shots_per_class"] if previous else 0
    targets = list(args.gammas) if args.gammas is not None else list(GAMMA_WINDOWS[code.leak_order()])
    print("refining {}  (d_Z={})  {} -> {} density shots per class, {} of {} gamma points".format(
        code.name, code.leak_order(), ran_before, args.density_shots,
        len(targets), len(GAMMA_WINDOWS[code.leak_order()])))
    print("   re-running gammas: {}".format(", ".join("{:g}".format(g) for g in targets)))
    if previous:
        prior_fit = results["fits"].get(code.name, {})
        print("   previous fit: slope = {}   {}".format(
            prior_fit.get("slope"), prior_fit.get("reason", "")))
    if args.dry_run:
        per_point = (sum(r.get("wall_s", 0) for r in previous) / len(previous)) if previous else 0.0
        scale = args.density_shots / ran_before if ran_before else 1
        print("   estimated wall clock: {:.0f} s per point, {:.0f} min total (scaled from the previous run)".format(
            per_point * scale, per_point * scale * len(targets) / 60.0))
        print("DRY RUN -- nothing simulated, nothing written.")
        return

    fresh, _ = sweep(code, args.rounds, args.burn_in, args.density_shots, args.adversary_shots, SEED,
                     gammas=args.gammas)

    # Merge at the row level: a re-run gamma replaces its old row, a gamma that was not re-run keeps the shot count
    # it was measured at. Each row already carries its own density_shots_per_class and its own floor, so mixed
    # statistics within one curve are handled correctly and are visible in the figure -- points sit against the
    # floor they actually achieved. Re-running the low-gamma points at high statistics buys nothing: they are
    # below the floor by construction and cost the same wall clock as the points that decide the fit.
    refreshed = {round(r["gamma"], 12): r for r in fresh}
    merged = [refreshed.get(round(r["gamma"], 12), r) for r in previous] if previous else fresh
    for row in fresh:                                          # gammas not present before
        if not any(abs(row["gamma"] - r["gamma"]) < 1e-12 for r in merged):
            merged.append(row)
    merged.sort(key=lambda r: r["gamma"])

    from run_e2_preview import fit_exponent as _fit
    fit = _fit(merged)
    print("     fit: slope = {}   predicted d_Z = {}   r2 = {}   on {} points   {}".format(
        "n/a" if fit["slope"] is None else "{:.2f}".format(fit["slope"]), code.leak_order(),
        "n/a" if fit.get("r_squared") is None else "{:.3f}".format(fit["r_squared"]),
        fit["n_points"], fit.get("reason", "")))
    rows = merged

    results["sweeps"][code.name] = rows
    results["fits"][code.name] = {"d_z": code.leak_order(), **fit}
    results.setdefault("refinements", []).append(
        {"code": code.name, "density_shots_per_class": args.density_shots,
         "adversary_shots_per_class": args.adversary_shots,
         "gammas_rerun": [r["gamma"] for r in fresh],
         "previous_density_shots_per_class": ran_before, "slope": fit.get("slope")})
    results["feasibility"] = feasibility_table(
        results["sweeps"], results["sweeps"].get("repetition_d3", []),
        [CODES[name]() for name in ("repetition_d3", "repetition_d5", "code_412", "rotated_surface_d3")],
        args.rounds)

    with open(args.results, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print("\nmerged into {}".format(args.results))


if __name__ == "__main__":
    main()
