"""
E1 PREVIEW -- run the whole hardware pipeline on the simulator before any machine time is spent.

This script is the pre-registration of E1. It fixes, in advance and in writing:

  * the four arms and what each one predicts,
  * the distances, rounds and shot counts,
  * the adversary families and the statistic that will be compared to the theorem (TV lower bound, not AUC),
  * the QPU-time budget, reported rather than compared to an allocation number nobody has confirmed.

ARMS AND PREDICTIONS
  A. sym_control    -- same total error budget, every channel state-independent. H1* holds.
                       PREDICTION: TV_lb at the finite-sample floor for every d. A separation here is a pipeline bug.
  B. t1_asym        -- the representative device budget, amplitude damping left state-dependent.
                       PREDICTION: TV_lb well above the floor and INCREASING with d, i.e. the opposite of the
                       theorem's exp(-Theta(d)); the repetition code stores its logical basis in the noise-preferred
                       basis, so H1* fails maximally. This is the leaking arm of the dichotomy, measured.
  C. t1_asym+frame  -- arm B plus the E5 mitigation (uniform logical-frame randomization, zero gate cost).
                       PREDICTION: TV_lb collapses back to the floor at every d.
  D. cost           -- decoded logical error rate per logical input, with and without the frame randomization,
                       which prices the mitigation: randomization moves every run to the mean of the two inputs.

Nothing here is evidence about any device. It is a sizing and falsifiability instrument: if the hardware run does not
reproduce arm B, the honest conclusion is that the device's H1* violation is smaller than this budget predicts, and
the paper reports the measured bound instead.

Usage:
    python run_e1_preview.py                       # default sweep, fast model zoo
    python run_e1_preview.py --full --shots 8000   # add the MLP adversary, more shots
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import noise as noise_mod
from adversary import defect_count, minimum_detectable_tv, run_adversary
from decode import build_matching, logical_error_rate
from repcode_sim import RepCodeMemory, paired_transcripts

SEED = 20260819
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DISTANCES = (3, 5, 7, 9, 11, 15, 21)


# ------------------------------------------------------------------------------------------------ QPU budget
def qpu_budget(distances, rounds_factor, shots, n_logical_inputs, variants, device, rep_delay_us=250.0,
               job_overhead_s=8.0, repeats=3):
    """Estimate wall-clock QPU seconds for the planned E1 run.

    rep_delay_us is the inter-shot delay. IBM's default passive reset delay is ~250 us; enabling active init on the
    measured qubits cuts it to a few microseconds and is the single biggest lever on this budget, so both are shown.
    """
    out = {"per_setting": [], "assumptions": {
        "rep_delay_us": rep_delay_us, "job_overhead_s": job_overhead_s, "repeats": repeats,
        "shots": shots, "variants": variants, "n_logical_inputs": n_logical_inputs}}
    total_passive = total_active = 0.0
    n_circuits = 0
    for d in distances:
        t = rounds_factor * d
        circ_us = (t * device.t_round_ns + device.t_meas_ns) * 1e-3
        n = n_logical_inputs * variants * repeats
        n_circuits += n
        passive = n * shots * (circ_us + rep_delay_us) * 1e-6
        active = n * shots * (circ_us + 5.0) * 1e-6
        total_passive += passive
        total_active += active
        out["per_setting"].append({
            "distance": d, "rounds": t, "physical_qubits": 2 * d - 1,
            "circuit_us": round(circ_us, 2), "circuits": n,
            "qpu_s_passive_reset": round(passive, 1), "qpu_s_active_reset": round(active, 1)})
    overhead = n_circuits * job_overhead_s / max(1, shots // 10000)   # jobs batch many circuits; crude but honest
    out["total_min_passive_reset"] = round((total_passive + overhead) / 60.0, 2)
    out["total_min_active_reset"] = round((total_active + overhead) / 60.0, 2)
    out["total_circuits"] = n_circuits
    # No allocation number is asserted here: the Miami reference document mentions 10 min/month from
    # IBM's free tier while the project allocation is understood to be larger, and it has not been
    # confirmed in writing. Report the cost; let the operator compare it to the real number.
    out["allocation_min"] = None
    out["note"] = "confirm the monthly allocation with CECHelp@MiamiOH.edu before planning repeats"
    return out


# ------------------------------------------------------------------------------------------------ one arm
def run_arm(label, device, distances, rounds_factor, shots, seed, fast, frame_randomize, n_perm=1000):
    rows = []
    for d in distances:
        t = rounds_factor * d
        t0 = time.time()
        x, y, raw = paired_transcripts(d, t, device, shots, seed + 17 * d, frame_randomize=frame_randomize)
        res = run_adversary(x, y, seed=seed, n_boot=200, fast=fast, n_perm=n_perm)
        dens0 = float(defect_count(raw["class0"]["detectors"]).mean() / (t * (d - 1)))
        dens1 = float(defect_count(raw["class1"]["detectors"]).mean() / (t * (d - 1)))
        rows.append({
            "arm": label, "distance": d, "rounds": t, "shots_per_class": shots,
            "detector_density_0L": dens0, "detector_density_1L": dens1,
            "density_ratio": dens1 / max(dens0, 1e-12),
            "best_model": res["best"]["model"],
            "auc": res["best"]["auc"], "auc_ci95": list(res["best"]["auc_ci95"]),
            "tv_lower": res["best"]["tv_lower"], "tv_lower_ci95": list(res["best"]["tv_lower_ci95"]),
            "tv_null_floor_95": res["best"].get("tv_null_floor_95"),
            "tv_perm_p": res["best"].get("tv_perm_p"),
            "alpha_corrected": res["best"].get("alpha_corrected"),
            "clears_null_floor": res["best"].get("clears_null_floor"),
            "per_model": {k: {"auc": v["auc"], "tv_lower": v["tv_lower"],
                              "tv_null_floor_95": v.get("tv_null_floor_95"),
                              "tv_perm_p": v.get("tv_perm_p"),
                              "clears_null_floor": v.get("clears_null_floor")}
                          for k, v in res.items() if k not in ("best", "coarse_test")},
            "coarse_test": res["coarse_test"],
            "min_detectable_tv": minimum_detectable_tv(res["best"].get("n_test") or 2 * shots),
            "leak_fraction_1L": raw["class1"]["leak_fraction"],
            "wall_s": round(time.time() - t0, 1),
        })
        r = rows[-1]
        verdict = "LEAK" if r["clears_null_floor"] else "null"
        print("  [{}] d={:2d} T={:2d}  TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  perm_p={:.4f} -> {:4s}"
              "   AUC={:.4f} ({})  coarse_p={:.4f}".format(
                  label, d, t, r["tv_lower"], r["tv_lower_ci95"][0], r["tv_lower_ci95"][1],
                  r["tv_null_floor_95"], r["tv_perm_p"], verdict,
                  r["auc"], r["best_model"], r["coarse_test"]["p_value"]))
    return rows


# ------------------------------------------------------------------------------------------------ cost arm
def run_cost(device, distances, rounds_factor, shots, seed):
    rows = []
    for d in distances:
        t = rounds_factor * d
        matching = build_matching(d, t, device)
        entry = {"distance": d, "rounds": t, "shots": shots}
        for randomize in (False, True):
            key = "randomized" if randomize else "plain"
            per_input = {}
            for b in (0, 1):
                res = RepCodeMemory(d, t, device, seed=seed + 3 * d + b + (100 if randomize else 0)).sample(
                    b, shots, frame_randomize=randomize)
                per_input[str(b)] = logical_error_rate(res, device, matching)["p_logical"]
            entry[key] = per_input
        entry["asymmetry_plain"] = entry["plain"]["1"] - entry["plain"]["0"]
        entry["asymmetry_randomized"] = entry["randomized"]["1"] - entry["randomized"]["0"]
        rows.append(entry)
        print("  [cost] d={:2d}  plain p_L(0/1)={:.5f}/{:.5f}   randomized={:.5f}/{:.5f}".format(
            d, entry["plain"]["0"], entry["plain"]["1"], entry["randomized"]["0"], entry["randomized"]["1"]))
    return rows


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="heron_typical", choices=sorted(noise_mod.PRESETS))
    ap.add_argument("--distances", type=int, nargs="+", default=list(DEFAULT_DISTANCES))
    ap.add_argument("--rounds-factor", type=int, default=1, help="T = rounds_factor * d")
    ap.add_argument("--shots", type=int, default=4000, help="shots per logical class")
    ap.add_argument("--cost-shots", type=int, default=20000)
    ap.add_argument("--cost-device", default="eagle_typical", choices=sorted(noise_mod.PRESETS),
                    help="the cost arm needs a noise level where p_L is measurable at every d; on a deeply "
                         "below-threshold preset the decoded error rate is zero and the panel is empty")
    ap.add_argument("--full", action="store_true", help="include the MLP adversary (slower)")
    ap.add_argument("--out", default=os.path.join(HERE, "e1_preview_results.json"))
    args = ap.parse_args()

    device = noise_mod.PRESETS[args.device]
    control = device.symmetrized()
    fast = not args.full

    print("E1 preview -- device preset '{}'".format(device.name))
    print("  t_round = {:.0f} ns   gamma_down = {:.3e}   gamma_up = {:.3e}   H1* violation rate = {:.3e}".format(
        device.t_round_ns, device.gamma_down, device.gamma_up, device.asymmetry))
    print()

    results = {
        "seed": SEED,
        "device_preset": device.summary(),
        "control_preset": control.summary(),
        "config": vars(args),
        "arms": {},
    }

    print("arm A: sym_control  (H1* holds -- prediction: TV_lb at the floor)")
    results["arms"]["sym_control"] = run_arm("A/sym", control, args.distances, args.rounds_factor,
                                             args.shots, SEED, fast, frame_randomize=False)
    print("\narm B: t1_asym  (state-dependent T1 -- prediction: TV_lb above the floor and rising with d)")
    results["arms"]["t1_asym"] = run_arm("B/asym", device, args.distances, args.rounds_factor,
                                         args.shots, SEED, fast, frame_randomize=False)
    print("\narm C: t1_asym + logical-frame randomization  (E5 mitigation -- prediction: TV_lb back at the floor)")
    results["arms"]["t1_asym_frame"] = run_arm("C/mitig", device, args.distances, args.rounds_factor,
                                               args.shots, SEED, fast, frame_randomize=True)
    print("\narm D: mitigation cost (decoded logical error rate per logical input)")
    cost_device = noise_mod.PRESETS[args.cost_device]
    results["cost_device_preset"] = cost_device.summary()
    results["arms"]["cost"] = run_cost(cost_device, args.distances, args.rounds_factor, args.cost_shots, SEED)

    results["qpu_budget"] = qpu_budget(
        args.distances, args.rounds_factor, shots=20000, n_logical_inputs=2,
        variants=3, device=device, repeats=3)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    b = results["qpu_budget"]
    print("\nQPU budget for the real run (20k shots, 2 inputs, 3 variants, 3 repeats):")
    print("  {} circuits   {:.1f} min with passive reset   {:.1f} min with active reset".format(
        b["total_circuits"], b["total_min_passive_reset"], b["total_min_active_reset"]))
    print("  {}".format(b["note"]))
    print("\nfrozen -> {}".format(args.out))


if __name__ == "__main__":
    main()
