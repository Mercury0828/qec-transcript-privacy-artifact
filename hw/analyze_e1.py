"""
E1 analysis -- turn saved hardware runs into the paper's numbers, through the same adversary as the simulator.

Reads the .npz files written by submit_e1.py, reassembles the pre-registered arms, and reports for each distance:

  * the TV lower bound with its bootstrap CI, permutation null floor, and permutation p-value  -> panel (a)
  * the decoded logical error rate per logical input, plain vs frame-randomized                 -> panel (b)
  * the per-class detection-event density                                                       -> panel (c)
  * the measured detector-detector correlation footprint (the E4 certificate leg)

THE E4 CERTIFICATE. PWTS assumes the transcript's correlations fall off with space-time separation fast enough for
the polymer expansion to converge. That is not an article of faith on hardware: the pairwise fault probability
p_ij between detectors is directly estimable from the syndrome record alone, by the standard second-moment
inversion, and its decay with separation is the cluster-tail rate the theorem calls mu. Measuring mu_hat and the
correlation footprint on the device, then feeding them back into the bound, is what turns the paper's diagnostic
from a proposal into something that was actually run. When the measured advantage exceeds the bound computed from
the measured mu_hat, the honest conclusion is named and localised: H1* failed, and by this much.

Usage:
    python analyze_e1.py --tag 20260901-1200 --datadir hw_data
    python analyze_e1.py --tag ... --out e1_hardware_results.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

import noise as noise_mod
from adversary import defect_count, minimum_detectable_tv, run_adversary
from decode import build_matching, logical_error_rate

HERE = os.path.dirname(os.path.abspath(__file__))
NAME_RE = re.compile(r"d(?P<d>\d+)_T(?P<T>\d+)_(?P<variant>plain|frame|witness)_b(?P<bit>\d)_f(?P<frame>\d)")


# ------------------------------------------------------------------------------------------------ loading
def load_runs(datadir, tag):
    """Load every .npz for a tag into {(d, T, variant, bit, frame): arrays}."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(datadir, "{}_*.npz".format(tag)))):
        match = NAME_RE.search(os.path.basename(path))
        if not match:
            continue
        blob = np.load(path, allow_pickle=False)
        key = (int(match["d"]), int(match["T"]), match["variant"], int(match["bit"]), int(match["frame"]))
        runs[key] = {k: blob[k] for k in blob.files if k != "meta"}
    if not runs:
        raise SystemExit("no runs found for tag {} in {}".format(tag, datadir))
    return runs


def _stack(runs, d, t, variant, bit):
    """All frames for one (distance, variant, logical bit), concatenated, with obs_flip recomputed per frame."""
    parts = [(f, runs[(d, t, variant, bit, f)]) for f in (0, 1) if (d, t, variant, bit, f) in runs]
    if not parts:
        return None
    out = {k: np.concatenate([p[k] for _, p in parts], axis=0)
           for k in ("detectors", "final_detectors", "final_data")}
    frame = np.concatenate([np.full(p["final_data"].shape[0], f, np.uint8) for f, p in parts])
    out["frame"] = frame
    out["obs_flip"] = (out["final_data"][:, 0] ^ frame ^ np.uint8(bit)).astype(np.uint8)
    if all("witness" in p and p["witness"].size for _, p in parts):
        out["witness"] = np.concatenate([p["witness"] for _, p in parts], axis=0)
    out["distance"], out["rounds"], out["logical_bit"] = d, t, bit
    return out


def _transcript(run, include_witness):
    """The adversary-visible array. The witness record is appended as one extra detector column when in play."""
    det = run["detectors"]
    if include_witness and "witness" in run:
        return np.concatenate([det, run["witness"][:, :, None]], axis=2)
    return det


# ------------------------------------------------------------------------------------------------ E4 leg
def pij_matrix(detectors):
    """Pairwise fault probabilities between detectors, from the syndrome record alone.

    Standard second-moment inversion for a graph-like error model: for detectors i, j with means x_i, x_j and
    correlation c_ij = <x_i x_j> - x_i x_j,

        p_ij = 1/2 - 1/2 * sqrt(1 - 4 c_ij / (1 - 2 x_i - 2 x_j + 4 <x_i x_j>)).

    Uses only the adversary-visible transcript, so it can be reported for a device without ever decoding.
    """
    x = detectors.reshape(detectors.shape[0], -1).astype(np.float64)
    mean = x.mean(axis=0)
    joint = (x.T @ x) / x.shape[0]
    cov = joint - np.outer(mean, mean)
    denom = 1.0 - 2.0 * mean[:, None] - 2.0 * mean[None, :] + 4.0 * joint
    with np.errstate(invalid="ignore", divide="ignore"):
        inner = 1.0 - 4.0 * cov / denom
        pij = 0.5 - 0.5 * np.sqrt(np.clip(inner, 0.0, None))
    pij[~np.isfinite(pij)] = 0.0
    np.fill_diagonal(pij, 0.0)
    return pij


def _separation_profile(pij, sep, min_pairs, max_sep):
    """Mean p_ij at each space-time separation, with the number of contributing pairs."""
    profile = {}
    for s in range(1, max_sep + 1):
        mask = sep == s
        n_pairs = int(mask.sum())
        if n_pairs < min_pairs:
            continue
        profile[s] = {"mean_pij": float(pij[mask].mean()), "n_pairs": n_pairs}
    return profile


def correlation_footprint(detectors, rounds, n_anc, n_blocks=10, min_pairs=20, seed=0):
    """Decay of the pairwise fault probability with space-time separation -- the E4 certificate leg.

    The fitted rate is the empirical stand-in for the PWTS cluster-tail rate mu: below threshold it stays under 1
    and the polymer expansion converges.

    THIS ESTIMATOR IS DELIBERATELY CONSERVATIVE, because its first version was not. p_ij is a second-moment
    inversion, so at small shot counts it is badly biased and noisy, and a naive fit over every separation returned
    mu_hat values that swung from 0.09 to 0.58 between neighbouring distances -- estimator noise presented as
    physics. Three changes fix that, and none of them may be removed to make a number appear:

      * a block jackknife over shots gives every separation an error bar, and gives mu_hat a confidence interval;
      * a separation enters the fit only if its mean p_ij exceeds twice its own jackknife standard error, so
        separations that are pure noise cannot set the slope;
      * time-like (same ancilla, different round) and space-like (same round, different ancilla) profiles are
        reported separately as well as combined, because they are different physical channels -- measurement error
        versus data error -- and a single "separation" that mixes them can fit a slope that describes neither.

    Returns None for mu_hat when fewer than three separations survive. Report that, do not fill it in.
    """
    detectors = np.asarray(detectors)
    shots = detectors.shape[0]
    idx = np.arange(rounds * n_anc)
    t_idx, a_idx = idx // n_anc, idx % n_anc
    dt = np.abs(t_idx[:, None] - t_idx[None, :])
    da = np.abs(a_idx[:, None] - a_idx[None, :])
    sep = dt + da
    max_sep = int(min(sep.max(), 12))

    full = pij_matrix(detectors)

    rng = np.random.default_rng(seed)
    order = rng.permutation(shots)
    blocks = np.array_split(order, min(n_blocks, max(2, shots // 200)))
    jack = []
    for held_out in blocks:
        keep = np.setdiff1d(order, held_out, assume_unique=True)
        jack.append(pij_matrix(detectors[keep]))

    def profile_with_errors(mask_fn):
        out = {}
        for s in range(1, max_sep + 1):
            mask = mask_fn(s)
            n_pairs = int(mask.sum())
            if n_pairs < min_pairs:
                continue
            mean = float(full[mask].mean())
            replicates = np.array([float(j[mask].mean()) for j in jack])
            n = len(replicates)
            stderr = float(np.sqrt((n - 1) / n * ((replicates - replicates.mean()) ** 2).sum())) if n > 1 else 0.0
            out[s] = {"mean_pij": mean, "stderr": stderr, "n_pairs": n_pairs,
                      "resolved": bool(mean > 2 * stderr and mean > 0)}
        return out

    combined = profile_with_errors(lambda s: sep == s)
    timelike = profile_with_errors(lambda s: (dt == s) & (da == 0))
    spacelike = profile_with_errors(lambda s: (da == s) & (dt == 0))

    def fit(profile):
        usable = sorted(s for s, v in profile.items() if v["resolved"])
        if len(usable) < 3:
            return {"mu_hat": None, "n_points": len(usable),
                    "reason": "fewer than 3 separations resolved above 2 standard errors"}
        xs = np.array(usable, dtype=float)
        ys = np.log([profile[s]["mean_pij"] for s in usable])
        slope, intercept = np.polyfit(xs, ys, 1)
        residual = ys - np.polyval([slope, intercept], xs)
        ss_tot = ((ys - ys.mean()) ** 2).sum()
        # propagate the jackknife errors into the slope by refitting at the +-1 sigma envelopes
        hi = np.log([profile[s]["mean_pij"] + profile[s]["stderr"] for s in usable])
        lo_vals = [max(profile[s]["mean_pij"] - profile[s]["stderr"], 1e-12) for s in usable]
        lo = np.log(lo_vals)
        slopes = [slope, np.polyfit(xs, hi, 1)[0], np.polyfit(xs, lo, 1)[0]]
        return {"mu_hat": float(np.exp(slope)),
                "mu_hat_range": [float(np.exp(min(slopes))), float(np.exp(max(slopes)))],
                "r_squared": float(1.0 - (residual ** 2).sum() / ss_tot) if ss_tot > 0 else None,
                "n_points": len(usable), "separations": usable}

    return {"n_detectors": int(full.shape[0]), "shots": int(shots), "n_jackknife_blocks": len(jack),
            "combined": {"profile": combined, **fit(combined)},
            "timelike": {"profile": timelike, **fit(timelike)},
            "spacelike": {"profile": spacelike, **fit(spacelike)},
            "mu_hat": fit(combined)["mu_hat"]}


# ------------------------------------------------------------------------------------------------ arms
def analyse(runs, decoder_noise, seed=0, n_boot=400, n_perm=1000, fast=True):
    rows = {"plain": [], "frame": [], "witness": [], "cost": [], "footprint": []}
    keys = sorted({(d, t) for d, t, *_ in runs})

    for d, t in keys:
        matching = build_matching(d, t, decoder_noise)

        for variant, include_witness in (("plain", False), ("frame", False), ("witness", True)):
            r0, r1 = _stack(runs, d, t, variant, 0), _stack(runs, d, t, variant, 1)
            if r0 is None or r1 is None:
                continue
            x = np.concatenate([_transcript(r0, include_witness), _transcript(r1, include_witness)], axis=0)
            y = np.concatenate([np.zeros(r0["detectors"].shape[0], np.uint8),
                                np.ones(r1["detectors"].shape[0], np.uint8)])
            res = run_adversary(x, y, seed=seed, n_boot=n_boot, fast=fast, n_perm=n_perm)
            best = res["best"]
            n_det = t * (d - 1)
            rows[variant].append({
                "distance": d, "rounds": t, "variant": variant,
                "shots_per_class": int(r0["detectors"].shape[0]),
                "best_model": best["model"], "auc": best["auc"], "auc_ci95": list(best["auc_ci95"]),
                "tv_lower": best["tv_lower"], "tv_lower_ci95": list(best["tv_lower_ci95"]),
                "tv_null_floor_95": best["tv_null_floor_95"], "tv_perm_p": best["tv_perm_p"],
                "clears_null_floor": best["clears_null_floor"],
                "coarse_test": res["coarse_test"],
                "min_detectable_tv": minimum_detectable_tv(best["n_test"]),
                "detector_density_0L": float(defect_count(r0["detectors"]).mean() / n_det),
                "detector_density_1L": float(defect_count(r1["detectors"]).mean() / n_det),
            })
            print("  d={:2d} {:8s} TV_lb={:.4f} [{:.4f},{:.4f}] floor={:.4f} p={:.4f} -> {:4s}  AUC={:.4f}".format(
                d, variant, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
                best["tv_null_floor_95"], best["tv_perm_p"],
                "LEAK" if best["clears_null_floor"] else "null", best["auc"]))

        cost = {"distance": d, "rounds": t}
        for variant, key in (("plain", "plain"), ("frame", "randomized")):
            per_input = {}
            for b in (0, 1):
                run = _stack(runs, d, t, variant, b)
                if run is None:
                    continue
                per_input[str(b)] = logical_error_rate(run, decoder_noise, matching)["p_logical"]
            if per_input:
                cost[key] = per_input
        rows["cost"].append(cost)

        base = _stack(runs, d, t, "plain", 0)
        if base is not None:
            fp = correlation_footprint(base["detectors"], t, d - 1)
            fp.update(distance=d, rounds=t)
            rows["footprint"].append(fp)
            print("     footprint d={:2d}  mu_hat={}  n_det={}".format(
                d, "n/a" if fp["mu_hat"] is None else "{:.4f}".format(fp["mu_hat"]), fp["n_detectors"]))

    return rows


def selftest_footprint(rounds=12, n_anc=8, shots=40000, q0=0.02, mu=0.45, single=0.005, seed=0):
    """Recover a KNOWN correlation decay rate from synthetic detector data.

    Builds detectors in which each pair at space-time separation s is flipped together with probability
    q0 * mu**s, plus independent single-detector noise. p_ij should then recover q0 * mu**s, and the fitted decay
    rate should recover `mu`. Without this the estimator has no ground truth anywhere: its earlier version produced
    mu_hat values swinging from 0.09 to 0.58 between neighbouring distances and nothing in the pipeline objected.

    Returns the truth, the estimate, and the ratio.
    """
    rng = np.random.default_rng(seed)
    n_det = rounds * n_anc
    idx = np.arange(n_det)
    t_idx, a_idx = idx // n_anc, idx % n_anc
    sep = np.abs(t_idx[:, None] - t_idx[None, :]) + np.abs(a_idx[:, None] - a_idx[None, :])

    detectors = (rng.random((shots, n_det)) < single).astype(np.uint8)
    for i in range(n_det):
        for j in range(i + 1, n_det):
            s = int(sep[i, j])
            if s == 0 or s > 6:
                continue
            fire = rng.random(shots) < q0 * mu ** s
            detectors[fire, i] ^= 1
            detectors[fire, j] ^= 1

    measured = correlation_footprint(detectors.reshape(shots, rounds, n_anc), rounds, n_anc, seed=seed)
    estimate = measured["combined"]["mu_hat"]
    return {"mu_true": mu, "mu_hat": estimate,
            "ratio": None if estimate is None else estimate / mu,
            "n_points": measured["combined"].get("n_points"),
            "r_squared": measured["combined"].get("r_squared"),
            "profile": {s: round(v["mean_pij"], 5) for s, v in measured["combined"]["profile"].items()}}


def write_selftest_data(datadir, tag, distances=(3, 5, 7), shots=3000, preset="heron_typical", seed=7):
    """Emit simulator runs in the on-disk layout submit_e1.py produces, so this analysis path can be exercised
    end to end before machine time. The files are indistinguishable in shape from device data; only the physics
    inside them is simulated, which is exactly the property that makes the test meaningful."""
    from repcode_sim import RepCodeMemory

    device = noise_mod.PRESETS[preset]
    os.makedirs(datadir, exist_ok=True)
    for d in distances:
        t = d
        for variant, frames, randomize in (("plain", (0,), False), ("frame", (0, 1), False),
                                           ("witness", (0,), False)):
            for b in (0, 1):
                for f in frames:
                    mem = RepCodeMemory(d, t, device, seed=seed + 13 * d + 7 * b + 3 * f + len(variant))
                    # the "frame" variant is two static circuits; frame f prepares the physical bit b xor f
                    res = mem.sample(b ^ f if variant == "frame" else b, shots, frame_randomize=randomize)
                    witness = np.zeros((0, 0), np.uint8)
                    if variant == "witness":
                        # a charged calibrated record: a QND read of Z_bar = Z_{D_0} each round, with readout error
                        rng = np.random.default_rng(seed + d + b)
                        truth = np.full((shots, t), b, np.uint8)
                        witness = (truth ^ (rng.random((shots, t)) < device.p_ro_10 * (truth == 1)
                                            + device.p_ro_01 * (truth == 0))).astype(np.uint8)
                    name = "d{}_T{}_{}_b{}_f{}".format(d, t, variant, b, f)
                    np.savez_compressed(
                        os.path.join(datadir, "{}_{}.npz".format(tag, name)),
                        detectors=res["detectors"], final_detectors=res["final_detectors"],
                        final_data=res["final_data"], witness=witness)
    print("selftest data written to {} (tag {})".format(datadir, tag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--selftest", action="store_true",
                    help="generate simulator data in the hardware layout first, then analyse it")
    ap.add_argument("--datadir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--decoder-preset", default="heron_typical", choices=sorted(noise_mod.PRESETS),
                    help="only sets the state-BLIND matching weights; it is not a claim about the device")
    ap.add_argument("--out", default=None)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        write_selftest_data(args.datadir, args.tag)

    runs = load_runs(args.datadir, args.tag)
    print("loaded {} runs for tag {}".format(len(runs), args.tag))

    decoder_noise = noise_mod.PRESETS[args.decoder_preset]
    meta_path = os.path.join(args.datadir, "meta_{}.json".format(args.tag))
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    arms = analyse(runs, decoder_noise, fast=not args.full)
    out_path = args.out or os.path.join(HERE, "e1_hardware_results_{}.json".format(args.tag))
    with open(out_path, "w") as fh:
        json.dump({"tag": args.tag, "meta": meta, "arms": arms}, fh, indent=2, default=float)
    print("\nwrote {}".format(out_path))

    plain = {r["distance"]: r for r in arms["plain"]}
    leaks = [d for d, r in plain.items() if r["clears_null_floor"]]
    print("\nheadline: honest transcript leaks at d = {}".format(leaks if leaks else "no distance (null everywhere)"))
    if arms["witness"]:
        w = arms["witness"][0]
        print("positive control (witness) at d={}: TV_lb={:.4f} -> {}".format(
            w["distance"], w["tv_lower"],
            "chain OK" if w["clears_null_floor"] else "CHAIN BROKEN: no null in this run is evidence"))


if __name__ == "__main__":
    main()
