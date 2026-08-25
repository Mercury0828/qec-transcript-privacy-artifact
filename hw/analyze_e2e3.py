"""
E2/E3 hardware analysis -- the .npz files written by submit_e2e3.py turned into the paper's numbers.

It mirrors run_e2_preview.py and run_e3_preview.py exactly: same arms, same labels, same adversary, same verdict
rule. The only difference is where the transcript array comes from. Anything that differs between the simulator
preview and this file is a discrepancy in the analysis, not in the device, so there is deliberately nothing here
that the preview does not also do.

E2 -- the d_Z contrast, on one device, one calibration.
    repetition d=3 has d_Z = 1: its logical basis IS the damping-preferred basis, so the transcript leak is
    first order in gamma and it should leak hard.
    rotated surface d=3 has d_Z = 3: the leak is O(gamma^3), so at the same gamma it should be far weaker.
    The comparison is the point. A single code's TV_lb means little; the RATIO between two codes measured in the
    same session, on the same chip, is what the d_Z criterion predicts.

    Caveat that must travel with this number: the surface-code circuit is routing-dominated on a heavy-hex device
    (1125 two-qubit gates against the repetition code's 48). Its extra gate error is not part of the theory, and
    it pushes the surface code toward MORE leak, not less. So a suppression measured here is a lower bound on the
    true suppression, and a null is not evidence against the criterion. Report it as a bound.

E3 -- the converse, with the honest arm as its own control.
    arm A/B: the logical-parity error p_LS from the merge, versus merge rounds and versus distance. On a line the
             seam is one stabilizer at every d, so p_LS should NOT improve with distance -- the limitation the
             paper states rather than hides.
    arm C:   the adversary asked to read the logical parity. Given only the split-phase records it should fail;
             handed the merge records too it should be near-perfect. Both arms come from the same submitted
             circuits, so nothing differs between them except what the adversary is allowed to see.

Usage:
    python analyze_e2e3.py --tag e2e3-20260820-212925
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from adversary import run_adversary

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with np.load(path, allow_pickle=True) as z:
        out = {k: z[k] for k in z.files if k != "meta"}
        out["meta"] = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return out


def analyze_e2(datadir, tag, fast=True, n_perm=1000, seed=0):
    print()
    print("E2 -- the d_Z contrast (repetition d_Z=1 versus rotated surface d_Z=3, same device, same session)")
    rows = []
    codes = sorted({os.path.basename(p).split("_e2_")[1].rsplit("_b", 1)[0]
                    for p in glob.glob(os.path.join(datadir, "{}_e2_*.npz".format(tag)))})
    for code in codes:
        blocks, labels = [], []
        for bit in (0, 1):
            path = os.path.join(datadir, "{}_e2_{}_b{}.npz".format(tag, code, bit))
            if not os.path.exists(path):
                print("   {}: missing bit {}".format(code, bit))
                blocks = []
                break
            rec = load(path)
            blocks.append(rec["detectors"])
            labels.append(np.full(rec["detectors"].shape[0], bit, np.uint8))
        if not blocks:
            continue
        x = np.concatenate(blocks, axis=0)
        y = np.concatenate(labels)
        best = run_adversary(x, y, seed=seed, n_boot=300, fast=fast, n_perm=n_perm)["best"]
        density = float(x.reshape(x.shape[0], -1).mean())
        rows.append({"code": code, "shots_per_class": int(blocks[0].shape[0]), "detector_density": density,
                     "tv_lower": best["tv_lower"], "tv_lower_ci95": list(best["tv_lower_ci95"]),
                     "tv_null_floor_95": best["tv_null_floor_95"], "tv_perm_p": best["tv_perm_p"],
                     "auc": best["auc"], "leak": bool(best["clears_null_floor"]),
                     "best_model": best["model"]})
        print("   {:<22} density={:.4f}  TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  p={:.4f} -> {}".format(
            code, density, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
            best["tv_null_floor_95"], best["tv_perm_p"], "LEAK" if best["clears_null_floor"] else "null"))

    rep = next((r for r in rows if r["code"].startswith("repetition")), None)
    surf = next((r for r in rows if "surface" in r["code"]), None)
    verdict = None
    if rep and surf:
        ratio = rep["tv_lower"] / max(surf["tv_lower"], 1e-12)
        verdict = {"repetition_tv": rep["tv_lower"], "surface_tv": surf["tv_lower"], "ratio": ratio}
        print()
        print("   CONTRAST: d_Z=1 leaks {:.4f}, d_Z=3 leaks {:.4f}  ->  {:.1f}x suppression".format(
            rep["tv_lower"], surf["tv_lower"], ratio))
        if surf["leak"]:
            print("   The surface code still clears its floor. With a routing-dominated circuit that is expected;")
            print("   the measured suppression is a LOWER BOUND on the d_Z criterion's prediction, not a test of it.")
        else:
            print("   The surface code is at its floor -- consistent with O(gamma^{d_Z}) suppression, and a bound")
            print("   rather than a measurement because routing error works against the surface code here.")
    return rows, verdict


def analyze_e3(datadir, tag, fast=True, n_perm=1000, seed=0):
    print()
    print("E3 -- the converse: logical parity from the transcript, with and without the merge records")
    paths = glob.glob(os.path.join(datadir, "{}_e3_*.npz".format(tag)))
    keys = set()
    for p in paths:
        stem = os.path.basename(p).split("_e3_")[1][:-4]
        d = int(stem.split("_")[0][1:])
        m = int(stem.split("_")[1][1:])
        keys.add((d, m))

    # ---- arm A / B: the merge's own logical-parity error, from the reported parity estimate ----
    print()
    print("   arm A/B -- p_LS (logical parity error of the merge) versus merge rounds and distance")
    ps_rows = []
    for d, m in sorted(keys):
        wrong = tot = 0
        for parity in (0, 1):
            for bit_a in (0, 1):
                path = os.path.join(datadir, "{}_e3_d{}_m{}_p{}_a{}.npz".format(tag, d, m, parity, bit_a))
                if not os.path.exists(path):
                    continue
                rec = load(path)
                est = np.asarray(rec["parity_estimate"]).reshape(-1)
                wrong += int((est != parity).sum())
                tot += est.size
        if tot:
            p_ls = wrong / tot
            ps_rows.append({"distance": d, "merge_rounds": m, "p_LS": p_ls, "shots": tot})
            print("     d={:2d} m={:2d}  p_LS={:.4f}  ({} shots)".format(d, m, p_ls, tot))

    by_d = {}
    for r in ps_rows:
        by_d.setdefault(r["distance"], []).append(r)
    verdict_b = None
    if len(by_d) >= 2:
        m_common = sorted({r["merge_rounds"] for r in ps_rows})
        m_pick = m_common[len(m_common) // 2]
        at_m = sorted([r for r in ps_rows if r["merge_rounds"] == m_pick], key=lambda r: r["distance"])
        if len(at_m) >= 2:
            improves = at_m[-1]["p_LS"] < at_m[0]["p_LS"]
            verdict_b = ("p_LS improves with distance -- unexpected for a one-stabilizer seam, investigate"
                         if improves else
                         "p_LS does not improve with distance on a line, as expected from the one-stabilizer seam")
            print("     at m={}: p_LS(d={}) = {:.4f} -> p_LS(d={}) = {:.4f}".format(
                m_pick, at_m[0]["distance"], at_m[0]["p_LS"], at_m[-1]["distance"], at_m[-1]["p_LS"]))
            print("     verdict: {}".format(verdict_b))

    # ---- arm C: the adversary, exactly as paired_converse builds it ----
    print()
    print("   arm C -- adversary reading the logical parity")
    rows = []
    for d, m in sorted(keys):
        for include_merge, label in ((False, "honest only"), (True, "with merge records")):
            blocks, labels = [], []
            for parity in (0, 1):
                for bit_a in (0, 1):
                    path = os.path.join(datadir, "{}_e3_d{}_m{}_p{}_a{}.npz".format(tag, d, m, parity, bit_a))
                    if not os.path.exists(path):
                        continue
                    rec = load(path)
                    feature = rec["honest_detectors"]
                    if include_merge:
                        feature = np.concatenate([feature, rec["merge_detectors"]], axis=1)
                    blocks.append(feature)
                    labels.append(np.full(feature.shape[0], parity, np.uint8))
            if len(blocks) < 4:
                continue
            x = np.concatenate(blocks, axis=0)
            y = np.concatenate(labels)
            best = run_adversary(x, y, seed=seed, n_boot=200, fast=fast, n_perm=n_perm)["best"]
            rows.append({"distance": d, "merge_rounds": m, "include_merge": include_merge,
                         "tv_lower": best["tv_lower"], "tv_lower_ci95": list(best["tv_lower_ci95"]),
                         "tv_null_floor_95": best["tv_null_floor_95"], "tv_perm_p": best["tv_perm_p"],
                         "auc": best["auc"], "leak": bool(best["clears_null_floor"])})
            print("     d={:2d} m={:2d} {:<20} TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  AUC={:.4f} -> {}".format(
                d, m, label, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
                best["tv_null_floor_95"], best["auc"], "LEAK" if best["clears_null_floor"] else "null"))
    return {"p_ls": ps_rows, "arm_b_verdict": verdict_b, "arm_c": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--datadir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--arms", nargs="+", default=["e2", "e3"], choices=["e2", "e3"])
    ap.add_argument("--full", action="store_true", help="include the MLP adversary")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    n = len(glob.glob(os.path.join(args.datadir, "{}_*.npz".format(args.tag))))
    print("loaded {} runs for tag {}".format(n, args.tag))
    if not n:
        raise SystemExit("no files for that tag in {}".format(args.datadir))

    out = {"tag": args.tag}
    if "e2" in args.arms:
        rows, verdict = analyze_e2(args.datadir, args.tag, fast=not args.full, n_perm=args.n_perm)
        out["e2"] = rows
        out["e2_contrast"] = verdict
    if "e3" in args.arms:
        out["e3"] = analyze_e3(args.datadir, args.tag, fast=not args.full, n_perm=args.n_perm)

    path = args.out or os.path.join(HERE, "e2e3_hardware_results_{}.json".format(args.tag))
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print()
    print("wrote {}".format(path))


if __name__ == "__main__":
    main()
