#!/usr/bin/env python3
"""e6: does the marginal excess follow the label gate, or stay on the A pair?

The design and the decision rule were frozen in briefs/pra/CONTROL_ANALYSIS_PLAN.md before the job
was sent. This applies them and nothing else. The estimator is the one from EXP_ANALYSIS_PLAN.md,
imported rather than reimplemented so the two acquisitions are read the same way.

  Xbar       = X_0 X_2   (arm gA) touches the A pair only
  Xbar * S_X = X_1 X_3   (arm gB) touches the B pair only

Both send the prepared mixture to the same state, so the null of Proposition 1 predicts zero for
every single-check marginal in both arms. If the measured excess is created by the gate acting on
an imperfectly prepared state it moves to B in gB; if it is attached to the A-pair hardware it stays
on A.

Run:  python analyze_e6.py --tag e6-20260907
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from briefs_path import briefs_dir

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "hw_data")
BRIEFS = briefs_dir()

from joint_vs_marginal import (bias_bound, dev_bound, ever_fired,  # noqa: E402
                               pack, sampling_floor, tv_hat)

PLAN = "briefs/pra/CONTROL_ANALYSIS_PLAN.md"
M_FROZEN = 30                       # plan section 4
DELTA = 0.05 / M_FROZEN
PRIMARY_TAU = 60
FNAME = re.compile(r"_(?P<arm>[A-Za-z0-9]+)_tau(?P<tau>\d+)_b(?P<bit>[01])(?:_p(?P<blk>\d+))?\.npz$")
STATS = (("joint", (0, 1), 64), ("A", (0,), 8), ("B", (1,), 8))


def load(tag: str, data_dir: str = DATA) -> dict:
    """{arm: {tau: {bit: array(shots, rounds, 2)}}}, blocks concatenated."""
    out: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(glob.glob(os.path.join(data_dir, f"{tag}_*.npz"))):
        m = FNAME.search(os.path.basename(path))
        if not m:
            continue
        det = np.load(path)["detectors"]
        if det.ndim != 3 or det.shape[2] != 2:
            raise SystemExit(f"unexpected detector shape {det.shape} in {path}")
        out[m.group("arm")][int(m.group("tau"))][int(m.group("bit"))].append(det.astype(np.uint8))
    return {a: {t: {b: np.concatenate(v) for b, v in sorted(bs.items())}
                for t, bs in sorted(ts.items())} for a, ts in sorted(out.items())}


def interval(d0: np.ndarray, d1: np.ndarray, checks, k: int) -> dict:
    x = pack(d0, checks) if checks is not None else ever_fired(d0)
    y = pack(d1, checks) if checks is not None else ever_fired(d1)
    n = min(len(x), len(y))
    t = tv_hat(x, y, k)
    return {"tv": t, "n": int(n), "k": int(k),
            "lo": max(0.0, t - bias_bound(k, n) - dev_bound(n, DELTA)),
            "hi": min(1.0, t + dev_bound(n, DELTA))}


def decide(res: dict, tau: int) -> tuple[str, str]:
    """Plan section 5, applied verbatim."""
    need = [("gA", "A"), ("gB", "A"), ("gB", "B")]
    if any((a, tau, c) not in res for a, c in need):
        return "inconclusive", "the primary exposure is missing an arm"
    lo_a_ga = res[("gA", tau, "A")]["lo"]
    ga = res[("gB", tau, "A")]
    gb = res[("gB", tau, "B")]
    if gb["lo"] > 0.0 and ga["hi"] < lo_a_ga:
        return "preparation", ("the excess moved with the gate: under X_1X_3 the B marginal is "
                               f"bounded above zero (LCB {gb['lo']:.4f}) and the A marginal falls "
                               f"below the A excess seen under X_0X_2 (UCB {ga['hi']:.4f} < "
                               f"LCB {lo_a_ga:.4f})")
    if ga["lo"] > 0.0 and gb["hi"] < lo_a_ga:
        return "hardware", ("the excess stayed on A although the gate moved: LCB "
                            f"{ga['lo']:.4f} > 0 and the B marginal stays below it "
                            f"(UCB {gb['hi']:.4f} < LCB {lo_a_ga:.4f})")
    return "inconclusive", "neither branch of the frozen rule is satisfied"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e6-20260907")
    ap.add_argument("--data-dir", default=DATA,
                    help="where the .npz shots live; point it elsewhere to rehearse on simulated "
                         "transcripts without putting them next to the hardware data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = load(args.tag, args.data_dir)
    if not data:
        raise SystemExit(f"no shots found for tag {args.tag} in {args.data_dir}")

    print(f"plan {PLAN}   M = {M_FROZEN}, delta = {DELTA:.4e}\n")
    res, rows = {}, []
    for arm in sorted(data):
        for tau in sorted(data[arm]):
            bits = data[arm][tau]
            if set(bits) != {0, 1}:
                print(f"  {arm} tau={tau}: only labels {sorted(bits)}, skipped")
                continue
            print(f"  {arm}  tau = {tau} us   n = {min(len(bits[0]), len(bits[1]))} per label")
            for name, checks, k in STATS:
                r = interval(bits[0], bits[1], checks, k)
                res[(arm, tau, name)] = r
                rows.append({"arm": arm, "tau_us": tau, "stat": name, **r})
                print(f"     {name:<6} TV {r['tv']:.5f}   [{r['lo']:.5f}, {r['hi']:.5f}]")
            r = interval(bits[0], bits[1], None, 4)
            res[(arm, tau, "coarse")] = r
            rows.append({"arm": arm, "tau_us": tau, "stat": "coarse", **r})
            print(f"     {'coarse':<6} TV {r['tv']:.5f}   [{r['lo']:.5f}, {r['hi']:.5f}]")

    # The null cell invalidates the session if it separates, whatever the signal cells show.
    null_ok, null_note = True, "no null cell found"
    for arm in data:
        if not arm.startswith("null"):
            continue
        bad = [(t, s) for (a, t, s), r in res.items() if a == arm and r["lo"] > 0.0]
        floor = sampling_floor(8, *[len(data[arm][sorted(data[arm])[0]][b]) for b in (0, 1)])
        null_ok = not bad
        null_note = (f"{arm}: every statistic consistent with zero (sampling floor {floor:.5f})"
                     if null_ok else f"{arm}: separated on {bad} -- session is drift-contaminated")
    print(f"\n  null cell: {null_note}")

    verdict, why = decide(res, PRIMARY_TAU)
    if not null_ok:
        verdict, why = "invalid", "the on-device null separated, so no origin is claimed"
    print(f"\n  VERDICT at the primary exposure tau = {PRIMARY_TAU} us: {verdict.upper()}")
    print(f"    {why}")

    secondary = {t for (_a, t, _s) in res} - {PRIMARY_TAU}
    for tau in sorted(secondary):
        v, _ = decide(res, tau)
        print(f"    secondary tau = {tau} us reads: {v}")

    out = {"plan": PLAN, "tag": args.tag, "M": M_FROZEN, "delta": DELTA,
           "primary_tau_us": PRIMARY_TAU, "verdict": verdict, "reason": why,
           "null_ok": null_ok, "null_note": null_note, "rows": rows}
    path = args.out or os.path.join(BRIEFS, f"{args.tag}_control_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
