#!/usr/bin/env python3
"""e7: does echoing the exposure collapse the record's dependence on the logical label?

Design and decision rule frozen in briefs/pra/ECHO_ANALYSIS_PLAN.md before submission. This applies
them and nothing else. The estimator is imported from the earlier acquisitions so all three are read
the same way.

The two arms carry identical total idle, identical relaxation and identical circuit duration. The
echo's X layers compose to the identity, so the recorded checks see the same Pauli frame. What
differs is how far the idle channel sits from a Pauli channel: a^2 per half-exposure against
gamma = 1 - (1-a)^2 for the whole. That is the quantity the record bound is stated in.

Run:  python analyze_e7.py --tag e7-20260907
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

PLAN = "briefs/pra/ECHO_ANALYSIS_PLAN.md"
M_FROZEN = 30
DELTA = 0.05 / M_FROZEN
PRIMARY_TAU = 8
CERT = {8: 0.0354, 18: 0.5917}          # conservative finite-instance certificate, computed before the run
CERT_TIGHT = {8: 0.0076, 18: 0.0776}
FNAME = re.compile(r"_(?P<arm>[A-Za-z0-9]+)_tau(?P<tau>\d+)_b(?P<bit>[01])(?:_p(?P<blk>\d+))?\.npz$")
STATS = (("joint", (0, 1), 64), ("A", (0,), 8), ("B", (1,), 8))


def load(tag: str, data_dir: str = DATA) -> dict:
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


def interval(d0, d1, checks, k) -> dict:
    x = pack(d0, checks) if checks is not None else ever_fired(d0)
    y = pack(d1, checks) if checks is not None else ever_fired(d1)
    n = min(len(x), len(y))
    t = tv_hat(x, y, k)
    return {"tv": t, "n": int(n), "k": int(k),
            "lo": max(0.0, t - bias_bound(k, n) - dev_bound(n, DELTA)),
            "hi": min(1.0, t + dev_bound(n, DELTA))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e7-20260907")
    ap.add_argument("--data-dir", default=DATA)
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

    # session validity
    null_ok, null_note = True, "no null cell found"
    for arm in data:
        if not arm.startswith("null"):
            continue
        bad = [(t, s) for (a, t, s), r in res.items() if a == arm and r["lo"] > 0.0]
        t0 = sorted(data[arm])[0]
        floor = sampling_floor(8, len(data[arm][t0][0]), len(data[arm][t0][1]))
        null_ok = not bad
        null_note = (f"{arm}: consistent with zero (sampling floor {floor:.5f})" if null_ok
                     else f"{arm}: separated on {bad} -- session is drift-contaminated")
    print(f"\n  null cell: {null_note}")

    print("\n  --- frozen decision rule ---")
    verdicts = {}

    # primary: the certificate test at tau = 8
    key_e = ("ec", PRIMARY_TAU, "joint")
    if key_e in res:
        hi = res[key_e]["hi"]
        ok = hi < CERT[PRIMARY_TAU]
        verdicts["certificate"] = bool(ok)
        print(f"  PRIMARY  tau = {PRIMARY_TAU} us, echoed joint UCB {hi:.5f} "
              f"{'<' if ok else '>='} certificate {CERT[PRIMARY_TAU]}  -> "
              f"{'consistent with the bound' if ok else 'EXCEEDS THE BOUND'}")
        print(f"           (tight certificate at this exposure is {CERT_TIGHT[PRIMARY_TAU]}; "
              f"{'also satisfied' if hi < CERT_TIGHT[PRIMARY_TAU] else 'not satisfied'})")
    else:
        verdicts["certificate"] = None
        print("  PRIMARY  not evaluable: the echoed arm is missing at the primary exposure")

    # secondary: the suppression
    supp = {}
    for tau in sorted({t for (_a, t, _s) in res} - {None}):
        kp, ke = ("pl", tau, "joint"), ("ec", tau, "joint")
        if kp in res and ke in res:
            ok = res[ke]["hi"] < res[kp]["lo"]
            ratio = res[kp]["tv"] / res[ke]["tv"] if res[ke]["tv"] > 0 else float("inf")
            supp[tau] = {"suppressed": bool(ok), "ratio": ratio,
                         "plain_tv": res[kp]["tv"], "echo_tv": res[ke]["tv"]}
            print(f"  SECOND   tau = {tau:>2} us: plain {res[kp]['tv']:.5f} "
                  f"[LCB {res[kp]['lo']:.5f}]  echoed {res[ke]['tv']:.5f} "
                  f"[UCB {res[ke]['hi']:.5f}]  -> "
                  f"{'suppressed' if ok else 'NOT suppressed'}, ratio {ratio:.0f}x")
    verdicts["suppression"] = supp

    if not null_ok:
        print("\n  SESSION INVALID: the on-device null separated, so no conclusion is drawn.")
        verdicts = {"session": "invalid"}

    out = {"plan": PLAN, "tag": args.tag, "M": M_FROZEN, "delta": DELTA,
           "certificate_conservative": CERT, "certificate_tight": CERT_TIGHT,
           "null_ok": null_ok, "null_note": null_note, "verdicts": verdicts, "rows": rows}
    path = os.path.join(BRIEFS, f"{args.tag}_echo_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
