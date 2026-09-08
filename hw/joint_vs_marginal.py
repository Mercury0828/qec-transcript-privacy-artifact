#!/usr/bin/env python3
"""Joint-versus-marginal transcript distinguishability for the [[4,1,2]] Z-memory.

Executes briefs/pra/EXP_ANALYSIS_PLAN.md, which was frozen before this ran. Read it first: the
estimator, the confidence construction, the acquisition-block test and the pass/fail criteria are
all fixed there, and nothing here may deviate from them.

The physics under test is that each weight-2 Z check's record is, by itself, EXACTLY blind to the
logical label, while the pair of records together is not -- so the logical information lives in the
correlation between the two check histories rather than in either one. Marginal blindness follows
from POVM completeness and the pair-factorized branch structure alone, with no assumption about the
noise; the sharper product law TV_joint = TV_A * TV_B additionally needs the per-pair effects to be
real, which damping and Z-checks satisfy and a coherent Z rotation would not.

No classifier is used. Every estimate is a direct plug-in on an explicit finite alphabet.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "hw_data")
PLAN = "briefs/pra/EXP_ANALYSIS_PLAN.md"

FNAME = re.compile(r"(?P<tag>[^_]+)_code412_tau(?P<tau>\d+)_b(?P<bit>[01])(?:_p(?P<blk>\d+))?\.npz$")


# --------------------------------------------------------------------------- loading

def load_shots(tag: str) -> dict:
    """Return {tau: {bit: {block: array(shots, rounds, 2)}}} for one acquisition tag."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for path in sorted(glob.glob(os.path.join(DATA, f"{tag}_code412_tau*_b*.npz"))):
        m = FNAME.search(os.path.basename(path))
        if not m:
            continue
        z = np.load(path)
        det = z["detectors"]
        if det.ndim != 3 or det.shape[2] != 2:
            raise SystemExit(f"unexpected detector shape {det.shape} in {path}")
        blk = m.group("blk") or "0"
        out[int(m.group("tau"))][int(m.group("bit"))][blk] = det.astype(np.uint8)
    return {t: {b: dict(v) for b, v in sorted(bs.items())} for t, bs in sorted(out.items())}


def pack(det: np.ndarray, checks) -> np.ndarray:
    """Pack the selected checks' round histories into one integer per shot."""
    sel = det[:, :, list(checks)].reshape(det.shape[0], -1)
    weights = (1 << np.arange(sel.shape[1], dtype=np.int64))
    return (sel.astype(np.int64) * weights).sum(axis=1)


def ever_fired(det: np.ndarray) -> np.ndarray:
    """The prespecified coarse statistic: (did A ever fire, did B ever fire), 4 outcomes."""
    a = (det[:, :, 0].any(axis=1)).astype(np.int64)
    b = (det[:, :, 1].any(axis=1)).astype(np.int64)
    return a + 2 * b


# --------------------------------------------------------------------------- estimation

def tv_hat(x: np.ndarray, y: np.ndarray, k: int) -> float:
    p = np.bincount(x, minlength=k)[:k] / len(x)
    q = np.bincount(y, minlength=k)[:k] / len(y)
    return 0.5 * float(np.abs(p - q).sum())


def bias_bound(k: int, n: int) -> float:
    """Upper bound on E[TV_hat] - TV; see plan section 4."""
    return 0.5 * math.sqrt(2.0 * k / n)


def dev_bound(n: int, delta: float) -> float:
    """McDiarmid deviation for TV_hat with n shots per label; see plan section 4."""
    return math.sqrt(math.log(2.0 / delta) / n)


def sampling_floor(k: int, n1: int, n2: int) -> float:
    """Expected TV_hat between two samples drawn from the SAME distribution.

    Context for the block check, not a frozen criterion. Worst case over distributions on k
    outcomes: E|p1_i - p2_i| ~ sqrt(2 p_i (1/n1 + 1/n2) / pi), summed and maximised by the uniform
    distribution via Cauchy-Schwarz. A block TV at this level is sampling noise, not drift.
    """
    return 0.5 * math.sqrt(2.0 * (1.0 / n1 + 1.0 / n2) / math.pi) * math.sqrt(k)


# --------------------------------------------------------------------------- reporting

def analyse(tag: str, delta: float, verbose: bool = True) -> list[dict]:
    data = load_shots(tag)
    rows = []
    for tau, bits in data.items():
        if 0 not in bits or 1 not in bits:
            continue
        d0 = np.concatenate(list(bits[0].values()))
        d1 = np.concatenate(list(bits[1].values()))
        n = min(len(d0), len(d1))
        rounds = d0.shape[1]

        rec = {"tag": tag, "tau_us": tau, "rounds": rounds, "n_per_label": int(n)}

        for name, checks, k in (("joint", (0, 1), 4 ** rounds),
                                ("A", (0,), 2 ** rounds),
                                ("B", (1,), 2 ** rounds)):
            t = tv_hat(pack(d0, checks), pack(d1, checks), k)
            rec[f"tv_{name}"] = t
            rec[f"k_{name}"] = k
            rec[f"lo_{name}"] = max(0.0, t - bias_bound(k, n) - dev_bound(n, delta))
            rec[f"hi_{name}"] = min(1.0, t + dev_bound(n, delta))

        # The prespecified coarse statistic (plan section 3, third bullet): alphabet 4 instead of
        # 64, so the intervals are far tighter and the same joint-versus-marginal question can be
        # asked with much more power.
        e0, e1 = ever_fired(d0), ever_fired(d1)
        t = tv_hat(e0, e1, 4)
        rec["tv_fired"] = t
        rec["lo_fired"] = max(0.0, t - bias_bound(4, n) - dev_bound(n, delta))
        for name, shift in (("firedA", 0), ("firedB", 1)):
            m0, m1 = (e0 >> shift) & 1, (e1 >> shift) & 1
            tm = tv_hat(m0, m1, 2)
            rec[f"tv_{name}"] = tm
            rec[f"hi_{name}"] = min(1.0, tm + dev_bound(n, delta))
        rec["sep_fired"] = bool(rec["lo_fired"] > max(rec["hi_firedA"], rec["hi_firedB"]))
        rec["gap_fired"] = rec["lo_fired"] - max(rec["hi_firedA"], rec["hi_firedB"])

        # Acquisition-block check: same label, different submission block. Only defined where the
        # setting actually has two blocks; where it does not, the test is UNDEFINED, not failed.
        blocks = []
        floors = []
        for b in (0, 1):
            keys = sorted(bits[b])
            if len(keys) >= 2:
                x, y = bits[b][keys[0]], bits[b][keys[1]]
                blocks.append(tv_hat(pack(x, (0, 1)), pack(y, (0, 1)), 4 ** rounds))
                floors.append(sampling_floor(4 ** rounds, len(x), len(y)))
        rec["block_tv"] = max(blocks) if blocks else None
        rec["block_floor"] = max(floors) if floors else None
        rec["n_blocks"] = len(blocks)

        rec["separated"] = bool(rec["lo_joint"] > max(rec["hi_A"], rec["hi_B"]))
        gap = rec["lo_joint"] - max(rec["hi_A"], rec["hi_B"])
        rec["gap"] = gap
        if not rec["separated"] or rec["block_tv"] is None:
            rec["block_ok"] = None          # undefined, not failed
        else:
            rec["block_ok"] = bool(rec["block_tv"] < gap)
        rows.append(rec)

    if verbose:
        print(f"\n=== acquisition {tag} ===")
        hdr = (f"{'tau_us':>7}{'n/label':>9}{'TVjoint':>9}{'lower':>8}"
               f"{'TV_A':>8}{'A lo':>8}{'A hi':>8}{'TV_B':>8}{'B lo':>8}"
               f"{'gap':>8}{'blockTV':>9}  sep")
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(f"{r['tau_us']:>7}{r['n_per_label']:>9}"
                  f"{r['tv_joint']:>9.5f}{r['lo_joint']:>8.4f}"
                  f"{r['tv_A']:>8.5f}{r['lo_A']:>8.4f}{r['hi_A']:>8.4f}"
                  f"{r['tv_B']:>8.5f}{r['lo_B']:>8.4f}"
                  f"{r['gap']:>8.4f}"
                  f"{(r['block_tv'] if r['block_tv'] is not None else float('nan')):>9.5f}"
                  f"  {'YES' if r['separated'] else 'no'}")
        print()
        print("  prespecified coarse statistic -- (did A ever fire, did B ever fire), alphabet 4")
        hdr2 = (f"{'tau_us':>7}{'TVfired':>9}{'lower':>8}{'TV_A':>8}{'upper':>8}"
                f"{'TV_B':>8}{'upper':>8}{'gap':>8}  sep")
        print(hdr2)
        print("-" * len(hdr2))
        for r in rows:
            print(f"{r['tau_us']:>7}{r['tv_fired']:>9.5f}{r['lo_fired']:>8.4f}"
                  f"{r['tv_firedA']:>8.5f}{r['hi_firedA']:>8.4f}"
                  f"{r['tv_firedB']:>8.5f}{r['hi_firedB']:>8.4f}"
                  f"{r['gap_fired']:>8.4f}  {'YES' if r['sep_fired'] else 'no'}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tags", nargs="*", default=["e5c-20260823", "e5b-20260822"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    print(f"executing the frozen plan at {PLAN}")

    # Count every interval statement first, so the Bonferroni delta is the real one rather than a
    # number chosen to make the result pass.
    total = 0
    for tag in args.tags:
        for tau, bits in load_shots(tag).items():
            if 0 in bits and 1 in bits:
                # Two-sided on the joint and each marginal, plus the coarse statistic and its
                # two marginals: eight interval statements per exposure.
                total += 8
    delta = 0.05 / max(total, 1)
    print(f"interval statements M = {total}; Bonferroni delta = 0.05/M = {delta:.3e}"
          f"  (95% simultaneous)")

    out = {"plan": PLAN, "M": total, "delta": delta, "acquisitions": {}}
    for tag in args.tags:
        out["acquisitions"][tag] = analyse(tag, delta)

    # Criteria from plan section 7.
    prim = out["acquisitions"].get(args.tags[0], [])
    rep = out["acquisitions"].get(args.tags[1], []) if len(args.tags) > 1 else []
    c1 = sum(r["separated"] for r in prim)
    c1_ok = c1 >= 3
    common = {r["tau_us"] for r in prim if r["separated"]} & {r["tau_us"] for r in rep}
    rep_sep = {r["tau_us"] for r in rep if r["separated"]}
    c2_ok = bool(common) and common <= rep_sep
    tested = [r for r in prim if r["block_ok"] is not None]
    c3_ok = bool(tested) and all(r["block_ok"] for r in tested)
    untested = [r["tau_us"] for r in prim if r["separated"] and r["block_ok"] is None]

    print("\n=== frozen criteria (plan section 7) ===")
    print(f"  1 separation at >=3 of 5 exposures : {c1} separated  -> {'PASS' if c1_ok else 'FAIL'}")
    print(f"  2 replication in {args.tags[1] if len(args.tags)>1 else 'n/a':<14}    : "
          f"common {sorted(common)}, replicated {sorted(common & rep_sep)}, "
          f"NOT {sorted(common - rep_sep)} -> {'PASS' if c2_ok else 'FAIL'}")
    print(f"  3 block stability                  : {len(tested)} testable -> "
          f"{'PASS' if c3_ok else 'FAIL'}"
          + (f"   (tau {untested} has one block only: UNDEFINED, not failed)" if untested else ""))
    cf1 = sum(r["sep_fired"] for r in prim)
    common_f = {r["tau_us"] for r in prim if r["sep_fired"]} & {r["tau_us"] for r in rep}
    rep_sep_f = {r["tau_us"] for r in rep if r["sep_fired"]}
    cf2_ok = bool(common_f) and common_f <= rep_sep_f
    print()
    print("  coarse statistic, same two tests (plan section 3):")
    print(f"    separation  : {cf1} of {len(prim)} exposures")
    print(f"    replication : common {sorted(common_f)}, replicated {sorted(common_f & rep_sep_f)}, "
          f"NOT {sorted(common_f - rep_sep_f)}  -> {'PASS' if cf2_ok else 'FAIL'}")
    print()
    print("  4 model direction                  : see heterogeneous model step")

    out["criteria"] = {"separation": c1_ok, "replication": c2_ok, "block_stability": c3_ok,
                       "coarse_separation_count": cf1, "coarse_replication": cf2_ok}

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
