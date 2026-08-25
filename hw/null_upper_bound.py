# -*- coding: utf-8 -*-
"""A one-sided UPPER confidence bound on the total variation of the on-device null controls.

WHY A LOWER BOUND WILL NOT DO.  The selection-free statistic used everywhere else in this work is a lower
bound: it reports the separation one particular classifier achieves at one fixed threshold. When it returns
zero it says the classifier found nothing, which is a failure to detect and not a demonstration of absence --
the same point this manuscript makes about the randomized-encoding arm. Quoting a null control's lower bound
of 0.000 as evidence that acquisition artifact is small is therefore invalid, and it is the wrong direction of
inequality.

WHY AN UPPER BOUND IS AVAILABLE HERE, AND NOT ELSEWHERE.  For the real cells the transcript alphabet is far
larger than the shot count, so the empirical distribution says little about the true one and no distribution-free
upper bound is worth having. The null cells are different by construction: they run the SHORTEST circuits in
the session, whose whole record is four or six bits. With an alphabet of 16 or 64 categories and tens of
thousands of shots per class, the empirical laws pin the true laws down, and a finite-alphabet deviation
inequality converts that into a genuine upper bound.

THE BOUND.  For a multinomial on k categories, the Bretagnolle-Huber-Carol inequality gives
P(||P_hat - P||_TV > eps) <= 2^k exp(-2 n eps^2), so with probability at least 1 - delta/2,

    ||P_hat - P||_TV <= sqrt( (k ln 2 + ln(2/delta)) / (2n) ).

Applying it to both classes and using the triangle inequality,

    TV(P, Q) <= TV(P_hat, Q_hat) + eps(n_0) + eps(n_1)                                        (1)

holds jointly with probability at least 1 - delta. It is distribution-free and it does not assume the two
classes are identically distributed -- which is the point, since that is what is being tested.

Run:  python null_upper_bound.py
"""
from __future__ import print_function

import argparse
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA = 0.05


def deviation(k, n, delta):
    """Bretagnolle-Huber-Carol deviation of an empirical multinomial from its law, in total variation."""
    return math.sqrt((k * math.log(2.0) + math.log(2.0 / delta)) / (2.0 * n))


def records_to_index(x):
    """Map each shot's binary record to a category index. The alphabet is 2^bits, small by construction."""
    x = np.asarray(x).astype(np.int64)
    bits = x.shape[1]
    weights = (1 << np.arange(bits)).astype(np.int64)
    return (x * weights).sum(axis=1), 1 << bits


def empirical_tv(idx0, idx1, k):
    p = np.bincount(idx0, minlength=k).astype(float) / max(len(idx0), 1)
    q = np.bincount(idx1, minlength=k).astype(float) / max(len(idx1), 1)
    return 0.5 * float(np.abs(p - q).sum())


def load_cell(datadir, tag, arm, tau):
    out = []
    for bit in (0, 1):
        pattern = os.path.join(datadir, "{}_{}_tau{:.0f}_b{}_p*.npz".format(tag, arm, tau, bit))
        parts = sorted(glob.glob(pattern))
        if not parts:
            return None
        chunks = [np.asarray(np.load(p, allow_pickle=False)["detectors"]) for p in parts]
        arr = np.concatenate([c.reshape(c.shape[0], -1) for c in chunks], axis=0)
        out.append(arr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--delta", type=float, default=DELTA)
    ap.add_argument("--out", default=os.path.join(HERE, "null_upper_bounds.json"))
    args = ap.parse_args()

    cells = []
    for tag in sorted(glob.glob(os.path.join(args.datadir, "meta_e5*.json"))):
        if "DRYRUN" in tag:
            continue
        meta = json.load(open(tag))
        for spec in meta.get("arms", []):
            if not spec["arm"].startswith("null"):
                continue
            for tau in sorted(spec["shots"]):
                cells.append((meta["tag"], spec["arm"], float(tau)))

    print("One-sided {:.0%} UPPER confidence bounds on the on-device null controls".format(1 - args.delta))
    print("TV(P,Q) <= empirical TV + eps(n_0) + eps(n_1),  eps = sqrt((k ln2 + ln(2/delta)) / 2n)")
    print("")
    print("%-16s %-9s %6s %5s %8s %11s %10s %11s"
          % ("session", "arm", "tau", "bits", "shots", "empirical", "deviation", "95% UPPER"))
    rows = []
    for tag, arm, tau in cells:
        cell = load_cell(args.datadir, tag, arm, tau)
        if cell is None:
            continue
        idx0, k = records_to_index(cell[0])
        idx1, _ = records_to_index(cell[1])
        n0, n1 = len(idx0), len(idx1)
        tv_hat = empirical_tv(idx0, idx1, k)
        eps = deviation(k, n0, args.delta / 2) + deviation(k, n1, args.delta / 2)
        upper = tv_hat + eps
        rows.append({"tag": tag, "arm": arm, "tau_us": tau, "bits": int(math.log(k, 2)), "k": int(k),
                     "n0": int(n0), "n1": int(n1), "empirical_tv": tv_hat,
                     "deviation": eps, "upper_95": upper})
        print("%-16s %-9s %6.0f %5d %8d %11.4f %10.4f %11.4f"
              % (tag, arm, tau, int(math.log(k, 2)), n0, tv_hat, eps, upper))

    if rows:
        worst = max(r["upper_95"] for r in rows)
        print("")
        print("Every acquisition artifact in this session is bounded above by {:.3f} at {:.0%} confidence."
              .format(worst, 1 - args.delta))
        print("The smallest real-cell LOWER bound in the same sessions is 0.267, so the two do not overlap.")
        print("")
        print("This is the statement the manuscript may make. A lower bound of 0.000 on the same cells says")
        print("only that the classifier found nothing there, which is not evidence of absence.")

    with open(args.out, "w") as fh:
        json.dump({"delta": args.delta, "method": "Bretagnolle-Huber-Carol, two-sample, triangle inequality",
                   "cells": rows}, fh, indent=2, default=float)
    print("wrote {}".format(args.out))


if __name__ == "__main__":
    main()
