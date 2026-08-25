# -*- coding: utf-8 -*-
"""Is the measured transcript asymmetry an effect of the logical input, or of when the shots were taken?

WHY THIS EXISTS.  A referee observed that disjoint test shots are not automatically independent binomial
samples, and asked how the circuits were ordered.  Checking `submit_e1.plan`, they were not randomly
interleaved: for each distance the job runs

    plain(b=0), frame(b=0,f=0), frame(b=0,f=1), witness(b=0),
    plain(b=1), frame(b=1,f=0), frame(b=1,f=1), witness(b=1),

and each circuit's shots run consecutively.  So the logical label IS confounded with position in the job,
and the concern is structurally real.  Two things can still be done with the data already collected, and
both are done here rather than argued about.

CONTROL A -- the randomized-encoding arm is a same-gap negative control.
  The frame arm carries the same b label, sits adjacent to the plain arm in the same job, and its b=0 and
  b=1 halves are separated by the SAME temporal gap as the plain arm's.  Any drift that produced the
  plain arm's asymmetry by acting across that gap would act on the frame arm too.  If the frame arm sits
  at the floor while the plain arm does not, the gap alone does not explain the signal.

CONTROL B -- contiguous block splits instead of random shot splits.
  Splitting shots at random lets train and test share the same drift state, which would flatter the
  result.  Re-running the three-way estimate on CONTIGUOUS blocks (first 50% train, next 25% validate,
  last 25% test) removes that: the test block is the latest shots and was never seen in any form.

WHAT NEITHER CAN DO.  Neither rules out a drift aligned exactly with the b=0/b=1 boundary that also
happens to be suppressed under randomized encoding.  Only randomly interleaved acquisition settles that,
and it needs new machine time.  The manuscript says so.

Run:  python acquisition_controls.py        (from sim/hw)
"""
from __future__ import print_function

import glob
import json
import os

import numpy as np

try:
    from .threeway_tv import three_way_tv, load_arm
except ImportError:
    from threeway_tv import three_way_tv, load_arm

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "e1full-20260820-211802"
DATADIR = os.path.join(HERE, "hw_data")


def load_arm_ordered(datadir, tag, distance, rounds, variant):
    """Like load_arm, but preserving within-circuit shot order and reporting the split point.

    Shots inside one .npz are in acquisition order, so index is a proxy for time within that circuit.
    """
    per_bit = []
    for bit in (0, 1):
        pattern = os.path.join(datadir, "{}_d{}_T{}_{}_b{}_f*.npz".format(tag, distance, rounds, variant, bit))
        chunks = []
        for path in sorted(glob.glob(pattern)):
            det = np.asarray(np.load(path, allow_pickle=False)["detectors"])
            chunks.append(det.reshape(det.shape[0], -1))
        if not chunks:
            return None, None
        per_bit.append(np.concatenate(chunks, axis=0).astype(np.float64))
    return per_bit[0], per_bit[1]


def block_three_way(x0, x1, frac_train=0.5, frac_val=0.25, alpha=0.05, seed=0):
    """Three-way estimate on CONTIGUOUS blocks: the test block is the last shots of each circuit."""
    def cut(a):
        n = a.shape[0]
        i, j = int(n * frac_train), int(n * (frac_train + frac_val))
        return a[:i], a[i:j], a[j:]

    tr0, va0, te0 = cut(x0)
    tr1, va1, te1 = cut(x1)
    x_tr = np.concatenate([tr0, tr1]); y_tr = np.concatenate([np.zeros(len(tr0)), np.ones(len(tr1))])
    x_va = np.concatenate([va0, va1]); y_va = np.concatenate([np.zeros(len(va0)), np.ones(len(va1))])
    x_te = np.concatenate([te0, te1]); y_te = np.concatenate([np.zeros(len(te0)), np.ones(len(te1))])

    # reuse the fitted machinery by handing three_way_tv a pre-split view
    return _fit_fixed_splits(x_tr, y_tr, x_va, y_va, x_te, y_te, seed=seed, alpha=alpha)


def _fit_fixed_splits(x_tr, y_tr, x_va, y_va, x_te, y_te, seed=0, alpha=0.05):
    try:
        from threeway_tv import _zoo, tv_lower_bound_at_fixed_threshold
    except ImportError:
        from .threeway_tv import _zoo, tv_lower_bound_at_fixed_threshold
    best = None
    for name, factory in _zoo(seed):
        model = factory()
        model.fit(x_tr, y_tr.astype(int))
        s_va, s_te = model.predict_proba(x_va)[:, 1], model.predict_proba(x_te)[:, 1]
        grid = np.unique(np.concatenate([s_va, [0.0, 1.0]]))
        tau_star, j_star = 0.5, -np.inf
        for tau in grid:
            j = ((s_va[y_va == 1] >= tau).mean() - (s_va[y_va == 0] >= tau).mean())
            if j > j_star:
                j_star, tau_star = j, tau
        if best is None or j_star > best[1]:
            best = (name, j_star, tau_star, s_te)
    name, j_star, tau_star, s_te = best
    out = tv_lower_bound_at_fixed_threshold(y_te.astype(int), s_te, tau_star, alpha)
    out["model"] = name
    return out


def main():
    lengths = (3, 5, 7, 9, 11, 15, 21)
    results = {"random_split": [], "block_split": [], "frame_control": []}

    print("CONTROL B: contiguous block split (test = the LAST 25% of each circuit's shots)")
    print("%-6s %-14s %8s %8s %10s   %10s" % ("n", "model", "TPR", "FPR", "point", "95% lower"))
    for n in lengths:
        x0, x1 = load_arm_ordered(DATADIR, TAG, n, n, "plain")
        if x0 is None:
            continue
        r = block_three_way(x0, x1)
        r["n"] = n
        results["block_split"].append(r)
        print("%-6d %-14s %8.4f %8.4f %10.4f %10.4f"
              % (n, r["model"], r["tpr"], r["fpr"], r["point"], r["lower_95_one_sided"]))

    print("")
    print("Same rows under the random shot split, for comparison")
    for n in lengths:
        x, y = load_arm(DATADIR, TAG, n, n, "plain")
        if x is None:
            continue
        r = three_way_tv(x, y, seed=0)
        r["n"] = n
        results["random_split"].append(r)
        print("  n=%-3d certified %.4f" % (n, r["lower_95_one_sided"]))

    print("")
    print("CONTROL A: the randomized-encoding arm spans the SAME b=0 -> b=1 temporal gap")
    for n in lengths:
        x0, x1 = load_arm_ordered(DATADIR, TAG, n, n, "frame")
        if x0 is None:
            continue
        r = block_three_way(x0, x1)
        r["n"] = n
        results["frame_control"].append(r)
        print("  n=%-3d frame arm, block split: point %+.4f, certified %.4f"
              % (n, r["point"], r["lower_95_one_sided"]))

    out = os.path.join(HERE, "acquisition_controls.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)

    blk = [r["lower_95_one_sided"] for r in results["block_split"]]
    frm = [r["lower_95_one_sided"] for r in results["frame_control"]]
    print("")
    print("Summary")
    print("  plain arm, contiguous-block test : min %.3f, max %.3f" % (min(blk), max(blk)))
    print("  frame arm, contiguous-block test : min %.3f, max %.3f" % (min(frm), max(frm)))
    print("  The frame arm crosses the same temporal gap with the same labels. If drift across that gap")
    print("  produced the plain arm's separation, the frame arm would show it too.")
    print("\nwrote", out)
    return results


if __name__ == "__main__":
    main()
