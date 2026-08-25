# -*- coding: utf-8 -*-
"""A selection-bias-free TV lower bound: train / validate / test, with an exact one-sided confidence bound.

WHY THIS EXISTS.  The headline hardware statistic is TV_hat = max_tau (TPR - FPR).  Maximising over tau on the
same split that evaluates it makes the point estimate optimistically biased: the estimator is allowed to pick
the threshold that happens to look best on the noise it is then scored against.  We already quantified that
bias with a test-label permutation null, whose 95th percentile is the ~0.022 floor, and against 0.991 it is
plainly negligible.  Near the floor it is not, and a value like 0.032 deserves a cleaner procedure.

WHAT THIS DOES.  Three disjoint splits:

    train      -- fit the score function
    validate   -- choose the single threshold tau* that maximises TPR - FPR
    test       -- evaluate TPR - FPR at that *fixed* tau*, never re-optimised

With tau* fixed before the test set is touched, TPR and FPR are independent binomial proportions, so

    TV(P_0, P_1)  >=  P_1(score >= tau*) - P_0(score >= tau*)

is estimated without selection bias, and an exact one-sided lower confidence bound follows from
Clopper-Pearson bounds on the two proportions (lower on TPR, upper on FPR, each at alpha/2).  That is a
genuine lower bound on the population TV at the stated confidence, rather than a selected empirical statistic.

Run:  python threeway_tv.py --e1 e1_hardware_results_<tag>.json --datadir hw_data --tag <tag>
"""
from __future__ import print_function

import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import beta
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _zoo(seed):
    """The same adversary families the main analysis uses, so the comparison isolates the bias, not capacity."""
    return [
        ("logistic", lambda: make_pipeline(StandardScaler(with_mean=False),
                                           LogisticRegression(max_iter=2000, C=1.0))),
        ("random_forest", lambda: RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)),
        ("grad_boost", lambda: GradientBoostingClassifier(random_state=seed)),
        ("mlp", lambda: make_pipeline(StandardScaler(with_mean=False),
                                      MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400,
                                                    early_stopping=True, random_state=seed))),
    ]

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------------------
# exact one-sided bounds
# ------------------------------------------------------------------------------------------------------
def clopper_pearson_lower(k, n, alpha):
    """Exact lower confidence bound for a binomial proportion."""
    if k == 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


def clopper_pearson_upper(k, n, alpha):
    """Exact upper confidence bound for a binomial proportion."""
    if k == n:
        return 1.0
    return float(beta.isf(alpha, k + 1, n - k))


def tv_lower_bound_at_fixed_threshold(y_test, scores_test, tau, alpha=0.05):
    """TPR - FPR at a FIXED tau, with an exact one-sided (1-alpha) lower bound on the population value.

    TPR and FPR come from disjoint groups of shots, so they are independent; bounding TPR from below and FPR
    from above at alpha/2 each gives a one-sided (1-alpha) bound on the difference by the union bound.
    """
    y_test = np.asarray(y_test).astype(int)
    pos, neg = scores_test[y_test == 1], scores_test[y_test == 0]
    k_pos, n_pos = int((pos >= tau).sum()), int(len(pos))
    k_neg, n_neg = int((neg >= tau).sum()), int(len(neg))
    tpr, fpr = k_pos / max(n_pos, 1), k_neg / max(n_neg, 1)
    lo = clopper_pearson_lower(k_pos, n_pos, alpha / 2) - clopper_pearson_upper(k_neg, n_neg, alpha / 2)
    return {"tau": float(tau), "tpr": tpr, "fpr": fpr, "point": tpr - fpr,
            "lower_95_one_sided": max(0.0, lo), "n_pos": n_pos, "n_neg": n_neg}


def three_way_tv(x, y, seed=0, frac_train=0.5, frac_val=0.25, alpha=0.05):
    """Fit on train, pick tau on validate, evaluate at fixed tau on test.  Returns the bound and diagnostics."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y).astype(int)
    x_tr, x_rest, y_tr, y_rest = train_test_split(
        x, y, train_size=frac_train, random_state=seed, stratify=y)
    val_share = frac_val / (1.0 - frac_train)
    x_va, x_te, y_va, y_te = train_test_split(
        x_rest, y_rest, train_size=val_share, random_state=seed + 1, stratify=y_rest)

    # The model family is ALSO chosen on the validation split, never on the test split, so the reported
    # bound is free of model-selection bias as well as threshold-selection bias.  Using a single weak model
    # would understate the adversary and confound "less bias" with "less capacity".
    best = None
    for name, factory in _zoo(seed):
        model = factory()
        model.fit(x_tr, y_tr)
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
    out = tv_lower_bound_at_fixed_threshold(y_te, s_te, tau_star, alpha)
    out["model"] = name
    out["validation_point"] = float(j_star)
    out["n_train"], out["n_val"] = int(len(y_tr)), int(len(y_va))
    return out


# ------------------------------------------------------------------------------------------------------
# hardware data
# ------------------------------------------------------------------------------------------------------
def load_arm(datadir, tag, distance, rounds, variant):
    """Concatenated detector records and labels for one (distance, variant) cell."""
    xs, ys = [], []
    for bit in (0, 1):
        pattern = os.path.join(
            datadir, "{}_d{}_T{}_{}_b{}_f*.npz".format(tag, distance, rounds, variant, bit))
        chunks = []
        for path in sorted(glob.glob(pattern)):
            blob = np.load(path, allow_pickle=False)
            det = np.asarray(blob["detectors"])
            chunks.append(det.reshape(det.shape[0], -1))
        if not chunks:
            return None, None
        arr = np.concatenate(chunks, axis=0)
        xs.append(arr)
        ys.append(np.full(arr.shape[0], bit, dtype=np.uint8))
    return np.concatenate(xs, axis=0).astype(np.float64), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--tag", default="e1full-20260820-211802")
    ap.add_argument("--variants", default="plain,frame,witness")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "threeway_tv_results.json"))
    args = ap.parse_args()

    variants = args.variants.split(",")
    results = []
    print("Selection-bias-free TV lower bound (train 50%% / validate 25%% / test 25%%, tau fixed before test)")
    print("%-9s %-6s %-14s %8s %8s %8s %10s" % ("variant", "n", "model", "TPR", "FPR", "point", "95% lower"))
    for variant in variants:
        for distance in (3, 5, 7, 9, 11, 15, 21):
            x, y = load_arm(args.datadir, args.tag, distance, distance, variant)
            if x is None:
                continue
            r = three_way_tv(x, y, seed=args.seed)
            r.update({"variant": variant, "n": distance, "rounds": distance})
            results.append(r)
            print("%-9s %-6d %-14s %8.4f %8.4f %8.4f %10.4f"
                  % (variant, distance, r["model"], r["tpr"], r["fpr"], r["point"],
                     r["lower_95_one_sided"]))
        print()

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote", args.out)
    return results


if __name__ == "__main__":
    main()
