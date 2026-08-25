"""
The transcript-reading attacker. One code path for E1, E2, E3, simulator and hardware alike.

The paper's threat model hands the adversary the ENTIRE non-output transcript and unbounded computation. This module
is the operational stand-in: it takes a detector array of shape (shots, rounds, n_ancilla) plus logical labels and
reports how well the best model it can fit separates the two logical inputs.

Three things are reported, and they answer three different objections:

  1. held-out AUC per model family (logistic, boosted trees, and an MLP unless `fast`). Answers "can a real
     attacker do it". A convolutional model over the (rounds x ancilla) record would be the natural next family to
     add; it is not here, so the reported advantage is a lower bound on what a better-architected attacker gets.
  2. TV_hat = max_threshold (TPR - FPR) on held-out data. By definition this is a LOWER BOUND on TV(P_0, P_1), the
     exact quantity the theorem bounds above by exp(-Theta(d)). This is the number that goes head to head with the
     theorem, not the AUC.
  3. a model-free coarse-grained TV with a permutation null. By the data-processing inequality the TV of any
     statistic of the transcript lower-bounds the TV of the transcript, so a significant separation here cannot be
     blamed on classifier overfitting, and a null result comes with its own finite-sample floor.

The permutation floor matters for the honest reading of a NEGATIVE result: "the adversary failed" is only
informative if the test could have succeeded, so every null is reported with the effect size it excludes.

INVARIANT: nothing in this module may be given the final data readout, the decoded observable, or the logical frame.
Callers pass RepCodeMemory.sample()["detectors"] only. On hardware, pass the mid-circuit ancilla record only.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


# ------------------------------------------------------------------------------------------------ features
def flatten_transcript(detectors):
    """(shots, rounds, n_anc) -> (shots, rounds*n_anc) float32. The adversary's raw view.

    A 2-D (shots, n_features) array is accepted unchanged, because some transcripts are already flat and cannot be
    put back into a (rounds, n_anc) rectangle: E3's converse feature is the pre-merge and post-merge split records
    concatenated with the merge records, and those three blocks have different numbers of ancillas per round --
    the seam adds a stabilizer. Rejecting 2-D here silently broke `run_e3_preview.py`'s arm C.

    The guard still rejects 1-D and 4-D, which is what it was for: catching a withheld array (`final_data`, or a
    per-shot label) being handed to the adversary by mistake.
    """
    det = np.asarray(detectors)
    if det.ndim == 2:
        return det.astype(np.float32)
    if det.ndim != 3:
        raise ValueError("expected (shots, rounds, n_anc) or (shots, n_features), got shape {}".format(det.shape))
    return det.reshape(det.shape[0], -1).astype(np.float32)


def defect_count(detectors):
    """Total detection events per shot -- the single coarse-grained statistic used for the model-free test."""
    return np.asarray(detectors).reshape(np.asarray(detectors).shape[0], -1).sum(axis=1).astype(np.float64)


# ------------------------------------------------------------------------------------------------ metrics
def tv_from_scores(y_true, scores):
    """max_threshold (TPR - FPR) = Youden's J. A LOWER BOUND on TV between the two transcript laws."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.max(tpr - fpr))


def bootstrap_ci(y_true, scores, stat, n_boot=400, seed=0, alpha=0.05):
    """Percentile bootstrap CI for a (y, score) statistic, resampling shots with replacement."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(stat(y_true[idx], scores[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def coarse_tv_test(detectors, labels, n_perm=400, seed=0):
    """Model-free TV of the defect-count distribution, with a permutation null and its 95% floor.

    Returns the empirical TV, the permutation p-value, and the floor -- the TV that label-shuffled data reaches at
    this sample size. A measured TV at or below the floor is a null; the floor IS the resolution of the experiment.
    """
    s = defect_count(detectors)
    y = np.asarray(labels).astype(int)
    rng = np.random.default_rng(seed)

    edges = np.arange(-0.5, s.max() + 1.5, 1.0)

    def tv(sv, yv):
        h0, _ = np.histogram(sv[yv == 0], bins=edges, density=False)
        h1, _ = np.histogram(sv[yv == 1], bins=edges, density=False)
        n0, n1 = max(h0.sum(), 1), max(h1.sum(), 1)
        return 0.5 * np.abs(h0 / n0 - h1 / n1).sum()

    observed = tv(s, y)
    null = np.array([tv(s, rng.permutation(y)) for _ in range(n_perm)])
    return {
        "tv_coarse": float(observed),
        "p_value": float((1 + (null >= observed).sum()) / (1 + n_perm)),
        "null_floor_95": float(np.quantile(null, 0.95)),
        "null_median": float(np.median(null)),
        "statistic": "defect_count",
    }


# ------------------------------------------------------------------------------------------------ models
def _model_zoo(seed, fast=False):
    """Factories, not instances: the null-floor permutation refits need a fresh unfitted model each time."""
    zoo = {
        "logistic": lambda: make_pipeline(
            StandardScaler(with_mean=True),
            LogisticRegression(max_iter=2000, C=1.0, random_state=seed),
        ),
        "hist_gb": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, early_stopping=True, random_state=seed
        ),
    }
    if not fast:
        zoo["mlp"] = lambda: make_pipeline(
            StandardScaler(with_mean=True),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=seed),
        )
    return zoo


def _fit_score(clf_factory, x, y, seed, test_size):
    """Split, fit, and return (y_test, held-out scores)."""
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=test_size, random_state=seed, stratify=y)
    clf = clf_factory()
    clf.fit(x_tr, y_tr)
    return y_te, clf.predict_proba(x_te)[:, 1]


def permutation_null(y_test, scores, n_perm=1000, seed=0):
    """Null distribution of the held-out TV lower bound, by permuting the TEST labels only.

    Why test-label permutation and not a refit. max_threshold(TPR - FPR) is a maximum over thresholds, so it is
    positively biased at finite sample size: a raw value of 0.04 means nothing until the null is known. Refitting
    the model on permuted labels estimates that null but costs a full fit per permutation, which in practice caps
    the permutation count at single digits -- and a 95th percentile taken from five draws is so noisy that it
    manufactures false positives in the control arm. Under the null the test labels are exchangeable given the
    fitted score function, so permuting them is a valid null for the held-out statistic and costs one ROC curve per
    draw. That buys 1000 permutations, a p-value with resolution 1e-3, and a stable floor.
    """
    rng = np.random.default_rng(seed + 991)
    y_test = np.asarray(y_test)
    null = np.array([tv_from_scores(rng.permutation(y_test), scores) for _ in range(n_perm)])
    return null


def run_adversary(detectors, labels, seed=0, test_size=0.3, n_boot=400, fast=False, models=None,
                  n_perm=1000, alpha=0.01):
    """Fit the model zoo on a held-out split and report AUC and the TV lower bound for each.

    `detectors` is the adversary-visible transcript only. Returns a dict keyed by model name, plus "best" (the model
    family achieving the largest TV lower bound) and the model-free coarse test.

    LEAK VERDICT. A model is credited with a leak only when BOTH conditions hold:
      (i)  its test-label permutation p-value is below `alpha`, and
      (ii) the lower end of its bootstrap CI clears the 95th percentile of that permutation null.
    Requiring both is deliberate. (i) alone rejects on effects too small to matter; (ii) alone is a point estimate
    against a point estimate. Under the null this rule fires at well below alpha, which is the right asymmetry for
    an experiment whose headline claim in the control and mitigation arms is a NEGATIVE result.
    """
    x = flatten_transcript(detectors)
    y = np.asarray(labels).astype(int)

    zoo = _model_zoo(seed, fast=fast)
    if models is not None:
        zoo = {k: v for k, v in zoo.items() if k in models}

    def _verdict(entry, y_te, scores):
        null = permutation_null(y_te, scores, n_perm=n_perm, seed=seed)
        entry["tv_null_floor_95"] = float(np.quantile(null, 0.95))
        entry["tv_null_median"] = float(np.median(null))
        entry["tv_perm_p"] = float((1 + (null >= entry["tv_lower"]).sum()) / (1 + n_perm))
        entry["clears_null_floor"] = bool(
            entry["tv_perm_p"] < alpha and entry["tv_lower_ci95"][0] > entry["tv_null_floor_95"])
        return entry

    out = {}
    for name, factory in zoo.items():
        y_te, scores = _fit_score(factory, x, y, seed, test_size)
        entry = {
            "auc": float(roc_auc_score(y_te, scores)),
            "auc_ci95": bootstrap_ci(y_te, scores, lambda a, b: float(roc_auc_score(a, b)), n_boot, seed),
            "tv_lower": tv_from_scores(y_te, scores),
            "tv_lower_ci95": bootstrap_ci(y_te, scores, tv_from_scores, n_boot, seed),
            "n_test": int(len(y_te)),
        }
        out[name] = _verdict(entry, y_te, scores)

    # defect density as an interpretable single-statistic attacker. It is unfitted, so it needs no held-out split
    # and no overfitting caveat -- it is evaluated on the full sample.
    s_te = defect_count(detectors)
    dd = {
        "auc": float(roc_auc_score(y, s_te)),
        "auc_ci95": bootstrap_ci(y, s_te, lambda a, b: float(roc_auc_score(a, b)), n_boot, seed),
        "tv_lower": tv_from_scores(y, s_te),
        "tv_lower_ci95": bootstrap_ci(y, s_te, tv_from_scores, n_boot, seed),
        "n_test": int(len(y)),
    }
    out["defect_density"] = _verdict(dd, y, s_te)

    out["coarse_test"] = coarse_tv_test(detectors, labels, seed=seed)

    # "best" is chosen by the largest observed effect, so its p-value is a maximum over families and needs a
    # multiplicity correction. Bonferroni over the families actually tried is crude but never anti-conservative,
    # which is the direction that matters when the control and mitigation arms are reporting nulls.
    families = [k for k in out if k != "coarse_test"]
    best = max(families, key=lambda k: out[k]["tv_lower"])
    keep = ("auc", "auc_ci95", "tv_lower", "tv_lower_ci95", "n_test",
            "tv_null_floor_95", "tv_null_median", "tv_perm_p")
    alpha_corrected = alpha / len(families)
    out["best"] = {
        "model": best,
        "n_families": len(families),
        "alpha_corrected": alpha_corrected,
        **{k: out[best][k] for k in keep if k in out[best]},
    }
    out["best"]["clears_null_floor"] = bool(
        out[best]["tv_perm_p"] < alpha_corrected
        and out[best]["tv_lower_ci95"][0] > out[best]["tv_null_floor_95"])
    return out


def minimum_detectable_tv(n_test, power=0.80, alpha=0.05):
    """Rough two-sided normal-approximation floor: the smallest TV lower bound this many held-out shots can resolve.

    Used to state what a null result excludes. n_test is the held-out sample size (both classes combined).
    """
    from scipy.stats import norm

    n_per_class = n_test / 2.0
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return float(z * np.sqrt(2.0 / n_per_class) / 2.0)
