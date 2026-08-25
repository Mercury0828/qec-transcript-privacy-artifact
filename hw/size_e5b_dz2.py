# -*- coding: utf-8 -*-
"""How many shots does the d_Z = 2 arm need, and is the exponent recoverable at that count?

WHY NOT SIMULATE THE CIRCUIT.  The [[4,1,2]] transcript law is available exactly: damping_order.transcript_law
returns the full {syndrome record -> probability} map for either logical class at any gamma.  Sampling from
that law is the same experiment a density-matrix simulator would run, minus the simulator -- and at the shot
counts this arm needs (hundreds of thousands at the shortest exposure) the simulator is hours where this is
seconds.  Device imperfection enters as an explicit symmetric flip q on every measured syndrome bit before the
detectors are formed, which is where readout and routing error actually act.  q is a nuisance parameter, so it
is swept rather than fitted: the arm is only worth submitting if it survives the pessimistic end of the sweep.

THE ADVERSARY HERE IS DELIBERATELY WEAK.  Sizing uses logistic regression alone, not the four-model zoo the
published analysis uses.  A weaker adversary gives a smaller lower bound, so a shot count that suffices here
suffices there.  The full zoo is too slow to run at 400k shots per class and would only make the answer
look better.

Run:  python size_e5b_dz2.py
"""
from __future__ import print_function

import argparse
import json
import math
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codes import code_412, repetition_code
from damping_order import transcript_law
from threeway_tv import tv_lower_bound_at_fixed_threshold
from validate_e5_offline import EXPOSURES_US, cached_calibration, gamma_of

HERE = os.path.dirname(os.path.abspath(__file__))


def sample_detectors(code, logical_bit, gamma, rounds, shots, q, rng):
    """Draw `shots` transcripts from the exact law, corrupt each syndrome bit at rate q, then difference."""
    law, pruned = transcript_law(code, logical_bit, gamma, rounds)
    keys = list(law)
    probs = np.array([law[k] for k in keys], float)
    probs /= probs.sum()
    table = np.array(keys, dtype=np.uint8)
    syn = table[rng.choice(len(keys), size=shots, p=probs)]
    if q > 0:
        syn = syn ^ (rng.random(syn.shape) < q).astype(np.uint8)
    n_anc = syn.shape[1] // rounds
    s = syn.reshape(shots, rounds, n_anc)
    det = s.copy()
    det[:, 1:, :] ^= s[:, :-1, :]                       # the hardware extractor's detector convention
    return det.reshape(shots, -1).astype(np.float64), pruned


def logistic_bound(x, y, seed=0):
    """The same three-way split and the same exact bound, with a single linear score function."""
    x_tr, x_rest, y_tr, y_rest = train_test_split(x, y, train_size=0.5, random_state=seed, stratify=y)
    x_va, x_te, y_va, y_te = train_test_split(x_rest, y_rest, train_size=0.5, random_state=seed + 1,
                                              stratify=y_rest)
    model = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(max_iter=2000))
    model.fit(x_tr, y_tr)
    s_va, s_te = model.predict_proba(x_va)[:, 1], model.predict_proba(x_te)[:, 1]
    grid = np.unique(np.round(s_va, 6))
    best_tau, best_j = 0.5, -np.inf
    pos_va, neg_va = s_va[y_va == 1], s_va[y_va == 0]
    for tau in grid:
        j = (pos_va >= tau).mean() - (neg_va >= tau).mean()
        if j > best_j:
            best_j, best_tau = j, tau
    return tv_lower_bound_at_fixed_threshold(y_te, s_te, best_tau)


def loglog_slope(gammas, values):
    keep = [(g, v) for g, v in zip(gammas, values) if v > 0]
    if len(keep) < 3:
        return None
    lg = np.log([g for g, _v in keep])
    lv = np.log([v for _g, v in keep])
    return float(np.polyfit(lg, lv, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default="0.0,0.03,0.05", help="background syndrome flip rates to sweep")
    ap.add_argument("--out", default=os.path.join(HERE, "e5b_dz2_sizing.json"))
    args = ap.parse_args()

    dev = cached_calibration()
    rng = np.random.default_rng(20260823)
    plans = {"flat_20k": {t: 20000 for t in EXPOSURES_US},
             "scaled": {0.0: 400000, 3.0: 100000, 8.0: 20000, 18.0: 5000}}
    cases = (("code412", code_412(), 2, 2), ("rep3", repetition_code(3), 1, 1))

    print("d_Z = 2 shot sizing, from the exact transcript law")
    print("logistic-only adversary (conservative); background enters as a symmetric syndrome flip q")
    out = []
    for q in [float(v) for v in args.q.split(",")]:
        print("")
        print("  q = {:.3f}   (detector density this alone produces: {:.3f})".format(q, 2 * q * (1 - q)))
        for plan_name, plan in plans.items():
            for name, code, rounds, d_z in cases:
                if name == "rep3" and plan_name == "scaled":
                    continue                            # the d_Z = 1 arm is flat by design
                gammas, lows, shots_used = [], [], []
                for tau in EXPOSURES_US:
                    g = gamma_of(tau, dev)
                    n = plan[tau] if name == "code412" else 20000
                    x0, _ = sample_detectors(code, 0, g, rounds, n, q, rng)
                    x1, _ = sample_detectors(code, 1, g, rounds, n, q, rng)
                    x = np.concatenate([x0, x1])
                    y = np.concatenate([np.zeros(n), np.ones(n)])
                    r = logistic_bound(x, y)
                    gammas.append(g)
                    lows.append(r["lower_95_one_sided"])
                    shots_used.append(n)
                slope = loglog_slope(gammas, lows)
                n_floor = sum(1 for v in lows if v <= 0)
                print("     {:8s} {:9s} d_Z={}  bounds {}   floor {}/4   slope {}"
                      .format(name, plan_name, d_z, " ".join("%.4f" % v for v in lows), n_floor,
                              "n/a" if slope is None else "%.2f" % slope))
                out.append({"q": q, "plan": plan_name, "arm": name, "d_Z": d_z, "gammas": gammas,
                            "tv_lower": lows, "shots": shots_used, "slope": slope, "at_floor": n_floor})

    print("")
    verdict = [r for r in out if r["arm"] == "code412" and r["plan"] == "scaled"]
    ok = [r for r in verdict if r["at_floor"] == 0 and r["slope"] is not None and 1.4 <= r["slope"] <= 2.6]
    if len(ok) == len(verdict) and verdict:
        print("VERDICT: the d_Z = 2 arm is worth submitting at the scaled shot counts, at every q tested.")
    elif ok:
        worst = [r["q"] for r in verdict if r not in ok]
        print("VERDICT: the d_Z = 2 arm holds up only for q <= {:.3f}. It fails at q = {}."
              .format(max(r["q"] for r in ok), ", ".join("%.3f" % v for v in worst)))
        print("         The measured background on this device was ~0.06-0.13 detector density, i.e. q ~ 0.03-0.07.")
    else:
        print("VERDICT: the d_Z = 2 arm does not recover its exponent at any tested background. Do not submit it.")

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("wrote {}".format(args.out))


if __name__ == "__main__":
    main()
