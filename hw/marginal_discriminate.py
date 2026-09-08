#!/usr/bin/env python3
"""Which of the three candidate mechanisms produces the marginal excess? Existing data only.

`marginal_mechanism.py` established the negative result: per-qubit rate spread cannot make either
marginal nonzero, so the measured excess on check A witnesses a failure of pair factorization. Three
candidates remain, and they are separated here without spending any processor time.

  M1  cross-pair correlated noise
  M2  ancilla readout crosstalk
  M3  unequal branch weights -- the preparation does not give the equal two-branch structure

TEST 1 (model-free, decisive between {M1,M2} and M3). Under exact pair factorization the state is a
mixture of TWO product branches, so the joint law, written as an 8x8 matrix over
(A-history) x (B-history), has RANK AT MOST 2 -- for either label, whatever the branch weights are.
M3 changes the weights and so leaves the rank at 2. M1 and M2 correlate the pairs and must raise it.
The third singular value is compared against a parametric-bootstrap noise floor drawn from the
best rank-2 fit at the same shot count, so sampling noise cannot masquerade as extra rank.

TEST 2 (direction test, confirms M3 if test 1 says rank 2). Writing p, p' for the weights of the
first branch under each label, the marginal differences are

    A-marginal difference = (p + p' - 1) (f_0 - f_1),
    B-marginal difference = (p - p')     (g_0 - g_1),

so an excess on A alone with B silent requires p ~ p' ~ 1/2 + eps. The A-marginal difference must
then be PARALLEL to the model's pair-level vector f_0 - f_1, with one scalar per exposure. Cross-pair
noise has no reason to align with that direction.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from briefs_path import brief  # noqa: E402

from codes import code_412_light                            # noqa: E402
from heterogeneous_damping import law_zchecks_heterogeneous  # noqa: E402
from joint_vs_marginal import load_shots                     # noqa: E402

ROUNDS = 3
DIM = 2 ** ROUNDS
RNG = np.random.default_rng(20260907)


def joint_matrix(det: np.ndarray) -> np.ndarray:
    """Empirical joint law as an 8x8 matrix over (A history) x (B history)."""
    w = 1 << np.arange(ROUNDS)
    a = (det[:, :, 0].astype(np.int64) * w).sum(axis=1)
    b = (det[:, :, 1].astype(np.int64) * w).sum(axis=1)
    m = np.zeros((DIM, DIM))
    np.add.at(m, (a, b), 1.0)
    return m / det.shape[0]


def rank2_fit(m: np.ndarray) -> np.ndarray:
    u, s, vt = np.linalg.svd(m)
    return (u[:, :2] * s[:2]) @ vt[:2]


def sigma3_null(m2: np.ndarray, n: int, trials: int = 200) -> tuple[float, float]:
    """Bootstrap floor on the third singular value if the truth were exactly rank 2."""
    p = np.clip(m2.ravel(), 0, None)
    p = p / p.sum()
    out = []
    for _ in range(trials):
        draw = RNG.multinomial(n, p).reshape(m2.shape) / n
        out.append(np.linalg.svd(draw, compute_uv=False)[2])
    return float(np.mean(out)), float(np.quantile(out, 0.99))


def model_pair_difference(gammas, rounds=ROUNDS) -> np.ndarray:
    """The model's pair-level vector f_0 - f_1: A-check history law from pair state 00 minus 11.

    Obtained from the full four-qubit law by taking label 0, whose two branches are exactly the two
    pair states, and reading off the A-marginal conditioned on each branch. Equivalent and simpler:
    run the exact law on the two-qubit sub-problem by giving the other pair zero damping and
    projecting, but the cleanest route with the existing machinery is to use the identity that for
    label 0 the joint is w f_0 (x) g_0 + (1-w) f_1 (x) g_1, so the two rank-one factors of the
    rank-2 joint matrix ARE f_0 and f_1 up to scale.
    """
    law = law_zchecks_heterogeneous(code_412_light(), 0, gammas, rounds)
    m = np.zeros((DIM, DIM))
    for rec, w in law.items():
        a = sum(int(rec[2 * t + 0]) << t for t in range(rounds))
        b = sum(int(rec[2 * t + 1]) << t for t in range(rounds))
        m[a, b] += w
    u, s, vt = np.linalg.svd(m)
    # The two branches are the two rank-one components; their A-side factors are u[:,0], u[:,1].
    # f_0 - f_1 is recovered as the difference of the two normalised branch A-laws.
    f = []
    for i in (0, 1):
        col = u[:, i] * s[i]
        col = col * np.sign(col.sum() if abs(col.sum()) > 1e-12 else 1.0)
        f.append(col / col.sum())
    return f[0] - f[1]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-15 and nb > 1e-15 else float("nan")


def main() -> None:
    data = load_shots("e5c-20260823")
    t1s = (234.0, 250.0, 241.0, 246.0)

    print("TEST 1 -- rank of the empirical joint 8x8 law. Exact pair factorization forces rank <= 2.")
    print(f"{'tau':>5}{'label':>7}{'n':>8}{'sig1':>9}{'sig2':>9}{'sig3':>9}"
          f"{'null sig3':>11}{'null 99%':>10}   verdict")
    print("-" * 84)
    rows = []
    for tau, bits in data.items():
        for lab in (0, 1):
            det = np.concatenate(list(bits[lab].values()))
            n = det.shape[0]
            m = joint_matrix(det)
            s = np.linalg.svd(m, compute_uv=False)
            mean3, q99 = sigma3_null(rank2_fit(m), n)
            over = s[2] > q99
            rows.append({"tau_us": tau, "label": lab, "n": int(n),
                         "sigma": s[:4].tolist(), "null_mean_sigma3": mean3,
                         "null_q99_sigma3": q99, "exceeds_null": bool(over)})
            print(f"{tau:>5}{lab:>7}{n:>8}{s[0]:>9.5f}{s[1]:>9.5f}{s[2]:>9.5f}"
                  f"{mean3:>11.5f}{q99:>10.5f}   {'RANK > 2' if over else 'rank 2 ok'}")

    n_over = sum(r["exceeds_null"] for r in rows)
    print(f"\n  {n_over} of {len(rows)} label/exposure cells exceed the rank-2 null at 99%.")
    if n_over == 0:
        print("  => the joint law is consistent with EXACTLY TWO product branches.")
        print("     M1 (cross-pair noise) and M2 (readout crosstalk) are disfavoured;")
        print("     M3 (unequal branch weights) survives.")
    else:
        print("  => extra rank is present: the pairs are genuinely correlated, favouring M1/M2.")

    print("\nTEST 2 -- is the A-marginal difference parallel to the model's f_0 - f_1?")
    print(f"{'tau':>5}{'cosine':>10}{'implied 2*eps':>15}{'|A diff|':>11}{'|B diff|':>11}")
    print("-" * 54)
    t2 = []
    for tau, bits in data.items():
        d0 = np.concatenate(list(bits[0].values()))
        d1 = np.concatenate(list(bits[1].values()))
        w = 1 << np.arange(ROUNDS)
        def marg(det, c):
            idx = (det[:, :, c].astype(np.int64) * w).sum(axis=1)
            return np.bincount(idx, minlength=DIM)[:DIM] / det.shape[0]
        dA = marg(d0, 0) - marg(d1, 0)
        dB = marg(d0, 1) - marg(d1, 1)
        gam = [1.0 - math.exp(-tau / t) for t in t1s]
        ref = model_pair_difference(gam)
        cos = cosine(dA, ref)
        scale = float(dA @ ref / (ref @ ref)) if ref @ ref > 1e-18 else float("nan")
        t2.append({"tau_us": tau, "cosine": cos, "implied_2eps": scale,
                   "normA": float(np.abs(dA).sum() / 2), "normB": float(np.abs(dB).sum() / 2)})
        print(f"{tau:>5}{cos:>10.4f}{scale:>15.5f}"
              f"{np.abs(dA).sum()/2:>11.5f}{np.abs(dB).sum()/2:>11.5f}")

    cs = [r["cosine"] for r in t2]
    eps = [r["implied_2eps"] for r in t2]
    print(f"\n  cosine range {min(cs):+.4f} to {max(cs):+.4f}")
    print(f"  implied 2*eps range {min(eps):+.5f} to {max(eps):+.5f}"
          f"   (spread {max(eps)-min(eps):.5f})")
    print("  M3 predicts a HIGH cosine and a 2*eps that is roughly constant across exposures,")
    print("  because the branch-weight bias is a property of the preparation, not of the exposure.")

    out = {"test1_rank": rows, "test2_direction": t2}
    path = brief("marginal_discriminate_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
