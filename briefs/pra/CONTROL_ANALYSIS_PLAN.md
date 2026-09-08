# Pre-registered analysis plan — the label-gate-support control (e6)

**Frozen 2026-09-07, before any circuit was submitted.** Nothing below may be changed once the job
is sent. If the run forces a change, the change is recorded as an amendment with its date and
reason, and the original text stays.

---

## 0. What is already known, disclosed before freezing

This is not a blind analysis and pretending otherwise would be dishonest. At the time of freezing we
already know, from the `e5c-20260823` acquisition:

- With the label gate `Xbar = X_0 X_2`, the `A = Z_0 Z_2` marginal separates the two labels by
  `TV_A = 0.0627` at `tau = 60 us` and `0.0384` at `tau = 35 us`, with lower bounds `0.0475` and
  `0.0259` under the multiplicity correction used there.
- The `B = Z_1 Z_3` marginal is consistent with zero at every exposure.
- The joint record separates them by up to `0.29`.
- A linear program over all static local input differences bounds what one could contribute at
  `tau = 60 us` by `0.040`, below the measured lower bound `0.0475`
  (`sim/hw/prep_static_test.py`). That bound depends on the recording model and holds for
  recorded-pair `T1` up to `371 us` against calibrated `234` and `241 us`.

So the direction of the existing effect is known. What is **not** known, and what this run decides,
is whether the excess is attached to the *label gate's support* or to the *A-pair hardware*.

## 1. The question, and why this design answers it

`Xbar * S_X = X_1 X_3`, so the logical-`X` coset contains a representative supported on the `B` pair
alone. Both representatives are transversal single-qubit `X` on the pinned line, so the two circuits
have identical gate counts, identical depth, and need no rerouting.

On the ideal preparation the two are indistinguishable:
`X_0X_2 varrho_0 X_0X_2 = X_1X_3 varrho_0 X_1X_3` exactly. On a state that has already suffered
local noise they are not. Under independent damping of rate `eta` before the gate,

| gate | `delta_A^prep` | `delta_B^prep` |
|---|---|---|
| `X_0 X_2` | `eta` | `0` |
| `X_1 X_3` | `0` | `eta` |

exactly and symmetrically. Therefore:

- **the excess follows the gate** (appears on `B` under `X_1X_3`) ⟹ it is created by the gate acting
  on an imperfectly prepared state, i.e. a preparation-stage effect;
- **the excess stays on `A`** ⟹ it is attached to the `A`-pair hardware and is not explained by the
  label gate's support.

This inference uses no noise model, no calibrated `T1`, and no fitted constant. That is the point:
the linear-programme argument already in hand is model-dependent, and this is not.

## 2. Design, frozen

Tag `e6-20260907`. Backend `ibm_cleveland`, the same pinned seven-qubit line as `e5c-20260823`,
same `code_412_light` arm, same `build_zmemory_circuit`, `burn_in = 2`, `rounds = 3`,
`idle_where = "pre_check"`.

| cell | gate | label | tau (us) | shots |
|---|---|---|---|---|
| `gA` | `X_0 X_2` | 0, 1 | 35, 60 | 100000 each |
| `gB` | `X_1 X_3` | 0, 1 | 35, 60 | 100000 each |
| `null` | — | 0, 0 | 60 | 20000 each |

Eight signal cells and two null cells; 840000 shots. The `gA` cells are a *matched re-acquisition*,
not a reuse of `e5c`: calibration drifts between sessions and the comparison is only meaningful
within one session.

The `null` cell acquires the **same** logical class twice under two different labels. Any total
variation found there is drift or acquisition artifact and bounds how much of the signal cells'
separation could be the same thing.

Submission order is interleaved with seed `20260907` so that no cell occupies a contiguous block of
machine time, and the two labels of each cell are balanced across the first and second halves.

Estimated cost `272 s` nominal; the account meter read `1580 s` remaining at freezing, over a window
ending `2026-09-08T00:10Z`. Budgeting the project's standing `40-56%` overrun gives `380-425 s`.
**If the pre-submission estimate exceeds `500 s`, the run is not sent and the design is cut to
`tau = 60 us` only.**

## 3. Estimator, identical to `EXP_ANALYSIS_PLAN.md`

Plug-in total variation on explicit alphabets, no classifier, no model:

- joint record: `2^(2*3) = 64` outcomes; each single check: `2^3 = 8` outcomes.
- `TV_hat = (1/2) sum |p_hat - q_hat|`.
- upward bias bound `(1/2) sqrt(2k/n)`; deviation `sqrt(ln(2/delta)/n)` (McDiarmid).
- lower bound `max(0, TV_hat - bias - dev)`, upper bound `min(1, TV_hat + dev)`.
- also reported: the coarse prespecified statistic (did `A` ever fire, did `B` ever fire), 4
  outcomes.

No post-selection. No shots discarded. Reported counts are the submitted counts.

## 4. Multiplicity, frozen

Interval statements: 2 gates × (joint, `A`, `B`) × 2 exposures × 2 endpoints = 24, plus the null
cell's (joint, `A`, `B`) × 2 endpoints = 6. **`M = 30`, `delta = 0.05/M = 1.667e-3`.** With
`n = 100000` this gives `dev = 0.0085` and, for the 8-outcome marginals, `bias = 0.0063`.

Resolution check, computed before freezing: against a true separation near `0.06` the lower bound
lands near `0.045`; against a true separation of zero the upper bound lands near `0.0085`. The two
hypotheses are separated by roughly five times the interval width.

## 5. Decision rule, frozen

Let `LCB` and `UCB` be the corrected bounds above, at `tau = 60 us`, which is the primary exposure.
`tau = 35 us` is secondary and must not overturn the primary; it is reported either way.

- **Preparation origin.** `LCB(TV_B | gB) > 0` **and** `UCB(TV_A | gB) < LCB(TV_A | gA)`.
  The excess moved with the gate.
- **Hardware origin.** `LCB(TV_A | gB) > 0` **and** `UCB(TV_B | gB) < LCB(TV_A | gA)`.
  The excess stayed on `A` although the gate moved.
- **Inconclusive.** Anything else, including both marginals separated under `gB`, both consistent
  with zero, or `gA` failing to reproduce its own `e5c` separation.

A `null` cell with `LCB > 0` on any statistic invalidates the session: the result is reported as
drift-contaminated and no origin is claimed, whatever the signal cells show.

**We commit in advance to reporting whichever of the three obtains.** The preparation-origin outcome
is a real possibility and it would narrow the paper's experimental claim; it is not a reason to
withhold or re-cut the analysis.

## 6. What this cannot decide

The control localizes the excess to the gate's support or away from it. It does not identify a
mechanism, and "hardware origin" is not by itself a demonstration that the recording is non-local:
it excludes the label gate's support as the explanation, which is the specific alternative the
existing data cannot rule out.
