# Pre-registered analysis plan — the echo run (e7)

**Frozen 2026-09-07, before any circuit was submitted.** Nothing below may change once the job is
sent. Any forced change is recorded as a dated amendment; the original text stays.

---

## 0. What is already known, disclosed before freezing

- The un-echoed joint separation is measured: `0.093` at `tau = 18 us` (`e5c`) and `0.289` /
  `0.294` at `tau = 60 us` (`e6`). The device runs at roughly half the damping-only law.
- The exact three-round law at today's calibration predicts, for the plain and echoed circuits,
  `0.0863 -> 0.00002` at `tau = 8 us` and `0.1955 -> 0.00013` at `tau = 18 us`.
- The finite-instance certificate (`finite_instance_certificate.py`, our own computation, not
  checked by anyone else) gives, for this exact circuit with the echo,
  `kappa_Z <= 0.0354` at `tau = 8 us` and `<= 0.5917` at `tau = 18 us` under the conservative
  setting, and `0.0076` / `0.0776` under the tight one. **Without the echo it gives nothing at any
  exposure**: `r = Bq` runs from 1.5 to 45, so the series does not converge.

So the direction of the expected effect is known, and the bound being tested was computed before
the run. What is not known is what the hardware does.

## 1. What this run is for

Two questions, in order of importance.

**(a) Is the record's dependence on the logical label controlled by the *non-Pauli* part of the
relaxation, rather than by the relaxation itself?** The echo splits each exposure and flips the data
qubits in the middle and at the end. Total idle, total relaxation and circuit duration are
unchanged; the two `X` layers compose to the identity so the recorded checks see the same Pauli
frame. What changes is the distance from the idle channel to a Pauli channel: for damping of
strength `a` on each half the composite acts on the Bloch vector as
`(x,y,z) -> ((1-a)x, (1-a)y, (1-a)^2 z - a^2)`, whose distance to the Pauli channel with the same
contractions is exactly `a^2`, against `gamma = 1 - (1-a)^2` for the same exposure left alone.

**(b) Is the measurement consistent with the certificate in a regime where the certificate says
something?** `tau = 8 us` is the exposure at which the computed bound and our measurement
resolution meet.

## 2. Design, frozen

Tag `e7-20260907`. Backend `ibm_cleveland`, pinned to the same seven qubits as `e5c` and `e6`,
`[58,71,70,69,78,89,90]`. Same code, same `build_zmemory_circuit`, `burn_in = 2`, `rounds = 3`,
`idle_where = "pre_check"`, label gate `Xbar = X_0X_2`.

| cell | idle | tau (us) | labels | shots each |
|---|---|---|---|---|
| `pl` | plain | 8, 18 | 0, 1 | 200000 |
| `ec` | echoed | 8, 18 | 0, 1 | 200000 |
| `nulle` | echoed | 18 | one class, both labels | 20000 |

Eight signal cells and two null cells, 1.64M shots. The echoed and plain arms are submitted in one
session, interleaved under a schedule fixed before submission, with the labels balanced across the
run. The two arms have identical total delay, verified per cell rather than assumed.

Estimated cost `~110 s` nominal; with the project's documented 40-56% overrun, `~170 s`. The meter
read `1299 s` remaining before this run. **If the pre-submission estimate exceeds 400 s the design
is cut to `tau = 8 us` only.**

## 3. Estimator

Identical to `EXP_ANALYSIS_PLAN.md` and `CONTROL_ANALYSIS_PLAN.md`, imported rather than
reimplemented: plug-in TV on explicit alphabets (64 outcomes joint, 8 per check), bias bound
`(1/2)sqrt(2k/n)`, McDiarmid deviation `sqrt(ln(2/delta)/n)`, lower bound
`max(0, TV - bias - dev)`, upper bound `min(1, TV + dev)`. No post-selection, no discarded shots.

## 4. Multiplicity

2 exposures x 2 arms x (joint, A, B) x 2 endpoints = 24, plus the null cell's 3 x 2 = 6.
**`M = 30`, `delta = 1.667e-3`.** At `n = 2x10^5` and 64 outcomes this gives `bias = 0.01265`,
`dev = 0.00595`, so a true zero yields an upper bound near `0.019`.

## 5. Decision rule, frozen

**Primary, the certificate test.** At `tau = 8 us`: `UCB(TV_AB | echoed) < 0.0354`, the conservative
certificate value. Passing this is a measurement consistent with the bound in a regime where the
bound is not vacuous. Failing it means either the bound or one of its hypotheses fails, and that is
reported as such and not explained away.

**Secondary, the mechanism test.** At both exposures:
`UCB(TV_AB | echoed) < LCB(TV_AB | plain)`. This says the echo suppressed the record's label
dependence at fixed exposure and fixed relaxation.

**Reported either way, not a criterion:** the suppression ratio
`TV_AB(plain) / TV_AB(echoed)` with its interval, and the same three statistics for each single
check.

**Session validity.** The null cell prepares one logical class and reports it under both labels; if
any of its statistics has `LCB > 0`, the session is drift-contaminated and no conclusion is drawn,
whatever the signal cells show.

**We commit in advance to reporting the outcome whichever way it falls**, including the case where
the echoed arm shows no suppression, which would contradict the mechanism the theorem rests on.

## 5a. Addendum, 2026-09-07, before submission

Recorded here rather than silently assumed. The certificate bounds `kappa_Z`, which the theorem
states for the two computational-basis *codewords*, while the states this experiment prepares are
the mixtures of Eq.~(prepared), which are not code states: they satisfy both `Z` checks but have
`Tr(S_X varrho) = 0`, so half their weight lies outside the code space. Applying a codeword bound to
them therefore needs a reason.

The reason is that the recorded observables are `Z`-type and the record law cannot see the
difference. Evaluating the exact three-round law on the coherent codewords and on the mixtures at
the calibrated relaxation gives, at `tau = 8` and `18 us`, joint separations `0.086291` and
`0.195519` for both, agreeing to `0.00e+00`. The coherence that distinguishes a codeword from the
corresponding mixture is invisible to a computational-basis parity record, so the bound applies to
what is actually run. This changes no part of the design or the decision rule.

## 6. What this cannot establish

The echo algebra is exact for an idle with no intervening record. This circuit has mid-circuit
measurements, and a small defect of a terminal data channel does not imply a small defect of the
full quantum instrument. The certificate of §0 is our own computation over this circuit's fault
structure; it has not been independently checked, and it assumes the theorem as stated. A pass is
therefore consistency with a computed bound, not a proof of the theorem, and not a demonstration of
fault-tolerant transcript privacy.
