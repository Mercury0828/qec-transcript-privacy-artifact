# Pre-registered analysis plan — joint-versus-marginal transcript distinguishability, [[4,1,2]] memory

**Frozen 2026-09-07, before the analysis was run.** Gated stage: if the criteria in §7 are not met,
the result is not to be softened and resubmitted (constitution §9). Zero quantum-processor seconds.

## 0. Disclosure of what was already seen

Honesty about the pre-registration boundary. An exploratory re-analysis by the external audit had
already reported, for the **τ = 18 μs, 3-round** setting only: joint TV ≈ 0.170, `A`-marginal
≈ 0.020, `B`-marginal ≈ 0.0025. Those three numbers were known before this plan was written. The
plan below fixes the estimator, the confidence construction, the acquisition-block test, the
heterogeneous-rate model and the pass/fail criteria **across all five exposures and both
acquisitions**, none of which had been computed. No exposure may be dropped for disagreeing with a
prediction — that is the specific defect being corrected (`hardware.tex` selected three exposures
because measured recovery exceeded 80% of the predicted curve).

## 1. The system

The `[[4,1,2]]` code, Z-basis memory, recording **only** the two disjoint weight-2 Z checks
`A = Z₀Z₂` and `B = Z₁Z₃` (the weight-4 X check is measured during burn-in and not recorded;
see `sim/hw/qiskit_circuits.py:build_zmemory_circuit`). Codewords

    |0_L⟩ = (|0000⟩ + |1111⟩)/√2 ,     |1_L⟩ = (|1010⟩ + |0101⟩)/√2 .

Both are +1 eigenstates of `Z₀Z₂`, `Z₁Z₃` and `XXXX`. In the pair variables
`A = (q₀,q₂)`, `B = (q₁,q₃)`:

| state | branch 1 | branch 2 |
|---|---|---|
| `|0_L⟩` | A=00, B=00 | A=11, B=11 |
| `|1_L⟩` | A=11, B=00 | A=00, B=11 |

Data: `sim/hw/hw_data/e5c-20260823_code412_tau{3,8,18,35,60}_b{0,1}_p{0,1}.npz`,
`detectors` of shape `(shots, 3 rounds, 2 checks)`. Second acquisition `e5b-20260822_*` for
replication. Blocks `p0`/`p1` are separate submissions of the same setting and give the
acquisition-block split.

## 2. The two structural facts under test

Let `E^A_u`, `E^B_v` be the per-pair transcript effects and write
`f_x(u) = ⟨x|E^A_u|x⟩`, `g_x(v) = ⟨x|E^B_v|x⟩` for `x ∈ {00,11}`, with coherences
`c(u) = ⟨11|E^A_u|00⟩`, `e(v) = ⟨11|E^B_v|00⟩`. Carrying the branch coherences through,

    P₀ − P₁ = ½[(f₀−f₁)⊗(g₀−g₁) + (c−c̄)⊗(e−ē)] .          (★)

**Fact 1 — marginal blindness is exact, and unconditionally so.** Summing (★) over `v`,
POVM completeness gives `Σ_v g₀ = Σ_v g₁ = 1` and `Σ_v e = ⟨11|I|00⟩ = 0`, so **both marginals of
`P₀ − P₁` vanish identically**. This needs only (i) the equal-weight two-branch structure above and
(ii) that the noise and readout factorize over the pairs `{0,2}` and `{1,3}`. It does **not**
require damping, homogeneity, or reality. Verified by this session on 20 000 random per-pair laws
(`independent_checks.py` companion run): marginal TV = 0 to machine precision.

**Fact 2 — the product law needs reality.** If the per-pair effects are real in the computational
basis — true for amplitude damping, Z-check projectors and a classical readout kernel, all of which
are real — then `c = c̄` and the second term of (★) drops, giving

    TV_joint = TV_A-pair · TV_B-pair .

A coherent `Z` rotation makes `c` complex and reinstates the second term. **This qualification was
not in the external analysis and must not be dropped.** Fact 1 is the load-bearing claim; Fact 2 is
a model prediction.

**Therefore a measured nonzero marginal TV is a quantitative witness of the failure of pair
factorization** — cross-pair correlated noise, ancilla readout crosstalk, or a preparation that does
not produce the equal two-branch structure. That is the physical content, and it is why the marginal
is worth measuring rather than merely asserting.

## 3. Estimators (frozen)

For each exposure τ and each acquisition, with `n` shots per label:

- **Joint**: empirical distributions on the 64-outcome alphabet (3 rounds × 2 checks);
  `TV̂_joint = ½Σ|p̂−q̂|`.
- **Marginals**: the 8-outcome alphabets obtained by discarding the other check's three bits;
  `TV̂_A`, `TV̂_B`.
- **Prespecified coarse statistic** (fixed here, not chosen after seeing the data): the 4 categories
  *(did `A` ever fire, did `B` ever fire)*. `TV̂_fired` on those 4 outcomes, and its two marginals.
  In the ideal model this statistic attains the full TV; on hardware it is a directly measurable
  lower bound with no alphabet-size penalty.

No classifier is used anywhere. All estimates are direct plug-in.

## 4. Confidence construction (frozen)

`TV̂` is biased **upward**, so each bound is taken in its conservative direction:

- **Lower** bound on the joint: `TV_joint ≥ TV̂_joint − bias(k,n) − t(δ)`.
- **Upper** bound on a marginal: `TV_marginal ≤ TV̂ + t(δ)` — the upward bias helps here, so no bias
  term is subtracted.

with, for alphabet size `k` and `n` shots per label,

    bias(k,n) = ½·√(2k/n)        (Cauchy–Schwarz on ½Σ E|(p̂−p)−(q̂−q)| ≤ ½Σ√((p+q)/n))
    t(δ)      = √(ln(2/δ)/n)     (McDiarmid; TV̂ has bounded difference 1/n in each of 2n samples)

**Simultaneous coverage.** `δ = 0.05 / M` with `M` the total number of interval statements made,
counted and reported by the script rather than assumed. This is a Bonferroni correction over every
comparison at every exposure in both acquisitions.

These hold **under the within-class IID sampling model**. That model is not proved; §5 tests it.

## 5. Acquisition-block check (frozen)

For every setting with two blocks, compute `TV̂` between the **same label** in `p0` and `p1`. Under
IID sampling this should sit at the finite-sample floor. Report it beside every result. A block
discrepancy comparable to the signal invalidates the interval statements for that setting, and that
setting is then reported as failing the check — not dropped.

## 6. Heterogeneous-rate model (frozen)

Per-qubit `γ_i = 1 − exp(−t_exposure/T1_i)` from the **contemporaneous** calibration in
`sim/hw/ccqc_preflight.json` for the pinned line, plus the recorded readout kernel `p_ro_01`,
`p_ro_10` per ancilla. Predict `f_x`, `g_x` by exact enumeration over the 3-round record for each
pair independently, then form the joint by (★) with `c = c̄`. Compare predicted against measured at
**every** exposure. Report the residual across all five; do not fit and do not select.

## 7. Pass / fail criteria (frozen — decided before running)

The stage **passes** iff all four hold:

1. **Separation.** At a majority of exposures (≥3 of 5), the joint lower bound strictly exceeds both
   marginal upper bounds, with simultaneous 95% coverage.
2. **Replication.** The same ordering (joint > both marginals, by non-overlapping bounds) holds in
   the independent `e5b-20260822` acquisition at its common exposures.
3. **Block stability.** At every exposure entering criterion 1, the same-label block-to-block `TV̂`
   is below the joint–marginal gap.
4. **Model direction.** The heterogeneous-rate model reproduces the *sign and rough magnitude* of
   the marginal excess over zero without per-exposure fitting — i.e. we can say what the nonzero
   marginal is, not merely that it is nonzero.

**If criterion 1 or 2 fails, the stage fails and the experimental claim is dropped, not softened.**
If only 4 fails, the separation may still be reported, but the physical attribution of the marginal
excess must be stated as unresolved and no mechanism may be named.

## 8. What this stage does not do

It does not certify the device against the theorem's `q ≤ 10⁻³` requirement — the measured lines
miss that by 10.8×–21.2×. It does not measure a distance law. It does not use, or rehabilitate, the
`0.85 ± 0.03` exponent. No quantum-processor time is consumed; any future run requires reading the
IBM account meter for the 1800 s rolling 28-day allocation first.
