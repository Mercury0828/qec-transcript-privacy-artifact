# Syndrome blindness and its breakdown in a dissipative stabilizer measurement --- code and data

Everything needed to reproduce the numbers in the manuscript. Code and data only; the manuscript lives elsewhere.

## What is here

    hw/            circuit construction, submission, analysis, offline validation and audit
    hw/hw_data/    raw per-shot detector records from ibm_cleveland (one .npz per circuit), plus one
                   metadata file per session: job ids, the pinned physical qubit line, per-qubit
                   calibration taken at submission and again after the job, transpiled depths, the
                   inter-shot delay, and the realised acquisition order
    briefs/pra/    the analysis plan frozen before each acquisition was submitted, and the analysis
                   outputs every figure and table in the manuscript is generated from
    *.py           the simulation and figure code

## The three hardware acquisitions

    e5b / e5c / e5d   the exposure sweep. Joint and single-check distinguishability of the two logical
                      labels, at five programmed idle exposures.
    e6                the support-swap control. Two representatives of the same logical gate send the
                      reference preparation to the same state and touch different recorded pairs; the
                      question is whether the single-check excess follows the gate's support.
    e7                the echo run. Both arms carry identical total idle, identical relaxation and
                      identical circuit duration, and differ only in whether each exposure is echoed.

Each was rehearsed offline before any processor time was spent, and each was governed by a plan
written down and frozen before submission:

    briefs/pra/EXP_ANALYSIS_PLAN.md        the sweep      -> hw/joint_vs_marginal.py
    briefs/pra/CONTROL_ANALYSIS_PLAN.md    the control    -> hw/analyze_e6.py
    briefs/pra/ECHO_ANALYSIS_PLAN.md       the echo       -> hw/analyze_e7.py

The estimator, the confidence construction, the acquisition-block test and the decision rule are
fixed in the plan, and the analysis script applies them and nothing else. The estimator is imported
by the later two scripts rather than reimplemented, so all three acquisitions are read the same way.

## Reproducing the checks

    cd hw
    python audit_si_constants.py       # re-derives every number quoted in the manuscript (170 checks)
    python validate_e5_offline.py      # rehearses the exposure sweep end to end, no QPU needed
    python validate_e6_offline.py      # the same for the support-swap control
    python validate_e7_offline.py      # the same for the echo run
    python coset_distances.py          # d_X, d_Y, d_Z by exact enumeration
    python damping_order.py            # exact transcript laws under amplitude damping, and the order in gamma
    python null_upper_bound.py         # one-sided UPPER confidence bounds on the null controls
    python heterogeneous_damping.py    # the per-qubit damping law, and why a median-gamma law misreads a T1 spread
    python marginal_mechanism.py       # can a per-qubit rate spread produce the single-check excess? no
    python prep_static_test.py         # can a static local preparation difference produce it? no
    python oaqec_check.py              # operator-algebra correctability of the logical Z-algebra
    python local_validate.py           # the full local validation suite

`audit_si_constants.py` fails loudly if any number in the manuscript is not reproduced by the code that is
supposed to produce it.

## Regenerating the figures and tables

    cd hw
    python make_pra_figures.py         # the null and its measurement, the mechanism, the certificate
    python make_pra_mainfig.py         # the two-column main figure: support swap and echo
    python make_pra_systemfig.py       # the system figure
    python make_pra_tables.py          # the results table and the control table
    python make_echo_table.py          # the echo table

Every one of these reads a JSON written by the analysis and never a number retyped into the plotting
code, so a figure or a table cannot drift away from the result it reports.

## Hardware runs

Raw records are included, so no analysis here requires quantum-processor access. To re-run the hardware you
need your own IBM Quantum credentials and allocation; the submission scripts read them from your own
environment. **No credential is included here and none should ever be added.** Account resource names are
redacted from the session records.

`submit_e5b.py` will refuse to submit unless `validate_e5_offline.json` is present, passing, and newer than
the circuit builder, the estimator and the simulator it validated. That gate exists because an earlier
exposure sweep passed circuit-level validation, ran, and measured nothing: its exposure knob was inserted
after the ancilla measurement, so no recorded check ever saw it. `qpu_usage.json` records the charge for
every job run for this work, including that one.

## Acquisition order

It matters for transcript measurements and is recorded per session. Sessions tagged `e1int-*`, `e5b-*`,
`e5c-*`, `e5d-*`, `e6-*` and `e7-*` used randomised, label-balanced interleaving under a recorded seed;
the earlier `e1full-*` / `e1rep-*` sessions used grouped order, and the manuscript reports both, because
the difference is itself a result.

## Licence

Code: MIT. Data: CC BY 4.0.
