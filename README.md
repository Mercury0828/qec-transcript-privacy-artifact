# Execution-transcript privacy for fault-tolerant surface-code memories --- code and data

Everything needed to reproduce the numbers in the manuscript. Code and data only; the manuscript lives elsewhere.

## What is here

    hw/            circuit construction, submission, analysis, offline validation and audit
    hw/hw_data/    raw per-shot detector records from ibm_cleveland (one .npz per circuit), plus one
                   metadata file per session: job ids, physical qubit lines, per-qubit calibration taken
                   at submission and again after the job, transpiled depths, and the realised
                   acquisition order
    *.py           the simulation and figure code

## Reproducing the checks

    cd hw
    python audit_si_constants.py       # re-derives every number quoted in the manuscript (160 checks)
    python validate_e5_offline.py      # rehearses the hardware experiment end to end, no QPU needed
    python coset_distances.py          # d_X, d_Y, d_Z by exact enumeration
    python damping_order.py            # exact transcript laws under amplitude damping, and the order in gamma
    python null_upper_bound.py         # one-sided UPPER confidence bounds on the null controls
    python heterogeneous_damping.py    # the per-qubit damping law, and why a median-gamma law misreads a T1 spread
    python oaqec_check.py              # operator-algebra correctability of the logical Z-algebra
    python local_validate.py           # the full local validation suite

`audit_si_constants.py` fails loudly if any number in the manuscript is not reproduced by the code that is
supposed to produce it.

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
`e5c-*` and `e5d-*` used randomised, label-balanced interleaving under a recorded seed; the earlier
`e1full-*` / `e1rep-*` sessions used grouped order, and the manuscript reports both, because the difference
is itself a result.

## Licence

Code: MIT. Data: CC BY 4.0.
