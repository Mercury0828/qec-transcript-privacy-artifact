# -*- coding: utf-8 -*-
"""E5: measure the order in gamma directly, by holding the code fixed and varying the damping exposure.

WHAT THIS TESTS.  Propositions 1-2 predict that the basis-label leak has order gamma^{d_Z} at FIXED code
as gamma -> 0.  The published length sweep varies the circuit at fixed device and therefore does not
measure that exponent.  This does: the code and the round count are held fixed, an explicit idle of tau
is inserted on the data qubits in every round, and the slope d log TV / d log gamma is read off.

DESIGN, and why these two codes.  Exact computation (damping_order.py) over the exposure grid predicts

    repetition n=3, T=1  (d_Z = 1) : local slopes 0.94, 0.91, 0.85, 0.71   log-log fit 0.85
    [[4,1,2]]     T=2    (d_Z = 2) : local slopes 1.83, 1.73, 1.55, 1.16   log-log fit 1.54

The slopes fall short of exactly 1 and 2 because the device's smallest reachable gamma is 0.042 and the
total variation is already leaving the asymptotic regime; that is a property of the hardware, not of the
theory, and it is why the prediction is stated as a curve rather than as two integers.  What the
experiment can decide is the CONTRAST, and 0.85 against 1.54 is well outside the error bars at these
shot counts.

ACQUISITION.  Randomly interleaved and label-balanced under a recorded seed, so the logical label is not
confounded with position in the job -- the limitation that the first E1 run had.

Run:  python submit_e5.py --backend ibm_cleveland --interleave-seed 20260822 --tag e5-<stamp>
      add --dry-run first.
"""
from __future__ import print_function

import argparse
import json
import os
import time

import numpy as np

from codes import code_412, repetition_code
from noise import DeviceNoise
from qiskit_circuits import build_css_memory_circuit, css_transcript_from_pub, to_isa
from submit_e1 import interleave

HERE = os.path.dirname(os.path.abspath(__file__))

# (label, code factory, recorded rounds, d_Z, shots per logical class)
ARMS = (
    ("rep3", repetition_code, 3, 1, 1, 20000),      # (label, factory, arg, rounds, d_Z, shots)
    ("code412", code_412, None, 2, 2, 100000),
)
EXPOSURES_US = (0.0, 3.0, 8.0, 18.0, 40.0)
BURN_IN = 2
T_ROUND_US = 5.6
T_MEAS_US = 1.4


def build_arm(label, factory, arg):
    return factory(arg) if arg is not None else factory()


def plan(interleave_seed=None):
    jobs = []
    for label, factory, arg, rounds, d_z, shots in ARMS:
        for tau in EXPOSURES_US:
            for bit in (0, 1):
                jobs.append({"arm": label, "arg": arg, "rounds": rounds, "d_Z": d_z,
                             "tau_us": tau, "bit": bit, "shots": shots})
    if interleave_seed is not None:
        jobs = interleave(jobs, interleave_seed)
    return jobs


def estimate_seconds(jobs, rep_delay_us):
    total = 0.0
    per_arm = {}
    for j in jobs:
        circ_us = (j["rounds"] + BURN_IN) * (T_ROUND_US + j["tau_us"]) + T_MEAS_US
        secs = j["shots"] * (circ_us + rep_delay_us) * 1e-6
        total += secs
        per_arm[j["arm"]] = per_arm.get(j["arm"], 0.0) + secs
    return total, per_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--rep-delay-us", type=float, default=50.0)
    ap.add_argument("--interleave-seed", type=int, default=None)
    ap.add_argument("--optimization-level", type=int, default=1)
    ap.add_argument("--outdir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--tag", default="e5-" + time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService(instance=args.instance) if args.instance else QiskitRuntimeService()
    backend = service.backend(args.backend)
    print("backend {}  ({} qubits)".format(backend.name, backend.num_qubits))

    jobs = plan(interleave_seed=args.interleave_seed)
    if args.interleave_seed is not None:
        bits = "".join(str(j["bit"]) for j in jobs)
        half = bits[:len(bits) // 2]
        print("interleaved seed {}: {}".format(args.interleave_seed, bits))
        print("   b=1 fraction, first half: {:.2f}".format(half.count("1") / max(len(half), 1)))
    else:
        print("WARNING: grouped order; the logical label will be confounded with position in the job.")

    total_s, per_arm = estimate_seconds(jobs, args.rep_delay_us)
    print("\n{} circuits".format(len(jobs)))
    for k, v in sorted(per_arm.items()):
        print("   {:8s} {:7.1f} s".format(k, v))
    print("   TOTAL: {:.1f} s = {:.1f} min".format(total_s, total_s / 60.0))

    compiled = []
    for j in jobs:
        code = build_arm(j["arm"], repetition_code if j["arm"] == "rep3" else code_412, j["arg"])
        circ = build_css_memory_circuit(code, j["rounds"], j["bit"], prep="post_burn",
                                        burn_in=BURN_IN, idle_ns=j["tau_us"] * 1000.0)
        tcirc = to_isa(circ, backend, optimization_level=args.optimization_level, seed=0)
        j["n_ancilla"] = circ.num_qubits - code.n
        j["code_n"] = code.n
        compiled.append((j, tcirc))
    depths = {}
    for j, tc in compiled:
        depths.setdefault(j["arm"], []).append(tc.depth())
    print("transpiled depth: " + "  ".join(
        "{}={}-{}".format(k, min(v), max(v)) for k, v in sorted(depths.items())))

    meta = {"tag": args.tag, "backend": backend.name, "config": dict(vars(args)),
            "exposures_us": list(EXPOSURES_US), "burn_in": BURN_IN,
            "arms": [{"arm": a, "rounds": r, "d_Z": d, "shots": s} for a, _f, _g, r, d, s in ARMS],
            "estimated_qpu_seconds": total_s, "n_circuits": len(jobs),
            "submission_order": [{"index": j.get("submission_index"), "arm": j["arm"],
                                  "tau_us": j["tau_us"], "bit": j["bit"]} for j in jobs],
            "depths": {k: {"min": min(v), "max": max(v)} for k, v in depths.items()}}

    os.makedirs(args.outdir, exist_ok=True)
    if args.dry_run:
        path = os.path.join(args.outdir, "meta_{}_DRYRUN.json".format(args.tag))
        with open(path, "w") as fh:
            json.dump(meta, fh, indent=2, default=float)
        print("\nDRY RUN -- nothing submitted. plan frozen -> {}".format(path))
        return

    sampler = SamplerV2(mode=backend)
    try:
        sampler.options.execution.rep_delay = args.rep_delay_us * 1e-6
        sampler.options.execution.init_qubits = True
        meta["rep_delay_s"] = args.rep_delay_us * 1e-6
    except Exception as exc:
        print("  WARNING: could not set rep_delay ({}); the estimate above may be wrong".format(exc))

    max_batch = getattr(backend, "max_circuits", None) or 300
    batches = [compiled[i:i + max_batch] for i in range(0, len(compiled), max_batch)]
    print("\nsubmitting {} circuits in {} job(s)".format(len(compiled), len(batches)))
    for bi, batch in enumerate(batches):
        job = sampler.run([(tc, None, j["shots"]) for j, tc in batch])
        print("  job {}/{} id={}".format(bi + 1, len(batches), job.job_id()))
        meta.setdefault("job_ids", []).append(job.job_id())
        result = job.result()
        try:
            meta.setdefault("usage_seconds", []).append(job.usage_estimation)
        except Exception:
            pass
        for (j, _tc), pub in zip(batch, result):
            rec = css_transcript_from_pub(pub, j["rounds"], j["n_ancilla"], burn_in=BURN_IN)
            name = "{}_tau{:.0f}_b{}".format(j["arm"], j["tau_us"], j["bit"])
            out = os.path.join(args.outdir, "{}_{}.npz".format(args.tag, name))
            np.savez_compressed(out, detectors=rec["detectors"],
                                meta=json.dumps({**j, "backend": backend.name}))
            print("    {}  shots={}  -> {}".format(name, rec["detectors"].shape[0],
                                                   os.path.basename(out)))

    path = os.path.join(args.outdir, "meta_{}.json".format(args.tag))
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("\ndone. metadata -> {}".format(path))


if __name__ == "__main__":
    main()
