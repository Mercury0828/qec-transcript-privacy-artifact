# -*- coding: utf-8 -*-
"""Attach to an already-submitted E1 job and write its results, instead of resubmitting.

WHY THIS EXISTS.  The submitting client can time out while a job is still queued or running.  The job
keeps going and keeps consuming the allocation, so resubmitting would spend it twice and produce two
half-runs.  This attaches to a job by id and decodes it through exactly the same path
`submit_e1.py` would have used.

That is only safe because the plan is deterministic: the interleaving seed, the qubit-line selection
seed and the transpile seed are all fixed, so reconstructing the circuit list here reproduces the
submitted order exactly.  The reconstruction is checked against the job's own pub count before anything
is written.

Run:  python attach_e1.py --job-id <ID> --distances 3 7 21 --shots 20000 --interleave-seed 20260822 --tag <TAG>
"""
from __future__ import print_function

import argparse
import json
import os
import time

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService

from noise import DeviceNoise
from qiskit_circuits import (bitarrays_to_detectors, build_memory_circuit, line_length,
                             select_line, to_isa)
from submit_e1 import plan

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--distances", type=int, nargs="+", required=True)
    ap.add_argument("--rounds-factor", type=int, default=1)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--interleave-seed", type=int, default=None)
    ap.add_argument("--optimization-level", type=int, default=1)
    ap.add_argument("--outdir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    service = QiskitRuntimeService(instance=args.instance) if args.instance else QiskitRuntimeService()
    job = service.job(args.job_id)
    backend = job.backend()
    print("job {}  backend {}  status {}".format(args.job_id, backend.name, job.status()))

    # rebuild the exact submitted plan -- deterministic in the three fixed seeds
    lines, devices = {}, {}
    for d in args.distances:
        line, cost = select_line(backend, d, witness=True, seed=0)
        lines[d] = line
        devices[d] = DeviceNoise.from_backend(backend, line, name="{}:d{}".format(backend.name, d))
        print("  d={:2d}  line={}  T1_min={:.1f}us".format(d, line, devices[d].T1_us))

    jobs = plan(args.distances, args.rounds_factor, args.shots,
                interleave_seed=args.interleave_seed)
    print("reconstructed {} circuits; bit order {}".format(
        len(jobs), "".join(str(j["bit"]) for j in jobs)))

    print("waiting for the job to finish ...")
    t0 = time.time()
    result = job.result()
    print("  returned after {:.1f}s".format(time.time() - t0))

    if len(result) != len(jobs):
        raise SystemExit(
            "REFUSING: job has {} pubs but the reconstructed plan has {} circuits. The plan does not "
            "match what was submitted, so the results cannot be labelled safely."
            .format(len(result), len(jobs)))

    os.makedirs(args.outdir, exist_ok=True)
    meta = {"tag": args.tag, "backend": backend.name, "job_ids": [args.job_id],
            "attached": True, "interleave_seed": args.interleave_seed,
            "lines": {str(k): v for k, v in lines.items()},
            "calibration": {str(k): v.summary() for k, v in devices.items()},
            "n_circuits": len(jobs),
            "submission_order": [{"index": j.get("submission_index"), "distance": j["distance"],
                                  "variant": j["variant"], "bit": j["bit"], "frame": j["frame"]}
                                 for j in jobs]}
    try:
        meta["usage_seconds"] = job.usage_estimation
    except Exception:
        pass

    for j, pub_result in zip(jobs, result):
        name = "d{}_T{}_{}_b{}_f{}".format(j["distance"], j["rounds"], j["variant"], j["bit"], j["frame"])
        rec = bitarrays_to_detectors(pub_result, j["distance"], j["rounds"], witness=j["witness"])
        out = os.path.join(args.outdir, "{}_{}.npz".format(args.tag, name))
        np.savez_compressed(
            out,
            detectors=rec["detectors"], final_detectors=rec["final_detectors"],
            final_data=rec["final_data"], witness=rec.get("witness", np.zeros((0, 0), np.uint8)),
            meta=json.dumps({**j, "backend": backend.name, "line": lines[j["distance"]]}),
        )
        print("    {}  shots={}  -> {}".format(name, rec["shots"], os.path.basename(out)))

    path = os.path.join(args.outdir, "meta_{}.json".format(args.tag))
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("\ndone. metadata -> {}".format(path))


if __name__ == "__main__":
    main()
