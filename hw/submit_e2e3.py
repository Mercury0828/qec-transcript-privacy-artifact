"""
E2/E3 submission -- build, transpile, cost, and (optionally) run the contrast and converse arms on the backend.

RUN --dry-run FIRST, EVERY TIME, as with submit_e1.py. This one has an extra reason: the E2 surface-code circuit
does NOT map onto a line. Its stabilizer graph is 2D and the heavy-hex coupling map is not, so the transpiler will
insert routing SWAPs, and how many it inserts decides whether the experiment is worth running at all. The dry run
prints the SWAP count and depth per circuit. If routing dominates the gate budget, say so in the paper and treat
the E2 hardware arm as a bound rather than a measurement -- do not quietly present a routed circuit as if the
layout were free.

CIRCUIT SET
    E2  css     : rotated surface code d=3 (17 qubits) and repetition d=3 (5 qubits), both logical inputs,
                  prep="post_burn" so the two classes share a preparation history and X_bar is applied to an
                  established code state. This is the d_Z = 3 versus d_Z = 1 contrast, on one device.
    E3  merge   : two repetition patches of distance d on one line, merged for m rounds. One submitted circuit
                  yields BOTH arms -- the honest split-phase records alone, and the same records plus the charged
                  merge records -- so the control and the converse come from identical hardware conditions.

E3 additionally sweeps the merge rounds m at fixed d, because the line geometry gives temporal suppression and
an optimal merge duration but no spatial d-scaling (see merge_sim.py). Sweeping m is the measurement that exists;
sweeping d is the control that documents the limitation.

Requires: qiskit, qiskit-ibm-runtime (install at machine time).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from codes import repetition_code, rotated_surface_code
from noise import DeviceNoise
from qiskit_circuits import (build_css_memory_circuit, build_merge_split_circuit, css_transcript_from_pub,
                             line_length, merge_transcript_from_pub, select_line, to_isa)

HERE = os.path.dirname(os.path.abspath(__file__))


def e2_plan(rounds, burn_in, shots):
    """Both codes, both logical inputs. `n_ancilla` is carried along because the extractor needs it."""
    jobs = []
    for code in (repetition_code(3), rotated_surface_code(3)):
        n_anc = len(code.z_stabilizers) + (0 if code.x_stabilizers is None else len(code.x_stabilizers))
        for bit in (0, 1):
            jobs.append(dict(arm="e2", code=code, code_name=code.name, bit=bit, rounds=rounds,
                             burn_in=burn_in, n_ancilla=n_anc, shots=shots,
                             n_qubits=code.n + n_anc))
    return jobs


def e3_plan(distances, merge_rounds, shots):
    """Merge/split at several distances and merge durations, with both parity values and both patch-A values."""
    jobs = []
    for d in distances:
        for m in merge_rounds:
            for parity in (0, 1):
                for bit_a in (0, 1):
                    jobs.append(dict(arm="e3", distance=d, pre=d, merge=m, post=d, parity=parity,
                                     bit_a=bit_a, shots=shots // 2, n_qubits=4 * d - 1))
    return jobs


def estimate_qpu_seconds(jobs, device, rep_delay_us):
    """Wall-clock estimate. Round duration is taken from the device budget; depth is handled by the transpile step."""
    total = 0.0
    per_arm = {}
    for job in jobs:
        rounds = job.get("rounds", 0) + job.get("burn_in", 0) if job["arm"] == "e2" else (
            job["pre"] + job["merge"] + job["post"])
        circuit_us = (rounds * device.t_round_ns + device.t_meas_ns) * 1e-3
        secs = job["shots"] * (circuit_us + rep_delay_us) * 1e-6
        total += secs
        per_arm[job["arm"]] = per_arm.get(job["arm"], 0.0) + secs
    return total, per_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--arms", nargs="+", default=["e2", "e3"], choices=["e2", "e3"])
    ap.add_argument("--e2-rounds", type=int, default=10)
    ap.add_argument("--e2-burn-in", type=int, default=2)
    ap.add_argument("--e3-distances", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--e3-merge-rounds", type=int, nargs="+", default=[1, 3, 5, 9, 17])
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--rep-delay-us", type=float, default=250.0)
    ap.add_argument("--optimization-level", type=int, default=2,
                    help="E2's surface code needs routing; level 2 gives the transpiler room to reduce SWAPs")
    ap.add_argument("--outdir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService(instance=args.instance) if args.instance else QiskitRuntimeService()
    backend = service.backend(args.backend)
    print("backend {}  ({} qubits)".format(backend.name, backend.num_qubits))

    jobs = []
    if "e2" in args.arms:
        jobs += e2_plan(args.e2_rounds, args.e2_burn_in, args.shots)
    if "e3" in args.arms:
        jobs += e3_plan(args.e3_distances, args.e3_merge_rounds, args.shots)

    widest = max(job["n_qubits"] for job in jobs)
    if widest > backend.num_qubits:
        raise SystemExit("widest circuit needs {} qubits, backend has {}".format(widest, backend.num_qubits))

    # E3 runs on a line, so pick one per distance; E2's surface code does not, so the transpiler chooses.
    lines, devices = {}, {}
    for d in sorted({job["distance"] for job in jobs if job["arm"] == "e3"}):
        need = 4 * d - 1
        line, cost = select_line(backend, (need + 1) // 2, witness=False, seed=0)
        lines[d] = line[:need]
        devices[d] = DeviceNoise.from_backend(backend, lines[d], name="{}:e3d{}".format(backend.name, d))
        print("  E3 d={:2d}  {:2d} qubits  path-cost={:.4f}  T1_min={:.1f}us  gamma_down/round={:.3e}".format(
            d, len(lines[d]), cost, devices[d].T1_us, devices[d].gamma_down))
    reference_device = devices[max(devices)] if devices else DeviceNoise.from_backend(
        backend, list(range(min(17, backend.num_qubits))), name=backend.name)

    total_s, per_arm = estimate_qpu_seconds(jobs, reference_device, args.rep_delay_us)
    print("\n{} circuits".format(len(jobs)))
    for arm, secs in sorted(per_arm.items()):
        print("   {}: {:.1f} s".format(arm, secs))
    print("   TOTAL: {:.1f} s = {:.1f} min   -- check this against your confirmed allocation "
          "(CCQC_SETUP.md s0.4); do not assume a number".format(total_s, total_s / 60.0))

    compiled, routing = [], []
    for job in jobs:
        if job["arm"] == "e2":
            circ = build_css_memory_circuit(job["code"], job["rounds"], job["bit"],
                                            prep="post_burn", burn_in=job["burn_in"])
            tcirc = to_isa(circ, backend, optimization_level=args.optimization_level, seed=0)
        else:
            circ = build_merge_split_circuit(job["distance"], job["pre"], job["merge"], job["post"],
                                             job["parity"], job["bit_a"])
            tcirc = to_isa(circ, backend, initial_layout=lines[job["distance"]],
                           optimization_level=1, seed=0)
        ops = tcirc.count_ops()
        routing.append({"arm": job["arm"],
                        "label": job.get("code_name") or "d{}_m{}".format(job["distance"], job["merge"]),
                        "depth": tcirc.depth(),
                        "swaps": int(ops.get("swap", 0)),
                        "two_qubit": int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx")))})
        compiled.append((job, tcirc))

    print("\nrouting cost (E2's surface code is not a line; watch the SWAP column):")
    seen = set()
    for row in routing:
        key = (row["arm"], row["label"])
        if key in seen:
            continue
        seen.add(key)
        print("   {:<4} {:<22} depth={:<5} 2q gates={:<6} swaps={}".format(
            row["arm"], row["label"], row["depth"], row["two_qubit"], row["swaps"]))

    os.makedirs(args.outdir, exist_ok=True)
    # dict(vars(args)) -- NOT vars(args). vars() hands back the Namespace's live __dict__, so the pop() below
    # would delete args.dry_run itself and the dry-run branch would raise AttributeError instead of running.
    meta = {"tag": args.tag, "backend": backend.name, "config": dict(vars(args)),
            "lines": {str(k): v for k, v in lines.items()},
            "calibration": {str(k): v.summary() for k, v in devices.items()},
            "estimated_qpu_min": total_s / 60.0, "n_circuits": len(jobs), "routing": routing,
            "submitted_utc": None}
    meta["config"].pop("dry_run", None)

    if args.dry_run:
        path = os.path.join(args.outdir, "meta_e2e3_{}_DRYRUN.json".format(args.tag))
        with open(path, "w") as fh:
            json.dump(meta, fh, indent=2, default=str)
        print("\nDRY RUN -- nothing submitted. plan frozen -> {}".format(path))
        return

    meta["submitted_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sampler = SamplerV2(mode=backend)
    # Same two corrections as submit_e1.py: actually apply the rep_delay the estimate was computed at, and batch
    # the circuit set into as few jobs as the backend allows so the whole arm sits in one calibration window.
    try:
        sampler.options.execution.rep_delay = args.rep_delay_us * 1e-6
        meta["rep_delay_s"] = args.rep_delay_us * 1e-6
    except Exception as exc:
        print("  WARNING: could not set rep_delay ({}); the estimate above assumed {}us".format(
            exc, args.rep_delay_us))
        meta["rep_delay_s"] = None

    max_batch = getattr(backend, "max_circuits", None) or 300
    batches = [compiled[i:i + max_batch] for i in range(0, len(compiled), max_batch)]
    print("\nsubmitting {} circuit(s) in {} job(s)".format(len(compiled), len(batches)))
    results = []
    for bi, batch in enumerate(batches):
        t0 = time.time()
        job_h = sampler.run([(tc, None, j["shots"]) for j, tc in batch])
        print("  job {}/{} id={}".format(bi + 1, len(batches), job_h.job_id()))
        res = job_h.result()
        meta.setdefault("job_ids", []).append(job_h.job_id())
        print("  job {}/{} returned in {:.1f}s".format(bi + 1, len(batches), time.time() - t0))
        results.extend(zip(batch, res))

    for (job, tcirc), pub_result in results:
        if job["arm"] == "e2":
            name = "e2_{}_b{}".format(job["code_name"], job["bit"])
        else:
            name = "e3_d{}_m{}_p{}_a{}".format(job["distance"], job["merge"], job["parity"], job["bit_a"])
        result = [pub_result]
        if job["arm"] == "e2":
            rec = css_transcript_from_pub(result[0], job["rounds"], job["n_ancilla"], burn_in=job["burn_in"])
            payload = {"detectors": rec["detectors"]}
        else:
            rec = merge_transcript_from_pub(result[0], job["distance"], job["pre"], job["merge"], job["post"])
            payload = {"honest_detectors": rec["honest_detectors"], "merge_detectors": rec["merge_detectors"],
                       "parity_reports": rec["parity_reports"], "parity_estimate": rec["parity_estimate"]}
        out = os.path.join(args.outdir, "{}_{}.npz".format(args.tag, name))
        np.savez_compressed(out, meta=json.dumps({k: v for k, v in job.items() if k != "code"}), **payload)
        print("    {}  shots={}  -> {}".format(name, rec["shots"], os.path.basename(out)))

    path = os.path.join(args.outdir, "meta_e2e3_{}.json".format(args.tag))
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print("\ndone. metadata -> {}".format(path))


if __name__ == "__main__":
    main()
