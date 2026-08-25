"""
E1 submission -- build, transpile, cost, and (optionally) run the pre-registered circuit set on the CCQC backend.

RUN --dry-run FIRST, EVERY TIME. It does everything except submit: resolves the backend, picks and prints the qubit
line for each distance, freezes the device calibration into a DeviceNoise, transpiles, and prints the QPU-second
estimate per distance and in total. Machine time is the scarce resource; a mis-sized job is the one mistake this
experiment cannot afford.

CIRCUIT SET (per distance d, rounds T = rounds_factor * d):
    plain      : logical bit 0 and 1, frame 0                       -> the honest-transcript arm
    frame      : logical bit 0 and 1, frames 0 and 1, half shots    -> the E5 mitigation arm
    witness    : logical bit 0 and 1, frame 0, witness ancilla on   -> the charged-record POSITIVE CONTROL

The witness arm is not optional. It is what makes a null result from the plain arm meaningful: if the same device,
line, and analysis chain cannot see the leak that is deliberately planted there, nothing else in the run is evidence.

Outputs: one .npz per (distance, variant, logical bit, frame) holding the raw per-shot registers, plus a metadata
JSON with the backend name, the calibration snapshot, the qubit lines, the transpiled depths, and the timestamps.
Freeze all of it with the paper.

Requires: qiskit, qiskit-ibm-runtime (pip install qiskit-ibm-runtime).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from noise import DeviceNoise
from qiskit_circuits import (bitarrays_to_detectors, build_memory_circuit, line_length, select_line,
                             to_isa)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DISTANCES = (3, 5, 7, 9, 11, 15, 21)

# Allocation-matched presets, mirrored from ccqc_preflight.TIERS so a session can be sized in one flag.
TIERS = {
    "minimal": dict(distances=[3, 7, 15], shots=8000,
                    note="~0.7 min of QPU: fits a 10 min/month allocation, or a first real session"),
    "standard": dict(distances=[3, 5, 7, 9, 11], shots=20000,
                     note="~5-6 min of QPU: the sensible default"),
    "full": dict(distances=[3, 5, 7, 9, 11, 15, 21], shots=20000,
                 note="~12-13 min of QPU: the full pre-registered sweep"),
}


def interleave(jobs, seed):
    """Randomly permute the circuit list with a recorded seed, so no logical label runs systematically
    earlier than another.

    Without this the job runs all b=0 circuits for a distance and then all b=1, which confounds the
    logical label with position in the job and with any device drift across it.  The permutation is
    deterministic in `seed`, and the seed is written into every output file's metadata, so the realised
    order is reproducible and auditable after the fact.
    """
    order = list(range(len(jobs)))
    state = seed & 0x7FFFFFFF
    for i in range(len(order) - 1, 0, -1):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        j = state % (i + 1)
        order[i], order[j] = order[j], order[i]
    out = [jobs[i] for i in order]
    for k, job in enumerate(out):
        job["submission_index"] = k
        job["interleave_seed"] = seed
    return out


def plan(distances, rounds_factor, shots, interleave_seed=None):
    """Enumerate the (distance, variant, logical_bit, frame, shots, witness) circuit set.

    With `interleave_seed`, the returned list is randomly permuted so the logical label is not
    confounded with acquisition order; without it the historical grouped order is preserved, which is
    what the published E1 run used.
    """
    jobs = []
    for d in distances:
        t = rounds_factor * d
        for b in (0, 1):
            jobs.append(dict(distance=d, rounds=t, variant="plain", bit=b, frame=0,
                             shots=shots, witness=False))
            for f in (0, 1):
                jobs.append(dict(distance=d, rounds=t, variant="frame", bit=b, frame=f,
                                 shots=shots // 2, witness=False))
            jobs.append(dict(distance=d, rounds=t, variant="witness", bit=b, frame=0,
                             shots=shots, witness=True))
    if interleave_seed is not None:
        jobs = interleave(jobs, interleave_seed)
    return jobs


def estimate_qpu_seconds(jobs, device, rep_delay_us):
    total = 0.0
    per_distance = {}
    for j in jobs:
        circ_us = (j["rounds"] * device.t_round_ns + device.t_meas_ns) * 1e-3
        secs = j["shots"] * (circ_us + rep_delay_us) * 1e-6
        total += secs
        per_distance[j["distance"]] = per_distance.get(j["distance"], 0.0) + secs
    return total, per_distance


def rep_delay_scan(backend, values_us, shots, distance=3, rounds=3, outdir=None, tag=""):
    """Measure whether shortening the inter-shot delay corrupts the transcript. Costs seconds; can save 80%.

    The inter-shot delay is ~81% of this experiment's QPU cost on ibm_cleveland, so cutting it from the 250 us
    default is by far the largest saving available. It is also the one saving that can silently destroy the result.
    The delay is what lets the data qubits relax to |0> between shots; shorten it too far and population survives
    into the next shot. That carryover is state-dependent -- a shot preparing |1_L> leaves more population behind
    than one preparing |0_L> -- and it is exactly the signature E1 attributes to intra-shot amplitude damping.
    A leak manufactured this way would be indistinguishable from the real one in the transcript.

    So: scan, and look for the value below which the detector density or the two-class separation starts to move.
    Stay above it with margin. A flat curve down to some value licenses that value and nothing lower.
    """
    from adversary import defect_count, run_adversary
    from qiskit_ibm_runtime import SamplerV2

    line, _cost = select_line(backend, distance, witness=False, seed=0)
    layout = line[: line_length(distance, False)]
    circuits = [to_isa(build_memory_circuit(distance, rounds, b, frame=0, witness=False),
                       backend, initial_layout=layout, optimization_level=1, seed=0) for b in (0, 1)]

    print("rep_delay scan: d={} T={} {} shots/class at each of {} us".format(distance, rounds, shots, values_us))
    print("looking for the point where density or TV_lb STARTS TO MOVE; that is the floor, and you stay above it")
    rows = []
    for rd_us in values_us:
        sampler = SamplerV2(mode=backend)
        try:
            sampler.options.execution.rep_delay = rd_us * 1e-6
        except Exception as exc:
            print("  cannot set rep_delay ({}), aborting scan".format(exc))
            return rows
        result = sampler.run([(c, None, shots) for c in circuits]).result()
        recs = [bitarrays_to_detectors(result[i], distance, rounds, witness=False) for i in (0, 1)]
        dens = [float(defect_count(r["detectors"]).mean() / (rounds * (distance - 1))) for r in recs]
        x = np.concatenate([recs[0]["detectors"], recs[1]["detectors"]], axis=0)
        y = np.concatenate([np.zeros(shots, np.uint8), np.ones(shots, np.uint8)])
        res = run_adversary(x, y, seed=0, n_boot=200, fast=True, n_perm=500)
        best = res["best"]
        rows.append({"rep_delay_us": rd_us, "density_0L": dens[0], "density_1L": dens[1],
                     "tv_lower": best["tv_lower"], "tv_lower_ci95": list(best["tv_lower_ci95"]),
                     "tv_null_floor_95": best["tv_null_floor_95"], "tv_perm_p": best["tv_perm_p"],
                     "leak": bool(best.get("clears_null_floor"))})
        print("  rep_delay={:6.1f}us  density 0L/1L = {:.4f}/{:.4f}  TV_lb={:.4f} [{:.4f},{:.4f}]  p={:.4f}  {}"
              .format(rd_us, dens[0], dens[1], best["tv_lower"], best["tv_lower_ci95"][0],
                      best["tv_lower_ci95"][1], best["tv_perm_p"],
                      "LEAK" if best.get("clears_null_floor") else "null"))

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, "rep_delay_scan_{}.json".format(tag))
        with open(path, "w") as fh:
            json.dump({"backend": backend.name, "distance": distance, "rounds": rounds,
                       "shots_per_class": shots, "line": line, "scan": rows}, fh, indent=2, default=float)
        print("  frozen -> {}".format(path))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, help="e.g. ibm_cleveland -- confirm the exact name with CCQC")
    ap.add_argument("--instance", default=None, help="IBM Quantum instance / CRN for the CCQC allocation")
    ap.add_argument("--tier", default=None, choices=sorted(TIERS),
                    help="preset distance/shot budget matched to an allocation; see CCQC_SETUP.md. Explicit "
                         "--distances/--shots override it. One tier is ONE session -- run repeats on separate "
                         "days with fresh tags, because drift between calibrations is the confounder.")
    ap.add_argument("--distances", type=int, nargs="+", default=None)
    ap.add_argument("--rounds-factor", type=int, default=1)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--rep-delay-us", type=float, default=250.0,
                    help="inter-shot delay, ACTUALLY SET on the sampler and used in the estimate. On ibm_cleveland "
                         "this is ~85%% of the QPU cost and the legal range is [0, 2000]us. Lowering it is the one "
                         "big saving available, but it is not free: the delay is what lets the data qubits relax "
                         "between shots, so cutting it risks carrying population from one shot into the next -- a "
                         "state-dependent, shot-correlated effect that would look exactly like the leak E1 hunts "
                         "for. If you lower it, validate with --rep-delay-scan first.")
    ap.add_argument("--no-init-qubits", action="store_true",
                    help="disable active initialisation between shots. Do not use this without --rep-delay-scan "
                         "evidence; it makes the shot-to-shot carryover above worse, not better.")
    ap.add_argument("--optimization-level", type=int, default=1,
                    help="keep at 1 so the chosen initial_layout survives transpilation")
    ap.add_argument("--outdir", default=os.path.join(HERE, "hw_data"))
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--interleave-seed", type=int, default=None, metavar="SEED",
                    help="randomly permute the circuit order with this seed so the logical label is not "
                         "confounded with position in the job. Strongly recommended: the published E1 run "
                         "did not do this, and it is the one limitation its analysis cannot remove.")
    ap.add_argument("--rep-delay-scan", type=float, nargs="+", default=None, metavar="US",
                    help="run ONLY the inter-shot-delay control (a few seconds of QPU) and exit, e.g. "
                         "--rep-delay-scan 250 100 50 20. Do this before trusting any lowered --rep-delay-us.")
    ap.add_argument("--scan-shots", type=int, default=4000)
    ap.add_argument("--avoid-from", default=None, metavar="META.JSON",
                    help="run the sweep on qubits DISJOINT from those used by a previous run, by pointing at its "
                         "meta_*.json. This is the replicate control for the one confounder a single sweep cannot "
                         "avoid: each distance needs a different line length, so each d is measured on different "
                         "qubits, and a trend in d is entangled with which qubits carried it. It needs no "
                         "recalibration, so it can be run immediately after the first sweep -- unlike a drift "
                         "control, which needs the device to actually recalibrate.")
    args = ap.parse_args()

    tier = TIERS.get(args.tier) if args.tier else None
    if args.distances is None:
        args.distances = list(tier["distances"]) if tier else list(DEFAULT_DISTANCES)
    if args.shots is None:
        args.shots = tier["shots"] if tier else 20000
    if tier:
        print("tier '{}': {}".format(args.tier, tier["note"]))

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService(instance=args.instance) if args.instance else QiskitRuntimeService()
    backend = service.backend(args.backend)
    print("backend {}  ({} qubits)".format(backend.name, backend.num_qubits))

    if args.rep_delay_scan:
        rep_delay_scan(backend, args.rep_delay_scan, args.scan_shots,
                       outdir=args.outdir, tag=args.tag)
        return

    max_len = line_length(max(args.distances), witness=True)
    if max_len > backend.num_qubits:
        raise SystemExit("d={} needs {} qubits, backend has {}".format(
            max(args.distances), max_len, backend.num_qubits))

    # ---- qubit lines and the frozen calibration snapshot ------------------------------------------------
    avoid = set()
    if args.avoid_from:
        with open(args.avoid_from) as fh:
            prev = json.load(fh)
        for qs in prev.get("lines", {}).values():
            avoid |= set(int(q) for q in qs)
        print("replicate control: avoiding {} qubits used by {}".format(avoid and len(avoid), prev.get("tag")))
        print("  {} of {} qubits remain available".format(backend.num_qubits - len(avoid), backend.num_qubits))

    lines, devices = {}, {}
    for d in args.distances:
        need_witness = True                                  # reserve the witness ancilla for every distance
        line, cost = select_line(backend, d, witness=need_witness, seed=0, avoid=avoid or None)
        if avoid and set(line) & avoid:
            raise SystemExit("d={} line overlaps the avoided set -- replicate would not be disjoint".format(d))
        lines[d] = line
        devices[d] = DeviceNoise.from_backend(backend, line, name="{}:d{}".format(backend.name, d))
        print("  d={:2d}  {:2d} qubits  line={}  path-cost={:.4f}  T1_min={:.1f}us  "
              "p_ro_10={:.4f}  gamma_down/round={:.3e}".format(
                  d, len(line), line, cost, devices[d].T1_us, devices[d].p_ro_10, devices[d].gamma_down))

    jobs = plan(args.distances, args.rounds_factor, args.shots,
                interleave_seed=args.interleave_seed)
    if args.interleave_seed is not None:
        bits = "".join(str(j["bit"]) for j in jobs)
        half = bits[:len(bits) // 2]
        print("")
        print("interleaved with seed {}: order {}".format(args.interleave_seed, bits))
        print("   b=1 fraction in the first half: {:.2f}  (0.50 is balanced)"
              .format(half.count("1") / max(len(half), 1)))
    else:
        print("")
        print("WARNING: grouped acquisition order (all b=0 then all b=1 per distance).")
        print("   The logical label will be confounded with position in the job.")
        print("   Pass --interleave-seed to randomise it; see acquisition_controls.py.")
    total_s, per_d = estimate_qpu_seconds(jobs, devices[max(args.distances)], args.rep_delay_us)
    print("\n{} circuits, {} shots each (frame arm: half)".format(len(jobs), args.shots))
    for d in sorted(per_d):
        print("   d={:2d}: {:6.1f} s".format(d, per_d[d]))
    print("   TOTAL: {:.1f} s = {:.1f} min   -- check this against your confirmed allocation "
          "(CCQC_SETUP.md s0.4); do not assume a number".format(total_s, total_s / 60.0))

    # ---- transpile -------------------------------------------------------------------------------------
    compiled = []
    for j in jobs:
        d = j["distance"]
        need = line_length(d, j["witness"])
        circ = build_memory_circuit(d, j["rounds"], j["bit"], frame=j["frame"], witness=j["witness"])
        tcirc = to_isa(circ, backend, initial_layout=lines[d][:need],
                       optimization_level=args.optimization_level, seed=0)
        compiled.append((j, tcirc))
    depths = {}
    for j, tc in compiled:
        depths.setdefault(j["distance"], []).append(tc.depth())
    print("\ntranspiled depth (min/max per distance): " + "  ".join(
        "d{}={}-{}".format(d, min(v), max(v)) for d, v in sorted(depths.items())))

    os.makedirs(args.outdir, exist_ok=True)
    meta = {
        "tag": args.tag, "backend": backend.name, "num_qubits": backend.num_qubits,
        "config": vars(args), "lines": {str(k): v for k, v in lines.items()},
        "calibration": {str(k): v.summary() for k, v in devices.items()},
        "estimated_qpu_min": total_s / 60.0,
        "n_circuits": len(jobs),
        "depths": {str(k): {"min": min(v), "max": max(v)} for k, v in depths.items()},
        "submitted_utc": None,
    }

    if args.dry_run:
        path = os.path.join(args.outdir, "meta_{}_DRYRUN.json".format(args.tag))
        with open(path, "w") as fh:
            json.dump(meta, fh, indent=2, default=float)
        print("\nDRY RUN -- nothing submitted. plan frozen -> {}".format(path))
        return

    # ---- submit ----------------------------------------------------------------------------------------
    # ONE job for the whole circuit set, not one job per circuit. The backend reports max_experiments = 300 and the
    # full sweep is 56 circuits, so it fits, and batching matters twice over: it avoids paying per-job overhead 56
    # times, and it keeps every circuit inside the same calibration window. Circuits submitted as separate jobs can
    # straddle a recalibration, which is precisely the confounder the repeats-on-separate-days design controls for
    # -- having it appear WITHIN a single sweep would be uncontrolled.
    meta["submitted_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = args.shots
    # The estimate above is computed at args.rep_delay_us, so the run has to actually use it, or the reported cost
    # is a number that describes no experiment.
    try:
        sampler.options.execution.rep_delay = args.rep_delay_us * 1e-6
        sampler.options.execution.init_qubits = not args.no_init_qubits
        meta["rep_delay_s"] = args.rep_delay_us * 1e-6
        meta["init_qubits"] = not args.no_init_qubits
    except Exception as exc:                                 # option surface differs across runtime versions
        print("  WARNING: could not set rep_delay/init_qubits ({}); the QPU-time estimate above assumed "
              "rep_delay={}us and may be wrong".format(exc, args.rep_delay_us))
        meta["rep_delay_s"] = None

    max_batch = getattr(backend, "max_circuits", None) or 300
    batches = [compiled[i:i + max_batch] for i in range(0, len(compiled), max_batch)]
    print("\nsubmitting {} circuit(s) in {} job(s)".format(len(compiled), len(batches)))

    for bi, batch in enumerate(batches):
        pubs = [(tcirc, None, j["shots"]) for j, tcirc in batch]
        t0 = time.time()
        job = sampler.run(pubs)
        print("  job {}/{} id={}".format(bi + 1, len(batches), job.job_id()))
        result = job.result()
        meta.setdefault("job_ids", []).append(job.job_id())
        try:
            meta.setdefault("usage_seconds", []).append(job.usage_estimation)
        except Exception:
            pass
        print("  job {}/{} returned in {:.1f}s".format(bi + 1, len(batches), time.time() - t0))

        for (j, _tc), pub_result in zip(batch, result):
            name = "d{}_T{}_{}_b{}_f{}".format(j["distance"], j["rounds"], j["variant"], j["bit"], j["frame"])
            rec = bitarrays_to_detectors(pub_result, j["distance"], j["rounds"], witness=j["witness"])
            out = os.path.join(args.outdir, "{}_{}.npz".format(args.tag, name))
            np.savez_compressed(
                out,
                detectors=rec["detectors"], final_detectors=rec["final_detectors"], final_data=rec["final_data"],
                witness=rec.get("witness", np.zeros((0, 0), np.uint8)),
                meta=json.dumps({**j, "backend": backend.name, "line": lines[j["distance"]]}),
            )
            print("    {}  shots={}  -> {}".format(name, rec["shots"], os.path.basename(out)))

    path = os.path.join(args.outdir, "meta_{}.json".format(args.tag))
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("\ndone. metadata -> {}".format(path))


if __name__ == "__main__":
    main()
