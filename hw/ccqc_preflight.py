"""
CCQC preflight -- everything you can learn about the machine before spending a measurable amount of its time.

RUN THIS FIRST, AND RUN --offline FIRST OF ALL. It answers the questions that decide whether the planned run is
even the right run, and the offline mode does it without touching the QPU:

  * does the credential work, and which instance is it billing?
  * which backends are visible, how many qubits, which processor generation? (Eagle vs Heron changes the predicted
    effect size by ~3x, because it changes the round duration and therefore the per-round T1 exposure)
  * does the backend actually support what these circuits need -- mid-circuit measurement and reset?
  * what does the live calibration say, on the specific qubit lines this experiment would use?
  * what does the theorem's convergence condition say about THIS device, not a preset?
  * how many QPU-seconds does each experiment tier cost, and does it fit the allocation?

`--smoke` then submits ONE tiny circuit (a d=3 repetition memory, 3 rounds, 1000 shots -- a few seconds of QPU) to
prove the whole path works end to end before a real session: many classical registers, mid-circuit measurement,
reset, and the transcript extractor. The first real job should never be the first job ever submitted. It also
calibrates the wall-clock model against reality, which the offline estimate cannot do.

CREDENTIALS. IBM Quantum Platform on IBM Cloud, so an API key plus an instance CRN. One-time:

    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(token="<44-char API key>", instance="<CRN>", set_as_default=True)

Never put the key in this repository. See CCQC_SETUP.md.

    python ccqc_preflight.py --offline
    python ccqc_preflight.py --offline --backend ibm_cleveland
    python ccqc_preflight.py --smoke --backend ibm_cleveland
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from certificate import evaluate
from noise import DeviceNoise
from qiskit_circuits import (add_obs_flip, bitarrays_to_detectors, build_memory_circuit, line_length,
                             select_line, to_isa)

HERE = os.path.dirname(os.path.abspath(__file__))

# Experiment tiers, so the plan can be matched to whatever the allocation actually turns out to be. The Miami
# reference document mentions 10 minutes/month from IBM's free tier while the project allocation is understood to
# be larger; until that is confirmed in writing, plan for the small one and scale up.
TIERS = {
    "minimal": dict(distances=[3, 7, 15], shots=8000, repeats=1, variants=3,
                    note="fits a ~10 min/month allocation; three distances is the fewest that can show a trend"),
    "standard": dict(distances=[3, 5, 7, 9, 11], shots=20000, repeats=2, variants=3,
                     note="the pre-registered E1 sweep at a reduced distance set"),
    "full": dict(distances=[3, 5, 7, 9, 11, 15, 21], shots=20000, repeats=3, variants=3,
                 note="the full pre-registered sweep, three repeats on separate days"),
}


def describe_backend(backend):
    """Everything worth freezing about a backend before using it, read defensively."""
    info = {"name": getattr(backend, "name", "?"), "num_qubits": getattr(backend, "num_qubits", None)}
    target = getattr(backend, "target", None)
    ops = sorted(target.operation_names) if target is not None else []
    info["operations"] = ops
    info["supports_reset"] = "reset" in ops
    info["supports_measure"] = "measure" in ops
    info["supports_dynamic_if_else"] = "if_else" in ops
    for attr in ("max_circuits", "processor_type", "basis_gates"):
        try:
            info[attr] = getattr(backend, attr, None)
        except Exception:
            info[attr] = None
    try:
        config = backend.configuration()
        info["processor_type"] = info.get("processor_type") or getattr(config, "processor_type", None)
        info["max_shots"] = getattr(config, "max_shots", None)
        info["max_experiments"] = getattr(config, "max_experiments", None)
    except Exception:
        info.setdefault("max_shots", None)
        info.setdefault("max_experiments", None)
    try:
        info["status"] = {"operational": backend.status().operational,
                          "pending_jobs": backend.status().pending_jobs}
    except Exception:
        info["status"] = None
    return info


def tier_cost(tier, device, rounds_factor=1, rep_delay_us=250.0):
    """QPU seconds for one tier, from the device's own round duration."""
    total = 0.0
    rows = []
    for d in tier["distances"]:
        t = rounds_factor * d
        circuit_us = (t * device.t_round_ns + device.t_meas_ns) * 1e-3
        circuits = 2 * tier["variants"] * tier["repeats"]           # two logical inputs
        secs = circuits * tier["shots"] * (circuit_us + rep_delay_us) * 1e-6
        total += secs
        rows.append({"distance": d, "rounds": t, "qubits": 2 * d - 1, "circuits": circuits,
                     "circuit_us": round(circuit_us, 1), "qpu_s": round(secs, 1)})
    return {"per_distance": rows, "total_qpu_s": round(total, 1), "total_qpu_min": round(total / 60.0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None, help="backend name; omitted means survey everything visible")
    ap.add_argument("--instance", default=None, help="instance CRN, if not the saved default")
    ap.add_argument("--offline", action="store_true", help="no QPU time at all: metadata and calibration only")
    ap.add_argument("--smoke", action="store_true", help="also submit ONE tiny circuit to prove the path works")
    ap.add_argument("--smoke-shots", type=int, default=1000)
    ap.add_argument("--rep-delay-us", type=float, default=250.0)
    ap.add_argument("--out", default=os.path.join(HERE, "ccqc_preflight.json"))
    args = ap.parse_args()

    if not args.offline and not args.smoke:
        args.offline = True

    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(instance=args.instance) if args.instance else QiskitRuntimeService()
    report = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "backends": [], "tiers": {}}

    try:
        report["active_account"] = {k: v for k, v in service.active_account().items() if k != "token"}
    except Exception as exc:
        report["active_account"] = {"error": str(exc)}
    for probe in ("usage",):
        try:
            report[probe] = getattr(service, probe)()
        except Exception as exc:
            report[probe] = {"unavailable": str(exc)}

    print("account: {}".format(json.dumps(report["active_account"])[:300]))
    if isinstance(report.get("usage"), dict) and "unavailable" not in report["usage"]:
        print("usage:   {}".format(json.dumps(report["usage"])[:300]))
    else:
        print("usage:   not reported by this SDK version -- confirm the allocation with CECHelp@MiamiOH.edu")

    backends = ([service.backend(args.backend)] if args.backend
                else [b for b in service.backends(simulator=False, operational=True)])
    if not backends:
        raise SystemExit("no operational hardware backends visible on this instance")

    print("\nvisible hardware backends:")
    for backend in backends:
        info = describe_backend(backend)
        report["backends"].append(info)
        print("   {:<20} {:>4} qubits   processor={:<12} reset={} measure={} dynamic={} pending={}".format(
            info["name"], info["num_qubits"], str(info.get("processor_type")),
            info["supports_reset"], info["supports_measure"], info["supports_dynamic_if_else"],
            (info["status"] or {}).get("pending_jobs", "?")))

    target_backend = backends[0] if args.backend else max(
        backends, key=lambda b: getattr(b, "num_qubits", 0) or 0)
    print("\nusing {} for the calibration read and the cost estimate".format(target_backend.name))

    if not describe_backend(target_backend)["supports_reset"]:
        print("  !! this backend does not advertise `reset`. These circuits need mid-circuit reset; stop here "
              "and ask CECHelp@MiamiOH.edu which backend supports it.")

    # ---- live calibration on the lines the experiment would actually use -------------------------------
    print("\nlive calibration on the candidate qubit lines:")
    report["lines"] = {}
    widest_device = None
    for d in (3, 7, 11, 21):
        if line_length(d, witness=True) > (getattr(target_backend, "num_qubits", 0) or 0):
            continue
        try:
            line, cost = select_line(target_backend, d, witness=True, seed=0)
        except Exception as exc:
            report["lines"][str(d)] = {"error": str(exc)}
            print("   d={:2d}  line selection failed: {}".format(d, exc))
            continue
        device, provenance = DeviceNoise.from_backend(
            target_backend, line, name="{}:d{}".format(target_backend.name, d), return_provenance=True)
        widest_device = device
        report["lines"][str(d)] = {"qubits": line, "path_cost": cost,
                                   "calibration": device.summary(), "provenance": provenance}
        print("   d={:2d}  {:2d} qubits  T1_min={:6.1f} us  t_round={:6.0f} ns  gamma_down/round={:.3e}  "
              "p_ro=({:.4f},{:.4f})".format(d, len(line), device.T1_us, device.t_round_ns, device.gamma_down,
                                            device.p_ro_01, device.p_ro_10))
        for note in provenance["notes"]:
            print("        note: {}".format(note))
        if provenance["missing"]:
            print("        MISSING from the backend: {}".format(", ".join(provenance["missing"])))

    # ---- what the theorem says about THIS device -------------------------------------------------------
    if widest_device is not None:
        cert = evaluate(widest_device, distance=11, rounds=11)
        report["certificate"] = cert
        print("\nE4 certificate on the live calibration (most generous constants):")
        print("   eps_0 = {:.4e}   required < {:.3e}   e*a = {:.2f}  ->  {}".format(
            cert["eps_0"], cert["required_eps_0"], cert["kotecky_preiss_ea"],
            "CONVERGES" if cert["converges"] else "does NOT converge ({:.1f}x too large)".format(
                cert["eps_0_excess_factor"])))
        print("   dominant channel: {}".format(
            max(("eps_dep", "eps_meas", "eps_reset", "eps_xtalk", "eps_leak"), key=lambda k: cert[k])))

    # ---- cost per tier ---------------------------------------------------------------------------------
    if widest_device is not None:
        print("\nQPU cost per tier (rep_delay = {:.0f} us; active init would cut this a lot):".format(
            args.rep_delay_us))
        for name, tier in TIERS.items():
            cost = tier_cost(tier, widest_device, rep_delay_us=args.rep_delay_us)
            report["tiers"][name] = {"spec": tier, **cost}
            print("   {:<9} d={:<22} {:>5} shots x{} repeats  ->  {:6.1f} min   ({})".format(
                name, str(tier["distances"]), tier["shots"], tier["repeats"],
                cost["total_qpu_min"], tier["note"]))

    # ---- smoke job -------------------------------------------------------------------------------------
    if args.smoke:
        print("\nsmoke job: d=3 repetition memory, 3 rounds, {} shots".format(args.smoke_shots))
        from qiskit_ibm_runtime import SamplerV2

        line, _ = select_line(target_backend, 3, witness=False, seed=0)
        circuit = build_memory_circuit(3, 3, 1, frame=0, witness=False)
        isa = to_isa(circuit, target_backend, initial_layout=line[:line_length(3)])
        print("   line={}  transpiled depth={}  2q gates={}".format(
            line[:line_length(3)], isa.depth(),
            sum(v for k, v in isa.count_ops().items() if k in ("cz", "ecr", "cx"))))

        started = time.time()
        job = SamplerV2(mode=target_backend).run([isa], shots=args.smoke_shots)
        print("   job id {} submitted; waiting...".format(job.job_id()))
        result = job.result()
        wall = time.time() - started

        record = add_obs_flip(bitarrays_to_detectors(result[0], 3, 3, witness=False), 1, frame=0)
        detectors = record["detectors"]
        smoke = {
            "job_id": job.job_id(), "wall_seconds": round(wall, 1), "shots": int(detectors.shape[0]),
            "transpiled_depth": isa.depth(), "line": line[:line_length(3)],
            "detector_shape": list(detectors.shape),
            "detector_density": float(detectors.mean()),
            "final_readout_mean": float(record["final_data"].mean()),
            "logical_error_rate": float(record["obs_flip"].mean()),
        }
        try:
            smoke["usage_seconds"] = job.usage_estimation
        except Exception:
            pass
        report["smoke"] = smoke

        print("   wall {:.1f} s   detectors {}   detector density {:.4f}".format(
            wall, detectors.shape, detectors.mean()))
        print("   final readout mean {:.4f} (prepared |1_L>, so this should be near 1)".format(
            record["final_data"].mean()))
        print("   logical error rate {:.4f}".format(record["obs_flip"].mean()))
        if detectors.shape != (smoke["shots"], 3, 2):
            print("   !! detector array has the wrong shape -- the register layout did not survive submission")
        elif detectors.mean() > 0.4:
            print("   !! detector density near 1/2 means the syndrome is random: check the layout and the "
                  "mid-circuit measurement support before spending a session")
        else:
            print("   path verified end to end: registers, mid-circuit measurement, reset, extraction.")

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print("\nfrozen -> {}".format(args.out))


if __name__ == "__main__":
    main()
