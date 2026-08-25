"""
SIMULATOR DRESS REHEARSAL -- run the exact circuits that would be submitted, on a simulator, before spending QPU time.

local_validate.py validates the PHYSICS models (repcode_sim, stabsim, codes, certificate) against closed forms.
It never touches Qiskit. This script validates the OTHER half, the half that has never been executed:

    build_memory_circuit -> to_isa(real backend target) -> SamplerV2 pub result -> bitarrays_to_detectors -> adversary

Every one of those steps can be wrong in a way no local test catches: a classical register silently merged during
transpilation, a bit-order flip in the BitArray unpack, a layout that puts a "data" qubit on a physical qubit with
no edge to its ancilla, a detector definition off by one round. Each of those failures produces plausible-looking
numbers. Finding them costs nothing here and costs the whole allocation on the machine.

FOUR STAGES, each answering a different question.

  S1  STRUCTURE (noiseless, stabilizer, real ISA circuits on the real coupling map)
      Noiseless, every observable is a known constant, so any deviation is a code bug and not statistics:
        detectors        == 0 everywhere        (no defects without noise)
        final_detectors  == 0 everywhere        (final readout consistent with the last syndrome round)
        final_data       == logical_bit XOR frame, on every data qubit
        witness register == logical_bit XOR frame, in every round   (the charged record is a perfect copy)
      This is the strongest test in the file. It is also the one that catches transpiler damage.

  S2  PIPELINE CONTROLS (Pauli + readout noise from the live target, stabilizer, real ISA circuits)
      A Pauli channel is state-independent by construction, so H1* holds exactly and the theorem's regime is the
      one being simulated. Two arms, opposite predictions, same analysis chain:
        plain    -> the adversary must return NULL. A leak here is a false positive in the hardware pipeline.
        witness  -> the adversary must return LEAK, TV_lb near 1. A null here means the pipeline is blind and no
                    null it ever reports is evidence of anything.
      Note what this stage does NOT do: Pauli noise cannot produce the amplitude-damping asymmetry E1 is about.
      That is the point. Arm A of E1 predicts a null under exactly these conditions, and this is that prediction,
      tested through the deployable code path.

  S3  LEAK PHYSICS THROUGH THE QISKIT PATH (density matrix, real thermal relaxation, pre-layout, small d only)
      Amplitude damping is not a stabilizer channel, so this runs on the virtual circuit at d=3 and d=5 where a
      density matrix is affordable. It cross-checks the Qiskit path's detector density against repcode_sim's
      independent trajectory simulator at matched rates. Two simulators written from different primitives agreeing
      is worth more than either agreeing with itself.

  S4  MACHINE TIME, measured rather than assumed
      Every earlier estimate used a preset t_round. This one reads the real instruction durations out of the live
      target, schedules the real ISA circuits, and reports QPU seconds per tier against the allocation actually
      returned by the API. It also prices the inter-shot delay, which on this backend dominates everything else.

Usage:
    python simulate_submission.py --backend ibm_cleveland                 # S1+S2+S4, tier minimal
    python simulate_submission.py --backend ibm_cleveland --stages 1 2 3 4
    python simulate_submission.py --backend ibm_cleveland --tier full --shots 4000
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import noise as noise_mod
from adversary import defect_count, run_adversary
from noise import DeviceNoise
from qiskit_circuits import bitarrays_to_detectors, build_memory_circuit, line_length, select_line, to_isa
from repcode_sim import RepCodeMemory
from submit_e1 import TIERS, plan

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260820

_FAILURES = []
_CHECKS = [0]


def check(ok, label, detail=""):
    _CHECKS[0] += 1
    if ok:
        print("   PASS  {}  {}".format(label, detail))
    else:
        print("   FAIL  {}  {}".format(label, detail))
        _FAILURES.append(label)
    return bool(ok)


# ---------------------------------------------------------------------------------------- simulator plumbing
def aer_sampler(backend=None, noise_model=None, method="stabilizer", seed=SEED):
    """A SamplerV2 whose pub results have the same shape the runtime SamplerV2 returns.

    Using the primitive rather than backend.run() matters: the extractor reads `pub_result.data.<register>` as a
    BitArray, and that is a property of the primitive interface, not of the simulator. Testing against anything
    else would test a different code path than the one that runs on hardware.
    """
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

    sim = AerSimulator(method=method, noise_model=noise_model, seed_simulator=seed)
    return AerSamplerV2.from_backend(sim) if hasattr(AerSamplerV2, "from_backend") else AerSamplerV2(
        options={"backend_options": {"method": method, "noise_model": noise_model, "seed_simulator": seed}})


def run_pubs(circuits, shots, noise_model=None, method="stabilizer", seed=SEED):
    """Execute ISA circuits and return the list of pub results."""
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method=method, noise_model=noise_model, seed_simulator=seed)
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    sampler = AerSamplerV2(options={"backend_options": {"method": method, "noise_model": noise_model,
                                                        "seed_simulator": seed}})
    job = sampler.run([(c,) for c in circuits], shots=shots)
    res = job.result()
    return [res[i] for i in range(len(circuits))]


def pauli_noise_model_from_target(backend, qubits=None, readout_scale=1.0):
    """A Pauli + readout noise model built from the LIVE target, restricted to the qubits actually used.

    Depolarizing stands in for the coherent and incoherent gate error the target reports as a single number. It is
    a deliberate simplification: the point of S2 is that ANY state-independent channel must yield a null, so the
    channel's detailed form is irrelevant to the prediction being tested. The readout error is applied with the
    target's own value, symmetrically, for the same reason.
    """
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    target = backend.target
    nm = NoiseModel()
    used = None if qubits is None else set(int(q) for q in qubits)

    n1 = n2 = nro = 0
    for op in ("sx", "x"):
        if op not in target.operation_names:
            continue
        for key, props in target[op].items():
            q = int(key[0])
            if used is not None and q not in used:
                continue
            err = getattr(props, "error", None)
            if err is None or not np.isfinite(err) or err <= 0:
                continue
            nm.add_quantum_error(depolarizing_error(min(float(err), 0.75), 1), op, [q])
            n1 += 1

    for op in ("cz", "ecr", "cx"):
        if op not in target.operation_names:
            continue
        for key, props in target[op].items():
            pair = [int(k) for k in key]
            if used is not None and not used.issuperset(pair):
                continue
            err = getattr(props, "error", None)
            if err is None or not np.isfinite(err) or err <= 0:
                continue
            nm.add_quantum_error(depolarizing_error(min(float(err), 0.9), 2), op, pair)
            n2 += 1

    if "measure" in target.operation_names:
        for key, props in target["measure"].items():
            q = int(key[0])
            if used is not None and q not in used:
                continue
            err = getattr(props, "error", None)
            if err is None or not np.isfinite(err) or err <= 0:
                continue
            p = float(np.clip(err * readout_scale, 0.0, 0.45))
            nm.add_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]), [q])
            nro += 1

    return nm, {"one_qubit_gates": n1, "two_qubit_gates": n2, "readout": nro}


# ---------------------------------------------------------------------------------------- S1: structure
def stage_structure(backend, distances, rounds_factor, shots):
    print()
    print("S1  STRUCTURE -- noiseless, real ISA circuits on the real coupling map")
    print("    every observable below is a constant; a deviation is a bug, not statistics")
    lines = {}
    depths = {}
    for d in distances:
        need = line_length(d, witness=True)
        line, _cost = select_line(backend, d, witness=True, seed=0)
        lines[d] = line
        t = rounds_factor * d
        for bit in (0, 1):
            for frame in (0, 1):
                for witness in (False, True):
                    circ = build_memory_circuit(d, t, bit, frame=frame, witness=witness)
                    layout = line[: line_length(d, witness)]
                    isa = to_isa(circ, backend, initial_layout=layout, optimization_level=1, seed=0)
                    depths.setdefault(d, []).append(isa.depth())
                    pub = run_pubs([isa], shots=shots, method="stabilizer")[0]
                    rec = bitarrays_to_detectors(pub, d, t, witness=witness)
                    tag = "d{} T{} b{} f{}{}".format(d, t, bit, frame, " +w" if witness else "")
                    phys = bit ^ frame

                    ok_shape = rec["detectors"].shape == (shots, t, d - 1)
                    check(ok_shape, "shape   " + tag, str(rec["detectors"].shape))
                    check(rec["detectors"].sum() == 0, "detectors==0  " + tag,
                          "sum={}".format(int(rec["detectors"].sum())))
                    check(rec["final_detectors"].sum() == 0, "final_det==0  " + tag,
                          "sum={}".format(int(rec["final_detectors"].sum())))
                    check(bool((rec["final_data"] == phys).all()), "final_data=={}  {}".format(phys, tag),
                          "mean={:.4f}".format(float(rec["final_data"].mean())))
                    if witness:
                        w = rec["witness"]
                        check(w.shape == (shots, t), "witness shape " + tag, str(w.shape))
                        check(bool((w == phys).all()), "witness=={}  {}".format(phys, tag),
                              "mean={:.4f}".format(float(w.mean())))
    print("    transpiled depth: " + "  ".join(
        "d{}={}-{}".format(d, min(v), max(v)) for d, v in sorted(depths.items())))
    return lines, depths


# ---------------------------------------------------------------------------------------- S2: controls
def stage_controls(backend, lines, distances, rounds_factor, shots, fast=True, n_perm=1000):
    print()
    print("S2  PIPELINE CONTROLS -- Pauli + readout noise from the live target, real ISA circuits")
    print("    plain  -> must be NULL   (a leak here is a false positive in the deployable pipeline)")
    print("    witness-> must be LEAK   (a null here means the pipeline cannot see a leak that is really there)")
    rows = []
    for d in distances:
        t = rounds_factor * d
        line = lines[d]
        nm, counts = pauli_noise_model_from_target(backend, qubits=line)
        for witness in (False, True):
            need = line_length(d, witness)
            layout = line[:need]
            pubs = []
            for bit in (0, 1):
                circ = build_memory_circuit(d, t, bit, frame=0, witness=witness)
                isa = to_isa(circ, backend, initial_layout=layout, optimization_level=1, seed=0)
                pubs.append(run_pubs([isa], shots=shots, noise_model=nm, method="stabilizer",
                                     seed=SEED + 7 * d + bit)[0])
            recs = [bitarrays_to_detectors(p, d, t, witness=witness) for p in pubs]

            x = np.concatenate([recs[0]["detectors"], recs[1]["detectors"]], axis=0)
            if witness:
                # The adversary sees the charged record appended to the transcript, which is what "charged" means.
                # It is one bit per round, so it joins as an extra ancilla column and the array stays
                # (shots, rounds, n_anc + 1) -- the shape every downstream model expects.
                w = np.concatenate([recs[0]["witness"], recs[1]["witness"]], axis=0)[:, :, None]
                x = np.concatenate([x, w.astype(x.dtype)], axis=2)
            y = np.concatenate([np.zeros(shots, np.uint8), np.ones(shots, np.uint8)])

            res = run_adversary(x, y, seed=SEED, n_boot=200, fast=fast, n_perm=n_perm)
            best = res["best"]
            dens = float(defect_count(recs[0]["detectors"]).mean() / (t * (d - 1)))
            verdict = "LEAK" if best.get("clears_null_floor") else "null"
            arm = "witness" if witness else "plain"
            print("   [{:7s}] d={:2d} T={:2d}  density={:.4f}  TV_lb={:.4f} [{:.4f},{:.4f}]  floor={:.4f}  "
                  "perm_p={:.4f} -> {}".format(
                      arm, d, t, dens, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
                      best["tv_null_floor_95"], best["tv_perm_p"], verdict))
            rows.append({"arm": arm, "distance": d, "rounds": t, "density": dens,
                         "tv_lower": best["tv_lower"], "tv_lower_ci95": list(best["tv_lower_ci95"]),
                         "tv_null_floor_95": best["tv_null_floor_95"], "tv_perm_p": best["tv_perm_p"],
                         "leak": bool(best.get("clears_null_floor")), "noise_terms": counts})

            if witness:
                check(bool(best.get("clears_null_floor")) and best["tv_lower"] > 0.5,
                      "positive control leaks  d={}".format(d), "TV_lb={:.4f}".format(best["tv_lower"]))
            else:
                check(not best.get("clears_null_floor"),
                      "negative control null   d={}".format(d),
                      "TV_lb={:.4f} p={:.4f}".format(best["tv_lower"], best["tv_perm_p"]))
                check(0.0 < dens < 0.40, "detector density sane   d={}".format(d), "{:.4f}".format(dens))
    return rows


# ---------------------------------------------------------------------------------------- S3: leak physics
def stage_damping(backend, lines, distances, rounds_factor, shots):
    print()
    print("S3  LEAK PHYSICS THROUGH THE QISKIT PATH -- density matrix, real thermal relaxation, pre-layout")
    print("    cross-checks the Qiskit path against repcode_sim's independent trajectory simulator")
    from qiskit_aer.noise import NoiseModel, thermal_relaxation_error

    target = backend.target

    def dur(op, default):
        try:
            vals = [p.duration for p in target[op].values() if p is not None and p.duration is not None]
            return float(np.median(vals)) if vals else default
        except Exception:
            return default

    d_2q = dur("cz", 68e-9)
    d_meas = dur("measure", 2652e-9)
    d_reset = dur("reset", 2684e-9)

    rows = []
    for d in distances:
        n_virtual = line_length(d, witness=False)
        if n_virtual > 12:
            print("   d={:2d}: skipped -- {} qubits is past what a density matrix affords here".format(d, n_virtual))
            continue
        t = rounds_factor * d
        line = lines[d]
        dev, prov = DeviceNoise.from_backend(backend, line, name="{}:d{}".format(backend.name, d),
                                             return_provenance=True)
        t1_s = dev.T1_us * 1e-6
        t2_s = t1_s                          # conservative: T2 is not exposed by the Target; T2 = T1 is a floor

        # Aer applies noise only on instructions. The circuit is NOT scheduled, so the data qubits accrue no
        # relaxation while they idle through the ancilla measure and reset -- which on this backend is 5.3 us of a
        # 5.5 us round. Comparing raw densities would therefore compare two different physical situations. The
        # cross-check is run at MATCHED exposure instead: a DeviceNoise whose round is only the two CX layers, with
        # every Pauli and readout channel switched off, so the two independent implementations see the same gamma.
        err_1q = thermal_relaxation_error(t1_s, t2_s, d_2q)
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(err_1q.tensor(err_1q), ["cx", "cz", "ecr"])

        matched = DeviceNoise(name="{}:matched-exposure".format(dev.name), T1_us=dev.T1_us,
                              t_2q_ns=d_2q * 1e9, t_meas_ns=0.0, t_reset_ns=0.0, t_idle_extra_ns=0.0)

        dens, ref = {}, {}
        for bit in (0, 1):
            circ = build_memory_circuit(d, t, bit, frame=0, witness=False)
            pub = run_pubs([circ], shots=shots, noise_model=nm, method="density_matrix",
                           seed=SEED + 11 * d + bit)[0]
            rec = bitarrays_to_detectors(pub, d, t, witness=False)
            dens[bit] = float(defect_count(rec["detectors"]).mean() / (t * (d - 1)))
            r = RepCodeMemory(d, t, matched, seed=SEED + 13 * d + bit).sample(bit, shots)
            ref[bit] = float(defect_count(r["detectors"]).mean() / (t * (d - 1)))

        # And the number that actually matters for the experiment: the same code under the FULL round, where the
        # idle window is included. The gap between `matched` and `full` is not an error -- it is the finding.
        full = {}
        for bit in (0, 1):
            r = RepCodeMemory(d, t, dev, seed=SEED + 19 * d + bit).sample(bit, shots)
            full[bit] = float(defect_count(r["detectors"]).mean() / (t * (d - 1)))

        print("   d={:2d} T={:2d}  T1={:.1f}us   gate-only exposure {:.0f}ns/round -> gamma={:.2e}".format(
            d, t, dev.T1_us, matched.t_round_ns, matched.gamma_down))
        print("        matched exposure:  aer 0L/1L = {:.4f}/{:.4f}   repcode_sim = {:.4f}/{:.4f}".format(
            dens[0], dens[1], ref[0], ref[1]))
        print("        full round ({:.0f}ns, gamma={:.2e}):  repcode_sim = {:.4f}/{:.4f}   <- the predicted "
              "experiment".format(dev.t_round_ns, dev.gamma_down, full[0], full[1]))

        rows.append({"distance": d, "rounds": t, "T1_us": dev.T1_us,
                     "matched_exposure_ns": matched.t_round_ns, "matched_gamma": matched.gamma_down,
                     "full_round_ns": dev.t_round_ns, "full_gamma": dev.gamma_down,
                     "aer_density": dens, "repcode_sim_density_matched": ref,
                     "repcode_sim_density_full": full, "provenance": prov})

        # Sign: the |1_L> class sits in the damping-preferred direction, so it must carry the higher density.
        check(dens[1] > dens[0] and ref[1] > ref[0], "damping asymmetry sign agrees  d={}".format(d),
              "aer d1-d0={:+.5f}  sim d1-d0={:+.5f}".format(dens[1] - dens[0], ref[1] - ref[0]))
        both = np.array([dens[1] - dens[0], ref[1] - ref[0]])
        if both.min() > 0:
            ratio = both.max() / both.min()
            check(ratio < 2.5, "damping asymmetry size agrees at matched exposure  d={}".format(d),
                  "ratio={:.2f}x".format(ratio))
        else:
            check(False, "damping asymmetry size agrees at matched exposure  d={}".format(d),
                  "one simulator saw no asymmetry: aer={:+.5f} sim={:+.5f}".format(both[0], both[1]))

    if rows:
        r = rows[0]
        amp = ((r["repcode_sim_density_full"][1] - r["repcode_sim_density_full"][0]) /
               max(r["repcode_sim_density_matched"][1] - r["repcode_sim_density_matched"][0], 1e-12))
        print()
        print("   NOTE: the full round is {:.0f}x the gate-only exposure, and the predicted state-dependent signal "
              "grows with it by ~{:.0f}x.".format(r["full_round_ns"] / r["matched_exposure_ns"], amp))
        print("   The leak E1 measures is therefore dominated by data qubits IDLING through ancilla measurement "
              "and reset, not by the gates.")
        print("   That is an architectural statement about the syndrome-extraction cycle, and it is the quantity "
              "a faster readout would change.")
    return rows


# ---------------------------------------------------------------------------------------- S4: machine time
def stage_time(backend, lines, distances, rounds_factor, shots, rep_delay_us, usage=None):
    print()
    print("S4  MACHINE TIME -- from the live target's instruction durations, not a preset")
    target = backend.target

    def dur(op):
        try:
            vals = [p.duration for p in target[op].values() if p is not None and p.duration is not None]
            return float(np.median(vals)) if vals else None
        except Exception:
            return None

    d_meas, d_reset = dur("measure"), dur("reset")
    d_1q = dur("sx") or 32e-9
    d_2q = dur("cz") or dur("ecr") or dur("cx") or 100e-9
    print("   measured durations:  measure={:.0f}ns  reset={:.0f}ns  1q={:.0f}ns  2q={:.0f}ns".format(
        (d_meas or 0) * 1e9, (d_reset or 0) * 1e9, d_1q * 1e9, d_2q * 1e9))

    # A syndrome round is: reset(ancilla) | 2 CX layers | measure(ancilla). The two CX layers do not commute so
    # they serialise; everything else within a layer is parallel across the line.
    t_round_s = (d_reset or 0) + 2 * (d_2q + 2 * d_1q) + (d_meas or 0)
    print("   modelled syndrome round = reset + 2 CX layers + measure = {:.0f} ns".format(t_round_s * 1e9))

    rows = []
    for name, tier in sorted(TIERS.items()):
        jobs = plan(tier["distances"], rounds_factor, tier["shots"])
        repeats = {"minimal": 1, "standard": 2, "full": 3}.get(name, 1)
        circ_s = 0.0
        for j in jobs:
            circuit_s = j["rounds"] * t_round_s + (d_meas or 0)
            circ_s += j["shots"] * circuit_s
        delay_s = sum(j["shots"] for j in jobs) * rep_delay_us * 1e-6
        total_one = circ_s + delay_s
        rows.append({"tier": name, "circuits": len(jobs), "repeats": repeats,
                     "shots_total": sum(j["shots"] for j in jobs) * repeats,
                     "execution_s": circ_s * repeats, "rep_delay_s": delay_s * repeats,
                     "total_s": total_one * repeats, "total_min": total_one * repeats / 60.0,
                     "rep_delay_us": rep_delay_us})
        print("   {:9s} {:3d} circuits x{} repeats  execution={:6.1f}s  inter-shot delay={:7.1f}s  "
              "TOTAL={:6.2f} min".format(name, len(jobs), repeats, circ_s * repeats, delay_s * repeats,
                                         total_one * repeats / 60.0))

    frac = rows[0]["rep_delay_s"] / max(rows[0]["total_s"], 1e-9)
    print("   the inter-shot delay is {:.0f}% of the cost at rep_delay={:.0f}us; the circuits themselves are the "
          "small term".format(100 * frac, rep_delay_us))

    if usage:
        remaining_min = usage.get("usage_remaining_seconds", 0) / 60.0
        limit_min = usage.get("usage_limit_seconds", 0) / 60.0
        print()
        print("   ALLOCATION (read from the API, not assumed):")
        print("     limit {:.1f} min per period   consumed {:.1f} min   REMAINING {:.1f} min".format(
            limit_min, usage.get("usage_consumed_seconds", 0) / 60.0, remaining_min))
        print("     period ends {}".format(usage.get("usage_period", {}).get("end_time")))
        for r in rows:
            fits = "fits" if r["total_min"] <= remaining_min else "DOES NOT FIT in what remains"
            print("     {:9s} {:6.2f} min -> {}".format(r["tier"], r["total_min"], fits))
    return rows, {"t_round_s": t_round_s, "measure_s": d_meas, "reset_s": d_reset,
                  "one_qubit_s": d_1q, "two_qubit_s": d_2q}


# ---------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_cleveland")
    ap.add_argument("--instance", default=None)
    ap.add_argument("--tier", default="minimal", choices=sorted(TIERS))
    ap.add_argument("--distances", type=int, nargs="+", default=None,
                    help="override the tier's distances for the SIMULATION stages (S4 always prices every tier)")
    ap.add_argument("--rounds-factor", type=int, default=1)
    ap.add_argument("--shots", type=int, default=2000, help="simulator shots per circuit")
    ap.add_argument("--struct-shots", type=int, default=200,
                    help="S1 needs few shots: noiseless observables are constants, not distributions")
    ap.add_argument("--rep-delay-us", type=float, default=250.0)
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 4], choices=[1, 2, 3, 4])
    ap.add_argument("--full-zoo", action="store_true", help="include the MLP adversary in S2")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(HERE, "simulate_submission.json"))
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(instance=args.instance) if args.instance else QiskitRuntimeService()
    backend = service.backend(args.backend)
    try:
        usage = service.usage()
    except Exception:
        usage = None

    distances = args.distances or TIERS[args.tier]["distances"]
    sim_distances = [d for d in distances if d <= 11]
    if sim_distances != list(distances):
        print("note: simulating d={} only; larger distances are priced in S4 but not simulated here".format(
            sim_distances))

    print("=" * 100)
    print("SIMULATOR DRESS REHEARSAL -- backend {} ({} qubits, {})".format(
        backend.name, backend.num_qubits, getattr(backend, "processor_type", None)))
    print("no QPU time is consumed by this script; only the backend's metadata and calibration are read")
    print("=" * 100)

    out = {"backend": backend.name, "num_qubits": backend.num_qubits,
           "processor_type": getattr(backend, "processor_type", None),
           "usage": usage, "config": vars(args), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    lines = {}
    if 1 in args.stages:
        lines, depths = stage_structure(backend, sim_distances, args.rounds_factor, args.struct_shots)
        out["depths"] = {str(k): {"min": min(v), "max": max(v)} for k, v in depths.items()}
    else:
        for d in sim_distances:
            lines[d] = select_line(backend, d, witness=True, seed=0)[0]
    out["lines"] = {str(k): v for k, v in lines.items()}

    if 2 in args.stages:
        out["controls"] = stage_controls(backend, lines, sim_distances, args.rounds_factor, args.shots,
                                         fast=not args.full_zoo, n_perm=args.n_perm)
    if 3 in args.stages:
        out["damping"] = stage_damping(backend, lines, sim_distances, args.rounds_factor, args.shots)
    if 4 in args.stages:
        rows, timing = stage_time(backend, lines, sim_distances, args.rounds_factor, args.shots,
                                  args.rep_delay_us, usage=usage)
        out["time"] = rows
        out["timing_model"] = timing

    print()
    print("=" * 100)
    if _FAILURES:
        print("{} checks, {} FAILED: {}".format(_CHECKS[0], len(_FAILURES), "; ".join(sorted(set(_FAILURES)))))
        print("DO NOT SUBMIT.")
    else:
        print("{} checks, all passed. The deployable path is validated end to end on the simulator.".format(
            _CHECKS[0]))
    print("=" * 100)

    out["checks"] = _CHECKS[0]
    out["failures"] = _FAILURES
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print("frozen -> {}".format(args.out))
    raise SystemExit(1 if _FAILURES else 0)


if __name__ == "__main__":
    main()
