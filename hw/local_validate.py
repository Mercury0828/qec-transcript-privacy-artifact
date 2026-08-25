"""
Validation suite for the whole hw/ pipeline -- run before every machine session. The gate on QPU time.

The checks are ordered by what they protect against:

  T1-T3  the hardware circuit really is a repetition-code memory, and the extractor really reproduces the
         simulator's transcript convention. A silent noiseless transcript is the tightest available test of both:
         any wiring, ordering, or bit-endianness error shows up as spurious detection events.
  T4     the charged-witness arm works. This is the POSITIVE control. A null result from the honest arm is only
         believable if the same measurement chain can see a leak that is definitely there.
  T5     the adversary is never handed the output. Enforced structurally, then asserted.
  T6-T8  the three pre-registered E1 arms behave as predicted on the simulator.
  T9     the decoder is correct on noiseless input.
  T10-11 E2's algebra and its statevector simulator agree, exactly, on the leak order AND its multiplicity. This
         is the strongest check in the suite: two computations with nothing in common except the code definition.
  T10b   the amplitude-damping channel matches its exact analytic solution at gamma > 0. Every other check here
         runs at gamma = 0, so without this one the noise channel the whole experiment is about is untested.
  T12    E3's merge reads the joint logical parity exactly when noiseless, and its honest arm stays silent.
  T13    E1-c's fits recover known parameters from synthetic data, so a calibration run can be trusted.
  T13b   the E4 correlation-footprint estimator recovers a KNOWN decay rate from synthetic data, and
         excludes the separations that are pure noise. Without this it had no ground truth anywhere.
  T13c   the E4 certificate's algebra is self-consistent, and it reports honestly that a representative
         device FAILS the theorem's own convergence condition rather than quoting an unevaluated bound.
  T14    the E2 and E3 hardware circuits reproduce their noiseless predictions -- the merge reads the
         joint parity exactly, and a CSS memory's transcript is silent once the code state is established.

Usage:  python local_validate.py
"""
from __future__ import annotations

import sys

import numpy as np
from qiskit import transpile
from qiskit.providers.basic_provider import BasicSimulator

import noise as noise_mod
from adversary import run_adversary
from decode import build_matching, logical_error_rate
from qiskit_circuits import (_to_bool_array, add_obs_flip, basic_result_to_pub, bitarrays_to_detectors,
                             build_frame_randomized_pair, build_memory_circuit, line_length,
                             merge_frame_pair)
from repcode_sim import RepCodeMemory, paired_transcripts

SEED = 20260819
FAILURES = []


def check(name, condition, detail=""):
    tag = "PASS" if condition else "FAIL"
    print("  [{}] {}{}".format(tag, name, ("  -- " + detail) if detail else ""))
    if not condition:
        FAILURES.append(name)


def hardware_run(distance, rounds, logical_bit, frame=0, witness=False, shots=64):
    sim = BasicSimulator()
    circ = build_memory_circuit(distance, rounds, logical_bit, frame=frame, witness=witness)
    tcirc = transpile(circ, sim)
    result = sim.run(tcirc, shots=shots, memory=True, seed_simulator=SEED).result()
    pub = basic_result_to_pub(result, tcirc)
    return add_obs_flip(bitarrays_to_detectors(pub, distance, rounds, witness=witness), logical_bit, frame=frame)


def main():
    print("T1-T3  hardware circuit + extractor, noiseless")
    for d, t in ((3, 3), (5, 4), (7, 3)):
        for b in (0, 1):
            out = hardware_run(d, t, b, witness=True)
            check("d={} T={} b={} transcript silent".format(d, t, b),
                  out["detectors"].sum() == 0 and out["final_detectors"].sum() == 0,
                  "det={} final_det={}".format(out["detectors"].sum(), out["final_detectors"].sum()))
            check("d={} T={} b={} output preserved".format(d, t, b),
                  bool(np.all(out["final_data"] == b)) and out["obs_flip"].sum() == 0)
            check("d={} T={} b={} transcript shape".format(d, t, b),
                  out["detectors"].shape == (out["shots"], t, d - 1), str(out["detectors"].shape))

    print("\nT3b  frame randomization is transcript-invisible noiselessly, and the frame is undone at readout")
    for b in (0, 1):
        parts = [hardware_run(5, 4, b, frame=f, witness=False) for f in (0, 1)]
        merged = merge_frame_pair(parts[0], parts[1], b)
        check("b={} frame pair silent".format(b), merged["detectors"].sum() == 0)
        check("b={} frame undone".format(b), merged["obs_flip"].sum() == 0)
        check("b={} frame 1 really flips the physical state".format(b),
              bool(np.all(parts[1]["final_data"] == (1 ^ b))), str(np.unique(parts[1]["final_data"])))

    print("\nT4  charged calibrated witness -- POSITIVE CONTROL")
    for b in (0, 1):
        out = hardware_run(5, 4, b, witness=True)
        check("b={} witness reports Z_bar exactly".format(b), bool(np.all(out["witness"] == b)))

    print("\nT5  the adversary is structurally denied the output")
    x, y, raw = paired_transcripts(5, 5, noise_mod.PRESETS["heron_typical"], 200, SEED)
    check("feature width = rounds*(d-1), no final-readout columns", x.shape[1:] == (5, 4), str(x.shape))
    check("withheld arrays kept out of the feature array",
          all(k in raw["class0"] for k in ("final_data", "final_detectors", "obs_flip")))

    print("\nT6-T8  the three pre-registered arms on the simulator (d=7, T=7)")
    device = noise_mod.PRESETS["heron_typical"]
    arms = {
        "A sym_control  (predict NULL)": (device.symmetrized(), False),
        "B t1_asym      (predict LEAK)": (device, False),
        "C asym+frame   (predict NULL)": (device, True),
    }
    verdicts = {}
    for label, (nz, randomize) in arms.items():
        xa, ya, _ = paired_transcripts(7, 7, nz, 3000, SEED + 5, frame_randomize=randomize)
        res = run_adversary(xa, ya, seed=SEED, n_boot=150, fast=True, n_perm=1000)
        best = res["best"]
        verdicts[label] = best["clears_null_floor"]
        print("     {}  TV_lb={:.4f} [{:.4f},{:.4f}]  null_floor={:.4f}  -> {}".format(
            label, best["tv_lower"], best["tv_lower_ci95"][0], best["tv_lower_ci95"][1],
            best["tv_null_floor_95"], "LEAK" if best["clears_null_floor"] else "null"))
    check("A control is a null", verdicts["A sym_control  (predict NULL)"] is False)
    check("B asymmetric arm leaks", verdicts["B t1_asym      (predict LEAK)"] is True)
    check("C mitigation restores the null", verdicts["C asym+frame   (predict NULL)"] is False)

    print("\nT9  decoder correctness")
    for d in (3, 5, 7):
        res = RepCodeMemory(d, d, noise_mod.IDEAL, seed=SEED).sample(0, 200)
        le = logical_error_rate(res, noise_mod.IDEAL, build_matching(d, d, noise_mod.IDEAL))
        check("d={} noiseless logical error = 0".format(d), le["p_logical"] == 0.0, str(le["p_logical"]))

    print("\nT10  E2 algebra: every code is k=1, validates, and has the expected Z-distance")
    from codes import code_412, repetition_code, rotated_surface_code
    from stabsim import moment_check
    e2_zoo = [(repetition_code(3), 1), (repetition_code(5), 1), (code_412(), 2),
              (rotated_surface_code(3), 3), (rotated_surface_code(5), 5)]
    for code, expected_dz in e2_zoo:
        problems = code.validate()
        check("{} validates".format(code.name), not problems, "; ".join(problems))
        check("{} d_Z = {}".format(code.name, expected_dz), code.leak_order() == expected_dz,
              "got {}".format(code.leak_order()))
        xbar = code.x_logical()
        check("{} Xbar is detector-silent".format(code.name),
              not ((code.z_stabilizers @ xbar) % 2).any() and bool((xbar @ code.z_logical) % 2 == 1))

    print("\nT10b  the damping channel itself, against its exact analytic solution at gamma > 0")
    from stabsim import damping_selftest
    damping = damping_selftest()
    check("excitation follows the two-state master equation from both |0...0> and |1...1>",
          damping["passes"],
          "worst deviation {:.5f} against tolerance {:.5f}, equilibrium {:.3f}".format(
              damping["worst_abs_deviation"], damping["tolerance"], damping["equilibrium"]))

    print("\nT11  E2 moment check: GF(2) algebra and statevectors agree on order AND multiplicity")
    for code, _ in e2_zoo[:4]:
        result = moment_check(code, max_weight=min(code.n, 4))
        multiplicity = result["per_weight"].get(result["d_z"], {}).get("n_differing")
        expected = len(code.charged_supports())
        check("{} first difference at |S| = d_Z".format(code.name),
              result["first_differing_weight"] == result["d_z"],
              "got {}".format(result["first_differing_weight"]))
        check("{} multiplicity matches the algebra".format(code.name), multiplicity == expected,
              "simulator {} vs algebra {}".format(multiplicity, expected))

    print("\nT12  E3 merge/split: noiseless parity exact, honest transcript silent")
    from merge_sim import MergeSplitMemory
    for d in (3, 5):
        for parity in (0, 1):
            for bit_a in (0, 1):
                res = MergeSplitMemory(d, d, d, d, noise_mod.IDEAL, seed=SEED).sample(parity, 64, bit_a=bit_a)
                check("d={} parity={} a={} read exactly".format(d, parity, bit_a), res["p_ls"] == 0.0,
                      str(res["p_ls"]))
                check("d={} parity={} a={} honest transcript silent".format(d, parity, bit_a),
                      res["honest_detectors"].sum() == 0)

    print("\nT13  E1-c analysis round-trips synthetic data with known parameters")
    from characterize import self_test
    recovery = self_test()
    for key, true_value in recovery["truth"].items():
        got = recovery["recovered"][key]
        check("E1-c recovers {} within 2x (worst-qubit aggregation)".format(key),
              0.5 * true_value <= got <= 2.0 * true_value, "truth {:.5f}, got {:.5f}".format(true_value, got))

    print("\nT13b  the E4 correlation-footprint estimator recovers a known decay rate")
    from analyze_e1 import selftest_footprint
    footprint = selftest_footprint()
    check("mu_hat recovers the injected decay within 20%",
          footprint["ratio"] is not None and 0.8 <= footprint["ratio"] <= 1.2,
          "truth {:.3f}, got {}".format(footprint["mu_true"],
                                        "None" if footprint["mu_hat"] is None else round(footprint["mu_hat"], 4)))
    check("unresolvable separations are excluded from the fit",
          footprint["n_points"] is not None and footprint["n_points"] <= 8,
          "fitted on {} separations".format(footprint["n_points"]))

    print("\nT13c  E4 certificate: the solved eps_0 threshold sits exactly at the Kotecky-Preiss boundary")
    from certificate import evaluate, polymer_activity, required_eps0
    for degree, c_blk, k_rod in ((12, 1.0, 1.0), (8, 2.0, 0.5), (20, 0.5, 4.0)):
        threshold = required_eps0(degree, c_blk=c_blk, k_rod=k_rod)
        _, _, activity = polymer_activity(threshold, degree, c_blk=c_blk, k_rod=k_rod)
        check("degree={} c_blk={} K_rod={}: e*a = 1 at the solved threshold".format(degree, c_blk, k_rod),
              abs(np.e * activity - 1.0) < 1e-9, "e*a = {:.9f}".format(np.e * activity))
    ideal_report = evaluate(noise_mod.IDEAL, distance=11, rounds=11)
    check("a noiseless device converges", ideal_report["converges"] is True)
    check("a noiseless device has eps_0 = 0", ideal_report["eps_0"] == 0.0)
    real_report = evaluate(noise_mod.PRESETS["heron_typical"], distance=11, rounds=11)
    check("a representative device does NOT converge, and says so",
          real_report["converges"] is False,
          "e*a = {:.2f}, eps_0 is {:.1f}x the requirement".format(
              real_report["kotecky_preiss_ea"], real_report["eps_0_excess_factor"]))

    print("\nT14  E2/E3 hardware circuits, noiseless  (--slow adds the 17-qubit surface-code case)")
    from qiskit_circuits import build_css_memory_circuit, build_merge_split_circuit

    def run_pub(circ, shots=16):
        sim = BasicSimulator()
        tcirc = transpile(circ, sim)
        return basic_result_to_pub(sim.run(tcirc, shots=shots, memory=True, seed_simulator=SEED).result(), tcirc)

    for d in (3, 5):
        for parity in (0, 1):
            for bit_a in (0, 1):
                pub = run_pub(build_merge_split_circuit(d, 2, 3, 2, parity, bit_a))
                reports = np.array([_to_bool_array(getattr(pub.data, "m{}".format(t)))[:, :d].sum(axis=1) % 2
                                    for t in range(3)])
                splits = np.concatenate([_to_bool_array(getattr(pub.data, "s{}".format(t))) for t in range(4)],
                                        axis=1)
                check("E3 d={} parity={} a={} read exactly".format(d, parity, bit_a),
                      bool((reports == parity).all()))
                check("E3 d={} parity={} a={} split phase silent".format(d, parity, bit_a), not splits.any())

    slow = "--slow" in sys.argv
    css_cases = [(repetition_code(3), 3, 2)] + ([(rotated_surface_code(3), 3, 2)] if slow else [])
    for code, rounds, burn in css_cases:
        for b in (0, 1):
            pub = run_pub(build_css_memory_circuit(code, rounds, b, prep="post_burn", burn_in=burn), shots=8)
            sequence = np.stack(
                [_to_bool_array(getattr(pub.data, "burn{}".format(k))) for k in range(burn)]
                + [_to_bool_array(getattr(pub.data, "r{}".format(t))) for t in range(rounds)], axis=1)
            detectors = sequence[:, 1:, :] ^ sequence[:, :-1, :]
            check("E2 {} b={} detectors silent after burn-in".format(code.name, b), detectors.sum() == 0,
                  "sum={}".format(detectors.sum()))
    if not slow:
        print("     (skipped the 17-qubit rotated_surface_d3 case; rerun with --slow to include it)")

    print("\nqubit line lengths required on the device:")
    for d in (3, 5, 7, 9, 11, 15, 21):
        print("   d={:2d}: {:2d} qubits ({} with the witness ancilla)".format(
            d, line_length(d), line_length(d, witness=True)))

    print("\n{} check(s) failed".format(len(FAILURES)) if FAILURES else "\nALL CHECKS PASSED")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
