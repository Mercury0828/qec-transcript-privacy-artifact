"""
E1 device-noise model -- the channels that decide whether H1* (backbone blindness) survives on real hardware.

The transcript-privacy theorem assumes the honest backbone acts SCALARLY on the code space (H1*). A physical device
breaks that assumption exactly when a noise channel is *logical-state dependent* in the basis the code is stored in.
For a Z-basis repetition-code memory the logical basis IS the physical computational basis, so the following channels
are state dependent by construction:

  * amplitude damping (T1): |1> -> |0> at rate gamma_down, |0> -> |1> only at the (small) thermal rate gamma_up.
    A |1_L> = |1...1> memory therefore emits detection events that a |0_L> = |0...0> memory does not. This is the
    dominant predicted leak and the reason E1 is run on a repetition code first.
  * asymmetric readout (p10 != p01), itself largely an ancilla-T1 effect during the ~1 us measurement.
  * excitation-dependent two-qubit gate error (static-ZZ / crosstalk): a gate is worse when its partner is excited.
  * leakage out of the computational subspace, reachable from |1> but not from |0>.

and the following are NOT state dependent, and serve as the control arm (H1* holds, predicted AUC = 1/2):

  * symmetric bit-flip / depolarizing noise on data and ancillas,
  * symmetric readout error.

Numbers below are REPRESENTATIVE public-order-of-magnitude values for IBM Eagle/Heron-class hardware, used only to
size the experiment before machine time is spent. from_backend() replaces every one of them with the actual
calibration of the actual device, and the paper must report the from_backend values, never these.

RED-FLAG: pre-registration artifact. These presets are frozen BEFORE hardware data is taken (see hw/README.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace


def _p_decay(t_ns, T_us):
    """Probability of a T1 relaxation event over t_ns nanoseconds. Returns 0 for a non-positive/infinite T1."""
    if T_us is None or T_us <= 0 or math.isinf(T_us):
        return 0.0
    return 1.0 - math.exp(-(t_ns * 1e-3) / T_us)


@dataclass(frozen=True)
class DeviceNoise:
    """Per-round noise budget for a Z-basis repetition-code memory. Probabilities are per round unless noted."""

    name: str = "custom"

    # --- coherence + timing (the state-dependent arm) ---
    T1_us: float = math.inf          # data/ancilla relaxation time -- from_backend stores the line MINIMUM
    T1_us_mean: float = None         # mean over the line; see the note on gamma_down below
    n_thermal: float = 0.0           # residual thermal population; gamma_up = n_thermal * gamma_down
    t_2q_ns: float = 0.0             # one two-qubit gate
    t_meas_ns: float = 0.0           # ancilla measurement
    t_reset_ns: float = 0.0          # ancilla reset
    t_idle_extra_ns: float = 0.0     # any further per-round idle on the data qubits

    # --- Pauli-twirled (state-independent) arm ---
    p_2q: float = 0.0                # bit-flip weight per two-qubit gate, per participant
    p_idle_sym: float = 0.0          # symmetric data bit-flip per round, on top of T1
    p_reset_residual: float = 0.0    # ancilla left in |1> after reset

    # --- readout ---
    p_ro_01: float = 0.0             # P(report 1 | qubit is |0>)
    p_ro_10: float = 0.0             # P(report 0 | qubit is |1>)  -- asymmetric on real hardware

    # --- excitation-dependent (crosstalk) arm ---
    p_exc_ancilla: float = 0.0       # extra ancilla flip per two-qubit gate whose DATA partner is excited
    p_exc_data: float = 0.0          # extra data flip per round, per excited nearest neighbour

    # --- leakage arm ---
    p_leak: float = 0.0              # |1> -> |2> per round (unreachable from |0>)
    p_seep: float = 0.0              # |2> -> computational subspace per round

    # ---------- derived quantities ----------
    @property
    def t_round_ns(self):
        """Data-qubit wall-clock exposure per syndrome-extraction round (2 CNOT layers + measure + reset)."""
        return 2 * self.t_2q_ns + self.t_meas_ns + self.t_reset_ns + self.t_idle_extra_ns

    @property
    def gamma_down(self):
        """P(|1> -> |0>) on a data qubit over one full round, at the line's WORST T1.

        `from_backend` sets `T1_us` to the minimum over the line, so this is a per-round upper bound driven by one
        qubit, not the rate a typical data qubit sees. That is the right choice for the E4 certificate, which has
        to hold for the whole line -- and the wrong one for predicting a mean detector density. Use
        `gamma_down_mean` for the latter.

        This distinction is not academic. Across the fourteen ibm_cleveland lines measured in E1, `gamma_down`
        spans 3.9x while `gamma_down_mean` spans only 1.5x: almost all of the apparent variation between lines is
        one bad qubit each, not a difference in the damping a typical data qubit experiences. Regressing anything
        against `gamma_down` therefore regresses against outlier T1, and will find a relationship that is not the
        physical one.
        """
        return _p_decay(self.t_round_ns, self.T1_us)

    @property
    def gamma_down_mean(self):
        """P(|1> -> |0>) per round at the line's MEAN T1 -- the effective rate for detector-density predictions."""
        if self.T1_us_mean is None:
            return self.gamma_down
        return _p_decay(self.t_round_ns, self.T1_us_mean)

    @property
    def gamma_up(self):
        """P(|0> -> |1>) on a data qubit over one full round (thermal)."""
        return self.n_thermal * self.gamma_down

    @property
    def asymmetry(self):
        """gamma_down - gamma_up: the per-qubit, per-round budget of logical-state-DEPENDENT detection events.

        This single number is the H1* violation rate for the dominant channel. The theorem's exp(-Theta(d)) bound
        describes the honest transcript only if this is driven to zero; on hardware it is not, which is E1's point.
        """
        return self.gamma_down - self.gamma_up

    def summary(self):
        out = asdict(self)
        out.update(
            t_round_ns=self.t_round_ns,
            gamma_down=self.gamma_down,
            gamma_down_mean=self.gamma_down_mean,
            gamma_up=self.gamma_up,
            asymmetry=self.asymmetry,
        )
        return out

    def symmetrized(self, name_suffix="+sym"):
        """Control arm: same total error budget, every channel made logical-state INDEPENDENT.

        T1 is replaced by a symmetric bit-flip of the same per-round rate, readout asymmetry is averaged, and the
        excitation-dependent and leakage arms are switched off. H1* holds for this device, so the theorem predicts
        AUC = 1/2 at every distance. A separation the adversary finds here is a pipeline bug, not physics.
        """
        p_sym = 0.5 * (self.gamma_down + self.gamma_up)
        p_ro = 0.5 * (self.p_ro_01 + self.p_ro_10)
        return replace(
            self,
            name=self.name + name_suffix,
            T1_us=math.inf,
            n_thermal=0.0,
            p_idle_sym=self.p_idle_sym + p_sym,
            p_ro_01=p_ro,
            p_ro_10=p_ro,
            p_exc_ancilla=0.0,
            p_exc_data=0.0,
            p_leak=0.0,
            p_seep=0.0,
        )

    @staticmethod
    def from_backend(backend, qubits, name=None, n_thermal=0.01, return_provenance=False):
        """Build the noise budget from a live IBM backend calibration over the chosen physical qubit line.

        TARGET FIRST, properties() ONLY AS A FALLBACK. IBM Quantum Platform on IBM Cloud exposes calibration
        through `backend.target`; the older `backend.properties()` object is deprecated and is missing on some
        backends. Reading `target` first means a machine-time run does not die on its first call. The one thing
        `target` does NOT carry is the READOUT ASYMMETRY -- it has a single `measure` error per qubit, where
        `properties()` had prob_meas0_prep1 and prob_meas1_prep0 separately. That asymmetry is precisely one of the
        logical-state-dependent channels this experiment is about, so when only the symmetric number is available
        the provenance record says so and the E1-c battery must supply the real one.

        Conservative (worst-qubit) aggregation throughout: the H1* violation is dominated by the worst qubit on the
        line, so a median would understate it.

        Returns the DeviceNoise, or (DeviceNoise, provenance) when `return_provenance` is set. Freeze both.
        """
        target = backend.target
        qubits = list(qubits)
        qset = set(qubits)
        provenance = {"source": "target", "readout_asymmetry_measured": False, "missing": [], "notes": []}

        # ---- T1 -------------------------------------------------------------------------------------
        t1s = []
        for q in qubits:
            value = None
            try:
                qp = target.qubit_properties[q]
                value = getattr(qp, "t1", None)
            except Exception:
                value = None
            if value:
                t1s.append(value * 1e6)                                  # seconds -> us
        if not t1s:
            provenance["missing"].append("T1")

        # ---- readout error and duration --------------------------------------------------------------
        ro01, ro10, tmeas = [], [], []
        legacy = None
        try:
            legacy = backend.properties()
        except Exception:
            legacy = None

        for q in qubits:
            asym = None
            if legacy is not None:
                try:
                    asym = (legacy.qubit_property(q, "prob_meas1_prep0")[0],
                            legacy.qubit_property(q, "prob_meas0_prep1")[0])
                except Exception:
                    asym = None
            if asym is not None:
                ro01.append(asym[0])
                ro10.append(asym[1])
                provenance["readout_asymmetry_measured"] = True
            elif "measure" in target.operation_names:
                inst = target["measure"].get((q,))
                err = getattr(inst, "error", None)
                if err is not None:
                    ro01.append(err)                                     # symmetric stand-in for both directions
                    ro10.append(err)
            if "measure" in target.operation_names:
                inst = target["measure"].get((q,))
                dur = getattr(inst, "duration", None)
                if dur is not None:
                    tmeas.append(dur * 1e9)                              # seconds -> ns
        if not provenance["readout_asymmetry_measured"]:
            provenance["notes"].append(
                "readout asymmetry not available from the backend; p_ro_01 = p_ro_10 here is a symmetric "
                "stand-in and UNDERSTATES a logical-state-dependent channel. Measure it with characterize.py.")

        # ---- two-qubit gates -------------------------------------------------------------------------
        two_q = []
        for gate in ("cz", "ecr", "cx"):
            if gate not in target.operation_names:
                continue
            for key, inst in target[gate].items():
                if inst is None or key is None or not qset.issuperset(key):
                    continue
                if inst.error is not None and inst.duration is not None:
                    two_q.append((inst.error, inst.duration * 1e9))
        if not two_q:
            provenance["missing"].append("two-qubit gate error/duration on this line")
        p2 = max((e for e, _ in two_q), default=0.0)
        t2q = max((t for _, t in two_q), default=0.0)

        # ---- reset ------------------------------------------------------------------------------------
        reset_ns = 0.0
        if "reset" in target.operation_names:
            reset_ns = max(
                (inst.duration * 1e9 for key, inst in target["reset"].items()
                 if inst is not None and inst.duration is not None and key is not None and qset.issuperset(key)),
                default=0.0,
            )
        if reset_ns == 0.0:
            provenance["missing"].append("reset duration")

        device = DeviceNoise(
            name=name or "{}:q{}-q{}".format(backend.name, qubits[0], qubits[-1]),
            T1_us=min(t1s) if t1s else math.inf,
            T1_us_mean=(sum(t1s) / len(t1s)) if t1s else None,
            n_thermal=n_thermal,       # not reported by the backend -- measure it (E1-c)
            t_2q_ns=t2q,
            t_meas_ns=max(tmeas) if tmeas else 0.0,
            t_reset_ns=reset_ns,
            p_2q=p2 / 2.0,             # split the two-qubit error budget over the two participants
            p_idle_sym=0.0,
            p_reset_residual=0.0,      # measure it (E1-c)
            p_ro_01=max(ro01) if ro01 else 0.0,
            p_ro_10=max(ro10) if ro10 else 0.0,
            p_exc_ancilla=0.0,         # measure it (E1-c)
            p_exc_data=0.0,
            p_leak=0.0,                # measure it (E1-c)
            p_seep=0.0,
        )
        provenance["unmeasured_defaults"] = ["n_thermal", "p_reset_residual", "p_exc_ancilla", "p_exc_data",
                                             "p_leak", "p_seep"]
        return (device, provenance) if return_provenance else device


# --------------------------------------------------------------------------------------------------------------
# Frozen presets, used ONLY to size the experiment before machine time. Replace with from_backend() on the device.
# --------------------------------------------------------------------------------------------------------------

IDEAL = DeviceNoise(name="ideal")

# Representative Eagle-class (r3): ~560 ns ECR, ~1.4 us readout, ~4 us unconditional reset, T1 ~ 150 us.
EAGLE_TYPICAL = DeviceNoise(
    name="eagle_typical",
    T1_us=150.0,
    n_thermal=0.015,
    t_2q_ns=560.0,
    t_meas_ns=1400.0,
    t_reset_ns=4000.0,
    p_2q=5.0e-3,
    p_idle_sym=0.0,
    p_reset_residual=5.0e-3,
    p_ro_01=8.0e-3,
    p_ro_10=2.2e-2,
    p_exc_ancilla=1.0e-3,
    p_exc_data=2.0e-4,
    p_leak=5.0e-4,
    p_seep=1.0e-1,
)

# Representative Heron-class (r2): ~68 ns CZ, ~1.2 us readout, ~1 us reset, T1 ~ 250 us.
HERON_TYPICAL = DeviceNoise(
    name="heron_typical",
    T1_us=250.0,
    n_thermal=0.010,
    t_2q_ns=68.0,
    t_meas_ns=1200.0,
    t_reset_ns=1000.0,
    p_2q=1.5e-3,
    p_idle_sym=0.0,
    p_reset_residual=2.0e-3,
    p_ro_01=6.0e-3,
    p_ro_10=1.5e-2,
    p_exc_ancilla=5.0e-4,
    p_exc_data=1.0e-4,
    p_leak=2.0e-4,
    p_seep=1.0e-1,
)

PRESETS = {p.name: p for p in (IDEAL, EAGLE_TYPICAL, HERON_TYPICAL)}
