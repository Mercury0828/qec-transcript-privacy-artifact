"""
E1 simulator -- exact classical Monte Carlo for a Z-basis repetition-code memory.

WHY THIS IS EXACT, NOT TWIRLED. A distance-d bit-flip repetition code stores its logical qubit in the physical
computational basis: |0_L> = |0...0>, |1_L> = |1...1>. The syndrome-extraction circuit is CNOTs from data onto
reset ancillas followed by ancilla measurement, and every gate in it maps computational basis states to
computational basis states. Under bit-flip, amplitude-damping, leakage and readout noise the state therefore never
leaves the computational basis and the whole memory is a classical Markov chain on (d + (d-1)) bits plus a leakage
flag per data qubit. Simulating that chain is exact for this noise class -- no Pauli twirl, no stabilizer-simulator
restriction. That is what lets us keep amplitude damping *state dependent*, which is the entire point of E1: a
stabilizer simulator would have to twirl T1 into a symmetric bit-flip and would destroy the effect being measured.

WHAT THE ADVERSARY SEES. sample() returns the transcript split into two disjoint parts, and the split is enforced
here rather than left to the caller:

    result["detectors"]        (shots, rounds, d-1)  -- ADVERSARY-VISIBLE non-output transcript U
    result["final_detectors"]  (shots, d-1)          -- WITHHELD (derived from the final data readout)
    result["final_data"]       (shots, d)            -- WITHHELD (this is the output Y)
    result["obs_flip"]         (shots,)              -- WITHHELD (used by us to price the mitigation)

Only "detectors" may ever be handed to adversary.py. The final data readout is the computation's answer; the paper's
threat model gives the adversary the telemetry and denies it the answer.

ROUND MODEL. Per round: (1) data-qubit idle for the full round duration t_round -- T1 down/up, symmetric bit-flip,
excitation-dependent neighbour flip, leakage; (2) ancilla reset with residual excitation; (3) CNOT layer a
(data i -> ancilla i) with gate noise; (4) CNOT layer b (data i+1 -> ancilla i) with gate noise; (5) ancilla readout
with asymmetric assignment error. Folding the round's whole T1 exposure into step (1) rather than spreading it over
the sub-round timeline shifts results only at O(gamma^2) and keeps the per-round rate -- the quantity that matters --
exact. Ancilla relaxation during the ~1 us measurement is absorbed into p_ro_10, which is how the hardware reports it.

RED-FLAG: this is a pre-machine-time sizing tool. It predicts what E1 should see; it is not evidence about any device.
"""
from __future__ import annotations

import numpy as np

from noise import DeviceNoise


class RepCodeMemory:
    """Distance-d bit-flip repetition-code memory, T rounds, mid-circuit ancilla measurement and reset.

    Layout is a line of 2d-1 physical qubits, data and ancilla alternating:

        D0  A0  D1  A1  D2  ...  A(d-2)  D(d-1)

    Ancilla A_i measures the stabilizer Z_{D_i} Z_{D_{i+1}}. The logical operator is Z_bar = Z_{D_0}.
    """

    def __init__(self, distance, rounds, noise: DeviceNoise, seed=None):
        if distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be an odd integer >= 3")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.d = int(distance)
        self.T = int(rounds)
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ layout
    @property
    def n_ancilla(self):
        return self.d - 1

    def physical_qubits(self, line):
        """Split an ordered line of 2d-1 physical qubit indices into (data, ancilla) lists."""
        line = list(line)
        if len(line) != 2 * self.d - 1:
            raise ValueError("need exactly {} physical qubits for d={}".format(2 * self.d - 1, self.d))
        return line[0::2], line[1::2]

    # ------------------------------------------------------------------ helpers
    def _flip(self, bits, prob, mask=None):
        """In-place independent bit flips with probability `prob` (scalar or array), optionally gated by `mask`."""
        if np.all(prob == 0.0):
            return
        draw = self.rng.random(bits.shape) < prob
        if mask is not None:
            draw &= mask
        bits ^= draw

    def _readout(self, bits, leaked=None):
        """Apply asymmetric assignment error. A leaked qubit is reported as a uniformly random bit."""
        nz = self.noise
        out = bits.copy()
        flip01 = (bits == 0) & (self.rng.random(bits.shape) < nz.p_ro_01)
        flip10 = (bits == 1) & (self.rng.random(bits.shape) < nz.p_ro_10)
        out ^= (flip01 | flip10)
        if leaked is not None and leaked.any():
            out = np.where(leaked, (self.rng.random(bits.shape) < 0.5).astype(np.uint8), out)
        return out

    # ------------------------------------------------------------------ main
    def sample(self, logical_bit, shots, frame_randomize=False):
        """Run `shots` independent memory experiments holding `logical_bit` in {0, 1}.

        frame_randomize applies the E5 mitigation: an independent uniform logical frame f per shot, so the state
        actually stored is X_bar^f |logical_bit>. X_bar = X^{(x)d} commutes with every measured ZZ stabilizer, so the
        frame is invisible in the noiseless transcript and is undone classically at readout; what it *does* change is
        which physical state the state-dependent noise acts on. Under randomization the adversary's transcript law is
        (P_0 + P_1)/2 for either logical input, hence identical -- that is the mitigation, and it costs no gates.
        """
        d, T, nz, rng = self.d, self.T, self.noise, self.rng
        na = self.n_ancilla

        frame = (rng.random(shots) < 0.5).astype(np.uint8) if frame_randomize else np.zeros(shots, np.uint8)
        phys_bit = (np.uint8(logical_bit) ^ frame)                      # physical value written to every data qubit

        data = np.repeat(phys_bit[:, None], d, axis=1).astype(np.uint8)
        leaked = np.zeros((shots, d), dtype=bool)
        anc = np.zeros((shots, na), dtype=np.uint8)

        meas = np.zeros((shots, T, na), dtype=np.uint8)

        for t in range(T):
            # (1) data idle over the full round -----------------------------------------------------------
            live = ~leaked
            self._flip(data, nz.gamma_down, mask=live & (data == 1))     # T1 relaxation  |1> -> |0>
            self._flip(data, nz.gamma_up, mask=live & (data == 0))       # thermal excitation |0> -> |1>
            self._flip(data, nz.p_idle_sym, mask=live)                   # symmetric bit-flip (control arm)

            if nz.p_exc_data > 0.0:
                exc = np.zeros(data.shape, dtype=np.int8)                # count of excited nearest neighbours
                excited = data.astype(bool) & live
                exc[:, 1:] += excited[:, :-1].astype(np.int8)
                exc[:, :-1] += excited[:, 1:].astype(np.int8)
                self._flip(data, np.minimum(1.0, nz.p_exc_data * exc), mask=live)

            if nz.p_leak > 0.0:                                          # |1> -> |2|, unreachable from |0>
                newly = live & (data == 1) & (rng.random(data.shape) < nz.p_leak)
                leaked |= newly
            if nz.p_seep > 0.0:                                          # |2> -> computational subspace
                back = leaked & (rng.random(data.shape) < nz.p_seep)
                if back.any():
                    leaked &= ~back
                    data = np.where(back, (rng.random(data.shape) < 0.5).astype(np.uint8), data)

            # (2) ancilla reset ---------------------------------------------------------------------------
            anc[:] = (rng.random(anc.shape) < nz.p_reset_residual).astype(np.uint8)

            # (3)-(4) two CNOT layers: A_i ^= D_i then A_i ^= D_{i+1} --------------------------------------
            for offset in (0, 1):
                part = slice(offset, offset + na)                        # the data qubits driving this layer
                dslice = data[:, part]
                lslice = leaked[:, part]

                copied = np.where(lslice, (rng.random(dslice.shape) < 0.5).astype(np.uint8), dslice)
                anc ^= copied                                            # a leaked control randomises the ancilla

                self._flip(anc, nz.p_2q)                                 # twirled two-qubit gate error, ancilla side
                if nz.p_exc_ancilla > 0.0:                               # static-ZZ style, excited control only
                    self._flip(anc, nz.p_exc_ancilla, mask=(copied == 1))

                gate_flip = rng.random(dslice.shape) < nz.p_2q           # twirled gate error, data side
                data[:, part] ^= (gate_flip & ~lslice)

            # (5) ancilla readout -------------------------------------------------------------------------
            meas[:, t, :] = self._readout(anc)

        # ---- final data readout: the OUTPUT, withheld from the adversary --------------------------------
        final_data = self._readout(data, leaked=leaked)
        final_det = (final_data[:, :-1] ^ final_data[:, 1:] ^ meas[:, T - 1, :]).astype(np.uint8)

        # ---- detectors: the adversary-visible transcript ------------------------------------------------
        detectors = meas.copy()
        detectors[:, 1:, :] ^= meas[:, :-1, :]                           # det[t] = m[t] xor m[t-1], m[-1] = 0

        obs_flip = (final_data[:, 0] ^ frame ^ np.uint8(logical_bit)).astype(np.uint8)

        return {
            "detectors": detectors,          # ADVERSARY-VISIBLE
            "final_detectors": final_det,    # withheld
            "final_data": final_data,        # withheld
            "obs_flip": obs_flip,            # withheld
            "frame": frame,                  # withheld
            "logical_bit": int(logical_bit),
            "distance": d,
            "rounds": T,
            "leak_fraction": float(leaked.mean()),
        }


def paired_transcripts(distance, rounds, noise, shots_per_class, seed, frame_randomize=False):
    """Sample matched |0_L> and |1_L> transcript sets and return (X, y) for the adversary.

    X is the adversary-visible detector record only, flattened to (2*shots, rounds*(d-1)); y is the logical label.
    The withheld arrays are returned separately so that a caller cannot accidentally feed the output to the
    adversary: nothing in `X` derives from the final data readout.
    """
    mem0 = RepCodeMemory(distance, rounds, noise, seed=seed)
    mem1 = RepCodeMemory(distance, rounds, noise, seed=seed + 1)
    r0 = mem0.sample(0, shots_per_class, frame_randomize=frame_randomize)
    r1 = mem1.sample(1, shots_per_class, frame_randomize=frame_randomize)

    x = np.concatenate([r0["detectors"], r1["detectors"]], axis=0)
    y = np.concatenate([np.zeros(shots_per_class, np.uint8), np.ones(shots_per_class, np.uint8)])
    return x, y, {"class0": r0, "class1": r1}
