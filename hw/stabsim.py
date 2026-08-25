"""
E2 simulator -- exact batched statevector trajectories for a stabilizer memory under AMPLITUDE DAMPING.

WHY A STATEVECTOR SIMULATOR IS UNAVOIDABLE HERE. E1 gets away with a classical Markov chain because a Z-basis
repetition-code memory never leaves the computational basis. A surface-code memory does: |0_L> is a superposition
over the X-stabilizer orbit, and the whole question E2 asks -- does a code with d_Z > 1 hide the logical input from
amplitude damping? -- lives in that superposition. A stabilizer simulator cannot answer it either, because Pauli
twirling amplitude damping destroys exactly the state dependence being measured. So: dense statevectors, batched
over shots, with stabilizers measured by projection.

That caps the reachable size at d = 3 for the rotated surface code (9 data qubits, 512 amplitudes). d = 5 is 2^25
amplitudes per shot and is out of reach; for those distances codes.py gives the algebra instead, which is exact at
every d. The two together are the argument: algebra for the scaling, simulation for the mechanism at d = 3.

WHAT IT MEASURES, AND THE TRAP IT AVOIDS. Preparing |1_L> as X_bar|0...0> and then starting the rounds gives the
two classes different physical excitation numbers *during the first round* -- |0...0> has n = 0, X_bar|0...0> has
n = d. That is a genuine preparation side channel, and it is distance-independent, transient, and NOT the
steady-state effect the theorem is about. Conflating the two is how a leak measurement turns into an artifact (this
project's own Round-0 audit killed an earlier result for exactly that reason). So preparation is a parameter:

    prep="direct"     X_bar applied to |0...0> before any round     -> includes the preparation transient
    prep="post_burn"  burn_in rounds first, X_bar applied to the    -> isolates the steady state; both classes
                      established code state, then the recorded        share an identical preparation history
                      rounds begin

X_bar is detector-silent (it commutes with every measured stabilizer), so under prep="post_burn" the noiseless
transcripts of the two classes are identical by construction and any separation is physics. Both modes are
realisable on hardware: X_bar is transversal.

DETECTOR CONVENTION. det[t] = m[t] xor m[t-1] for t = 1 .. T-1, for every ancilla, X-type and Z-type alike. Round 0
is dropped rather than special-cased: for a Z-memory the X-stabilizer outcomes in round 0 are random (|0...0> is not
an X-stabilizer eigenstate), so a "detector" there would compare against nothing. Dropping it keeps the array
rectangular and keeps the same convention for both code families.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from codes import CSSCode


class StabilizerMemory:
    """Batched statevector memory experiment for a CSS code under amplitude damping and readout error."""

    def __init__(self, code: CSSCode, rounds, gamma, gamma_up=0.0, p_ro_01=0.0, p_ro_10=0.0,
                 p_sym=0.0, burn_in=0, seed=None):
        if code.n > 16:
            raise ValueError("statevector simulation is capped at 16 qubits; got n={}".format(code.n))
        self.code = code
        self.n = code.n
        self.dim = 1 << code.n
        self.T = int(rounds)
        self.burn_in = int(burn_in)
        self.gamma = float(gamma)
        self.gamma_up = float(gamma_up)
        self.p_ro_01 = float(p_ro_01)
        self.p_ro_10 = float(p_ro_10)
        self.p_sym = float(p_sym)
        self.rng = np.random.default_rng(seed)

        idx = np.arange(self.dim, dtype=np.int64)
        self._idx = idx
        self._bit_set = [(idx >> q) & 1 == 1 for q in range(self.n)]
        self._pair_lo = [np.flatnonzero(~self._bit_set[q]) for q in range(self.n)]
        self._pair_hi = [lo | (1 << q) for q, lo in enumerate(self._pair_lo)]

        # measured stabilizers, in a fixed order: Z-type first, then X-type
        self.stabilizers = []
        for row in code.z_stabilizers:
            mask = sum(1 << q for q in np.flatnonzero(row))
            self.stabilizers.append(("Z", mask, self._z_sign(mask)))
        if code.x_stabilizers is not None:
            for row in code.x_stabilizers:
                mask = sum(1 << q for q in np.flatnonzero(row))
                self.stabilizers.append(("X", mask, idx ^ mask))
        self.n_ancilla = len(self.stabilizers)

        self._xbar_mask = sum(1 << q for q in np.flatnonzero(code.x_logical()))

    # ------------------------------------------------------------------ primitives
    def _z_sign(self, mask):
        """(-1)^popcount(index & mask) as a float array over the full Hilbert space."""
        pop = np.zeros(self.dim, dtype=np.int8)
        for q in range(self.n):
            if mask >> q & 1:
                pop ^= self._bit_set[q].astype(np.int8)
        return np.where(pop.astype(bool), -1.0, 1.0)

    @staticmethod
    def _renormalize(state):
        norm = np.sqrt((state.real ** 2 + state.imag ** 2).sum(axis=1))
        np.divide(state, norm[:, None], out=state, where=norm[:, None] > 0)

    def _apply_x(self, state, mask):
        if mask:
            state[:] = state[:, self._idx ^ mask]

    def _damp(self, state):
        """Stochastic unravelling of amplitude damping (and thermal excitation) on every data qubit."""
        gamma, gamma_up = self.gamma, self.gamma_up
        shots = state.shape[0]
        for q in range(self.n):
            lo, hi = self._pair_lo[q], self._pair_hi[q]
            if gamma > 0:
                pop = (state[:, hi].real ** 2 + state[:, hi].imag ** 2).sum(axis=1)
                jump = self.rng.random(shots) < gamma * pop
                if jump.any():
                    sub = state[jump]
                    moved = sub[:, hi]
                    sub[:, lo] = moved
                    sub[:, hi] = 0.0
                    state[jump] = sub
                still = ~jump
                if still.any():
                    state[np.ix_(still, hi)] *= np.sqrt(1.0 - gamma)
                self._renormalize(state)
            if gamma_up > 0:
                pop0 = (state[:, lo].real ** 2 + state[:, lo].imag ** 2).sum(axis=1)
                jump = self.rng.random(shots) < gamma_up * pop0
                if jump.any():
                    sub = state[jump]
                    moved = sub[:, lo]
                    sub[:, hi] = moved
                    sub[:, lo] = 0.0
                    state[jump] = sub
                still = ~jump
                if still.any():
                    state[np.ix_(still, lo)] *= np.sqrt(1.0 - gamma_up)
                self._renormalize(state)

    def _symmetric_flips(self, state):
        """Logical-state-INDEPENDENT bit flips, the control channel. Applied per qubit, per shot."""
        if self.p_sym <= 0:
            return
        shots = state.shape[0]
        for q in range(self.n):
            flip = self.rng.random(shots) < self.p_sym
            if flip.any():
                state[flip] = state[np.ix_(flip, self._idx ^ (1 << q))]

    def _measure(self, state):
        """Project onto each stabilizer's eigenspace in order; return the (shots, n_ancilla) outcome bits."""
        shots = state.shape[0]
        out = np.zeros((shots, self.n_ancilla), dtype=np.uint8)
        for k, (kind, mask, table) in enumerate(self.stabilizers):
            if kind == "Z":
                projected = state * table[None, :]
            else:
                projected = state[:, table]
            expectation = np.clip(np.einsum("ij,ij->i", state.conj(), projected).real, -1.0, 1.0)
            plus = self.rng.random(shots) < 0.5 * (1.0 + expectation)
            sign = np.where(plus, 1.0, -1.0)
            state += sign[:, None] * projected
            state *= 0.5
            self._renormalize(state)
            out[:, k] = (~plus).astype(np.uint8)
        return out

    def _readout_error(self, bits):
        flip01 = (bits == 0) & (self.rng.random(bits.shape) < self.p_ro_01)
        flip10 = (bits == 1) & (self.rng.random(bits.shape) < self.p_ro_10)
        return bits ^ (flip01 | flip10).astype(np.uint8)

    # ------------------------------------------------------------------ experiment
    def sample(self, logical_bit, shots, prep="post_burn"):
        """Run `shots` memory experiments and return the transcript, in the E1 output format.

        Returns "detectors" of shape (shots, T-1, n_ancilla). The final data readout is deliberately NOT produced:
        E2 asks only whether the transcript separates the two logical inputs, and not producing the output is the
        strongest possible enforcement of the threat model.
        """
        if prep not in ("direct", "post_burn"):
            raise ValueError("prep must be 'direct' or 'post_burn'")

        state = np.zeros((shots, self.dim), dtype=np.complex128)
        state[:, 0] = 1.0                                            # |0...0>

        if logical_bit and prep == "direct":
            self._apply_x(state, self._xbar_mask)

        for _ in range(self.burn_in):
            self._damp(state)
            self._symmetric_flips(state)
            self._measure(state)

        if logical_bit and prep == "post_burn":
            # X_bar on the established code state: transversal, commutes with every measured stabilizer, so the
            # noiseless transcript is unchanged and the two classes share an identical preparation history.
            self._apply_x(state, self._xbar_mask)

        meas = np.zeros((shots, self.T, self.n_ancilla), dtype=np.uint8)
        for t in range(self.T):
            self._damp(state)
            self._symmetric_flips(state)
            meas[:, t, :] = self._readout_error(self._measure(state))

        detectors = (meas[:, 1:, :] ^ meas[:, :-1, :]).astype(np.uint8)
        return {
            "detectors": detectors,
            "code": self.code.name,
            "distance_z": self.code.leak_order(),
            "rounds": self.T,
            "burn_in": self.burn_in,
            "prep": prep,
            "gamma": self.gamma,
            "logical_bit": int(logical_bit),
            "mean_excitation": float(
                sum((state.real ** 2 + state.imag ** 2)[:, self._pair_hi[q]].sum() for q in range(self.n)) / shots),
        }


def damping_selftest(gamma=0.08, gamma_up=0.02, rounds=12, shots=6000, seed=0, code=None):
    """Check the damping channel against its exact analytic solution. Nothing else in the suite tests gamma > 0.

    Every other check in this package runs the simulator at gamma = 0, where a transcript is silent and the algebra
    is exact -- which is a strong test of the CIRCUIT and the extractor, and no test at all of the noise channel
    that the whole experiment is about. A wrong factor in _damp would pass every one of them.

    Two exact predictions are available and are checked here. Starting from |1...1>, with no measurement in
    between, the excited-state population of each qubit follows the classical two-state master equation

        p_k = p_inf + (p_0 - p_inf) * (1 - gamma - gamma_up)^k,     p_inf = gamma_up / (gamma + gamma_up)

    so the mean excitation is n * p_k. Starting from |0...0> the same formula runs with p_0 = 0, and both must
    converge to the same equilibrium. Returns the measured and predicted trajectories and the worst deviation.

    A small systematic bias in one direction is expected and is not a bug: _damp applies the down channel and then
    the up channel sequentially within a round rather than as one combined channel, which leaves O(gamma *
    gamma_up) corrections. The tolerance is set to cover that; if the deviation ever exceeds it, the cause is
    something else and should be found rather than absorbed by loosening the tolerance.
    """
    from codes import repetition_code

    code = code or repetition_code(3)
    p_inf = gamma_up / (gamma + gamma_up) if (gamma + gamma_up) > 0 else 0.0
    decay = 1.0 - gamma - gamma_up

    out = {}
    worst = 0.0
    for start in (0, 1):
        mem = StabilizerMemory(code, rounds=1, gamma=gamma, gamma_up=gamma_up, seed=seed + start)
        state = np.zeros((shots, mem.dim), dtype=np.complex128)
        state[:, (mem.dim - 1) if start else 0] = 1.0          # |1...1> or |0...0>

        measured, predicted = [], []
        for k in range(1, rounds + 1):
            mem._damp(state)
            weights = (state.real ** 2 + state.imag ** 2)
            n_mean = float(sum(weights[:, mem._pair_hi[q]].sum() for q in range(mem.n)) / shots)
            measured.append(n_mean / code.n)
            predicted.append(p_inf + (float(start) - p_inf) * decay ** k)
            worst = max(worst, abs(measured[-1] - predicted[-1]))
        out["start_{}".format(start)] = {"measured": measured, "predicted": predicted}

    # sampling error on a mean of n*shots Bernoulli draws, loosened for the trajectory correlation within a shot
    tolerance = 4.0 / math.sqrt(shots * code.n)
    return {"gamma": gamma, "gamma_up": gamma_up, "equilibrium": p_inf, "rounds": rounds,
            "worst_abs_deviation": worst, "tolerance": tolerance, "passes": bool(worst <= tolerance), **out}


def moment_check(code, max_weight=None, burn_in=3, shots=64, seed=0):
    """Exact, noiseless verification that the two logical inputs first differ at moment weight d_Z.

    Run the memory at gamma = 0 with the SAME seed for both classes. The burn-in is then bit-for-bit identical, so
    both classes land in the same syndrome sector and the class-1 state is exactly X_bar times the class-0 state.
    In that setting <Z_S>_1 = (-1)^{|S and supp(X_bar)|} <Z_S>_0, so the two agree unless the overlap is odd AND
    <Z_S>_0 is nonzero -- which is precisely the condition Z_S lies in the coset Zbar*S. Comparing the measured
    expectations therefore tests codes.py's criterion against the actual simulated states, with NO sampling noise
    in the comparison: any disagreement is a bug in one of the two, not a statistical fluctuation.

    Returns the smallest weight at which some moment differs, and a per-weight breakdown.
    """
    cap = code.n if max_weight is None else int(max_weight)
    states = {}
    for b in (0, 1):
        mem = StabilizerMemory(code, rounds=1, gamma=0.0, burn_in=burn_in, seed=seed)
        state = np.zeros((shots, mem.dim), dtype=np.complex128)
        state[:, 0] = 1.0
        for _ in range(burn_in):
            mem._measure(state)
        if b:
            mem._apply_x(state, mem._xbar_mask)
        states[b] = state
    mem = StabilizerMemory(code, rounds=1, gamma=0.0, seed=seed)

    per_weight = {}
    first_difference = None
    for weight in range(1, cap + 1):
        differing, nonzero = 0, 0
        for support in itertools.combinations(range(code.n), weight):
            mask = sum(1 << q for q in support)
            sign = mem._z_sign(mask)
            exp0 = float(np.mean(((states[0].real ** 2 + states[0].imag ** 2) * sign[None, :]).sum(axis=1)))
            exp1 = float(np.mean(((states[1].real ** 2 + states[1].imag ** 2) * sign[None, :]).sum(axis=1)))
            if abs(exp0) > 1e-9 or abs(exp1) > 1e-9:
                nonzero += 1
            if abs(exp0 - exp1) > 1e-9:
                differing += 1
        per_weight[weight] = {"n_supports": math.comb(code.n, weight),
                              "n_nonzero": nonzero, "n_differing": differing}
        if differing and first_difference is None:
            first_difference = weight
    return {"code": code.name, "d_z": code.leak_order(), "first_differing_weight": first_difference,
            "per_weight": per_weight, "max_weight_checked": cap}


def density_stream(code, rounds, gamma, shots, seed, prep="post_burn", batch=40000, **kwargs):
    """Per-shot detector densities for both logical inputs, accumulated in batches.

    The exponent test needs the perturbative window gamma * n * rounds << 1, where the leak is |rho_1 - rho_0| ~
    gamma^{d_Z} and therefore very small -- 1e-4 and below for d_Z >= 2. Resolving that needs shot counts in the
    millions, which will not fit in memory as a (shots, 2^n) statevector array. This accumulates only the per-shot
    density scalars and discards each batch's detectors, so the shot count is bounded by time and not by RAM.
    """
    out = {}
    for bit in (0, 1):
        pieces = []
        remaining = int(shots)
        index = 0
        while remaining > 0:
            take = min(batch, remaining)
            mem = StabilizerMemory(code, rounds, gamma, seed=seed + 1000 * bit + index, **kwargs)
            det = mem.sample(bit, take, prep=prep)["detectors"]
            pieces.append(det.reshape(take, -1).mean(axis=1))
            remaining -= take
            index += 1
        out[bit] = np.concatenate(pieces)
    return out[0], out[1]


def paired(code, rounds, gamma, shots, seed, prep="post_burn", **kwargs):
    """Matched |0_L> / |1_L> transcript sets, returned as (X, y) for adversary.run_adversary."""
    m0 = StabilizerMemory(code, rounds, gamma, seed=seed, **kwargs)
    m1 = StabilizerMemory(code, rounds, gamma, seed=seed + 1, **kwargs)
    r0 = m0.sample(0, shots, prep=prep)
    r1 = m1.sample(1, shots, prep=prep)
    x = np.concatenate([r0["detectors"], r1["detectors"]], axis=0)
    y = np.concatenate([np.zeros(shots, np.uint8), np.ones(shots, np.uint8)])
    return x, y, {"class0": r0, "class1": r1}
