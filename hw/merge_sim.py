"""
E3 -- the converse on hardware: a lattice-surgery merge that puts a logical operator into the measured algebra.

WHY THIS IS THE RIGHT CONVERSE EXPERIMENT, AND WHY IT FITS ON A LINE. The manuscript's converse says a transcript
containing a CHARGED CALIBRATED record -- one whose value tracks a logical operator -- leaks the logical input
almost perfectly, with an error that shrinks with the code distance. Its headline example is a lattice-surgery
joint-parity measurement, which on a surface code needs two 2D patches and a seam. On a repetition code the same
primitive collapses onto a single line of qubits, which is what makes it runnable on heavy-hex hardware at
d = 3...21 instead of d = 3 only.

    patch A: data A_0 .. A_{d-1}          patch B: data B_0 .. B_{d-1}
    split  : stabilizers within each patch; the seam pair A_{d-1}, B_0 is NOT measured
    merged : the seam stabilizer Z_{A_{d-1}} Z_{B_0} is switched on, making one chain of length 2d

The algebra that makes the seam a charged record is short enough to state. Telescoping the patch-A stabilizers
gives Z_{A_0} Z_{A_{d-1}} in S_A, so

    Zbar_A Zbar_B = Z_{A_0} Z_{B_0} = (Z_{A_0} Z_{A_{d-1}}) * (Z_{A_{d-1}} Z_{B_0}) = [stabilizer of A] * S_seam

and equivalently the joint parity is the XOR of the first d stabilizer outcomes of the merged chain. So merging and
reading those outcomes IS a measurement of the joint logical parity: charged, because its value is a logical
operator; calibrated, because it tracks that operator with bounded error. Exactly the converse's two qualifiers.

A STRUCTURAL LIMIT OF THE LINE VERSION, FOUND WHILE BUILDING THIS AND NOT TO BE PAPERED OVER. The manuscript
explains the converse's distance scaling by the seam: "the merged parity is protected by the seam between the two
patches, whose length is the code distance, so the measurement fails only when an error chain crosses that seam".
For a surface code the seam is d stabilizers long. For a repetition code on a line, the seam is exactly ONE
stabilizer, at every distance. So the 1D merge does not inherit the spatial protection, and p_LS does NOT fall with
d -- measured here, it RISES, because the per-round parity report is an XOR of d outcomes and accumulates d
measurement errors while d grows.

That is a real property of the geometry, not a simulation artifact, and it decides what E3 can and cannot claim:

  CAN measure:    exponential suppression in the number of MERGE ROUNDS m at fixed d. Repeating the charged record
                  makes it exponentially reliable, which is the converse's mechanism in the time direction, and it
                  is directly runnable on a line at d = 3...21.
  CAN measure:    the optimal merge duration. Longer m suppresses measurement error but exposes the data to more
                  relaxation, so p_LS(m) has a minimum. That is a concrete resource-constraint statement of the
                  kind the manuscript was told it lacked.
  CANNOT measure: the spatial d-scaling of the converse. That needs a 2D seam, i.e. surface-code lattice surgery,
                  which this hardware cannot reach at useful distance. The paper must say so rather than let the
                  repetition-code curve stand in for it.

WHAT IT MEASURES.
  * p_LS, the merged-parity error, against merge rounds and against distance.
  * the adversary's advantage with and without the merge records in the transcript. PREDICTION: with them, the
    parity is read almost perfectly; without them, the honest-memory level.

The parity is reconstructed per merge round and combined by majority vote across rounds. Majority is deliberately
the weak decoder: it is what a transcript reader can do with no decoder at all, so the leak it achieves is a LOWER
bound on what an adversary running matching would get. Reporting the weaker attacker keeps the converse honest.
"""
from __future__ import annotations

import math

import numpy as np

from noise import DeviceNoise


class MergeSplitMemory:
    """Two distance-d repetition-code patches on one line, merged for `merge_rounds`, then split again.

    Data qubits are indexed 0 .. 2d-1 as A_0..A_{d-1}, B_0..B_{d-1}. During the split phases the measured
    stabilizers are the adjacent pairs inside each patch; during the merged phase the seam pair (d-1, d) joins them.
    """

    def __init__(self, distance, pre_rounds, merge_rounds, post_rounds, noise: DeviceNoise, seed=None):
        if distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be an odd integer >= 3")
        self.d = int(distance)
        self.n = 2 * self.d
        self.pre = int(pre_rounds)
        self.merge = int(merge_rounds)
        self.post = int(post_rounds)
        self.noise = noise
        self.rng = np.random.default_rng(seed)

        self.split_pairs = ([(i, i + 1) for i in range(self.d - 1)]
                            + [(self.d + i, self.d + i + 1) for i in range(self.d - 1)])
        self.merged_pairs = [(i, i + 1) for i in range(self.n - 1)]
        self.seam_index = self.merged_pairs.index((self.d - 1, self.d))
        # XOR of the first d merged-chain outcomes = Z_{A_0} xor Z_{B_0} = the joint logical parity
        self.parity_indices = list(range(self.d))

    # ------------------------------------------------------------------ helpers
    def _flip(self, bits, prob, mask=None):
        if np.all(prob == 0.0):
            return
        draw = self.rng.random(bits.shape) < prob
        if mask is not None:
            draw &= mask
        bits ^= draw

    def _readout(self, bits):
        nz = self.noise
        flip01 = (bits == 0) & (self.rng.random(bits.shape) < nz.p_ro_01)
        flip10 = (bits == 1) & (self.rng.random(bits.shape) < nz.p_ro_10)
        return bits ^ (flip01 | flip10).astype(np.uint8)

    def _idle(self, data, leaked):
        nz = self.noise
        live = ~leaked
        self._flip(data, nz.gamma_down, mask=live & (data == 1))
        self._flip(data, nz.gamma_up, mask=live & (data == 0))
        self._flip(data, nz.p_idle_sym, mask=live)
        if nz.p_leak > 0:
            leaked |= live & (data == 1) & (self.rng.random(data.shape) < nz.p_leak)
        if nz.p_seep > 0:
            back = leaked & (self.rng.random(data.shape) < nz.p_seep)
            if back.any():
                leaked &= ~back
                data[:] = np.where(back, (self.rng.random(data.shape) < 0.5).astype(np.uint8), data)

    def _round(self, data, leaked, pairs):
        """One syndrome-extraction round over `pairs`; returns the measured outcomes, shape (shots, len(pairs))."""
        nz = self.noise
        shots = data.shape[0]
        self._idle(data, leaked)

        anc = (self.rng.random((shots, len(pairs))) < nz.p_reset_residual).astype(np.uint8)
        for slot, (lo, hi) in enumerate(pairs):
            for q in (lo, hi):
                copied = np.where(leaked[:, q], (self.rng.random(shots) < 0.5).astype(np.uint8), data[:, q])
                anc[:, slot] ^= copied
                self._flip(anc[:, slot], nz.p_2q)
                if nz.p_exc_ancilla > 0:
                    self._flip(anc[:, slot], nz.p_exc_ancilla, mask=(copied == 1))
                gate_flip = (self.rng.random(shots) < nz.p_2q) & ~leaked[:, q]
                data[:, q] ^= gate_flip
        return self._readout(anc)

    # ------------------------------------------------------------------ experiment
    def sample(self, parity_bit, shots, bit_a=0):
        """Run the merge/split cycle holding logical parity `parity_bit` = Zbar_A xor Zbar_B.

        `bit_a` fixes patch A's own logical value; patch B is then bit_a xor parity_bit. The adversary is asked to
        read the PARITY, which is what the merge measures, so both (0,0)/(1,1) and (0,1)/(1,0) preparations are
        available and `bit_a` lets the caller balance them.
        """
        d = self.d
        bit_b = int(bit_a) ^ int(parity_bit)
        data = np.concatenate([np.full((shots, d), bit_a, np.uint8),
                               np.full((shots, d), bit_b, np.uint8)], axis=1)
        leaked = np.zeros((shots, self.n), dtype=bool)

        pre = np.stack([self._round(data, leaked, self.split_pairs) for _ in range(self.pre)], axis=1)
        merged = np.stack([self._round(data, leaked, self.merged_pairs) for _ in range(self.merge)], axis=1)
        post = np.stack([self._round(data, leaked, self.split_pairs) for _ in range(self.post)], axis=1)

        # per-round parity report, then majority across the merge rounds
        per_round = merged[:, :, self.parity_indices].sum(axis=2) % 2
        votes = per_round.sum(axis=1)
        estimate = (votes * 2 > self.merge).astype(np.uint8)
        if self.merge % 2 == 0:                                   # break ties with a coin, recorded not hidden
            tie = votes * 2 == self.merge
            estimate[tie] = (self.rng.random(tie.sum()) < 0.5).astype(np.uint8)

        def detectors(block):
            out = block.copy()
            out[:, 1:, :] ^= block[:, :-1, :]
            return out

        return {
            "honest_detectors": np.concatenate(
                [detectors(pre).reshape(shots, -1), detectors(post).reshape(shots, -1)], axis=1).astype(np.uint8),
            "merge_detectors": detectors(merged).reshape(shots, -1).astype(np.uint8),
            "parity_reports": per_round.astype(np.uint8),
            "parity_estimate": estimate,
            "parity_true": np.full(shots, int(parity_bit), np.uint8),
            "p_ls": float((estimate != int(parity_bit)).mean()),
            "distance": d,
            "merge_rounds": self.merge,
            "shots": int(shots),
        }


def merged_parity_error(distance, noise, pre_rounds=None, merge_rounds=None, post_rounds=None,
                        shots=20000, seed=0):
    """p_LS with a binomial CI, averaged over both parity values so a biased estimator cannot flatter the result."""
    d = int(distance)
    pre = d if pre_rounds is None else pre_rounds
    merge = d if merge_rounds is None else merge_rounds
    post = d if post_rounds is None else post_rounds

    errors, total = 0, 0
    for parity in (0, 1):
        for bit_a in (0, 1):
            res = MergeSplitMemory(d, pre, merge, post, noise,
                                   seed=seed + 7 * d + 3 * parity + bit_a).sample(parity, shots, bit_a=bit_a)
            errors += int((res["parity_estimate"] != parity).sum())
            total += res["shots"]
    p = errors / total
    se = math.sqrt(max(p * (1 - p), 0.0) / total)
    return {"distance": d, "merge_rounds": merge, "p_ls": p,
            "ci95": [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
            "converse_bound": 1.0 - 2.0 * p, "shots_total": total}


def paired_converse(distance, noise, shots, seed, include_merge=True, pre_rounds=None,
                    merge_rounds=None, post_rounds=None):
    """(X, y) for the adversary, asked to read the logical PARITY from the transcript.

    include_merge=True hands over the merge records too -- the charged calibrated witness -- and the converse says
    the adversary should then be near-perfect. include_merge=False hands over only the split-phase records, which
    is the honest-memory arm and the control for this experiment.
    """
    d = int(distance)
    pre = d if pre_rounds is None else pre_rounds
    merge = d if merge_rounds is None else merge_rounds
    post = d if post_rounds is None else post_rounds

    blocks, labels = [], []
    for parity in (0, 1):
        for bit_a in (0, 1):
            res = MergeSplitMemory(d, pre, merge, post, noise,
                                   seed=seed + 11 * d + 5 * parity + bit_a).sample(parity, shots // 2, bit_a=bit_a)
            feature = res["honest_detectors"]
            if include_merge:
                feature = np.concatenate([feature, res["merge_detectors"]], axis=1)
            blocks.append(feature)
            labels.append(np.full(feature.shape[0], parity, np.uint8))

    x = np.concatenate(blocks, axis=0)
    y = np.concatenate(labels)
    return x[:, None, :], y          # (shots, 1, features) to match the adversary's (shots, rounds, anc) contract
