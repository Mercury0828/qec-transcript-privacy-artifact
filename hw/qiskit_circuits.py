"""
E1 hardware layer -- repetition-code memory circuits for an IBM backend, and the transcript extractor.

DESIGN CONSTRAINT THAT SHAPES EVERYTHING HERE: the adversary code path must be byte-identical for simulator and
hardware. bitarrays_to_detectors() therefore returns exactly the array that RepCodeMemory.sample() returns under
the key "detectors" -- shape (shots, rounds, d-1), same detector convention det[t] = m[t] xor m[t-1] with m[-1] = 0
-- so adversary.run_adversary() cannot tell where the data came from. Any post-processing that differs between the
two paths is a place where a leak could be manufactured or hidden, so there is none.

NO DYNAMIC CIRCUITS. Decoding is offline, so the circuits need mid-circuit measurement and reset but no
feedforward. That avoids the conditional-branch latency, is supported far more uniformly across backends, and makes
the shot duration deterministic, which is what the QPU budget in run_e1_preview.py assumes.

PER-SHOT FRAME RANDOMIZATION ON A STATIC BACKEND. The E5 mitigation draws a fresh uniform logical frame per shot.
A submitted circuit is static, so the frame is realised as two circuits (frame 0 and frame 1) each given half the
shots, and merged in post-processing. That is exactly the same distribution: the adversary's law becomes
(P_0 + P_1)/2 for either logical input. build_frame_randomized_pair() returns the pair.

THE CHARGED WITNESS. For the repetition code Z_bar = Z_{D_0}, so an ancilla-mediated QND measurement of D_0 is a
record that is charged (its value is a logical operator) and calibrated (it tracks that operator with bounded error).
witness=True appends exactly that record to the transcript. Under the paper's converse it must drive the adversary to
near-perfect distinguishing, which makes it the positive control of the whole experiment: if the witness arm does
NOT leak, the measurement chain is broken and no null result from the honest arm can be trusted.

Requires qiskit; the submission helpers additionally require qiskit-ibm-runtime (install at machine time).
"""
from __future__ import annotations

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


# ------------------------------------------------------------------------------------------------ layout
def line_length(distance, witness=False):
    """Physical qubits needed: d data + (d-1) ancillas, plus one witness ancilla if requested."""
    return 2 * distance - 1 + (1 if witness else 0)


def select_line(backend, distance, witness=False, seed=0, candidates=4000, beam=12, t1_weight=1.0,
                t_round_ns=5500.0, return_stats=False, avoid=None):
    """Pick an induced path of the required length on the backend's coupling map, best-first by measured error.

    Cost = sum over the path of (two-qubit gate error) + (readout error) + t1_weight * (per-round damping
    probability t_round/T1). The T1 term is not decoration. On a 156-qubit device a handful of qubits can have T1
    several times below the median, and a purely greedy walk long enough to need 42 qubits will be forced through
    one of them: on ibm_cleveland the d=21 line picked up a qubit with T1 = 40 us and 15% readout error, eight
    times the cost of the d=15 line. That single qubit would dominate the transcript at the largest distance only,
    which is indistinguishable from -- and would be reported as -- a leak that grows with d. Excluding it is not
    cherry-picking the device; it is removing a confounder for the exact trend E1 measures. Report the line
    statistics with the result either way.

    The search is a beam search rather than a greedy walk, because greedy is myopic: it commits to a cheap first
    step and then has no way out of a bad neighbourhood. Deterministic given `seed`. Returns the ordered physical
    qubit list D0, A0, D1, ... (with the witness ancilla appended last when requested), and with
    `return_stats=True` also the per-line quality summary that belongs in the paper's methods.

    `avoid` excludes physical qubits outright. Its purpose is the replicate control: because each distance needs a
    different line length, one sweep necessarily measures each d on a different set of qubits, so a trend in d is
    confounded with which qubits were used. Re-running the sweep on a DISJOINT set separates the two. That control
    needs no recalibration, so unlike a drift control it is available immediately.
    """
    import rustworkx as rx

    target = backend.target
    n = backend.num_qubits
    need = line_length(distance, witness)

    graph = rx.PyGraph()
    graph.add_nodes_from(range(n))
    edge_err = {}
    for gate in ("cz", "ecr", "cx"):
        if gate not in target.operation_names:
            continue
        for key, inst in target[gate].items():
            if key is None or len(key) != 2:
                continue
            err = 1.0 if inst is None or inst.error is None else float(inst.error)
            a, b = sorted(key)
            edge_err[(a, b)] = min(edge_err.get((a, b), 1.0), err)
    for (a, b), err in edge_err.items():
        graph.add_edge(a, b, err)

    # Read readout error from the Target, which is what IBM Quantum Platform on IBM Cloud exposes; the legacy
    # properties() object is deprecated and absent on some backends, so it is a fallback and not the primary path.
    measure_props = target["measure"] if "measure" in target.operation_names else {}

    def ro_err(q):
        inst = measure_props.get((q,)) if measure_props else None
        err = getattr(inst, "error", None)
        if err is not None:
            return float(err)
        try:
            return float(backend.properties().readout_error(q))
        except Exception:
            return 0.0

    def t1_us(q):
        try:
            props = target.qubit_properties[q]
            t1 = getattr(props, "t1", None)
            if t1 is not None and np.isfinite(t1) and t1 > 0:
                return float(t1) * 1e6
        except Exception:
            pass
        return float("inf")                       # unknown T1 must not look like a bonus; treat as no damping term

    def gamma_round(q):
        t1 = t1_us(q)
        return 0.0 if not np.isfinite(t1) else float(t_round_ns * 1e-3 / t1)

    def node_cost(q):
        return ro_err(q) + t1_weight * gamma_round(q)

    def cost_edge(a, b):
        return edge_err.get((min(a, b), max(a, b)), 1.0)

    banned = set(int(q) for q in (avoid or ()))
    rng = np.random.default_rng(seed)
    starts = [q for q in range(n) if q not in banned]
    rng.shuffle(starts)
    best, best_cost = None, float("inf")

    for start in starts[:candidates]:
        # Beam of (cost, path, visited). Ties broken by path order so the result is deterministic.
        live = [(node_cost(start), [start], {start})]
        for _ in range(need - 1):
            nxt_beam = []
            for cost, path, seen in live:
                for q in graph.neighbors(path[-1]):
                    if q in seen or q in banned:
                        continue
                    nxt_beam.append((cost + cost_edge(path[-1], q) + node_cost(q),
                                     path + [q], seen | {q}))
            if not nxt_beam:
                live = []
                break
            nxt_beam.sort(key=lambda item: (item[0], item[1]))
            live = nxt_beam[:beam]
        for cost, path, _seen in live:
            if len(path) == need and cost < best_cost:
                best, best_cost = path, cost

    if best is None:
        raise RuntimeError("no induced path of length {} on {}".format(need, backend.name))
    if not return_stats:
        return best, best_cost

    t1s = [t1_us(q) for q in best]
    finite = [v for v in t1s if np.isfinite(v)]
    stats = {
        "length": len(best),
        "cost": best_cost,
        "t1_us_min": min(finite) if finite else None,
        "t1_us_median": float(np.median(finite)) if finite else None,
        "readout_err_max": max(ro_err(q) for q in best),
        "readout_err_median": float(np.median([ro_err(q) for q in best])),
        "two_qubit_err_max": max(cost_edge(best[i], best[i + 1]) for i in range(len(best) - 1)),
    }
    return best, best_cost, stats


# ------------------------------------------------------------------------------------------------ circuits
def build_memory_circuit(distance, rounds, logical_bit, frame=0, witness=False, name=None):
    """Repetition-code memory circuit in virtual qubit indices 0..line_length-1.

    Virtual layout: data at even indices 0,2,...,2(d-1); ancillas at odd indices 1,3,...,2d-3; the optional witness
    ancilla is the last index. Map onto physical qubits with transpile(initial_layout=select_line(...)[0]).

    Classical registers: one per round ("r0".."r{T-1}"), then "final" for the data readout, and "w" for the witness
    record when enabled. Keeping rounds in separate registers makes the per-shot decode unambiguous and keeps the
    withheld arrays ("final", and the observable derived from it) physically separate from the transcript.
    """
    d, t = int(distance), int(rounds)
    n = line_length(d, witness)
    qr = QuantumRegister(n, "q")
    circ = QuantumCircuit(qr, name=name or "rep_d{}_T{}_b{}_f{}{}".format(d, t, logical_bit, frame,
                                                                         "_w" if witness else ""))

    data = [2 * i for i in range(d)]
    anc = [2 * i + 1 for i in range(d - 1)]
    wit = n - 1 if witness else None

    cregs = [ClassicalRegister(d - 1, "r{}".format(k)) for k in range(t)]
    for creg in cregs:
        circ.add_register(creg)
    if witness:
        creg_w = ClassicalRegister(t, "w")
        circ.add_register(creg_w)
    creg_final = ClassicalRegister(d, "final")
    circ.add_register(creg_final)

    # ---- prepare the logical input, with the E5 frame applied. X_bar = X on every data qubit. ----
    phys_bit = (int(logical_bit) ^ int(frame)) & 1
    if phys_bit:
        for q in data:
            circ.x(q)
    circ.barrier()

    for k in range(t):
        circ.reset(anc)
        if witness:
            circ.reset(wit)
        for i in range(d - 1):                       # CNOT layer a: data i -> ancilla i
            circ.cx(data[i], anc[i])
        circ.barrier()
        for i in range(d - 1):                       # CNOT layer b: data i+1 -> ancilla i
            circ.cx(data[i + 1], anc[i])
        if witness:                                  # charged calibrated record: QND read of Z_bar = Z_{D_0}
            circ.cx(data[0], wit)
        circ.barrier()
        circ.measure(anc, cregs[k])
        if witness:
            circ.measure(wit, creg_w[k])
        circ.barrier()

    circ.measure(data, creg_final)                   # the OUTPUT -- withheld from the adversary
    return circ


def build_frame_randomized_pair(distance, rounds, logical_bit, witness=False):
    """The E5 mitigation as two static circuits (frame 0 and frame 1), to be given half the shots each."""
    return [build_memory_circuit(distance, rounds, logical_bit, frame=f, witness=witness) for f in (0, 1)]


def to_isa(circuit, backend, initial_layout=None, optimization_level=1, seed=0):
    """Lower a circuit to the backend's ISA using the preset pass manager, falling back to transpile().

    IBM Quantum Platform rejects jobs whose circuits are not already in the backend's instruction set, and the
    pass-manager route is the path their current documentation uses. transpile() still works today; keeping it as
    a fallback means a version bump on the runtime package cannot strand a machine-time session.
    """
    try:
        from qiskit.transpiler import generate_preset_pass_manager

        pm = generate_preset_pass_manager(backend=backend, optimization_level=optimization_level,
                                          initial_layout=initial_layout, seed_transpiler=seed)
        return pm.run(circuit)
    except Exception:
        from qiskit import transpile

        return transpile(circuit, backend, initial_layout=initial_layout,
                         optimization_level=optimization_level, seed_transpiler=seed)


# ------------------------------------------------------------------------------------------------ E3 circuits
def build_merge_split_circuit(distance, pre_rounds, merge_rounds, post_rounds, parity_bit, bit_a=0, name=None):
    """E3: two distance-d repetition patches on one line, merged for `merge_rounds`, then split.

    Virtual layout, 4d-1 qubits: A_0 a A_1 a ... A_{d-1} [seam ancilla] B_0 a ... B_{d-1}, data on even indices.
    The seam ancilla exists throughout but is measured ONLY during the merge phase -- that is the whole point, and
    it is why the split-phase and merge-phase classical registers have different widths.

    Registers: "s{t}" for the split rounds (2(d-1) bits), "m{t}" for the merge rounds (2d-1 bits). The joint logical
    parity is the XOR of the first d outcomes of a merge round, which is Zbar_A Zbar_B by the telescoping identity
    in merge_sim.py. No final data readout: E3 asks only what the transcript reveals.
    """
    d = int(distance)
    n = 4 * d - 1
    qr = QuantumRegister(n, "q")
    circ = QuantumCircuit(qr, name=name or "merge_d{}_p{}_a{}".format(d, parity_bit, bit_a))

    data = [2 * i for i in range(2 * d)]
    split_pairs = [(i, i + 1) for i in range(d - 1)] + [(d + i, d + i + 1) for i in range(d - 1)]
    merged_pairs = [(i, i + 1) for i in range(2 * d - 1)]
    anc_of = {pair: data[pair[0]] + 1 for pair in merged_pairs}   # one ancilla between every adjacent data pair

    split_regs = [ClassicalRegister(len(split_pairs), "s{}".format(t))
                  for t in range(pre_rounds + post_rounds)]
    merge_regs = [ClassicalRegister(len(merged_pairs), "m{}".format(t)) for t in range(merge_rounds)]
    for creg in split_regs[:pre_rounds] + merge_regs + split_regs[pre_rounds:]:
        circ.add_register(creg)

    bit_b = int(bit_a) ^ int(parity_bit)
    for i in range(d):
        if bit_a:
            circ.x(data[i])
        if bit_b:
            circ.x(data[d + i])
    circ.barrier()

    def round_on(pairs, creg):
        ancillas = [anc_of[p] for p in pairs]
        circ.reset(ancillas)
        for p in pairs:
            circ.cx(data[p[0]], anc_of[p])
        circ.barrier()
        for p in pairs:
            circ.cx(data[p[1]], anc_of[p])
        circ.barrier()
        circ.measure(ancillas, creg)
        circ.barrier()

    for t in range(pre_rounds):
        round_on(split_pairs, split_regs[t])
    for t in range(merge_rounds):
        round_on(merged_pairs, merge_regs[t])
    for t in range(post_rounds):
        round_on(split_pairs, split_regs[pre_rounds + t])
    return circ


# ------------------------------------------------------------------------------------------------ E2 circuits
def build_css_memory_circuit(code, rounds, logical_bit, prep="post_burn", burn_in=2, name=None,
                            idle_ns=0.0, idle_where="pre_check"):
    """E2: a generic CSS-code Z-memory, one ancilla per measured stabilizer.

    Works for any code codes.py can build, including the rotated surface code. Unlike the repetition-code circuits
    this does NOT map onto a line, so the transpiler will insert routing SWAPs on heavy-hex hardware; report the
    resulting depth and SWAP count with the data rather than pretending the layout is free.

    `prep` mirrors stabsim: "direct" applies X_bar before any round, "post_burn" runs `burn_in` unrecorded rounds
    first and then applies X_bar to the established code state, so both logical classes share a preparation
    history. X_bar is transversal and commutes with every measured stabilizer, so it is detector-silent either way.

    `idle_ns` inserts an explicit idle on the DATA qubits in every round.  It is the exposure knob for the damping
    sweep: the per-round decay probability becomes gamma = 1 - exp(-(t_round + idle)/T1), with the code, the round
    count and the measured operators unchanged.  The delay is detector-silent by construction -- it applies no
    gate -- so it changes the noise the transcript sees without changing what the transcript is.

    `idle_where` decides WHEN in the round the idle sits, and it is not a cosmetic choice.

      "pre_check"     (default) the idle sits after the ancillas are reset and prepared, immediately before the
                      CNOT layers that imprint the data state on them.  Every recorded syndrome therefore reads a
                      state that has been exposed for the full tau.
      "post_measure"  the idle sits after the ancilla measurement, which is where it was first placed.  Under that
                      placement round t's exposure is only seen by round t+1, so the FIRST recorded round sees no
                      added exposure at all -- and at rounds = 1 the knob is disconnected from the recorded
                      transcript entirely, adding background noise while changing nothing that is measured.  It is
                      kept only so the run that used it stays reproducible.
    """
    if idle_where not in ("pre_check", "post_measure"):
        raise ValueError("idle_where must be 'pre_check' or 'post_measure'")
    z_rows = [np.flatnonzero(r).tolist() for r in code.z_stabilizers]
    x_rows = [] if code.x_stabilizers is None else [np.flatnonzero(r).tolist() for r in code.x_stabilizers]
    n_anc = len(z_rows) + len(x_rows)
    n = code.n + n_anc

    qr = QuantumRegister(n, "q")
    circ = QuantumCircuit(qr, name=name or "{}_T{}_b{}_{}".format(code.name, rounds, logical_bit, prep))
    data = list(range(code.n))
    z_anc = [code.n + k for k in range(len(z_rows))]
    x_anc = [code.n + len(z_rows) + k for k in range(len(x_rows))]

    cregs = [ClassicalRegister(n_anc, "r{}".format(t)) for t in range(rounds)]
    for creg in cregs:
        circ.add_register(creg)

    xbar = np.flatnonzero(code.x_logical()).tolist()

    def apply_xbar():
        for q in xbar:
            circ.x(data[q])

    def apply_idle():
        for q in data:                                         # data qubits only: this is the exposure knob
            circ.delay(int(round(idle_ns)), q, unit="ns")
        circ.barrier()

    def syndrome_round(creg):
        circ.reset(z_anc + x_anc)
        for a in x_anc:
            circ.h(a)
        circ.barrier()
        if idle_ns and idle_where == "pre_check":
            apply_idle()                                       # exposed BEFORE the checks read the data
        for a, support in zip(z_anc, z_rows):                  # Z-type: data controls, ancilla target
            for q in support:
                circ.cx(data[q], a)
        for a, support in zip(x_anc, x_rows):                  # X-type: ancilla controls, data target
            for q in support:
                circ.cx(a, data[q])
        circ.barrier()
        for a in x_anc:
            circ.h(a)
        circ.measure(z_anc + x_anc, creg)
        if idle_ns and idle_where == "post_measure":
            circ.barrier()
            apply_idle()
        circ.barrier()

    if logical_bit and prep == "direct":
        apply_xbar()
    if prep == "post_burn":
        for k in range(burn_in):
            creg = ClassicalRegister(n_anc, "burn{}".format(k))
            circ.add_register(creg)
            syndrome_round(creg)
        if logical_bit:
            apply_xbar()

    for t in range(rounds):
        syndrome_round(cregs[t])
    return circ


# ------------------------------------------------------------------------------------------------ extraction
class _BitsField:
    """Minimal stand-in for a qiskit BitArray, so local validation exercises the hardware extractor unchanged."""

    def __init__(self, bits):
        self._bits = np.asarray(bits, dtype=np.uint8)
        self.num_bits = self._bits.shape[1]

    def to_bool_array(self, order="little"):
        return self._bits if order == "little" else self._bits[:, ::-1]


class _DataFields:
    def __init__(self, mapping):
        for key, value in mapping.items():
            setattr(self, key, value)


class _LocalPubResult:
    def __init__(self, mapping):
        self.data = _DataFields(mapping)


def basic_result_to_pub(result, circuit):
    """Adapt a BasicSimulator (or any BackendV2 memory=True) Result into a SamplerV2-like PubResult.

    Qiskit renders the classical state as space-separated registers, listed in REVERSE registration order, each
    register printed MSB-first. Undoing both conventions here is the only place the two paths differ, and it is
    validated against the noiseless prediction in local_validate.py.
    """
    memory = result.get_memory(circuit)
    names = [creg.name for creg in circuit.cregs]
    sizes = [creg.size for creg in circuit.cregs]

    chunks = [row.split(" ")[::-1] for row in memory]                  # reverse -> registration order
    mapping = {}
    for idx, (name, size) in enumerate(zip(names, sizes)):
        bits = np.array([[int(ch) for ch in chunk[idx][::-1]] for chunk in chunks], dtype=np.uint8)
        if bits.shape[1] != size:
            raise ValueError("register {} parsed to width {}, expected {}".format(name, bits.shape[1], size))
        mapping[name] = _BitsField(bits)
    return _LocalPubResult(mapping)


def _to_bool_array(bit_array):
    """qiskit BitArray -> (shots, num_bits) bool, bit 0 first. Works across the BitArray API variants."""
    if hasattr(bit_array, "to_bool_array"):
        arr = np.asarray(bit_array.to_bool_array(order="little"))
        return arr.astype(np.uint8)
    raw = np.asarray(bit_array.array)                                  # (shots, ceil(num_bits/8)) uint8
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    return bits[:, : bit_array.num_bits].astype(np.uint8)


def bitarrays_to_detectors(pub_result, distance, rounds, witness=False):
    """Convert a SamplerV2 PubResult into the same dict RepCodeMemory.sample() returns.

    The adversary-visible "detectors" array is built ONLY from the per-round ancilla registers; "final_data",
    "final_detectors" and "obs_flip" come from the withheld final readout and are returned separately so that the
    split enforced in the simulator is enforced here too.
    """
    d, t = int(distance), int(rounds)
    data_fields = pub_result.data

    meas = np.stack([_to_bool_array(getattr(data_fields, "r{}".format(k)))[:, : d - 1] for k in range(t)], axis=1)
    final = _to_bool_array(getattr(data_fields, "final"))[:, :d]

    detectors = meas.copy()
    detectors[:, 1:, :] ^= meas[:, :-1, :]

    final_det = (final[:, :-1] ^ final[:, 1:] ^ meas[:, t - 1, :]).astype(np.uint8)

    out = {
        "detectors": detectors.astype(np.uint8),
        "final_detectors": final_det,
        "final_data": final.astype(np.uint8),
        "distance": d,
        "rounds": t,
        "shots": int(meas.shape[0]),
    }
    if witness:
        out["witness"] = _to_bool_array(getattr(data_fields, "w"))[:, :t].astype(np.uint8)
    return out


def css_transcript_from_pub(pub_result, rounds, n_ancilla, burn_in=0):
    """E2: a CSS memory's adversary-visible transcript, in the same shape convention as everything else.

    Detectors compare consecutive syndrome rounds, including across the burn-in boundary when burn-in rounds were
    recorded, so the first recorded round is a real detector rather than a raw syndrome. Round 0 of the whole
    sequence has no predecessor and is dropped -- for a Z-memory started in |0...0> the X-stabilizer outcomes there
    are random, so a "detector" would be comparing against nothing.
    """
    fields = pub_result.data
    sequence = ([_to_bool_array(getattr(fields, "burn{}".format(k)))[:, :n_ancilla] for k in range(burn_in)]
                + [_to_bool_array(getattr(fields, "r{}".format(t)))[:, :n_ancilla] for t in range(rounds)])
    stacked = np.stack(sequence, axis=1)
    detectors = (stacked[:, 1:, :] ^ stacked[:, :-1, :]).astype(np.uint8)
    return {"detectors": detectors, "rounds": rounds, "burn_in": burn_in,
            "n_ancilla": int(n_ancilla), "shots": int(stacked.shape[0])}


def build_zmemory_circuit(code, rounds, logical_bit, burn_in=2, idle_ns=0.0, name=None,
                          x_support=None, echo=False):
    """A Z-basis memory that PREPARES in the full code space but RECORDS only the Z checks.

    WHY THIS EXISTS.  d_Z -- the minimum weight in the Zbar coset of the stabiliser group -- depends only on
    the Z-type stabilisers.  The [[4,1,2]] code's Z group is generated equally well by {ZZZZ, Z0Z2} and by
    {Z0Z2, Z1Z3}, and the second generating set is two DISJOINT WEIGHT-2 checks, which sit on two physical
    edges and need no routing at all.  Its weight-4 X check does need routing, and on heavy-hex hardware that
    single check is what makes the [[4,1,2]] transcript unusable: 109 routed two-qubit gates against the
    repetition code's 12, and a detector background of 0.19 that buries a second-order leak completely.

    So the X check is measured during the burn-in rounds, where it does its real job -- projecting the state
    into the code space -- and is not measured again.  The recorded rounds extract the two weight-2 Z checks
    only.  This is a different experiment from the fully-checked memory and is reported as one; what it is not
    is a different PREDICTION.  The exact transcript law under this recording still has leak order gamma^2
    (local log-log slopes 1.99, 1.98, 1.93 at gamma = 3e-3, 1e-2, 3e-2), because the order is set by d_Z and
    d_Z is set by the Z group, which is untouched.

    The first recorded round's raw syndrome is kept, not dropped.  The usual reason for dropping it -- that a
    Z-memory's X-stabiliser outcomes are random in the first round -- does not apply when no X check is
    recorded: after burn-in the state is in the code space, so every recorded Z outcome is deterministic
    absent noise and the first round is already a detector.

    echo SPLITS EACH EXPOSURE AND FLIPS THE DATA QUBITS IN THE MIDDLE AND AT THE END.  The total
    idle and the relaxation are unchanged; what changes is how much of that relaxation is non-Pauli,
    which is the quantity the record bound is stated in.  See the comment in idle() for the algebra.

    x_support NAMES WHICH LOGICAL-X REPRESENTATIVE LABELS THE RUN, and defaults to code.x_logical().  The
    coset has more than one member and they are not interchangeable on hardware even though they are in the
    ideal description.  For code_412_light, Xbar = X0X2 touches only the A pair while Xbar*S_X = X1X3 touches
    only the B pair, and both send the prepared state to the same target, so which one is used is a control
    on where a preparation-stage imprint lands rather than a change of experiment.
    """
    z_rows = [np.flatnonzero(r).tolist() for r in code.z_stabilizers]
    x_rows = [] if code.x_stabilizers is None else [np.flatnonzero(r).tolist() for r in code.x_stabilizers]
    n_z, n_x = len(z_rows), len(x_rows)
    n = code.n + n_z + n_x

    qr = QuantumRegister(n, "q")
    circ = QuantumCircuit(qr, name=name or "{}_zmem_T{}_b{}".format(code.name, rounds, logical_bit))
    data = list(range(code.n))
    z_anc = [code.n + k for k in range(n_z)]
    x_anc = [code.n + n_z + k for k in range(n_x)]

    burn_regs = [ClassicalRegister(n_z + n_x, "burn{}".format(k)) for k in range(burn_in)]
    rec_regs = [ClassicalRegister(n_z, "r{}".format(t)) for t in range(rounds)]
    for creg in burn_regs + rec_regs:
        circ.add_register(creg)

    def idle():
        if not idle_ns:
            return
        if not echo:
            for q in data:
                circ.delay(int(round(idle_ns)), q, unit="ns")
            circ.barrier()
            return
        # Split the exposure and flip the data qubits in the middle and again at the end.  The two
        # X layers compose to the identity, so the recorded checks see the same Pauli frame and the
        # code state is untouched; what changes is the character of the relaxation, not its amount.
        # Amplitude damping of strength a on each half gives, in the Bloch picture,
        #     (x, y, z) -> ((1-a)x, (1-a)y, (1-a)^2 z - a^2),
        # whose distance to the Pauli channel with the same contractions is exactly a^2, against
        # gamma = 1 - (1-a)^2 for the same total exposure left alone.  The relaxation is unchanged;
        # only its non-Pauli part is suppressed, and that is the only part the bound charges.
        half = int(round(idle_ns / 2.0))
        for _ in range(2):
            for q in data:
                circ.delay(half, q, unit="ns")
            circ.barrier()
            for q in data:
                circ.x(q)
            circ.barrier()

    def full_round(creg):
        circ.reset(z_anc + x_anc)
        for a in x_anc:
            circ.h(a)
        circ.barrier()
        idle()
        for a, support in zip(z_anc, z_rows):
            for q in support:
                circ.cx(data[q], a)
        for a, support in zip(x_anc, x_rows):
            for q in support:
                circ.cx(a, data[q])
        circ.barrier()
        for a in x_anc:
            circ.h(a)
        circ.measure(z_anc + x_anc, creg)
        circ.barrier()

    def z_round(creg):
        circ.reset(z_anc)
        circ.barrier()
        idle()                                                 # exposure BEFORE the checks read the data
        for a, support in zip(z_anc, z_rows):
            for q in support:
                circ.cx(data[q], a)
        circ.barrier()
        circ.measure(z_anc, creg)
        circ.barrier()

    for creg in burn_regs:
        full_round(creg)
    if logical_bit:
        support = (np.flatnonzero(code.x_logical()).tolist() if x_support is None
                   else [int(q) for q in x_support])
        for q in support:
            circ.x(data[q])
    for creg in rec_regs:
        z_round(creg)
    return circ


def zmemory_transcript_from_pub(pub_result, rounds, n_z):
    """Detector record for build_zmemory_circuit: first recorded round raw, then consecutive differences.

    Burn-in outcomes are NOT part of the transcript here.  They are preparation: they project the state into
    the code space before the logical operator is applied, and both logical classes see the same preparation.
    """
    fields = pub_result.data
    stacked = np.stack([_to_bool_array(getattr(fields, "r{}".format(t)))[:, :n_z] for t in range(rounds)],
                       axis=1)
    det = stacked.copy()
    det[:, 1:, :] ^= stacked[:, :-1, :]
    return {"detectors": det.astype(np.uint8), "rounds": rounds, "n_z": int(n_z),
            "shots": int(stacked.shape[0])}


def merge_transcript_from_pub(pub_result, distance, pre_rounds, merge_rounds, post_rounds):
    """E3: split-phase and merge-phase records, plus the per-round joint-parity report.

    The parity report is the XOR of the first d outcomes of a merged round, which is Zbar_A Zbar_B by the
    telescoping identity. Split and merge records are returned separately so the adversary can be run with and
    without the charged record -- the control and the converse arm come from one submitted circuit.
    """
    d = int(distance)
    fields = pub_result.data
    n_split = 2 * (d - 1)
    n_merged = 2 * d - 1

    split = np.stack([_to_bool_array(getattr(fields, "s{}".format(t)))[:, :n_split]
                      for t in range(pre_rounds + post_rounds)], axis=1)
    merged = np.stack([_to_bool_array(getattr(fields, "m{}".format(t)))[:, :n_merged]
                       for t in range(merge_rounds)], axis=1)

    def detectors(block):
        out = block.copy()
        out[:, 1:, :] ^= block[:, :-1, :]
        return out.astype(np.uint8)

    shots = split.shape[0]
    per_round = merged[:, :, :d].sum(axis=2) % 2
    votes = per_round.sum(axis=1)
    estimate = (votes * 2 > merge_rounds).astype(np.uint8)

    return {"honest_detectors": detectors(split).reshape(shots, -1),
            "merge_detectors": detectors(merged).reshape(shots, -1),
            "parity_reports": per_round.astype(np.uint8),
            "parity_estimate": estimate,
            "distance": d, "merge_rounds": int(merge_rounds), "shots": shots}


def merge_frame_pair(res_f0, res_f1, logical_bit):
    """Interleave the two frame circuits' results into one frame-randomized sample, and compute obs_flip.

    obs_flip needs the frame, which is known per sub-result, so it is computed here rather than in the extractor.
    """
    out = {}
    for key in ("detectors", "final_detectors", "final_data"):
        out[key] = np.concatenate([res_f0[key], res_f1[key]], axis=0)
    n0, n1 = res_f0["shots"], res_f1["shots"]
    frame = np.concatenate([np.zeros(n0, np.uint8), np.ones(n1, np.uint8)])
    out["frame"] = frame
    out["obs_flip"] = (out["final_data"][:, 0] ^ frame ^ np.uint8(logical_bit)).astype(np.uint8)
    out["logical_bit"] = int(logical_bit)
    out["distance"] = res_f0["distance"]
    out["rounds"] = res_f0["rounds"]
    out["shots"] = n0 + n1
    if "witness" in res_f0:
        out["witness"] = np.concatenate([res_f0["witness"], res_f1["witness"]], axis=0)
    return out


def add_obs_flip(res, logical_bit, frame=0):
    """Attach obs_flip to a single-frame hardware result (frame is a constant for that circuit)."""
    res = dict(res)
    res["frame"] = np.full(res["shots"], int(frame), np.uint8)
    res["obs_flip"] = (res["final_data"][:, 0] ^ np.uint8(frame) ^ np.uint8(logical_bit)).astype(np.uint8)
    res["logical_bit"] = int(logical_bit)
    return res
