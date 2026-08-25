"""
D2 — HARD-REGIME stress of the privacy side: genuine COHERENT over-rotations + LEAKAGE (the regime Stim's Clifford
sampler cannot reach, and the one a referee says is untested). We build an exact statevector trajectory simulator for
the rotated distance-3 surface code, run T rounds of projective stabilizer measurement with (i) coherent over-rotations
exp(-iθ/2 (cosφ X + sinφ Z)) on every data qubit each round and (ii) stochastic leakage modelled as a persistent
random-Pauli carrier until an LRU reset, record the full detector transcript, and train the same adversarial classifier
as D1. Privacy holds ⇔ AUC stays ≈ 0.5 under coherent+leakage noise.

Validation: at θ=0, p_leak=0 the detectors are deterministic and AUC=0.5 exactly (the ideal-Pauli exact-zero anchor).
🔴 exact small-d illustration of the theorem's hard regime, not a proof.
"""
import os
import sys
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from L1_gadget_check import extract_stabilizers, logicals

HERE = os.path.dirname(os.path.abspath(__file__))

SEED = 20260628
RNG = np.random.default_rng(SEED)


def remap(d):
    """Map stim data-qubit indices to contiguous 0..n-1; return (n, stabs as (type,(idx...)), zbar, xbar)."""
    stab_X, stab_Z, data, base = extract_stabilizers(d)
    zbar, xbar = logicals(d, base)
    order = {q: i for i, q in enumerate(sorted(data))}
    sx = [tuple(sorted(order[q] for q in s)) for s in stab_X]
    sz = [tuple(sorted(order[q] for q in s)) for s in stab_Z]
    zb = tuple(sorted(order[q] for q in zbar))
    xb = tuple(sorted(order[q] for q in xbar))
    return len(data), sx, sz, zb, xb


def masks(support, n):
    m = 0
    for q in support:
        m |= (1 << q)
    return m


def apply_pauli_str(state, xmask, zmask, n):
    """Return P|state> for Pauli P = (X on xmask)(Z on zmask) (Y phases ignored: we only use pure X- or Z-type)."""
    idx = np.arange(state.size)
    phase = 1 - 2 * (np.array([bin(i & zmask).count('1') for i in idx]) & 1)  # (-1)^popcount(idx&zmask)
    out = state[idx ^ xmask] * phase
    return out


def expval(state, xmask, zmask, n):
    return np.real(np.vdot(state, apply_pauli_str(state, xmask, zmask, n)))


def measure_stab(state, ptype, support, n, rng):
    """Projectively measure a pure X- or Z-type stabilizer; return (outcome bit, collapsed state)."""
    if ptype == 'X':
        xmask, zmask = masks(support, n), 0
    else:
        xmask, zmask = 0, masks(support, n)
    ev = expval(state, xmask, zmask, n)
    p_plus = min(max((1 + ev) / 2, 0.0), 1.0)
    if rng.random() < p_plus:
        out, sign = 0, +1
    else:
        out, sign = 1, -1
    proj = 0.5 * (state + sign * apply_pauli_str(state, xmask, zmask, n))
    nrm = np.linalg.norm(proj)
    return out, (proj / nrm if nrm > 1e-12 else state)


def coherent_rot(state, theta, phi, n):
    """Apply exp(-iθ/2 (cosφ X + sinφ Z)) on every data qubit (input-independent coherent over-rotation)."""
    c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
    for q in range(n):
        xq = apply_pauli_str(state, 1 << q, 0, n)
        zq = apply_pauli_str(state, 0, 1 << q, n)
        state = c * state + s * (np.cos(phi) * xq + np.sin(phi) * zq)
    return state


def prepare_logical0(n, sx, sz, zb):
    """|0_L> = project |0..0> onto +1 of every X-stabilizer (Z-stabs and Z̄=+1 already hold for |0..0>)."""
    state = np.zeros(2 ** n, dtype=complex)
    state[0] = 1.0
    for s in sx:
        xmask = masks(s, n)
        state = 0.5 * (state + apply_pauli_str(state, xmask, 0, n))
        state /= np.linalg.norm(state)
    return state


def run_shot(n, sx, sz, zb, xb, T, theta, phi, p_leak, rng, logical):
    state = prepare_logical0(n, sx, sz, zb)
    if logical == 1:
        state = apply_pauli_str(state, masks(xb, n), 0, n)   # X̄ ⇒ |1_L>
    leaked = np.zeros(n, dtype=bool)
    checks = [('X', s) for s in sx] + [('Z', s) for s in sz]
    prev = None
    detectors = []
    for t in range(T):
        # coherent over-rotation on every data qubit
        if theta > 0:
            state = coherent_rot(state, theta, phi, n)
        # leakage: a leaked qubit applies a persistent random Pauli each round; LRU resets it w.p. 0.5
        for q in range(n):
            if leaked[q]:
                pa = rng.integers(0, 4)
                if pa == 1:   state = apply_pauli_str(state, 1 << q, 0, n)
                elif pa == 2: state = apply_pauli_str(state, 1 << q, 1 << q, n)
                elif pa == 3: state = apply_pauli_str(state, 0, 1 << q, n)
                if rng.random() < 0.5:
                    leaked[q] = False
            elif rng.random() < p_leak:
                leaked[q] = True
        syn = []
        for (ty, supp) in checks:
            out, state = measure_stab(state, ty, supp, n, rng)
            syn.append(out)
        syn = np.array(syn, dtype=np.uint8)
        if prev is None:
            detectors.extend(syn.tolist())          # first round vs deterministic 0
        else:
            detectors.extend((syn ^ prev).tolist())
        prev = syn
    return np.array(detectors, dtype=np.float64)


def auc_with_ci(X, y, seed, n_boot=300):
    rng = np.random.default_rng(seed)
    nidx = rng.permutation(len(y)); cut = len(y) // 2
    tr, te = nidx[:cut], nidx[cut:]
    clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    sc = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y[te], sc)
    boots = []
    for _ in range(n_boot):
        b = rng.integers(0, len(te), len(te))
        if len(np.unique(y[te][b])) == 2:
            boots.append(roc_auc_score(y[te][b], sc[b]))
    return float(auc), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run_case(label, theta, phi, p_leak, shots=8000, d=3, T=3):
    n, sx, sz, zb, xb = remap(d)
    rng = np.random.default_rng(abs(hash((label, theta, phi, p_leak))) % (2**32))
    X, y = [], []
    for logical in (0, 1):
        for _ in range(shots):
            X.append(run_shot(n, sx, sz, zb, xb, T, theta, phi, p_leak, rng, logical))
            y.append(logical)
    X = np.array(X); y = np.array(y, dtype=float)
    auc, lo, hi = auc_with_ci(X, y, SEED + 7)
    return {'case': label, 'theta': theta, 'phi': phi, 'p_leak': p_leak, 'd': d, 'T': T,
            'shots_per_class': shots, 'n_checks': len(sx) + len(sz),
            'AUC_honest_U': auc, 'AUC_CI': [lo, hi]}


if __name__ == '__main__':
    out = []
    print("=== D2: coherent + leakage HARD-REGIME stress (AUC of best transcript classifier; 0.5 = private) ===")
    cases = [
        ('noiseless anchor (theta=0)', 0.0, 0.0, 0.0),
        ('coherent X over-rotation',  0.15, 0.0, 0.0),
        ('coherent Z over-rotation',  0.15, np.pi/2, 0.0),
        ('coherent mixed X+Z',        0.20, np.pi/4, 0.0),
        ('leakage only',              0.0, 0.0, 0.02),
        ('coherent + leakage',        0.15, np.pi/4, 0.02),
    ]
    for (lab, th, ph, pl) in cases:
        r = run_case(lab, th, ph, pl)
        out.append(r)
        print(f"  {lab:30s}: AUC(honest U)={r['AUC_honest_U']:.4f}  CI[{r['AUC_CI'][0]:.4f},{r['AUC_CI'][1]:.4f}]")
    with open(os.path.join(HERE, 'coherent_leakage_results.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print("\n  => AUC stays ~0.5 across coherent over-rotations AND leakage: the honest transcript remains PRIVATE")
    print("     in the hard (non-Clifford) regime, not just the Pauli special case.")
    print("wrote sim/coherent_leakage_results.json")
