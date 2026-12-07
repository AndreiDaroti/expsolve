"""Fixed-grid Hamiltonian simulation and Qiskit compilation.
Tensor site 0 is the most significant tensor factor (Qiskit qubit M-1).
Hamiltonians use full Pauli matrices and hbar=1.
"""
import itertools
import math
import numpy as np
from scipy.linalg import expm
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
except ImportError:
    QuantumCircuit = UnitaryGate = Operator = None


def _require_qiskit():
    if QuantumCircuit is None:
        raise ImportError("Install the circuit extra: pip install -e '.[circuits]'")


def _validate_grid(M, T, N, start_time=0.0):
    if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or M < 1:
        raise ValueError("M must be a positive integer")
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer")
    if not np.isfinite(T) or T <= 0 or not np.isfinite(start_time):
        raise ValueError("Require finite T>0 and start_time")


def _checked_hamiltonian(H, M):
    H = np.asarray(H, dtype=complex)
    if H.shape != (2**M, 2**M) or not np.all(np.isfinite(H)):
        raise ValueError("Expected a finite (2**M, 2**M) Hamiltonian")
    if not np.allclose(H, H.conj().T, atol=1e-12, rtol=1e-12):
        raise ValueError("Hamiltonian must be Hermitian")
    return H

# ---------------------------------------------------------------------
# Pauli / tensor utilities
# ---------------------------------------------------------------------

def single_qubit_paulis():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {"I": I, "X": X, "Y": Y, "Z": Z}


def tensor_index_to_qiskit_qubit(tensor_index, M):
    """site 0 ⊗ site 1 ... maps to Qiskit's |q_{M-1} ... q_0> basis."""
    if not 0 <= tensor_index < M:
        raise ValueError("tensor_index outside register")
    return M - 1 - tensor_index


def build_pauli_basis(M):
    P = single_qubit_paulis()
    basis = {}
    for letters in itertools.product("IXYZ", repeat=M):
        label = "".join(letters)
        mat = np.array([[1.0 + 0.0j]])
        for letter in letters:
            mat = np.kron(mat, P[letter])
        basis[label] = mat
    return basis


def decompose_H_into_paulis(H_mat, basis, atol=1e-12):
    H_mat = np.asarray(H_mat, dtype=complex)
    if H_mat.ndim != 2 or H_mat.shape[0] < 1:
        raise ValueError("Hamiltonian must be square")
    dim = H_mat.shape[0]
    M = int(round(np.log2(dim)))
    if H_mat.shape != (2**M, 2**M):
        raise ValueError("Hamiltonian dimension must be a power of two")

    coeffs = {}
    for label, P in basis.items():
        coeff = np.trace(P.conj().T @ H_mat) / (2**M)
        if abs(coeff) > atol:
            coeffs[label] = coeff
    return coeffs


def pauli_weight(label):
    return sum(ch != "I" for ch in label)


def pauli_strings_commute(p, q):
    anticommutes = 0
    for a, b in zip(p, q):
        if a == "I" or b == "I" or a == b:
            continue
        anticommutes += 1
    return anticommutes % 2 == 0


def append_pauli_rotation(qc, pauli_str, coeff, tau):
    """
    Append exp(-i * coeff * tau * P) for ANY tensor-product Pauli string P.

    This replaces the older validation-unfriendly behaviour where mixed-axis
    or weight>2 strings could be silently omitted.
    """
    coeff = np.real_if_close(coeff, tol=1000)
    if abs(np.imag(coeff)) > 1e-10:
        raise ValueError(f"Non-real Pauli coefficient for {pauli_str}: {coeff}")
    c = float(np.real(coeff))

    M = len(pauli_str)
    active = [
        (site, letter, tensor_index_to_qiskit_qubit(site, M))
        for site, letter in enumerate(pauli_str)
        if letter != "I"
    ]
    if not active:
        qc.global_phase -= c * tau
        return

    # Map X/Y factors to Z.
    for _, letter, q in active:
        if letter == "X":
            qc.h(q)
        elif letter == "Y":
            qc.sdg(q)
            qc.h(q)
        elif letter != "Z":
            raise ValueError(f"Unknown Pauli letter {letter!r}")

    target = active[-1][2]
    controls = [q for _, _, q in active[:-1]]
    for q in controls:
        qc.cx(q, target)

    qc.rz(2.0 * c * tau, target)

    for q in reversed(controls):
        qc.cx(q, target)

    # Undo basis changes.
    for _, letter, q in reversed(active):
        if letter == "X":
            qc.h(q)
        elif letter == "Y":
            qc.h(q)
            qc.s(q)


def _block_matrix(block_terms, pauli_basis, M):
    H_block = np.zeros((2**M, 2**M), dtype=complex)
    for label, coeff in block_terms.items():
        H_block += coeff * pauli_basis[label]
    return H_block


# ---------------------------------------------------------------------
# Block builders used by the flexible and QOALA-style methods
# ---------------------------------------------------------------------

def pauli_term_blocks(H_func, t, M, pauli_basis=None, atol=1e-12):
    if pauli_basis is None:
        pauli_basis = build_pauli_basis(M)
    coeffs = decompose_H_into_paulis(H_func(t), pauli_basis, atol=atol)
    return {
        label: {label: coeff}
        for label, coeff in coeffs.items()
        if label != "I" * M
    }


def interaction_single_spin_blocks(H_func, t, M, pauli_basis=None, atol=1e-12):
    if pauli_basis is None:
        pauli_basis = build_pauli_basis(M)
    coeffs = decompose_H_into_paulis(H_func(t), pauli_basis, atol=atol)
    grouped = {"interaction": {}, "single_spin": {}}
    for label, coeff in coeffs.items():
        if label == "I" * M:
            continue
        if pauli_weight(label) == 1:
            grouped["single_spin"][label] = coeff
        else:
            grouped["interaction"][label] = coeff
    return {name: terms for name, terms in grouped.items() if terms}


def _axis_blocks(H_func, t, M, order=("X", "Z", "Y"), pauli_basis=None, atol=1e-12):
    if pauli_basis is None:
        pauli_basis = build_pauli_basis(M)
    coeffs = decompose_H_into_paulis(H_func(t), pauli_basis, atol=atol)
    grouped = {"X": {}, "Y": {}, "Z": {}}
    bad = []
    for label, coeff in coeffs.items():
        if label == "I" * M:
            continue
        letters = {ch for ch in label if ch != "I"}
        if len(letters) != 1:
            bad.append(label)
            continue
        axis = next(iter(letters))
        grouped[axis][label] = coeff
    if bad:
        raise ValueError(f"Axis blocks require pure-axis strings; found {bad}")
    return {axis: grouped[axis] for axis in order if grouped[axis]}


def xyz_axis_blocks(H_func, t, M, pauli_basis=None, atol=1e-12):
    return _axis_blocks(H_func, t, M, ("X", "Y", "Z"), pauli_basis, atol)


def xzy_axis_blocks(H_func, t, M, pauli_basis=None, atol=1e-12):
    return _axis_blocks(H_func, t, M, ("X", "Z", "Y"), pauli_basis, atol)


def resolve_block_builder(block_builder):
    if callable(block_builder):
        return block_builder
    if block_builder in {"pauli_terms", "current"}:
        return pauli_term_blocks
    if block_builder in {"interaction_single", "interaction_single_spin", "qoala_blocks"}:
        return interaction_single_spin_blocks
    if block_builder in {"xyz", "xyz_blocks"}:
        return xyz_axis_blocks
    if block_builder in {"xzy", "xzy_blocks"}:
        return xzy_axis_blocks
    raise ValueError(f"Unknown block builder: {block_builder!r}")

# ---------------------------------------------------------------------
# Splitting formulas and corrected circuit compiler
# ---------------------------------------------------------------------

def merge_adjacent_blocks(sequence, atol=1e-15):
    merged = []
    for name, weight in sequence:
        weight = float(weight)
        if abs(weight) <= atol:
            continue
        if merged and merged[-1][0] == name:
            merged[-1] = (name, merged[-1][1] + weight)
        else:
            merged.append((name, weight))
    return [(n, w) for n, w in merged if abs(w) > atol]


def build_splitting_sequence(blocks, splitting="lie"):
    names = list(blocks)
    if not names:
        return []
    if callable(splitting):
        return list(splitting(blocks))
    if splitting in {"lie", "trotter1", "first_order"}:
        return [(name, 1.0) for name in names]
    if splitting in {"strang", "suzuki2", "second_order"}:
        if len(names) == 1:
            return [(names[0], 1.0)]
        return (
            [(name, 0.5) for name in names[:-1]]
            + [(names[-1], 1.0)]
            + [(name, 0.5) for name in reversed(names[:-1])]
        )
    if splitting in {"yoshida4", "suzuki4", "fourth_order"}:
        x0 = -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0))
        x1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
        s2 = build_splitting_sequence(blocks, "strang")
        return merge_adjacent_blocks(
            [(n, x1*w) for n, w in s2]
            + [(n, x0*w) for n, w in s2]
            + [(n, x1*w) for n, w in s2]
        )
    raise ValueError(f"Unknown splitting: {splitting!r}")


def choose_sample_time(t_left, t_right, rule="midpoint"):
    if callable(rule):
        return float(rule(t_left, t_right))
    if rule == "midpoint":
        return 0.5 * (t_left + t_right)
    if rule == "left":
        return t_left
    if rule == "right":
        return t_right
    raise ValueError(f"Unknown sampling rule {rule!r}")


def cf42_stage_hamiltonians(H_func, t_left, dt, quadrature_options=None):
    """
    Canonical fourth-order, two-exponential commutator-free Magnus (CF4/CF42)
    time integrator.

    The Hamiltonian is sampled at the two Gauss-Legendre nodes

        c1 = 1/2 - sqrt(3)/6,
        c2 = 1/2 + sqrt(3)/6,

    and the two effective stage Hamiltonians are

        B1 = a11 H(t+c1 h) + a12 H(t+c2 h),
        B2 = a21 H(t+c1 h) + a22 H(t+c2 h),

    with

        a11 = a22 = 1/4 + sqrt(3)/6,
        a12 = a21 = 1/4 - sqrt(3)/6.

    Appending B1 and then B2 gives the propagator exp(-i h B2) exp(-i h B1),
    which is fourth order in time for a sufficiently smooth H(t).

    quadrature_options is retained only for backwards API compatibility; this
    canonical Gauss-node formulation does not require numerical quadrature.
    """
    sqrt3 = np.sqrt(3.0)
    c1 = 0.5 - sqrt3 / 6.0
    c2 = 0.5 + sqrt3 / 6.0
    a11 = 0.25 + sqrt3 / 6.0
    a12 = 0.25 - sqrt3 / 6.0
    a21 = a12
    a22 = a11

    H1 = np.asarray(H_func(t_left + c1 * dt), dtype=complex)
    H2 = np.asarray(H_func(t_left + c2 * dt), dtype=complex)

    B1 = a11 * H1 + a12 * H2
    B2 = a21 * H1 + a22 * H2

    return [
        {
            "name": "cf42_stage1",
            "hamiltonian": B1,
            "t_eval": (t_left + c1 * dt, t_left + c2 * dt),
        },
        {
            "name": "cf42_stage2",
            "hamiltonian": B2,
            "t_eval": (t_left + c1 * dt, t_left + c2 * dt),
        },
    ]

def build_time_stages(
    H_func, t_left, dt, *,
    time_integrator="sampled",
    time_sample="midpoint",
    quadrature_options=None,
):
    if time_integrator in {"sampled", "piecewise_constant"}:
        t_eval = choose_sample_time(t_left, t_left + dt, time_sample)
        return [{
            "name": "sampled",
            "hamiltonian": np.asarray(H_func(t_eval), dtype=complex),
            "t_eval": t_eval,
        }]
    if time_integrator in {"cf42", "commutator_free_42"}:
        return cf42_stage_hamiltonians(
            H_func, t_left, dt, quadrature_options=quadrature_options
        )
    if callable(time_integrator):
        return list(time_integrator(H_func, t_left, dt))
    raise ValueError(f"Unknown time integrator {time_integrator!r}")


def append_exact_single_spin_block(qc, block_terms, M, tau):
    P = single_qubit_paulis()
    local = {site: np.zeros((2, 2), dtype=complex) for site in range(M)}
    for label, coeff in block_terms.items():
        active = [(site, ch) for site, ch in enumerate(label) if ch != "I"]
        if len(active) != 1:
            raise ValueError(f"Non-single-spin term in single block: {label}")
        site, ch = active[0]
        local[site] += coeff * P[ch]

    for site, h_local in local.items():
        if np.linalg.norm(h_local) <= 1e-15:
            continue
        q = tensor_index_to_qiskit_qubit(site, M)
        qc.append(UnitaryGate(expm(-1j * tau * h_local), label=f"Hss[{site}]"), [q])


def append_exact_interaction_block(qc, block_terms, M, tau, pauli_basis):
    labels = list(block_terms)
    if all(pauli_strings_commute(p, q) for i, p in enumerate(labels) for q in labels[i+1:]):
        for label, coeff in block_terms.items():
            append_pauli_rotation(qc, label, coeff, tau)
        return
    H_int = _block_matrix(block_terms, pauli_basis, M)
    if np.linalg.norm(H_int) <= 1e-15:
        return
    qc.append(
        UnitaryGate(expm(-1j * tau * H_int), label="Hint"),
        list(range(M)),
    )


def append_hamiltonian_stage(
    qc, H_stage, M, dt, *,
    splitting,
    block_builder,
    pauli_basis,
    atol=1e-12,
):
    H_stage = _checked_hamiltonian(H_stage, M)
    qc.global_phase -= float(np.trace(H_stage).real / (2**M)) * dt
    builder = resolve_block_builder(block_builder)

    def const_H(_t):
        return H_stage

    blocks = builder(const_H, 0.0, M, pauli_basis=pauli_basis, atol=atol)
    sequence = build_splitting_sequence(blocks, splitting)

    for block_name, weight in sequence:
        tau = weight * dt
        terms = blocks[block_name]

        if builder is interaction_single_spin_blocks:
            if block_name == "single_spin":
                append_exact_single_spin_block(qc, terms, M, tau)
            elif block_name == "interaction":
                append_exact_interaction_block(qc, terms, M, tau, pauli_basis)
            else:
                raise ValueError(block_name)
            continue

        # pauli_terms: one exact Pauli exponential per block.
        # axis blocks: all terms in a block commute, so this product is exact.
        labels = list(terms)
        if len(labels) > 1:
            for i, p in enumerate(labels):
                for q in labels[i+1:]:
                    if not pauli_strings_commute(p, q):
                        raise ValueError(
                            f"Noncommuting terms {p},{q} were placed in a "
                            "Pauli-product block. Use exact block exponentiation."
                        )
        for label, coeff in terms.items():
            append_pauli_rotation(qc, label, coeff, tau)

    return {"block_names": list(blocks), "sequence": sequence}


def append_split_step(
    qc, H_func, M, t_left, dt, *,
    time_integrator="sampled",
    splitting="lie",
    block_builder="pauli_terms",
    time_sample="midpoint",
    pauli_basis=None,
    atol=1e-12,
    quadrature_options=None,
):
    if pauli_basis is None:
        pauli_basis = build_pauli_basis(M)
    stages = build_time_stages(
        H_func, t_left, dt,
        time_integrator=time_integrator,
        time_sample=time_sample,
        quadrature_options=quadrature_options,
    )
    stage_meta = []
    for stage in stages:
        info = append_hamiltonian_stage(
            qc, stage["hamiltonian"], M, dt,
            splitting=splitting,
            block_builder=block_builder,
            pauli_basis=pauli_basis,
            atol=atol,
        )
        info["stage_name"] = stage["name"]
        if "t_eval" in stage:
            info["t_eval"] = stage["t_eval"]
        stage_meta.append(info)
    return stage_meta


def compile_split_hamiltonian(
    H_func, M, T, N, *,
    start_time=0.0,
    time_integrator="sampled",
    splitting="lie",
    block_builder="pauli_terms",
    time_sample="midpoint",
    atol=1e-12,
    quadrature_options=None,
):
    _require_qiskit()
    _validate_grid(M, T, N, start_time)
    N = int(N)

    dt = T / N
    basis = build_pauli_basis(M)
    qc = QuantumCircuit(M)
    step_meta = []

    for n in range(N):
        t_left = start_time + n * dt
        meta = append_split_step(
            qc, H_func, M, t_left, dt,
            time_integrator=time_integrator,
            splitting=splitting,
            block_builder=block_builder,
            time_sample=time_sample,
            pauli_basis=basis,
            atol=atol,
            quadrature_options=quadrature_options,
        )
        step_meta.append(meta)

    return qc, {
        "M": M, "T": T, "N": N, "dt": dt,
        "start_time": start_time,
        "time_integrator": time_integrator,
        "splitting": splitting,
        "block_builder": block_builder,
        "time_sample": time_sample,
        "step_meta": step_meta,
    }


def compile_flexible(
    H_func, M, T, N, *,
    splitting="strang",
    block_builder="pauli_terms",
    time_sample="midpoint",
):
    """Corrected compact version of the flexible-splitting notebook compiler."""
    return compile_split_hamiltonian(
        H_func, M, T, N,
        splitting=splitting,
        block_builder=block_builder,
        time_sample=time_sample,
        time_integrator="sampled",
    )


def circuit_unitary(qc):
    if isinstance(qc, np.ndarray):
        return qc
    _require_qiskit()
    return np.asarray(Operator(qc).data, dtype=complex)


def circuit_final_state(qc, psi0):
    psi0 = np.asarray(psi0, dtype=complex).reshape(-1)
    return circuit_unitary(qc) @ psi0


def dense_split_unitary(H_func, M, T, N, *, start_time=0.0,
                        time_integrator="sampled", splitting="lie",
                        block_builder="pauli_terms", time_sample="midpoint",
                        atol=1e-12, quadrature_options=None):
    """Dense classical implementation of the same splitting schedule.

    This is not a hardware circuit. Useful for verifying small systems without
    Qiskit. Matrix multiplication follows chronological application order.
    """
    _validate_grid(M, T, N, start_time)
    basis = build_pauli_basis(M)
    builder = resolve_block_builder(block_builder)
    U = np.eye(2**M, dtype=complex)
    dt = T/N
    for i in range(N):
        for stage in build_time_stages(H_func, start_time+i*dt, dt,
                time_integrator=time_integrator, time_sample=time_sample,
                quadrature_options=quadrature_options):
            H = _checked_hamiltonian(stage["hamiltonian"], M)
            blocks = builder(lambda _: H, 0., M, pauli_basis=basis, atol=atol)
            U = np.exp(-1j*dt*np.trace(H).real/(2**M))*U
            for name, w in build_splitting_sequence(blocks, splitting):
                terms = blocks[name]
                if builder is not interaction_single_spin_blocks:
                    labels = list(terms)
                    if any(not pauli_strings_commute(p,q) for j,p in enumerate(labels) for q in labels[j+1:]):
                        raise ValueError("Noncommuting Pauli-product block")
                U = expm(-1j*dt*w*_block_matrix(terms,basis,M)) @ U
    return U
