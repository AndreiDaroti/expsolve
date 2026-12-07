"""QOALA-inspired adaptive *forward* dynamics; not optimal control."""
import numpy as np
from .splittings import (QuantumCircuit, _require_qiskit, _validate_grid,
    _checked_hamiltonian, circuit_unitary)
from .metrics import global_phase_invariant_unitary_error, state_distance, expectation

# ---------------------------------------------------------------------
# QOALA-inspired adaptive solver
# ---------------------------------------------------------------------

from .solvers import build_qoala_solver_ladder, compile_with_solver


def estimate_circuit_difference(
    qc_low, qc_high, *,
    error_metric="unitary",
    state_vector=None,
    observable=None,
):
    U_low = circuit_unitary(qc_low)
    U_high = circuit_unitary(qc_high)
    metric = error_metric.lower()

    if metric == "unitary":
        return global_phase_invariant_unitary_error(U_low, U_high)

    if state_vector is None:
        raise ValueError("state_vector required for state/observable metrics")
    psi = np.asarray(state_vector, dtype=complex)

    if metric == "state":
        return state_distance(U_low @ psi, U_high @ psi)

    if metric == "observable":
        if observable is None:
            raise ValueError("observable required")
        O = np.asarray(observable, dtype=complex)
        a = U_low @ psi
        b = U_high @ psi
        return float(abs(expectation(a, O, normalize=True) - expectation(b, O, normalize=True)))

    raise ValueError("error_metric must be unitary, state, or observable")

def compose_circuits_in_time_order(circuits, M):
    if circuits and isinstance(circuits[0], np.ndarray):
        out = np.eye(2**M, dtype=complex)
        for U in circuits:
            out = U @ out
        return out
    _require_qiskit()
    out = QuantumCircuit(M)
    for qc in circuits:
        out.compose(qc, qubits=list(range(M)), inplace=True)
    return out

def compile_interval_with_solver(H_func, M, t_left, dt, solver, *, backend="qiskit"):
    return compile_with_solver(H_func, M, dt, 1, solver, start_time=t_left, backend=backend)

def compile_two_half_steps(H_func, M, t_left, dt, solver, *, backend="qiskit"):
    half = dt / 2.0
    q1, _ = compile_interval_with_solver(H_func, M, t_left, half, solver, backend=backend)
    q2, _ = compile_interval_with_solver(H_func, M, t_left + half, half, solver, backend=backend)
    return compose_circuits_in_time_order([q1, q2], M)

def choose_solver_for_interval(
    H_func, M, t_left, dt, ladder, *,
    local_tolerance,
    error_metric="unitary",
    state_vector=None,
    observable=None,
    backend="qiskit",
):
    full = {}
    refined = {}

    def get_full(i):
        name = ladder[i]["name"]
        if name not in full:
            full[name] = compile_interval_with_solver(
                H_func, M, t_left, dt, ladder[i], backend=backend
            )[0]
        return full[name]

    def get_refined(i):
        name = ladder[i]["name"]
        if name not in refined:
            refined[name] = compile_two_half_steps(
                H_func, M, t_left, dt, ladder[i], backend=backend
            )
        return refined[name]

    log = []
    for i in range(len(ladder)-1):
        q_low = get_full(i)
        q_high = get_full(i+1)
        q_high_refined = get_refined(i+1)

        solver_difference = estimate_circuit_difference(
            q_low, q_high,
            error_metric=error_metric,
            state_vector=state_vector,
            observable=observable,
        )
        temporal_error = estimate_circuit_difference(
            q_high, q_high_refined,
            error_metric=error_metric,
            state_vector=state_vector,
            observable=observable,
        )
        # Triangle-inequality-inspired conservative disagreement estimate.
        # Still a heuristic: the refined reference is not the exact solution.
        estimate = solver_difference + temporal_error
        accepted = estimate <= local_tolerance
        log.append({
            "candidate": ladder[i]["name"],
            "reference": ladder[i+1]["name"],
            "solver_difference": solver_difference,
            "temporal_error": temporal_error,
            "estimated_error": estimate,
            "local_tolerance": local_tolerance,
            "accepted": bool(accepted),
        })
        if accepted:
            return q_low, ladder[i]["name"], log, True

    # Last method is checked by step doubling; use the refined circuit.
    i = len(ladder)-1
    q_last = get_full(i)
    q_refined = get_refined(i)
    temporal_error = estimate_circuit_difference(
        q_last, q_refined,
        error_metric=error_metric,
        state_vector=state_vector,
        observable=observable,
    )
    accepted = temporal_error <= local_tolerance
    log.append({
        "candidate": ladder[i]["name"],
        "reference": ladder[i]["name"] + ":two_half_steps",
        "solver_difference": None,
        "temporal_error": temporal_error,
        "estimated_error": temporal_error,
        "local_tolerance": local_tolerance,
        "accepted": bool(accepted),
    })
    if accepted:
        return q_refined, ladder[i]["name"], log, True
    return None, None, log, False

def adaptive_compile_hamiltonian_dynamics(
    H_func, M, T, N, *,
    initial_state,
    ladder=None,
    tolerance=1e-3,
    local_tolerance=None,
    start_time=0.0,
    error_metric="unitary",
    observable=None,
    max_refinements=8,
    backend="qiskit",
):
    """
    Adaptive adjacent-solver comparison + step-doubling check.

    The tolerance is an estimated error budget, not a rigorous global error
    bound. Observable error alone does not bound state or unitary error.
    Candidate evaluation uses dense unitaries and is intended for small systems.

    Validation corrections: the state is ALWAYS propagated and returned, and
    propagated states are NEVER renormalized inside the solver. Norm drift is
    therefore an independent validation diagnostic.
    """
    _validate_grid(M, T, N, start_time)
    if backend not in {"qiskit", "dense"}:
        raise ValueError("backend must be qiskit or dense")
    if backend == "qiskit":
        _require_qiskit()
    if not isinstance(max_refinements, (int, np.integer)) or max_refinements < 0:
        raise ValueError("max_refinements must be a nonnegative integer")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if error_metric not in {"unitary", "state", "observable"}:
        raise ValueError("Unknown error_metric")
    if error_metric == "observable":
        if observable is None:
            raise ValueError("observable required")
        observable = _checked_hamiltonian(observable, M)
    if ladder is None:
        ladder = build_qoala_solver_ladder(include_cf42=False)
    ladder = [dict(s) for s in ladder]
    if not ladder or len({s["name"] for s in ladder}) != len(ladder):
        raise ValueError("Require nonempty ladder with unique names")

    psi0 = np.asarray(initial_state, dtype=complex).reshape(-1)
    if psi0.size != 2**M or not np.all(np.isfinite(psi0)) or np.linalg.norm(psi0) < 1e-15:
        raise ValueError("Initial state must be finite, nonzero and dimension 2**M")
    psi0 = psi0 / np.linalg.norm(psi0)

    if local_tolerance is None:
        local_tolerance = tolerance / N

    if not np.isfinite(local_tolerance) or local_tolerance <= 0:
        raise ValueError("local_tolerance must be positive and finite")
    base_dt = T / N
    final_qc = np.eye(2**M, dtype=complex) if backend == "dense" else QuantumCircuit(M)
    accepted = []
    refinements = []

    def solve_leaf(t_left, dt, tol, depth, psi_left, base_index):
        qc, solver_name, comparison_log, accepted_candidate = choose_solver_for_interval(
            H_func, M, t_left, dt, ladder,
            local_tolerance=tol,
            error_metric=error_metric,
            state_vector=psi_left,
            observable=observable,
            backend=backend,
        )

        if accepted_candidate:
            psi_right = circuit_unitary(qc) @ psi_left
            accepted.append({
                "base_step": base_index,
                "depth": depth,
                "t_left": t_left,
                "t_right": t_left + dt,
                "dt": dt,
                "selected_solver": solver_name,
                "comparison_log": comparison_log,
                "estimated_error": comparison_log[-1]["estimated_error"],
                "local_tolerance": tol,
                "two_half_steps": comparison_log[-1]["solver_difference"] is None,
                "state_at_right": psi_right.copy(),
            })
            return qc, psi_right

        if depth >= max_refinements:
            raise RuntimeError(
                f"Could not accept interval [{t_left}, {t_left+dt}] "
                f"within {max_refinements} refinements."
            )

        refinements.append({
            "base_step": base_index,
            "depth": depth,
            "t_left": t_left,
            "dt": dt,
        })

        half = dt/2.0
        q_left, psi_mid = solve_leaf(
            t_left, half, tol/2.0, depth+1, psi_left, base_index
        )
        q_right, psi_right = solve_leaf(
            t_left+half, half, tol/2.0, depth+1, psi_mid, base_index
        )
        return compose_circuits_in_time_order([q_left, q_right], M), psi_right

    psi = psi0.copy()
    for n in range(N):
        t_left = start_time + n*base_dt
        q_piece, psi = solve_leaf(
            t_left, base_dt, local_tolerance, 0, psi, n
        )
        if backend == "dense":
            final_qc = q_piece @ final_qc
        else:
            final_qc.compose(q_piece, qubits=list(range(M)), inplace=True)

    counts = {}
    for row in accepted:
        counts[row["selected_solver"]] = counts.get(row["selected_solver"], 0) + 1

    metadata = {
        "solver_counts": counts,
        "accepted_intervals": accepted,
        "refinement_events": refinements,
        "final_state": psi.copy(),
        "state_times": np.array([start_time] + [r["t_right"] for r in accepted]),
        "state_history": [psi0.copy()] + [r["state_at_right"].copy() for r in accepted],
        "error_metric": error_metric,
        "backend": backend,
        "estimated_error_sum": sum(r["estimated_error"] for r in accepted),
        "estimated_budget": N*local_tolerance,
        "tolerance": tolerance,
        "local_tolerance": local_tolerance,
    }
    return final_qc, metadata
