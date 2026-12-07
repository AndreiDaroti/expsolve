"""Named fixed-grid solver configurations, independent of adaptive selection."""
import numpy as np
from .splittings import _validate_grid, compile_split_hamiltonian, dense_split_unitary

def build_qoala_solver_ladder(include_cf42=False, *, time_dependent=True):
    """Nominal low-to-high order ladder; cost and accuracy are problem dependent.

    Set time_dependent=False only for autonomous Hamiltonians. XZY is an
    optional alternative for pure-axis Hamiltonians, not guaranteed higher order.
    """
    ladder = [
        {
            "name": "QOALA-S1",
            "time_integrator": "sampled",
            "time_sample": "midpoint",
            "splitting": "lie",
            "block_builder": "interaction_single_spin",
            "trotter_number": 1,
        },
        {
            "name": "QOALA-S2",
            "time_integrator": "sampled",
            "time_sample": "midpoint",
            "splitting": "strang",
            "block_builder": "interaction_single_spin",
            "trotter_number": 1,
        },
        {
            "name": "QOALA-S4",
            # IMPORTANT for non-autonomous problems: Yoshida-4 alone is only
            # fourth order for a frozen/autonomous Hamiltonian.  A midpoint
            # freeze is second order in time and would reduce the complete
            # method to O(h^2).  Use CF42 in time and Yoshida-4 only for the
            # interaction/single-spin block exponentials inside each CF stage.
            "time_integrator": "cf42" if time_dependent else "sampled",
            "time_sample": None if time_dependent else "midpoint",
            "splitting": "yoshida4",
            "block_builder": "interaction_single_spin",
            "trotter_number": 1,
        },
    ]
    if include_cf42:
        ladder.append({
            "name": "CF42-XZY-S4",
            "time_integrator": "cf42",
            "time_sample": None,
            "splitting": "yoshida4",
            "block_builder": "xzy",
            "trotter_number": 1,
        })
    return ladder

def compile_with_solver(H_func, M, T, N, solver, start_time=0.0, *, backend="qiskit"):
    _validate_grid(M, T, N, start_time)
    q = solver.get("trotter_number", 1)
    if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or q < 1:
        raise ValueError("trotter_number must be a positive integer")
    kwargs = dict(
        H_func=H_func, M=M, T=T, N=N*q,
        start_time=start_time,
        time_integrator=solver["time_integrator"],
        splitting=solver["splitting"],
        block_builder=solver["block_builder"],
    )
    if solver.get("time_sample") is not None:
        kwargs["time_sample"] = solver["time_sample"]
    if backend == "dense":
        qc = dense_split_unitary(**kwargs)
        meta = {"M": M, "T": T, "N": N*q, "start_time": start_time}
    elif backend == "qiskit":
        qc, meta = compile_split_hamiltonian(**kwargs)
    else:
        raise ValueError("backend must be qiskit or dense")
    meta["solver"] = solver["name"]
    return qc, meta

