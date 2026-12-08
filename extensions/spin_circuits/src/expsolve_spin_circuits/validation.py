"""Classical expsolve cross-checks, example models and notebook plotting.
Install the validation extra to use this module.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import expsolve as es
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from magpy import sigmax, sigmay, sigmaz, eye, kron
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXXGate, RYYGate, RZZGate
from .splittings import (compile_split_hamiltonian, circuit_final_state, build_pauli_basis,
    resolve_block_builder, build_time_stages, build_splitting_sequence, _block_matrix,
    circuit_unitary)
from .adaptive import compile_interval_with_solver
from .metrics import *

def op_on(site, M, base2):
    ops = [eye(2) for _ in range(M)]
    ops[site] = base2
    return kron(ops)


def spin_vectors(M):
    X2, Y2, Z2 = sigmax(), sigmay(), sigmaz()
    return (
        [op_on(k, M, X2) for k in range(M)],
        [op_on(k, M, Y2) for k in range(M)],
        [op_on(k, M, Z2) for k in range(M)],
    )




# ---------------------------------------------------------------------
# Deterministic trajectories, expsolve classical references, and plotting
# ---------------------------------------------------------------------

def _to_numpy_history(history):
    if torch.is_tensor(history):
        return history.detach().cpu().numpy()
    return np.vstack([
        item.detach().cpu().numpy() if torch.is_tensor(item) else np.asarray(item, dtype=complex)
        for item in history
    ])


def exact_static_trajectory(H, psi_initial, times):
    psi_initial = np.asarray(psi_initial, dtype=complex).reshape(-1)
    return np.vstack([expm(-1j*float(t)*H) @ psi_initial for t in times])


def fixed_split_trajectory(
    H_func, M, T, N, psi_initial, *,
    splitting="strang",
    block_builder="pauli_terms",
    time_sample="midpoint",
    start_time=0.0,
    time_integrator="sampled",
):
    """
    Store every raw deterministic Qiskit state.  No renormalization occurs:
    norm drift remains visible to the validation metrics.
    """
    dt = float(T) / int(N)
    times = np.array([start_time + n*dt for n in range(N+1)], dtype=float)
    states = [np.asarray(psi_initial, dtype=complex).reshape(-1).copy()]
    psi = states[0].copy()
    for n in range(N):
        t_left = start_time + n*dt
        qc_step, _ = compile_split_hamiltonian(
            H_func, M, dt, 1,
            start_time=t_left,
            time_integrator=time_integrator,
            splitting=splitting,
            block_builder=block_builder,
            time_sample=time_sample,
        )
        psi = circuit_final_state(qc_step, psi)
        states.append(psi.copy())
    return times, np.vstack(states)


def fixed_solver_trajectory(H_func, M, T, N, psi_initial, solver, *, start_time=0.0):
    dt = float(T) / int(N)
    times = np.array([start_time + n*dt for n in range(N+1)], dtype=float)
    states = [np.asarray(psi_initial, dtype=complex).reshape(-1).copy()]
    psi = states[0].copy()
    for n in range(N):
        t_left = start_time + n*dt
        qc_step, _ = compile_interval_with_solver(H_func, M, t_left, dt, solver)
        psi = circuit_final_state(qc_step, psi)
        states.append(psi.copy())
    return times, np.vstack(states)


def full_matrix_midpoint_trajectory(H_func, psi_initial, T, N_store, *, substeps_per_store=8):
    """
    Independent dense reference: directly exponentiate the complete H(t_mid)
    at each small substep.  No Hamiltonian splitting and no renormalization.
    """
    N_store = int(N_store)
    substeps_per_store = int(substeps_per_store)
    dt_store = float(T) / N_store
    h = dt_store / substeps_per_store
    times = np.linspace(0.0, float(T), N_store+1)
    states = [np.asarray(psi_initial, dtype=complex).reshape(-1).copy()]
    psi = states[0].copy()
    t = 0.0
    for _ in range(N_store):
        for _ in range(substeps_per_store):
            tm = t + 0.5*h
            psi = expm(-1j*h*np.asarray(H_func(tm), dtype=complex)) @ psi
            t += h
        states.append(psi.copy())
    return times, np.vstack(states)


def full_matrix_midpoint_at_times(H_func, psi_initial, target_times, *, max_step):
    target_times = np.asarray(target_times, dtype=float)
    if np.any(np.diff(target_times) < -1e-14):
        raise ValueError("target_times must be increasing")
    states = [np.asarray(psi_initial, dtype=complex).reshape(-1).copy()]
    psi = states[0].copy()
    t = float(target_times[0])
    for target in target_times[1:]:
        interval = float(target-t)
        n_sub = max(1, int(np.ceil(interval/max_step)))
        h = interval/n_sub
        for _ in range(n_sub):
            tm = t + 0.5*h
            psi = expm(-1j*h*np.asarray(H_func(tm), dtype=complex)) @ psi
            t += h
        states.append(psi.copy())
    return np.vstack(states)


def expsolve_full_matrix_trajectory(H_func, psi_initial, T, N, *, midpoint=True):
    """
    Classical expsolve evolution using torch.matrix_exp of the FULL Hamiltonian.
    For static H this is exact (up to matrix-exp roundoff); for time-dependent H
    midpoint sampling is a second-order reference that can be refined.
    """
    timegrid = es.timegrid((0.0, float(T)), ndt=int(N))
    psi0_t = torch.as_tensor(np.asarray(psi_initial, dtype=complex), dtype=torch.cdouble)

    def stepper(t, h, psi):
        t_eval = float(t) + (0.5*float(h) if midpoint else 0.0)
        Ht = torch.as_tensor(np.asarray(H_func(t_eval), dtype=complex),
                             dtype=torch.cdouble, device=psi.device)
        return torch.linalg.matrix_exp(-1j*float(h)*Ht) @ psi

    final, _, history = es.solvediffeq(
        psi0_t, timegrid, stepper, storeintermediate=True
    )
    times = timegrid.detach().cpu().numpy() if torch.is_tensor(timegrid) else np.asarray(timegrid, dtype=float)
    states = _to_numpy_history(history)
    final_np = final.detach().cpu().numpy() if torch.is_tensor(final) else np.asarray(final, dtype=complex)
    return times, states, final_np


def expsolve_dense_splitting_trajectory(
    H_func, M, T, N, psi_initial, *,
    splitting="strang",
    block_builder="interaction_single_spin",
    time_sample="midpoint",
    time_integrator="sampled",
):
    """
    Classical expsolve trajectory for the SAME splitting schedule as the circuit.
    Each Hamiltonian block is exponentiated densely, so comparing this trajectory
    with the Qiskit trajectory validates the compiler rather than the physics model.
    """
    basis = build_pauli_basis(M)
    builder = resolve_block_builder(block_builder)
    timegrid = es.timegrid((0.0, float(T)), ndt=int(N))
    psi0_t = torch.as_tensor(np.asarray(psi_initial, dtype=complex), dtype=torch.cdouble)

    def stepper(t, h, psi):
        t_left = float(t)
        dt = float(h)
        stages = build_time_stages(
            H_func, t_left, dt,
            time_integrator=time_integrator,
            time_sample=time_sample,
        )
        state = psi.detach().cpu().numpy()
        for stage in stages:
            H_stage = np.asarray(stage["hamiltonian"], dtype=complex)
            blocks = builder(lambda _t: H_stage, 0.0, M, pauli_basis=basis, atol=1e-12)
            sequence = build_splitting_sequence(blocks, splitting)
            for block_name, weight in sequence:
                H_block = _block_matrix(blocks[block_name], basis, M)
                state = expm(-1j*weight*dt*H_block) @ state
        return torch.as_tensor(state, dtype=torch.cdouble, device=psi.device)

    final, _, history = es.solvediffeq(
        psi0_t, timegrid, stepper, storeintermediate=True
    )
    times = timegrid.detach().cpu().numpy() if torch.is_tensor(timegrid) else np.asarray(timegrid, dtype=float)
    states = _to_numpy_history(history)
    final_np = final.detach().cpu().numpy() if torch.is_tensor(final) else np.asarray(final, dtype=complex)
    return times, states, final_np


def scipy_high_accuracy_trajectory(
    H_func,
    psi_initial,
    times,
    *,
    rtol=1e-12,
    atol=1e-14,
    method="DOP853",
):
    """High-accuracy independent reference for dpsi/dt = -i H(t) psi.

    This reference is used to *measure convergence order* of fourth-order
    methods.  The original expsolve fine-Strang and full-matrix-midpoint
    references are still retained and compared against it, but a second-order
    midpoint reference must not be used once the tested fourth-order error has
    fallen below the midpoint reference error floor.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 1:
        raise ValueError("times must be a non-empty 1D array")
    if len(times) == 1:
        return np.asarray(psi_initial, dtype=complex).reshape(1, -1)
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")

    psi0 = np.asarray(psi_initial, dtype=complex).reshape(-1)

    def rhs(t, psi):
        return -1j * np.asarray(H_func(t), dtype=complex) @ psi

    sol = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        psi0,
        t_eval=times,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"High-accuracy reference solve failed: {sol.message}")
    return np.asarray(sol.y.T, dtype=complex)


def population_history(states):
    return np.abs(np.asarray(states, dtype=complex))**2


def ideal_shot_population_trajectory(states, *, shots=8192, seed=12345):
    """
    Ideal finite-shot computational-basis samples.
    Sampling probabilities are normalized as required by multinomial sampling,
    while the underlying deterministic states remain raw and unrenormalized.
    """
    states = np.asarray(states, dtype=complex)
    rng = np.random.default_rng(seed)
    out = np.zeros(states.shape, dtype=float)
    for n, psi in enumerate(states):
        probs = np.abs(psi)**2
        total = probs.sum()
        if total <= 0:
            raise ValueError("Cannot sample from zero probability mass.")
        probs = probs/total
        out[n] = rng.multinomial(int(shots), probs)/float(shots)
    return out


def state_error_history(states, reference_states):
    states = np.asarray(states, dtype=complex)
    reference_states = np.asarray(reference_states, dtype=complex)
    if states.shape != reference_states.shape:
        raise ValueError("State histories must have identical shapes.")
    return np.array([state_distance(a, b) for a, b in zip(states, reference_states)])


def infidelity_history(states, reference_states):
    states = np.asarray(states, dtype=complex)
    reference_states = np.asarray(reference_states, dtype=complex)
    if states.shape != reference_states.shape:
        raise ValueError("State histories must have identical shapes.")
    return np.array([infidelity(a, b) for a, b in zip(states, reference_states)])


def norm_error_history(states):
    return np.array([norm_error(s) for s in np.asarray(states, dtype=complex)])


def hermitian_observable_history(states, O):
    return np.array([hermitian_expectation(s, O) for s in np.asarray(states, dtype=complex)])


def observable_error_history(states, reference_states, O):
    return np.array([
        observable_error(a, b, O)
        for a, b in zip(np.asarray(states, dtype=complex), np.asarray(reference_states, dtype=complex))
    ])


def energy_error_history(states, reference_states, H_or_func, times=None):
    states = np.asarray(states, dtype=complex)
    reference_states = np.asarray(reference_states, dtype=complex)
    if states.shape != reference_states.shape:
        raise ValueError("State histories must have identical shapes.")
    if callable(H_or_func):
        if times is None:
            raise ValueError("times required for time-dependent Hamiltonian.")
        return np.array([
            abs(energy_expectation(a, H_or_func(float(t))) - energy_expectation(b, H_or_func(float(t))))
            for t, a, b in zip(times, states, reference_states)
        ])
    H = np.asarray(H_or_func, dtype=complex)
    return np.array([energy_error(a, b, H) for a, b in zip(states, reference_states)])


def energy_drift_history(states, H):
    states = np.asarray(states, dtype=complex)
    e0 = energy_expectation(states[0], H)
    return np.array([abs(energy_expectation(s, H)-e0) for s in states])


def imaginary_residual_history(states, O_or_func, times=None):
    states = np.asarray(states, dtype=complex)
    if callable(O_or_func):
        if times is None:
            raise ValueError("times required for time-dependent operator.")
        return np.array([
            expectation_imaginary_residual(s, O_or_func(float(t)))
            for t, s in zip(times, states)
        ])
    O = np.asarray(O_or_func, dtype=complex)
    return np.array([expectation_imaginary_residual(s, O) for s in states])


def tv_distance_history(shot_populations, deterministic_states):
    det = population_history(deterministic_states)
    det = det / det.sum(axis=1, keepdims=True)
    return np.array([
        total_variation_distance(ps, pd)
        for ps, pd in zip(np.asarray(shot_populations, dtype=float), det)
    ])


def plot_population_comparison(times, trajectories, basis_index, *, title, shot_data=None, shot_stride=25):
    plt.figure(figsize=(8, 4.5))
    for label, states in trajectories.items():
        plt.plot(times, population_history(states)[:, basis_index], label=label)
    if shot_data is not None:
        label, shot_pops = shot_data
        plt.plot(times[::shot_stride], shot_pops[::shot_stride, basis_index],
                 "o", linestyle="None", markersize=3, label=label)
    nqubits = int(round(np.log2(next(iter(trajectories.values())).shape[1])))
    plt.xlabel("t")
    plt.ylabel(f"P(|{basis_index:0{nqubits}b}>)")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_core_error_metrics(times, reference_states, methods, *, H=None, H_func=None, prefix=""):
    """
    Standard visual validation panel as four separate plots:
    state error, infidelity, norm drift, and energy error (when supplied).
    """
    plt.figure(figsize=(8, 4.5))
    for label, states in methods.items():
        plt.semilogy(times, safe_log_values(state_error_history(states, reference_states)), label=label)
    plt.xlabel("t"); plt.ylabel("phase-aligned state error")
    plt.title(prefix + "state-vector error")
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()

    plt.figure(figsize=(8, 4.5))
    for label, states in methods.items():
        plt.semilogy(times, safe_log_values(infidelity_history(states, reference_states)), label=label)
    plt.xlabel("t"); plt.ylabel("1 - fidelity")
    plt.title(prefix + "infidelity")
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()

    plt.figure(figsize=(8, 4.5))
    for label, states in methods.items():
        plt.semilogy(times, safe_log_values(norm_error_history(states)), label=label)
    plt.xlabel("t"); plt.ylabel("|<psi|psi> - 1|")
    plt.title(prefix + "raw norm / probability-mass drift")
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()

    if H is not None or H_func is not None:
        plt.figure(figsize=(8, 4.5))
        for label, states in methods.items():
            errs = energy_error_history(
                states, reference_states,
                H if H is not None else H_func,
                times=times if H_func is not None else None,
            )
            plt.semilogy(times, safe_log_values(errs), label=label)
        plt.xlabel("t"); plt.ylabel("|<H>_method - <H>_ref|")
        plt.title(prefix + "energy expectation error")
        plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()



def select_history_at_times(history_times, history_states, target_times, *, atol=1e-10):
    """Select states at target times that are known endpoints of an adaptive history."""
    ht = np.asarray(history_times, dtype=float)
    hs = np.asarray(history_states, dtype=complex)
    out = []
    for target in np.asarray(target_times, dtype=float):
        idx = np.where(np.isclose(ht, target, rtol=0.0, atol=atol))[0]
        if len(idx) == 0:
            raise ValueError(f"Adaptive history has no stored state at t={target}.")
        out.append(hs[idx[-1]])
    return np.vstack(out)

def direct_source_xzy_step_circuit(t, h, px_fn, py_fn, Omega, J_vals):
    """
    Direct transcription of the uploaded source notebook's one-step Qiskit
    X -> Z -> Y schedule, with q labels exactly as in that notebook.
    """
    pairs = [(0,1), (0,2), (1,2)]
    qc = QuantumCircuit(3)
    theta_rx = float(px_fn(t)*h)
    theta_ry = float(py_fn(t)*h)
    theta_rz = 2*np.pi*np.asarray(Omega, dtype=float)*h
    theta_pair = np.pi*np.asarray(J_vals, dtype=float)*h

    for q in range(3):
        qc.rx(theta_rx, q)
    for theta, pair in zip(theta_pair, pairs):
        qc.append(RXXGate(float(theta)), list(pair))

    for q in range(3):
        qc.rz(float(theta_rz[q]), q)
    for theta, pair in zip(theta_pair, pairs):
        qc.append(RZZGate(float(theta)), list(pair))

    for q in range(3):
        qc.ry(theta_ry, q)
    for theta, pair in zip(theta_pair, pairs):
        qc.append(RYYGate(float(theta)), list(pair))
    return qc


def build_uploaded_driven_case():
    """
    Reproduce the physical Hamiltonian implied by the uploaded Qiskit schedule.

    Important ordering correction:
    source qubit q maps to tensor/MagPy site M-1-q.
    """
    M = 3
    Sx, Sy, Sz = spin_vectors(M)
    Omega = np.array([2.0, 1.5, 1.6], dtype=float)  # indexed by source Qiskit q
    J_vals = np.array([7.0, 12.0, 20.0], dtype=float)
    q_pairs = [(0,1), (0,2), (1,2)]

    def px(t):
        return 50.0*np.cos(2*np.pi*5.0*t)

    def py(t):
        return 40.0*np.sin(2*np.pi*3.0*t)

    def site(q):
        return M - 1 - int(q)

    def H_magpy(t):
        H = 0.0*Sx[0]
        for q in range(M):
            s = site(q)
            H = H + 0.5*px(t)*Sx[s] + 0.5*py(t)*Sy[s] + np.pi*Omega[q]*Sz[s]
        for J, (q0, q1) in zip(J_vals, q_pairs):
            i, j = site(q0), site(q1)
            H = H + 0.5*np.pi*J*(Sx[i]@Sx[j] + Sy[i]@Sy[j] + Sz[i]@Sz[j])
        return H

    def H(t):
        return np.asarray(H_magpy(t), dtype=complex)

    psi0 = np.zeros(8, dtype=complex)
    psi0[0] = 1.0
    return {
        "M": M, "H": H, "H_magpy": H_magpy,
        "px": px, "py": py, "Omega": Omega, "J_vals": J_vals,
        "psi0": psi0, "T": 2.0, "N": 1000,
    }



def _method_time_state_reference(value, default_times, default_reference):
    """
    Normalize method specifications for plots.

    value may be:
      states
      (times, states)
      (times, states, reference_states_at_those_times)

    The three-item form is used for adaptive/nonuniform histories.
    """
    if isinstance(value, tuple):
        if len(value) == 2:
            mt, ms = value
            mr = default_reference
        elif len(value) == 3:
            mt, ms, mr = value
        else:
            raise ValueError("Method tuple must have length 2 or 3.")
        return (
            np.asarray(mt, dtype=float),
            np.asarray(ms, dtype=complex),
            np.asarray(mr, dtype=complex),
        )
    return (
        np.asarray(default_times, dtype=float),
        np.asarray(value, dtype=complex),
        np.asarray(default_reference, dtype=complex),
    )


def plot_population_comparison_multigrid(
    reference_times,
    reference_states,
    methods,
    basis_index,
    *,
    title,
    shot_data=None,
    shot_stride=25,
):
    """
    Plot reference plus deterministic methods, allowing adaptive methods to use
    their native nonuniform time grid.

    shot_data is an optional mapping:
        label -> shot_populations
        label -> (times, shot_populations)
    """
    rt = np.asarray(reference_times, dtype=float)
    rs = np.asarray(reference_states, dtype=complex)

    plt.figure(figsize=(9, 5))
    plt.plot(rt, population_history(rs)[:, basis_index], label="Reference", linewidth=2.2)

    for label, value in methods.items():
        if isinstance(value, tuple):
            mt, ms = value[:2]
        else:
            mt, ms = rt, value
        mt = np.asarray(mt, dtype=float)
        ms = np.asarray(ms, dtype=complex)
        plt.plot(mt, population_history(ms)[:, basis_index], label=label)

    if shot_data is not None:
        for label, value in shot_data.items():
            if isinstance(value, tuple):
                st, sp = value
            else:
                st, sp = rt, value
            st = np.asarray(st, dtype=float)
            sp = np.asarray(sp, dtype=float)
            stride = max(1, int(shot_stride))
            plt.plot(
                st[::stride],
                sp[::stride, basis_index],
                "o",
                linestyle="None",
                markersize=2.8,
                alpha=0.65,
                label=label,
            )

    nqubits = int(round(np.log2(rs.shape[1])))
    plt.xlabel("t")
    plt.ylabel(f"P(|{basis_index:0{nqubits}b}>)")
    plt.title(title)
    plt.grid(True)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_core_error_metrics_multigrid(
    reference_times,
    reference_states,
    methods,
    *,
    H=None,
    H_func=None,
    prefix="",
):
    """
    Same core validation panel as plot_core_error_metrics, but each method may
    use its own time grid and a reference evaluated on that grid.

    methods maps:
        label -> states on reference_times
        label -> (times, states, reference_states_at_times)
    """
    metric_specs = [
        (
            "state-vector error",
            "phase-aligned state error",
            lambda s, r, t: state_error_history(s, r),
        ),
        (
            "infidelity",
            "1 - fidelity",
            lambda s, r, t: infidelity_history(s, r),
        ),
        (
            "raw norm / probability-mass drift",
            "|<psi|psi> - 1|",
            lambda s, r, t: norm_error_history(s),
        ),
    ]

    for title_suffix, ylabel, metric in metric_specs:
        plt.figure(figsize=(9, 5))
        for label, value in methods.items():
            mt, ms, mr = _method_time_state_reference(
                value, reference_times, reference_states
            )
            vals = metric(ms, mr, mt)
            plt.semilogy(mt, safe_log_values(vals), label=label)
        plt.xlabel("t")
        plt.ylabel(ylabel)
        plt.title(prefix + title_suffix)
        plt.grid(True)
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.show()

    if H is not None or H_func is not None:
        plt.figure(figsize=(9, 5))
        for label, value in methods.items():
            mt, ms, mr = _method_time_state_reference(
                value, reference_times, reference_states
            )
            errs = energy_error_history(
                ms,
                mr,
                H if H is not None else H_func,
                times=mt if H_func is not None else None,
            )
            plt.semilogy(mt, safe_log_values(errs), label=label)
        plt.xlabel("t")
        plt.ylabel("|<H>_method - <H>_ref|")
        plt.title(prefix + "energy expectation error")
        plt.grid(True)
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.show()


def plot_shot_tv_multigrid(
    deterministic_methods,
    shot_methods,
    default_times,
    *,
    title,
):
    """
    Plot total-variation sampling error for every method for which shot
    populations were generated. Each mapping entry may use the common grid or
    a native (times, data) tuple.
    """
    plt.figure(figsize=(9, 5))
    for label, shot_value in shot_methods.items():
        det_value = deterministic_methods[label]
        if isinstance(det_value, tuple):
            dt, ds = det_value[:2]
        else:
            dt, ds = default_times, det_value
        if isinstance(shot_value, tuple):
            st, sp = shot_value
        else:
            st, sp = default_times, shot_value
        dt = np.asarray(dt, dtype=float)
        st = np.asarray(st, dtype=float)
        if len(dt) != len(st) or not np.allclose(dt, st, rtol=0.0, atol=1e-12):
            raise ValueError(f"Shot/deterministic grids differ for {label}.")
        tv = tv_distance_history(sp, ds)
        plt.plot(st, tv, label=label)
    plt.xlabel("t")
    plt.ylabel("total variation distance")
    plt.title(title)
    plt.grid(True)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()

