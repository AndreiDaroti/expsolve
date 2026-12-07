"""Standalone expsolve companion for finite-dimensional spin dynamics."""
from .splittings import (compile_split_hamiltonian, compile_flexible, dense_split_unitary,
    circuit_unitary, circuit_final_state, build_pauli_basis, build_splitting_sequence,
    cf42_stage_hamiltonians, interaction_single_spin_blocks, single_qubit_paulis)
from .solvers import build_qoala_solver_ladder, compile_with_solver
from .adaptive import adaptive_compile_hamiltonian_dynamics
from .metrics import state_distance, global_phase_invariant_unitary_error, fidelity, norm_error
__version__ = "0.1.0"
