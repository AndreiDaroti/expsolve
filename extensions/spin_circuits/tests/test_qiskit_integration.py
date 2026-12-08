"""Real Qiskit checks. Skipped only when the optional dependency is absent."""
import pytest
import numpy as np
from scipy.linalg import expm
qiskit = pytest.importorskip("qiskit")
from expsolve_spin_circuits import (compile_split_hamiltonian, circuit_unitary,
    dense_split_unitary, adaptive_compile_hamiltonian_dynamics,
    single_qubit_paulis, build_qoala_solver_ladder, compile_with_solver)

P = single_qubit_paulis()
I,X,Y,Z = (P[k] for k in "IXYZ")

@pytest.mark.parametrize("label", ["XI","IX","YZ","XYZ","III"])
def test_pauli_gate_compiler(label):
    H=np.array([[1.+0j]])
    for letter in label: H=np.kron(H,P[letter])
    qc,_=compile_split_hamiltonian(lambda _:H,len(label),.37,1)
    np.testing.assert_allclose(circuit_unitary(qc),expm(-1j*.37*H),atol=1e-11)


def H(t):
    return .4*np.kron(Z,Z)+.3*np.kron(X,Z)+np.sin(4*t)*np.kron(X,I)+.6*np.kron(I,Y)


@pytest.mark.parametrize("name",["QOALA-S1","QOALA-S2","QOALA-S4"])
def test_exact_noncommuting_block_and_time_schedule(name):
    solver=next(s for s in build_qoala_solver_ladder() if s["name"]==name)
    qc,_=compile_with_solver(H,2,.7,8,solver)
    U,_=compile_with_solver(H,2,.7,8,solver,backend="dense")
    np.testing.assert_allclose(circuit_unitary(qc),U,atol=1e-10)


def test_adaptive_compiled_circuit_matches_dense_state():
    psi=np.array([1,0,0,0],complex)
    qc,m=adaptive_compile_hamiltonian_dynamics(H,2,.8,8,initial_state=psi,tolerance=.003)
    U,md=adaptive_compile_hamiltonian_dynamics(H,2,.8,8,initial_state=psi,tolerance=.003,backend="dense")
    assert m["solver_counts"]==md["solver_counts"]
    np.testing.assert_allclose(circuit_unitary(qc),U,atol=1e-10)
    np.testing.assert_allclose(circuit_unitary(qc)@psi,m["final_state"],atol=1e-10)
