"""Optional reference-library integration (uses the actual expsolve API)."""
import pytest
import numpy as np
from scipy.linalg import expm
pytest.importorskip("qiskit")
pytest.importorskip("expsolve")
pytest.importorskip("magpy")
pytest.importorskip("torch")
pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
from expsolve_spin_circuits.validation import (expsolve_full_matrix_trajectory,
    expsolve_dense_splitting_trajectory, fixed_solver_trajectory, spin_vectors)
from expsolve_spin_circuits import build_qoala_solver_ladder, state_distance


def test_expsolve_full_and_same_schedule():
    X, _, Z = spin_vectors(2)
    H=np.asarray(.5*X[0]+.3*Z[1]+.4*(Z[0]@Z[1]), dtype=complex)
    psi=np.array([1,0,0,0],complex)
    _,hist,_=expsolve_full_matrix_trajectory(lambda _:H,psi,.2,4)
    assert hist.shape==(5,4)
    assert state_distance(hist[-1],expm(-1j*.2*H)@psi)<2e-9
    solver=build_qoala_solver_ladder(time_dependent=False)[1]
    _,qc_hist=fixed_solver_trajectory(lambda _:H,2,.2,4,psi,solver)
    _,es_hist,_=expsolve_dense_splitting_trajectory(lambda _:H,2,.2,4,psi)
    assert max(state_distance(a,b) for a,b in zip(qc_hist,es_hist))<1e-8
