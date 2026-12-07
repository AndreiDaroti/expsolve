"""Independent numerical regression checks (no Qiskit or expsolve required)."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from expsolve_spin_circuits import (
    single_qubit_paulis, build_qoala_solver_ladder, compile_with_solver,
    dense_split_unitary, adaptive_compile_hamiltonian_dynamics,
    state_distance, norm_error, cf42_stage_hamiltonians,
)
from expsolve_spin_circuits.metrics import normalized_complex_state, unitarity_defect
from expsolve_spin_circuits.splittings import tensor_index_to_qiskit_qubit, pauli_strings_commute

P = single_qubit_paulis()
I, X, Y, Z = (P[k] for k in "IXYZ")
XI, IX, ZI, IZ = np.kron(X,I), np.kron(I,X), np.kron(Z,I), np.kron(I,Z)
XX, ZZ = np.kron(X,X), np.kron(Z,Z)
PSI = normalized_complex_state([1., .15j, -.25, .1+.05j])


def driven(t):
    """Two-spin non-autonomous model from Version 5."""
    fx = .05 + 3/(1+np.exp(-18*(t-.5)))
    fz = .35*np.sin(2*np.pi*t)
    return .65*XX+.18*ZZ+fx*(XI+.65*IX)+fz*(ZI-.4*IZ)


@pytest.fixture(scope="module")
def truth():
    sol = solve_ivp(lambda t,y: -1j*driven(t)@y, (0,1), PSI,
                    method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
    assert sol.success
    return sol.sol


def test_tensor_order_and_commutation():
    assert tensor_index_to_qiskit_qubit(0,3) == 2
    assert tensor_index_to_qiskit_qubit(2,3) == 0
    assert pauli_strings_commute("XX","ZZ")
    assert not pauli_strings_commute("XI","ZZ")


@pytest.mark.parametrize("label", ["X", "Y", "Z", "XY", "XYZ", "II"])
def test_exact_single_pauli(label):
    M = len(label)
    H = np.array([[1.+0j]])
    for c in label:
        H = np.kron(H,P[c])
    H *= .73
    U = dense_split_unitary(lambda _: H,M,.4,3,splitting="lie")
    np.testing.assert_allclose(U,expm(-1j*.4*H),atol=1e-12)


def test_cf42_static_stage_sum():
    H = driven(.2)
    stages = cf42_stage_hamiltonians(lambda _: H,.3,.4)
    for stage in stages:
        np.testing.assert_allclose(stage["hamiltonian"],H/2,atol=1e-14)


@pytest.mark.parametrize("method,minimum", [("QOALA-S1",.9),("QOALA-S2",1.9),("QOALA-S4",3.5),("CF42-XZY-S4",3.5)])
def test_non_autonomous_order(method,minimum,truth):
    solver = next(s for s in build_qoala_solver_ladder(True) if s["name"]==method)
    errors = [state_distance(compile_with_solver(driven,2,1.,n,solver,backend="dense")[0]@PSI, truth(1.)) for n in (16,32,64)]
    orders = np.log2(np.array(errors[:-1])/errors[1:])
    assert min(orders)>minimum, orders


def test_frozen_yoshida_is_only_second_order_in_time(truth):
    solver = build_qoala_solver_ladder(time_dependent=False)[-1]
    errors = [state_distance(compile_with_solver(driven,2,1.,n,solver,backend="dense")[0]@PSI,truth(1.)) for n in (16,32,64)]
    orders = np.log2(np.array(errors[:-1])/errors[1:])
    assert np.all((orders>1.8)&(orders<2.2)), orders


@pytest.mark.parametrize("name,minimum", [("lie",.9),("strang",1.9),("yoshida4",3.5)])
def test_autonomous_orders(name,minimum):
    H = driven(.3)
    exact = expm(-1j*H)@PSI
    errors = [state_distance(dense_split_unitary(lambda _:H,2,1.,n,splitting=name,block_builder="interaction_single_spin")@PSI,exact) for n in (8,16,32)]
    assert min(np.log2(np.array(errors[:-1])/errors[1:]))>minimum


def test_adaptive_uses_multiple_methods_and_records_estimates(truth):
    U,meta = adaptive_compile_hamiltonian_dynamics(driven,2,1.,32,initial_state=PSI,tolerance=.003,backend="dense")
    assert set(meta["solver_counts"]) == {"QOALA-S1","QOALA-S2","QOALA-S4"}
    assert len(meta["state_times"]) == len(meta["accepted_intervals"])+1
    np.testing.assert_allclose(U@PSI,meta["final_state"],atol=1e-12)
    assert max(norm_error(s) for s in meta["state_history"]) < 1e-10
    assert unitarity_defect(U)<1e-10
    assert state_distance(U@PSI,truth(1.)) < .003  # empirical for this case only
    assert meta["estimated_error_sum"] <= meta["estimated_budget"]*(1+1e-12)
    for r in meta["accepted_intervals"]:
        assert r["estimated_error"] <= r["local_tolerance"]
        assert r["comparison_log"][-1]["accepted"]
    np.testing.assert_allclose(meta["state_times"],np.linspace(0,1,33))


def test_bisection_and_failure_are_explicit(truth):
    U,meta = adaptive_compile_hamiltonian_dynamics(driven,2,1.,32,initial_state=PSI,tolerance=1e-7,backend="dense")
    assert meta["refinement_events"]
    assert len(meta["accepted_intervals"]) > 32
    assert np.all(np.diff(meta["state_times"])>0)
    assert meta["state_times"][-1]==pytest.approx(1.)
    assert meta["estimated_error_sum"] <= 1e-7
    assert state_distance(U@PSI,truth(1.)) < 1e-7
    with pytest.raises(RuntimeError,match="Could not accept"):
        adaptive_compile_hamiltonian_dynamics(driven,2,1.,2,initial_state=PSI,tolerance=1e-12,max_refinements=0,backend="dense")


@pytest.mark.parametrize("metric", ["state","observable"])
def test_other_metrics(metric):
    U,m = adaptive_compile_hamiltonian_dynamics(driven,2,.2,4,initial_state=PSI,tolerance=.01,error_metric=metric,observable=ZI,backend="dense")
    np.testing.assert_allclose(U@PSI,m["final_state"],atol=1e-12)
    assert m["estimated_error_sum"] <= .01


def test_reject_invalid_inputs():
    with pytest.raises(ValueError):
        dense_split_unitary(lambda _: np.array([[0,1],[0,0]]),1,1.,1)
    with pytest.raises(ValueError):
        dense_split_unitary(lambda _: X,1,1.,1.5)
    with pytest.raises(ValueError):
        adaptive_compile_hamiltonian_dynamics(driven,2,1.,4,initial_state=np.zeros(4),backend="dense")
    with pytest.raises(ValueError):
        dense_split_unitary(lambda _: np.kron(X,Y),2,1.,1,block_builder="xzy")
