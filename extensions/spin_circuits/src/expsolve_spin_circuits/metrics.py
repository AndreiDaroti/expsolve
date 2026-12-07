"""Phase-aware state/unitary error metrics and physical diagnostics."""
import numpy as np
from .splittings import single_qubit_paulis, circuit_unitary


# ---------------------------------------------------------------------
# Mathematically strict validation metrics
# ---------------------------------------------------------------------

def state_probability_mass(psi):
    """Return <psi|psi>, which should equal 1 for a normalized state."""
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    value = np.vdot(psi, psi)
    if abs(value.imag) > 1e-12:
        raise ValueError(f"<psi|psi> has unexpected imaginary part {value.imag:.3e}")
    return float(value.real)


def norm_error(psi):
    """Probability-mass normalization error |<psi|psi> - 1|."""
    return abs(state_probability_mass(psi) - 1.0)


def relative_hermiticity_defect(O):
    """Dimensionless Frobenius defect ||O-O†||_F / max(||O||_F, 1)."""
    O = np.asarray(O, dtype=complex)
    if O.ndim != 2 or O.shape[0] != O.shape[1]:
        raise ValueError("Operator must be square.")
    numerator = np.linalg.norm(O - O.conj().T, ord="fro")
    denominator = max(np.linalg.norm(O, ord="fro"), 1.0)
    return float(numerator / denominator)


def expectation(psi, O, *, normalize=True):
    """
    Complex expectation numerator <psi|O|psi>, or normalized expectation
    <psi|O|psi>/<psi|psi> when normalize=True.
    """
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    O = np.asarray(O, dtype=complex)
    if O.shape != (psi.size, psi.size):
        raise ValueError("Operator/state dimensions do not match.")
    numerator = np.vdot(psi, O @ psi)
    if not normalize:
        return numerator
    denominator = np.vdot(psi, psi)
    if abs(denominator) < 1e-15:
        raise ValueError("Expectation value is undefined for the zero state.")
    return numerator / denominator


def hermitian_expectation(psi, O, *, atol=1e-10):
    """
    Real expectation value of a Hermitian observable.
    Do not silently discard an imaginary component: validate it first.
    """
    defect = relative_hermiticity_defect(O)
    if defect > atol:
        raise ValueError(f"Operator is not Hermitian enough: relative defect={defect:.3e}")
    value = expectation(psi, O, normalize=True)
    scale = max(1.0, abs(value.real))
    if abs(value.imag) > atol * scale:
        raise ValueError(
            "Hermitian observable produced a significant imaginary expectation: "
            f"{value.imag:.3e}"
        )
    return float(value.real)


def expectation_imaginary_residual(psi, O):
    """Diagnostic |Im(<O>)| using the normalized expectation value."""
    return float(abs(expectation(psi, O, normalize=True).imag))


def energy_expectation(psi, H, *, atol=1e-10):
    """Energy <H> for a Hermitian Hamiltonian, with validity checks."""
    return hermitian_expectation(psi, H, atol=atol)


def unitarity_defect(U, *, normalized=True):
    """
    Frobenius defect of unitarity.  The normalized form divides by sqrt(d)
    so values are comparable across different Hilbert-space dimensions.
    """
    U = np.asarray(U, dtype=complex)
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError("U must be square.")
    d = U.shape[0]
    defect = np.linalg.norm(U.conj().T @ U - np.eye(d), ord="fro")
    if normalized:
        defect /= np.sqrt(d)
    return float(defect)


def global_phase_invariant_unitary_error(U_approx, U_ref):
    """Global-phase-invariant normalized Frobenius distance between unitaries."""
    U_approx = np.asarray(U_approx, dtype=complex)
    U_ref = np.asarray(U_ref, dtype=complex)
    if U_approx.shape != U_ref.shape:
        raise ValueError("Unitary matrices must have the same shape.")
    d = U_ref.shape[0]
    overlap = np.trace(U_ref.conj().T @ U_approx)
    phase = np.exp(-1j * np.angle(overlap)) if abs(overlap) else 1.0
    return float(np.linalg.norm(U_ref - phase * U_approx, ord="fro") / np.sqrt(2.0*d))


def align_state_global_phase(psi, psi_ref):
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    psi_ref = np.asarray(psi_ref, dtype=complex).reshape(-1)
    overlap = np.vdot(psi_ref, psi)
    if abs(overlap):
        psi = np.exp(-1j*np.angle(overlap)) * psi
    return psi


def _normalized_state_for_comparison(psi):
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    n = np.linalg.norm(psi)
    if n < 1e-15:
        raise ValueError("Cannot compare a zero state.")
    return psi / n


def state_distance(psi, psi_ref):
    """
    Phase-aligned Euclidean distance between normalized physical states.
    Norm drift is deliberately measured separately by norm_error().
    """
    a = _normalized_state_for_comparison(psi)
    b = _normalized_state_for_comparison(psi_ref)
    return float(np.linalg.norm(align_state_global_phase(a, b) - b))


def fidelity(psi, psi_ref):
    """Pure-state fidelity |<psi_ref|psi>|^2 after normalization."""
    a = _normalized_state_for_comparison(psi)
    b = _normalized_state_for_comparison(psi_ref)
    F = abs(np.vdot(b, a))**2
    return float(np.clip(F, 0.0, 1.0))


def infidelity(psi, psi_ref):
    return float(max(0.0, 1.0 - fidelity(psi, psi_ref)))


def observable_error(psi, psi_ref, O):
    return abs(hermitian_expectation(psi, O) - hermitian_expectation(psi_ref, O))


def energy_error(psi, psi_ref, H):
    return abs(energy_expectation(psi, H) - energy_expectation(psi_ref, H))


def energy_drift(psi, psi_initial, H):
    return abs(energy_expectation(psi, H) - energy_expectation(psi_initial, H))


def inner_product_preservation_error(psi_t, phi_t, psi0, phi0):
    """
    Raw inner-product preservation error.  No normalization is performed here,
    because unitary evolution should preserve norms and inner products itself.
    """
    return float(abs(np.vdot(psi_t, phi_t) - np.vdot(psi0, phi0)))


def total_variation_distance(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape:
        raise ValueError("Probability arrays must have the same shape.")
    return float(0.5 * np.sum(np.abs(p-q)))


def observed_orders(step_sizes, errors):
    """General observed order using the actual ratio h_i/h_{i+1}."""
    h = np.asarray(step_sizes, dtype=float)
    e = np.asarray(errors, dtype=float)
    if h.shape != e.shape:
        raise ValueError("step_sizes and errors must have the same shape.")
    out = np.full(len(e)-1, np.nan, dtype=float)
    for i in range(len(e)-1):
        if h[i] > 0 and h[i+1] > 0 and e[i] > 0 and e[i+1] > 0 and h[i] != h[i+1]:
            out[i] = np.log(e[i]/e[i+1]) / np.log(h[i]/h[i+1])
    return out


def normalized_complex_state(values):
    """Normalize only an explicitly supplied initial state; propagation is never renormalized."""
    psi = np.asarray(values, dtype=complex).reshape(-1)
    n = np.linalg.norm(psi)
    if n < 1e-15:
        raise ValueError("Initial state must be nonzero.")
    return psi / n


def amplitude_comparison(psi_ref, **methods):
    ref = np.asarray(psi_ref, dtype=complex).reshape(-1)
    nqubits = int(round(np.log2(len(ref))))
    data = {
        "basis": [format(i, f"0{nqubits}b") for i in range(len(ref))],
        "reference": ref,
    }
    for name, psi in methods.items():
        aligned = align_state_global_phase(np.asarray(psi, dtype=complex), ref)
        data[name] = aligned
        data[name + "_abs_error"] = np.abs(aligned - ref)
    import pandas as pd
    return pd.DataFrame(data)


def validation_row(name, psi, psi_ref, *, qc=None, H_for_energy=None):
    row = {
        "method": name,
        "norm_error": norm_error(psi),
        "state_error_phase_aligned": state_distance(psi, psi_ref),
        "infidelity": infidelity(psi, psi_ref),
        "fidelity": fidelity(psi, psi_ref),
    }
    if qc is not None:
        row["unitarity_defect_normalized"] = unitarity_defect(circuit_unitary(qc))
    if H_for_energy is not None:
        row["energy_error"] = energy_error(psi, psi_ref, H_for_energy)
        row["energy_imag_residual"] = expectation_imaginary_residual(psi, H_for_energy)
    return row


def safe_log_values(values, floor=1e-16):
    return np.maximum(np.asarray(values, dtype=float), floor)


def np_op_on(site, M, letter):
    P = single_qubit_paulis()
    out = np.array([[1.0 + 0j]])
    for k in range(M):
        out = np.kron(out, P[letter] if k == site else P["I"])
    return out

