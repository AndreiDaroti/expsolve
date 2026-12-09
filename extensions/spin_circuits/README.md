# expsolve spin-circuit companion

A research extension to [Pranav Singh's expsolve](https://github.com/brownadder/expsolve) for **forward simulation of finite-dimensional spin Hamiltonians** and optional construction of Qiskit circuits. This independently installable companion lives in `extensions/spin_circuits/` in the expsolve fork. It is not an official upstream release and does not change the core `expsolve` package.

## Executed example: adaptive two-spin dynamics

The [adaptive dynamics notebook](notebooks/validation_09_adaptive_dynamics.ipynb) includes fresh saved plots and numerical outputs from a complete clean-kernel run on **9 December 2026**, including its Qiskit checks.

![Adaptive state populations compared with SciPy DOP853, and accumulated phase-aligned state error](assets/adaptive_diagnostics.png)

![Accepted splitting method at each interval and local estimate relative to the acceptance threshold](assets/adaptive_solver_selection.png)

For this driven two-spin example, 32 intervals select Lie–Trotter 3 times, Strang 27 times, and CF42 with Yoshida-4 twice. Final phase-aligned state distance against SciPy DOP853 is approximately **2.02 × 10⁻⁴**. The local disagreement estimate used for acceptance is distinct from this accumulated error and is not a rigorous global error bound. Qiskit results are ideal circuit simulations, not hardware measurements.

The brute-force and split-step notebooks carry explicit partial-execution labels: their static sections passed, while their long driven three-spin sections have not been fully rerun. See the [validation report](docs/validation_report.md) for exact scope.

## Scope

Given a Hermitian matrix-valued `H(t)`, initial state, duration and time grid, the project implements:

- Flexible Lie–Trotter, symmetric Strang and Yoshida fourth-order splitting of Pauli terms or commuting XYZ/XZY blocks.
- Interaction/single-spin splitting inspired by QOALA, with exact single-spin SU(2) exponentials and exact interaction exponentials. Commuting interaction terms are emitted as Pauli rotations; noncommuting interaction terms use a dense unitary gate.
- Fourth-order two-exponential commutator-free Magnus integration (CF42) for smooth time-dependent Hamiltonians. The temporal integrator and block splitting are separate choices.
- **Optional adaptive forward dynamics**: estimate local differences between adjacent solver candidates on the same physical interval; check step doubling; append the first acceptable candidate or refine the interval. This is not QOALA's original fidelity-based optimal-control algorithm.
- Four validation notebooks following the structure of upstream expsolve tutorials 03, 06, 07 and 08, plus a standalone adaptive example.

The package does not solve optimal-control problems, calculate ESCALADE gradients or Hessians, or claim a quantum speedup. No target state or pulse parameters are optimized.

## Installation

Python 3.10 or newer is required. In a fresh virtual environment, first change from the expsolve repository root to this extension directory:

```bash
cd extensions/spin_circuits
```

Then install and test:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

For real Qiskit circuits, the original MagPy model, expsolve classical comparisons and notebooks:

```bash
python -m pip install -e '.[validation,test]'
python -m pytest
jupyter lab
```

The optional validation dependencies are `expsolve==0.1.7`, `magpy==1.0.0` (Danny Goodacre's spin package, not GeomagPy), PyTorch, Qiskit and the plotting/notebook tools. For only the adaptive dense demonstration, `pip install -e '.[notebooks]'` suffices. Install `.[circuits,notebooks]` to add circuit construction there.

## Quick start

```python
import numpy as np
from expsolve_spin_circuits import (
    single_qubit_paulis, compile_split_hamiltonian, circuit_unitary,
    adaptive_compile_hamiltonian_dynamics, build_qoala_solver_ladder,
)

P = single_qubit_paulis()
X, Z, I = P['X'], P['Z'], P['I']

def H(t):
    return 0.5*np.kron(Z,Z) + np.sin(4*t)*np.kron(X,I) + 0.2*np.kron(I,Z)

psi0 = np.array([1,0,0,0], dtype=complex)

# Fixed-grid circuit (requires Qiskit)
qc, fixed_meta = compile_split_hamiltonian(
    H, M=2, T=1.0, N=32,
    time_integrator='cf42', splitting='yoshida4',
    block_builder='interaction_single_spin',
)
psi_fixed = circuit_unitary(qc) @ psi0

# Optional adaptive circuit, with a nominal low-to-high-order solver ladder
qc_adaptive, meta = adaptive_compile_hamiltonian_dynamics(
    H, M=2, T=1.0, N=32, initial_state=psi0,
    ladder=build_qoala_solver_ladder(), tolerance=3e-3,
    error_metric='unitary',
)
print(meta['solver_counts'])
print(meta['estimated_error_sum'], meta['estimated_budget'])
print(meta['final_state'])
```

For a classical calculation without Qiskit, pass `backend='dense'` to `compile_with_solver` or `adaptive_compile_hamiltonian_dynamics`. The first return value is then a NumPy propagator, **not a quantum circuit**. The fixed classical equivalent is `dense_split_unitary`.

## Layout

```text
src/expsolve_spin_circuits/
  splittings.py    Pauli algebra, time stages, fixed compiler, dense backend
  solvers.py       Named fixed-order configurations
  adaptive.py      Optional local solver selection and refinement
  metrics.py       State, unitary, norm and observable diagnostics
  validation.py    expsolve comparisons, MagPy example and plotting helpers
notebooks/
  validation_03_non_autonomous.ipynb
  validation_06_brute_force.ipynb
  validation_07_split_step.ipynb
  validation_08_observables.ipynb
  validation_09_adaptive_dynamics.ipynb
tests/            Dense numerical and optional integration regression tests
docs/             Version selection, mathematical notes and attribution
```

Recommended reading order: **06 → 07 → 03 → 08 → 09**. The notebooks import the shared implementation; they no longer contain five repeated copies of the same code. Run each notebook top to bottom in the installed environment. Outputs from prior drafts have been cleared. The driven three-spin examples deliberately retain the original duration and grid and can take substantial compute time.

| Notebook | Main question | Reference |
|---|---|---|
| 06 | Does the compiler reproduce static Schrödinger dynamics? | SciPy `expm`, expsolve |
| 07 | Do local and global product formulas converge as expected? | Exact static matrix exponential, matching expsolve splits |
| 03 | Is temporal order preserved for smooth driven systems? | DOP853 plus fine expsolve cross-checks |
| 08 | Are norm, inner products, energy and observables correctly handled? | Exact static states; DOP853 for driven example |
| 09 | Can different solvers be selected on different physical intervals? | Independent DOP853; optional Qiskit equivalence and transpiled cost |

## Numerical method and conventions

See [mathematical notes](docs/methods.md) for CF42 stage ordering, the adaptive acceptance rule and limitations. `M` is the number of spins, dimensions are `2**M`, and `H` uses angular-frequency units with ℏ=1. Tensor site 0 is the leftmost Kronecker factor and maps to Qiskit qubit `M-1`. The built-in block builders omit the identity term from blocks; its scalar phase is retained in the compiled unitary.

## Verification status

See [validation report](docs/validation_report.md) for the actual test results and source selection. The NumPy/SciPy core is executable without the optional libraries. All 31 core and integration tests passed on 8 December 2026. The adaptive notebook was fully executed with Qiskit on 9 December; the four full tutorial notebooks still need complete clean-kernel runs. The extension GitHub Actions workflow has not yet been published or run here. This is a research review candidate, not a fully certified release.

## Acknowledgements and attribution

This work builds on Pranav Singh's [expsolve](https://github.com/brownadder/expsolve), Danny Goodacre's [MagPy](https://pypi.org/project/magpy/), and the uploaded MaQnus and QOALA materials. See [sources and licensing](docs/attribution.md) for papers, retained upstream notice and publication checks. New contribution ownership and the repository license should be confirmed before public release.

## Fork integration

The extension has its own packaging configuration. The repository-root `README.md`, `pyproject.toml`, `src/expsolve/`, and existing tutorials are unchanged. The workflow at `.github/workflows/spin-circuits-tests.yml` runs from this extension directory. The validation extra still uses the pinned published expsolve release (0.1.7); integration with an unpublished fork revision has not been verified. See `docs/attribution.md` and `docs/validation_report.md` before publishing.
