# Version audit and validation report

## Final-source publication checks — 12 December 2026

The remaining tutorial notebooks 03 and 08 passed nbformat validation and Python syntax checks for every code cell. Notebook 03 executed original code cells 2, 5, 8, 10, 12, 14 and 16, including the two-spin fine expsolve references, matching Qiskit/classical schedules, adaptive comparison and fourth-order convergence assertions. Its two finest observed orders were 4.002058 and 4.000417 for QOALA-S4, and 4.004228 and 4.001032 for CF42-XZY-S4. Notebook 08 executed original code cells 2, 5, 7, 9, 11, 13, 15, 17 and 19, including static observable, inner-product, norm and unitarity assertions. Both selected runs passed without changing numerical or plotting code.

These were direct Python interpreter executions in separate namespaces with a noninteractive Matplotlib backend, not Jupyter-kernel executions. The new source notebooks retain no saved outputs or execution counts. Their long driven three-spin sections were not run; notebook 03's final mixed two-/three-spin assertion cell was also not run. Syntax validation does not establish numerical correctness of those unexecuted sections. An initial local execution attempt stopped on duplicate OpenMP runtime initialization; the successful rerun used sequential MKL, without suppressing the runtime's duplicate-library safeguard.

The extension test suite passed all 31 tests, including Qiskit and expsolve integration, in 18.37 seconds. The included workflow passed YAML and packaging-requirement checks; no GitHub Actions result is claimed here. The final publication adds notebooks 03 and 08 and the extension workflow to both user-owned repositories. Existing notebook 06, 07 and 09 outputs, execution counts and plotting source are unchanged. No README gallery or removed gallery assets are restored.

## Original-plot output update — 10 December 2026

The added README gallery and dashboard plots were reverted at the contributor's request. The original experiment and plotting code in notebooks 06, 07 and 09 was restored without numerical changes.

The original cells were then executed directly in Python, with Matplotlib and display outputs captured into the notebook files. This is direct interpreter execution, not a Jupyter-kernel run; kernel startup was unsuccessful in this session. Notebook 09 executed all original code cells, including Qiskit checks, and retains its original solver-selection plot and numerical outputs. Notebook 06 executed its static sections through original zero-based cell 15 and contains 17 saved plots. Notebook 07 executed its static sections through original cell 21 and contains 14 saved plots, including static three-spin convergence. All executed assertions passed, and the plotting and experiment source in each notebook is unchanged from the pre-gallery version.

The long driven three-spin sections of notebooks 06 and 07 were not executed in this run. A short provenance note in each notebook states the saved-output scope; unexecuted cells retain empty outputs. Original references, comparisons and method labels are retained. No new dashboard figures or README gallery assets are included.

## Verification update — 9 December 2026

The historical preparation record below describes the earlier source review and its original execution environment. Its statements that Qiskit was unavailable apply to that earlier environment, not the current Windows validation environment.

- On 8 December 2026, a fresh clone of the standalone repository passed **31 tests in one run**, including the Qiskit and real expsolve integration tests. MagPy 1.0.0 was installed in an isolated temporary dependency directory. These tests cover the published core and integration modules; they do not establish that every notebook has run end-to-end.
- On 9 December 2026, all code cells of `validation_09_adaptive_dynamics.ipynb` were executed in order in the Python interpreter, including the optional Qiskit circuit section. The checks passed, including candidate selection, local estimate budgeting, step refinement and dense/circuit state agreement. Plotting used a noninteractive backend. This was direct code-cell execution, not a fresh Jupyter-kernel execution.
- The code cells of `validation_06_brute_force.ipynb` through cell 15 (zero-based indices) passed, covering the one-spin sanity case, static two-spin problem, exact and expsolve references, fixed and adaptive solvers, plotting and static assertions. Its long driven three-spin sections, starting at cell 17, were not rerun in this publication check.
- The code cells of `validation_07_split_step.ipynb` through cell 21 (zero-based indices) passed, covering the static two-spin comparisons, timing example, one-spin and static three-spin cases, convergence assertions and block equivalence. Its long driven three-spin sections, starting at cell 23, were not rerun in this publication check.
- All three notebooks passed notebook-format validation and Python syntax checks for every code cell, including the unexecuted driven sections. Published notebook outputs and execution counts remain cleared. Syntax checks do not establish numerical correctness of unexecuted sections.

The full driven three-spin sections and the remaining tutorial notebooks still need complete clean-kernel execution. No new GitHub Actions run is claimed; the extension workflow has not yet been published as of this update. The historical convergence tables below are retained with their original scope and are not relabelled as fresh 9 December results.

## Historical preparation record

Prepared from the conversation and the actual uploaded notebooks. The labels **Version 3**, **Version 4** and **Version 5** below are the upload-group labels assigned in the conversation, not package release numbers.

## Source selection

| Upload group | Files (filename suffix) | Decision |
|---|---|---|
| Version 3 | `validation_{03,06,07,08}_..._v3_corrected_validation(1).ipynb` | Superseded as publication notebooks. Retain the corrected mathematical metrics, qubit mapping, exact block exponentiation and adaptive step-doubling logic through the later versions. |
| Version 4 | `validation_{03,06,07,08}_..._v3_all_splittings(1).ipynb` | Use **06, 07, 08** as the experiment bases. They broaden fixed-method comparisons, matching classical schedules, trajectory plots and the three-spin convergence cases. The 03 notebook is superseded by Version 5. |
| Version 5 | `validation_03_non_autonomous_magpy_splittings_v3_all_splittings_fixed_order(1).ipynb` | Use as the base of **03** and as the source of the corrected shared core. It contains adaptive selection already, but its distinctive improvement is the non-autonomous S4 correction and DOP853 reference. |

All nine designated validation notebooks were opened and compared. Code cells 5–8 are identical across the Version 3 and Version 4 sets (same Pauli routines, splitting compiler, metrics and adaptive routine). Version 4 expands the shared validation helper cell 9 and the experiments. Version 5 changes cells 6, 8 and 9: CF42 uses two Gauss nodes, S4 uses CF42 rather than a single midpoint freeze, and an independent full Schrödinger ODE reference is added. Its adaptive comparison logic is the same as Version 4. The 03 experiment cells then use the new reference and include fourth-order convergence assertions. The saved output of Version 5 reports `PASS: non-autonomous validation checks, including fourth-order S4/CF42 regression tests.` Saved outputs from the other selected original files also report their validation assertions passed; those saved outputs are historical evidence, not new execution results.

Earlier conversation prototypes were inspected for their implemented functions: the flexible notebooks introduce a configurable compiler; CF42/Yoshida notebooks introduce separate time integration; `magpy_qoala_solver_ladder_pipeline*.ipynb` (non-adaptive versions) compile using a selected fixed method; `magpy_qoala_solver_ladder_pipeline_adaptive_dynamics.ipynb` adds per-interval adaptation. They are predecessors, not separate components required at runtime. The later validation notebooks supersede these drafts, including support for arbitrary Pauli strings, corrected tensor-to-qubit mapping and exact intra-block propagation. `escalade_complete_pipeline_executed.ipynb` and `qoala_complete_pipeline_executed.ipynb` address control optimization; their fidelity/derivative functionality is deliberately outside the scope of this forward solver release.

## Scientific and software changes in the repository edition

1. Shared definitions extracted into `splittings.py`, `solvers.py`, `adaptive.py`, `metrics.py` and `validation.py`. Four notebooks retain their validation experiments but import shared code. A fifth, `validation_09_adaptive_dynamics.ipynb`, isolates the optional adaptive extension. Fixed methods remain independently usable.
2. All genuinely driven S4 runs use CF42 + Yoshida; static benchmarks use a single frozen Yoshida step. The matching classical reference schedule is updated consistently. Fine expsolve midpoint calculations are retained, but DOP853 is the primary independent driven reference to avoid a second-order error floor. The driven tests in 06/07/08 also include the alternative CF42-XZY-S4 schedule.
3. Kept the corrected tensor convention, general Pauli rotations and exact one-body blocks. Commuting interactions now use explicit Pauli rotations; noncommuting interactions still use exact dense unitary gates, not an uncontrolled inner product approximation. Identity scalar phase is retained. Added Hermiticity, dimensions, initial-state, grid and tolerance validation.
4. The original adaptive rule accepted when each of two discrepancies was separately below the local budget. The repository accepts when their **sum** is below that budget, records the accepted estimate and reports summed estimates. Highest-rung step doubling and recursive bisection are retained. This is a more conservative heuristic, not a rigorous error certificate. Metadata explicitly records if a highest-rung two-half-step circuit was used.
5. A separate dense classical backend permits independent convergence/adaptive tests even without Qiskit. The optional Qiskit integration tests compare actual circuits against dense references. Added packaging metadata, dependency extras, CI, README and attribution; cleared all prior notebook outputs, execution counters and repeated installation cells. No upstream package code or papers are redistributed.

## Historical numerical validation in the original preparation environment

Executed `PYTHONPATH=src python -m pytest -q` with NumPy and SciPy. **21 tests passed.** Two optional integration modules were skipped because Qiskit was not installed (expsolve and MagPy were also absent); installation was attempted but the available package index did not offer Qiskit. The tests cover static and driven convergence orders, exact single Pauli rotations at the dense schedule level, tensor mapping, identity phase, CF42 static limit, physical diagnostics, invalid inputs, adaptive selection, failure at the refinement limit, and the state/observable metrics. The actual gate construction and real expsolve integration tests are present but not executed here.

The two-spin driven Hamiltonian from Version 5 was independently compared with SciPy DOP853 at rtol=1e-12 and atol=1e-14. Global phase-aligned state error gave the following observed orders at N = 16, 32, 64, 128, using the **new dense backend**:

| Method | Order 16→32 | Order 32→64 | Order 64→128 |
|---|---:|---:|---:|
| QOALA-S1 | 1.0212 | 1.0096 | 1.0046 |
| QOALA-S2 | 2.0024 | 2.0006 | 2.0001 |
| QOALA-S4 (CF42 + Yoshida) | 4.0085 | 4.0021 | 4.0004 |
| CF42-XZY-S4 | 4.0172 | 4.0042 | 4.0010 |

A regression test additionally confirms that midpoint-frozen Yoshida on this driven problem is only second order in time. These results agree with the saved Version 5 fourth-order convergence outputs.

The new `validation_09_adaptive_dynamics.ipynb` was executed with a real Jupyter kernel in this environment; the dense path passed, and its optional Qiskit section correctly skipped. The same driven case with 32 base intervals gave:

| Estimated budget | S1 | S2 | S4 | Bisections | Actual final state distance vs DOP853 |
|---|---:|---:|---:|---:|---:|
| 1e-2 | 17 | 15 | 0 | 0 | 1.7110e-3 |
| 3e-3 | 3 | 27 | 2 | 0 | 2.0183e-4 |
| 1e-5 | 0 | 0 | 32 | 0 | 4.8049e-9 |
| 1e-7 | 0 | 0 | 75 | 43 | 4.1599e-10 |

For budget 3e-3 the sum of local estimates is 1.2431e-3. These empirical results establish that the selector really changes solver by physical interval and refines when needed. They are not a proof that every Hamiltonian meets a requested global tolerance, or that adaptive circuits are faster than a fixed-order baseline.

## Original pre-publication checklist

- Run `python -m pip install -e '.[validation,test]'` in a fresh environment, then `python -m pytest` (ensure the optional integration modules run, not skip).
- Execute all four full validation notebooks from a clean kernel. Their Python syntax and global name bindings were checked, but the edited notebooks could not be executed end-to-end here. Confirm all assertions and plots; do not cite saved outputs from earlier drafts as new results.
- Compare transpiled native gate counts and end-to-end costs rather than logical dense unitary counts; benchmark against fixed-order methods before making efficiency claims.
- Confirm licensing, attribution and author list with the contributors. The archive is a review-ready standalone companion, not an upstream merge, and the CI workflow has not run on GitHub yet.
