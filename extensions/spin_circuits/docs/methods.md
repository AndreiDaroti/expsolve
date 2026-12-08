# Numerical methods and limitations

## Forward dynamics

The finite-dimensional equation is `dψ/dt = -i H(t) ψ`. We approximate the ordered product of local propagators. The caller supplies a Hermitian H(t) and a tensor-order state. There is no fidelity-maximization problem. Lie is first order, Strang second order and Yoshida fourth order for smooth/autonomous subflows when their block exponentials are exact. Midpoint freezing caps a genuinely time-dependent method at second order, even if the frozen product formula is fourth order.

CF42 uses the Gauss nodes c1,2 = 1/2 ∓ sqrt(3)/6. Let H1 = H(t+c1 h), H2 = H(t+c2 h), a = 1/4+sqrt(3)/6, b = 1/4−sqrt(3)/6. The first stage is B1 = a H1 + b H2, the second B2 = b H1 + a H2. Apply exp(−i h B1) first, then exp(−i h B2), so their chronological matrix product is exp(−i h B2) exp(−i h B1). Both stages are split using the selected block method. Constant H gives B1 = B2 = H/2. The combination CF42 + exact-block Yoshida-4 is fourth order for sufficiently smooth H. The backwards-compatibility `quadrature_options` argument is ignored by this Gauss-node implementation.

Within Hss, independent single-site operators commute across sites, but X,Y,Z on the same site generally do not; they are exponentiated together. Within Hint, commuting Pauli factors can be applied exactly as separate Pauli rotations; otherwise the full block is exponentiated. Pure-axis XZY/XYZ grouping rejects mixed-axis terms rather than silently dropping them. Yoshida negative weights are intentional. Built-in blocks omit the identity operator because it is handled as global phase. Custom block builders should likewise omit identity and partition nonidentity terms without overlap.

The ladder defaults to S1 (midpoint + Lie), S2 (midpoint + Strang), S4 (CF42 + Yoshida). Set `time_dependent=False` only for constant Hamiltonians to use one frozen Yoshida stage. Optional `CF42-XZY-S4` is an alternative fourth-order method for pure-axis Hamiltonians, not a universally better or cheaper reference; it is excluded from the default adaptive ladder. Neither nominal order nor gate count alone guarantees a universal cost/accuracy ordering.

## Optional local adaptive analogue of QOALA

The original QOALA algorithm compares fidelity values obtained from different solvers at the same optimal-control iterate and escalates when the cheaper method is insufficient relative to the current infidelity. This extension instead compares propagators or outputs on the **same physical interval**. It never compares the physical state at t with the physical state at t+h as an error estimate.

For an interval of width h, let U_l be a candidate, U_{l+1} the next candidate, and R_{l+1} two half-steps of the latter. Estimate the disagreement as

```
e = d(U_l, U_{l+1}) + d(U_{l+1}, R_{l+1})
```

Accept the first candidate in the supplied ladder with `e <= local_tolerance`. The final candidate uses its full-step versus two-half-step difference and, if acceptable, emits the refined two-half-step circuit. If none pass, bisect and distribute the interval budget between the halves. If the maximum refinement depth is reached, raise an exception. Each new physical interval begins at the inexpensive end of the ladder, so the selected order can go up or down during propagation. Accepted intervals record the chosen solver, all comparison estimates, budget, and state. `two_half_steps` distinguishes the refined last-rung output.

By default, a total estimated tolerance τ is divided by the number N of initial intervals, and recursively divided upon bisection. A user-provided `local_tolerance` overrides that allocation; the recorded `estimated_budget` is `N*local_tolerance`. The sum of accepted estimates is budgeted, but **this is not a rigorous bound on actual global error**. All candidates can share a systematic error or miss fast variation. Step doubling mitigates but cannot eliminate this. Known discontinuities should be aligned with grid boundaries.

Distance choices:

- `unitary`: min over global phase of Frobenius difference divided by sqrt(2d); dimension-normalized average measure, not a worst-case spectral norm.
- `state`: Euclidean difference between normalized, phase-aligned output states, starting from the same current propagated state.
- `observable`: difference between normalized expectation values of a specified Hermitian observable, on the two predicted outputs. This can hide state or unitary error and is not a global observable-error guarantee.

The solver normalizes the input state once. It does not renormalize propagated states. Raw norm drift is measured separately. Ideal shot populations in the validation notebooks are seeded multinomial samples of exact statevector probabilities, not noisy QPU executions. Energy is conserved by exact static evolution, not generally by time-dependent H(t), and a unitary approximate product formula need not exactly conserve H0 energy.

## Cost and scaling

The implementation is intended for small spin systems (the supplied cases use 1–3 spins). Explicit Pauli bases contain 4^M matrices, and dense unitaries are of dimension 2^M by 2^M. Noncommuting interaction exponentials are synthesized as dense unitary gates by Qiskit. This is an honest circuit representation but not necessarily hardware-efficient. Candidate comparisons use dense unitaries even with `backend='qiskit'`; they may cost more classically than a fixed-order calculation. No speedup is established. Compare transpiled native-gate depth and two-qubit counts using the same target, optimization level and seed; do not count an opaque unitary as one hardware gate. Large-system Pauli/commutator error estimates and structured interaction synthesis are future work.
