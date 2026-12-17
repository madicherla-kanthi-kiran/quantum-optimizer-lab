# Failure modes

## Annealing misses the optimum

Simulated annealing is a heuristic. On small dense random instances it
matched brute force in testing, but structured instances (planted
solutions, wide coefficient ranges, tight constraints encoded as large
penalties) can trap it. Mitigations available: more restarts, slower
cooling, and — for n ≤ 22 — the CLI's exact gap report. There is no
parameter setting that guarantees optimality.

Temperature scale matters. If coefficients are ~100 and `t_start` is
2.0, almost no uphill move is ever accepted and the "annealer" is a
greedy descent from a random start. Scale temperatures with your
coefficient magnitudes.

## Brute force explodes

2^n assignments with O(n^2) energy each: n=20 took ~9 s in the
benchmark, n=24 would take minutes, n=30 hours. The `max_n=24` guard
exists so this fails loudly instead of hanging. Raising it is possible
and almost never wise.

## Dense representation on sparse problems

A MaxCut graph with 60 vertices and 144 edges becomes a dense 60×60
matrix; every flip delta scans all 60 entries even though most are
zero. For very sparse large graphs this wastes most of the work. An
adjacency-based delta would fix it and is the first change to make if
sparse instances become the target.

## Grover simulation is not Grover speedup

Each simulated iteration touches all 2^n amplitudes. The algorithm's
advantage is in oracle queries on quantum hardware; classically
simulating it is exponential. The 20-qubit statevector cap keeps memory
bounded (~16 MB of amplitudes) and fails fast beyond it.

Iteration count also matters in the other direction: too many Grover
iterations rotate past the marked states and success probability
falls. `optimal_iterations` uses the exact angle form; passing an
explicit larger count will demonstrate the overshoot.

## VQE ansatz and optimiser limits

- One Ry layer plus a CNOT chain cannot prepare arbitrary states;
  Hamiltonians whose ground states need other rotation axes or deeper
  entanglement will plateau above the true ground energy.
- Coordinate grid search stalls in local minima and scales as
  O(rounds × parameters × grid points) evaluations, each costing a
  full statevector build.
- Expectations are exact. On hardware they would be estimated from
  shots, adding sampling noise this lab does not model. Do not read
  hardware readiness into clean convergence here.

## Numerical notes

- Incremental energy tracking in the annealer accumulates floating
  error; the returned energy is recomputed exactly, but accept/reject
  decisions during the run use the tracked value. With coefficients of
  wildly different magnitudes (1e6 next to 1e-6) this can flip borderline
  decisions. Rescaling the instance is the practical fix.
- Pauli expectations take the real part of the inner product; the
  discarded imaginary part is rounding noise for Hermitian operators,
  but a large imaginary part would indicate a bug, not physics.
