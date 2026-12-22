# Architecture

## Two halves, one bridge, one CLI

The package is split into a classical optimisation half and an exact
quantum-simulation half. QAOA (`qaoa.py`) is the one deliberate bridge:
its cost unitary is defined by QUBO energies and its state lives on
the statevector simulator. Everything else meets only at the CLI.

**Classical half** (`qubo.py`, `anneal.py`, `maxcut.py`)

- `QuboProblem` is an immutable, validated symmetric matrix. Validation
  happens once at construction so solvers never re-check shape or
  symmetry in inner loops.
- `energy()` is O(n^2); `flip_delta()` is O(n) and is what the annealer
  calls per proposal. A test pins the two together: for random
  assignments, the delta must equal the recomputed energy difference.
- `brute_force()` enumerates all assignments and refuses n > 24. Its
  job is verification, not solving.
- `simulated_annealing()` runs independent restarts from one seeded RNG
  stream, tracks the best assignment seen (not just the final one), and
  recomputes the final energy from scratch to cancel floating-point
  drift from incremental delta tracking.
- `MaxCutProblem.to_qubo()` is a pure function; the identity
  `energy(to_qubo(g), x) == -cut_value(g, x)` is tested exhaustively on
  a small weighted graph.

**Quantum half** (`statevector.py`, `grover.py`, `vqe.py`)

- `Statevector` stores `2^n` complex amplitudes, qubit 0 as the most
  significant bit. Single-qubit gates and CNOT are applied in place by
  index arithmetic; Pauli expectations apply the operator to a copy and
  take the inner product.
- `grover()` works directly on amplitudes (oracle phase flip, mean
  reflection) rather than building gate matrices — exact, and honest
  about the O(2^n) classical cost per iteration.
- `vqe.sweep()` builds the ansatz state per evaluation and sums Pauli
  expectations. Coordinate grid search with a halving window; the
  energy history is returned so convergence (or stalling) is visible.

**Bridge** (`qaoa.py`)

- All `2^n` assignment energies are computed once per optimisation and
  reused by every angle evaluation; the cost unitary is a diagonal
  phase over those energies and the mixer is `exp(-i·beta·X)` per qubit.
- Expected energy is the exact probability-weighted sum, never sampled.
  The optimiser is the same halving-window coordinate sweep as VQE, and
  the result carries the full output distribution plus history so
  concentration on optimal assignments can be checked directly.
- Capped at n ≤ 16: each evaluation is O(p · n · 2^n) and the sweep
  needs hundreds of evaluations.

## Why no dependencies

NumPy would speed up the statevector and annealing loops, but the
instances this lab targets (n ≤ a few hundred, ≤ 20 qubits) run fine in
pure Python, and zero dependencies means the code a reader sees is the
whole system — no hidden BLAS behaviour, no version drift in CI. The
benchmark script quantifies the cost of that choice (~50k annealing
proposals/second on dense n=120).
