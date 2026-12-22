# Changelog

## Unreleased

### Added

- QAOA (`quantumlab/qaoa.py`): cost/mixer layers over a QUBO with exact
  expected energy, deterministic angle sweep, full output distribution,
  n ≤ 16 guard, `qaoa` CLI subcommand with exact-gap reporting, and
  9 tests (44 total).

- Edge-case tests: non-finite QUBO/MaxCut inputs, asymmetric
  quadratic-form conversion, single-variable brute force, Grover
  with every state marked, and statevector norm preservation.
- Pytest configuration in `pyproject.toml`.

### Changed

- CI hardened: least-privilege permissions, per-ref concurrency
  cancellation, job timeout, a Python 3.10/3.12 matrix and a CLI
  smoke test.

### Fixed

- QUBO matrices and MaxCut edge weights containing NaN or infinity
  are now rejected. NaN previously slipped past the symmetry check
  (every comparison with NaN is False) and poisoned every energy
  computed from the instance.

## 0.1.0

- QUBO representation with single-count off-diagonal convention,
  `from_quadratic_form` conversion, O(n) flip delta, exact brute force.
- Simulated annealing with geometric cooling, restarts and seeding.
- MaxCut problem type and QUBO mapping (energy = −cut).
- Exact statevector simulator (≤ 20 qubits) with Pauli expectations.
- Grover search with exact optimal iteration count.
- Toy VQE: Ry + CNOT-chain ansatz, Pauli-sum Hamiltonian, coordinate
  grid sweep.
- CLI with `qubo`, `maxcut`, `grover`, `vqe` subcommands and exact-gap
  reporting for small instances.
