# Changelog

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
