# ADR-001: Ground-Truth Verification of Heuristic QUBO/MaxCut Solvers and Exact Grover Schedules

## Status
Accepted

## Context
Combinatorial optimization heuristics (Simulated Annealing, QAOA) and approximate Grover iteration formulas (`pi/4 * sqrt(N/M)`) silently degrade when marked fractions grow or cooling schedules settle in local minima.

## Decision
- Implement exact `O(2^n)` brute-force QUBO & weighted MaxCut verification alongside Simulated Annealing for `n <= 22` so solver gaps are directly measured.
- Compute optimal Grover iterations with the exact arcsin formula `round(pi / (4 * asin(sqrt(M/N))) - 0.5)`.
- Keep core statevector simulation and QUBO energy deltas dependency-free in Python 3.10+ stdlib.

## Consequences
- Every solver and quantum gate primitive is inspectable end-to-end and verified against exact mathematical identities in CI (`29 passed`).
