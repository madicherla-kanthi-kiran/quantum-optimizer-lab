# Roadmap

QUBO optimisation checked against brute force, MaxCut mapping, Grover and
VQE simulation. 35 tests, CI on GitHub Actions.

## Now
- Benchmark table: problem size vs exact-solver time vs annealer quality,
  with the machine and seed recorded.
- Document where brute-force checking stops being feasible.

## Next
- QAOA depth sweep (p=1..3) on the same MaxCut instances.
- Noise-model comparison for the Grover/VQE simulations.

## Later
- Weighted and constrained QUBO examples (portfolio-style selection).

## Not planned
- Claiming quantum advantage from small simulated instances.
