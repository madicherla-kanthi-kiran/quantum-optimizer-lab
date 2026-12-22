# Quantum Optimizer Lab

[![CI](https://github.com/madicherla-kanthi-kiran/quantum-optimizer-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/madicherla-kanthi-kiran/quantum-optimizer-lab/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Small, exact, dependency-free implementations of the pieces that sit
between classical optimisation and quantum computing: QUBO solving by
simulated annealing (checked against brute force), the MaxCut-to-QUBO
mapping, Grover search on a statevector simulator, a toy
variational quantum eigensolver (VQE) parameter sweep, and QAOA
over QUBO instances with exact expected energies.

Everything is plain Python 3.10+ standard library. Nothing here runs on
quantum hardware, and nothing here is faster than a compiled solver —
the point is code you can read end to end and verify against exact
answers on small instances.

## Problem

Optimisation and quantum-computing code is easy to write plausibly
and hard to trust: sign conventions differ between QUBO formulations,
MaxCut mappings hide factor-of-two errors, and Grover iteration
counts are often quoted from an approximation that overshoots. This
lab keeps every piece small enough to check against an exact answer —
brute force, a closed-form probability, or a known ground energy —
and the tests do exactly that.

## Quickstart

```bash
python -m quantumlab qubo examples/qubo.json --seed 7
python -m quantumlab maxcut examples/maxcut.json --seed 7
python -m quantumlab grover --qubits 4 --marked 5
python -m quantumlab vqe --term=1:Z --term=0.5:X
python -m quantumlab qaoa examples/qubo.json --layers 2
python -m pytest tests -q        # 44 tests
python scripts/benchmark.py
```

For QUBO and MaxCut inputs with n ≤ 22 the CLI also reports the exact
brute-force optimum and the annealer's gap, so a heuristic result never
has to be taken on faith.

## What's inside

| Module | Contents |
| --- | --- |
| `quantumlab/qubo.py` | QUBO representation, energy, O(n) flip delta, exact brute force (n ≤ 24) |
| `quantumlab/anneal.py` | Simulated annealing: single-bit Metropolis moves, geometric cooling, restarts, seeded |
| `quantumlab/maxcut.py` | Weighted MaxCut, cut value, mapping to QUBO with energy = −cut |
| `quantumlab/statevector.py` | Exact statevector simulator (≤ 20 qubits), Pauli expectations |
| `quantumlab/grover.py` | Grover search with the exact optimal iteration count |
| `quantumlab/vqe.py` | Ry + CNOT-chain ansatz, Pauli-sum Hamiltonian, coordinate grid sweep |
| `quantumlab/qaoa.py` | QAOA cost/mixer layers on a QUBO, exact expectation, angle sweep (n ≤ 16) |
| `quantumlab/cli.py` | `qubo` / `maxcut` / `grover` / `vqe` / `qaoa` subcommands, JSON in and out |

### QUBO convention

Energy is `sum_i Q[i][i] x[i] + sum_{i<j} Q[i][j] x[i] x[j]` — each
off-diagonal coefficient counted once. If your matrix is in `x^T Q x`
form (off-diagonals counted twice), convert it with
`from_quadratic_form()`; a test checks the energy is preserved for
every assignment.

### MaxCut mapping

An edge of weight `w` contributes `w (x_i + x_j − 2 x_i x_j)` to the
cut, so minimising the negative cut gives `Q[i][i] = −sum_j w_ij` and
`Q[i][j] = 2 w_ij`. A test verifies `energy == −cut_value` for all
assignments of a weighted graph, including a negative edge weight.

### Grover

The oracle phase-flips marked amplitudes and the diffuser reflects
about the mean, applied directly to the amplitude list. The iteration
count uses the exact form `round(pi / (4θ) − 1/2)` with
`sin θ = sqrt(M/N)`; the common `pi/4 · sqrt(N/M)` approximation
overshoots when the marked fraction is not small (it gave 0.67 success
probability instead of 0.96+ on a 5-qubit, 3-marked case during
development — there is a regression test).

### Toy VQE

One `Ry(θ)` per qubit plus a CNOT chain; the Hamiltonian is a sum of
Pauli terms. Optimisation is a deterministic coordinate grid sweep with
a halving window — reproducible and inspectable, but slow and prone to
local minima. It recovers the exact ground energy for `H = Z + 0.5X`
(−√1.25) and small Ising terms in the tests.

### QAOA

QAOA is where the two halves meet: the cost unitary phase-rotates each
basis state by its QUBO energy (`exp(-i·gamma·E(x))`), the mixer
applies `exp(-i·beta·X)` to every qubit, and the angles are tuned by
the same deterministic coordinate sweep as the VQE. The expected
energy is exact — a probability-weighted sum over all assignments —
so the CLI can report its gap to the brute-force optimum, and a test
checks that on a triangle MaxCut the optimised distribution puts
>99% probability on optimal assignments. Simulation cost is
exponential, so QAOA refuses n > 16; expected energy near the optimum
also does not guarantee the single most likely assignment is optimal.

## Benchmarks (measured)

One run of `scripts/benchmark.py` on the development machine,
21 December 2026 (Python 3.12, single core). Your numbers will differ; rerun
the script.

```
anneal n=18: energy -26.2303, exact -26.2303, gap 0.0000
anneal n=120, 300 sweeps x 4 restarts: 3.040s -> -430.0024
  47,366 proposals/s
brute force n=20: 9.615s -> -47.2197
maxcut n=60, 144 edges, annealed: 1.037s -> cut 146.1809
grover 12 qubits, 1 marked: 0.023s -> success 0.9999
vqe 3 qubits, ZZ+ZI+IZ terms: 0.014s -> -2.0
qaoa maxcut n=8, p=2: 0.538s -> expected energy -5.9597 (601 evaluations)
```

Tests: 44 passed, including QAOA analytic-angle and optimal-
probability checks, non-finite input rejection, the
asymmetric quadratic-form conversion, and norm preservation through
gate sequences.

The annealer matched the exact optimum on the n=18 instance and on the
five seeded n=12 instances in the test suite. That is evidence it works
on small dense random instances, not a guarantee for structured or
large ones.

## Architecture

```mermaid
flowchart LR
    Input[JSON / Python API] --> QUBO[qubo.py] --> Anneal[Simulated annealing]
    Input --> MaxCut[maxcut.py] -->|to_qubo| QUBO
    Input --> SV[statevector.py] --> Grover[Grover search]
    SV --> VQE[Toy VQE sweep]
    Input --> QAOA[qaoa.py]
    QUBO --> QAOA
    SV --> QAOA
    Anneal -.->|checked against| Brute[Brute force, small n]
```

```
JSON / Python API
      │
      ├── qubo.py ── anneal.py        (classical optimisation)
      ├── maxcut.py ──► to_qubo() ──► same solvers
      ├── statevector.py ── grover.py
      │                  └─ vqe.py    (exact simulation)
      └── qaoa.py: qubo.py energies + statevector.py (the bridge)
```

Apart from QAOA — which is defined by a classical cost function and a
quantum state, so it necessarily uses both — the halves share nothing
except the CLI. That separation is deliberate: the QUBO/annealing side
is a classical heuristic for problems that quantum annealers also
target, and the statevector side simulates gate-model algorithms
exactly. Conflating them would hide which claims are classical and
which are quantum. See `docs/ARCHITECTURE.md`.

## Trade-offs

- **Dense matrices.** QUBO storage and flip deltas are O(n) per
  proposal regardless of sparsity. A sparse MaxCut graph pays dense
  prices; an adjacency-list annealer would be faster on sparse inputs.
- **No auto-tuning.** Annealing temperatures are parameters, not
  inferred from coefficient scale. Auto-tuning would be convenient and
  would also silently change behaviour between instances.
- **Exact simulation only.** The statevector is `2^n` amplitudes with
  a 20-qubit cap. No noise model, no sampling, no shot statistics —
  expectations are exact, which real hardware never gives you.
- **Grid sweep, not gradients.** The VQE optimiser needs no gradient
  machinery and is fully deterministic, at the cost of many evaluations
  and local-minimum risk.

## Failure modes

Short version: annealing can miss the optimum (always check the gap
when n is small enough), brute force is exponential and refuses
n > 24, Grover simulation cost is O(2^n) per iteration even though the
algorithm's query count is O(sqrt(N/M)), and the VQE ansatz cannot
represent every ground state. Details in `docs/FAILURE_MODES.md`.

## Honest limits

- Simulated annealing here is a baseline heuristic, not competitive
  with tuned solvers (parallel tempering, tabu search, branch and
  bound) on hard instances.
- Grover, VQE and QAOA are classical simulations. They demonstrate the
  mathematics; they do not demonstrate quantum speedup, and the
  simulation cost grows exponentially in qubit count.
- The VQE ansatz (one Ry layer + CNOT chain) is shallow by design and
  will not reach the ground state of Hamiltonians that need deeper
  entanglement or different rotation axes.

## Configuration

No environment variables are read and there is no `.env` file to
create. Problem instances are JSON files or Python objects; solver
parameters are function arguments or CLI flags, and every randomised
path takes an explicit seed.

## License

MIT — see `LICENSE`.

## Repository layout

```text
quantumlab/   qubo, anneal, maxcut, statevector, grover, vqe, qaoa, cli
tests/        pytest suites incl. validation edge cases
examples/     sample QUBO and MaxCut inputs (JSON)
scripts/      benchmark runner
docs/         architecture, failure modes, ADRs
```
