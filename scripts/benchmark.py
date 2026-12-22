"""Measured benchmarks. Run: python scripts/benchmark.py

Numbers depend on the machine; the README quotes one run and says so.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantumlab import (  # noqa: E402
    MaxCutProblem,
    QuboProblem,
    brute_force,
    grover,
    optimize_qaoa,
    simulated_annealing,
    sweep,
    to_qubo,
)


def random_qubo(n, seed):
    rng = random.Random(seed)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = rng.uniform(-2, 2)
        for j in range(i + 1, n):
            matrix[i][j] = matrix[j][i] = rng.uniform(-2, 2)
    return QuboProblem.from_matrix(matrix)


def timed(label, fn):
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed:.3f}s -> {result}")
    return elapsed


def main():
    # Annealing quality against the exact optimum, small enough to check.
    problem = random_qubo(18, seed=11)
    exact = brute_force(problem)
    result = simulated_annealing(problem, sweeps=200, restarts=8, seed=11)
    print(
        f"anneal n=18: energy {result.solution.energy:.4f}, "
        f"exact {exact.energy:.4f}, gap {result.solution.energy - exact.energy:.4f}"
    )

    # Annealing throughput on a larger dense instance.
    big = random_qubo(120, seed=12)
    elapsed = timed(
        "anneal n=120, 300 sweeps x 4 restarts",
        lambda: simulated_annealing(big, sweeps=300, restarts=4, seed=12)
        .solution.energy,
    )
    proposals = 300 * 4 * 120
    print(f"  {proposals / elapsed:,.0f} proposals/s")

    # Brute force scaling reminder.
    timed("brute force n=20", lambda: brute_force(random_qubo(20, seed=13)).energy)

    # MaxCut on a random graph, solved through the QUBO mapping.
    rng = random.Random(14)
    edges = [
        (i, j, rng.uniform(0.5, 2.0))
        for i in range(60)
        for j in range(i + 1, 60)
        if rng.random() < 0.08
    ]
    graph = MaxCutProblem.from_edges(60, edges)
    timed(
        f"maxcut n=60, {len(edges)} edges, annealed",
        lambda: -simulated_annealing(
            to_qubo(graph), sweeps=250, restarts=6, seed=14
        ).solution.energy,
    )

    # Grover simulation cost grows as 2^n per iteration.
    timed(
        "grover 12 qubits, 1 marked",
        lambda: round(grover(12, [1234]).success_probability, 4),
    )

    # QAOA exact simulation: 601 expectation evaluations at n=8, p=2.
    ring = MaxCutProblem.from_edges(
        8,
        [(i, i + 1, 1.0) for i in range(7)]
        + [(0, 7, 1.0), (0, 4, 0.5), (2, 6, 0.5)],
    )
    timed(
        "qaoa maxcut n=8, p=2",
        lambda: round(optimize_qaoa(to_qubo(ring), layers=2).expected_energy, 4),
    )

    # VQE sweep evaluations.
    timed(
        "vqe 3 qubits, ZZ+ZI+IZ terms",
        lambda: (
            round(sweep([(-1.0, "ZZI"), (-1.0, "IZZ"), (0.3, "XII")], 3).energy, 4)
        ),
    )


if __name__ == "__main__":
    main()
