"""Command line interface.

Examples
--------
    python -m quantumlab qubo examples/qubo.json
    python -m quantumlab maxcut examples/maxcut.json --seed 7
    python -m quantumlab grover --qubits 4 --marked 5
    python -m quantumlab vqe --term=-1:Z --term=0.5:X
    python -m quantumlab qaoa examples/qubo.json --layers 2

QUBO JSON:    {"matrix": [[...], ...]}
MaxCut JSON:  {"n": 4, "edges": [[0, 1, 1.0], ...]}
"""

from __future__ import annotations

import argparse
import json
import sys

from .anneal import simulated_annealing
from .grover import grover
from .maxcut import MaxCutProblem, cut_value, to_qubo
from .qaoa import optimize_qaoa
from .qubo import QuboProblem, brute_force, energy
from .vqe import PauliTerm, sweep


def _load_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _solve_qubo(problem: QuboProblem, args) -> dict:
    result = simulated_annealing(
        problem,
        sweeps=args.sweeps,
        restarts=args.restarts,
        seed=args.seed,
    )
    out = {
        "assignment": list(result.solution.assignment),
        "energy": result.solution.energy,
        "method": result.solution.method,
        "proposals": result.proposals,
        "accepted": result.accepted,
    }
    if problem.n <= 22:
        exact = brute_force(problem)
        out["exact_energy"] = exact.energy
        out["exact_assignment"] = list(exact.assignment)
        out["gap"] = result.solution.energy - exact.energy
    return out


def _add_anneal_args(parser) -> None:
    parser.add_argument("--sweeps", type=int, default=200)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantumlab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_qubo = sub.add_parser("qubo", help="solve a QUBO JSON file")
    p_qubo.add_argument("file")
    _add_anneal_args(p_qubo)

    p_maxcut = sub.add_parser("maxcut", help="solve a MaxCut JSON file")
    p_maxcut.add_argument("file")
    _add_anneal_args(p_maxcut)

    p_grover = sub.add_parser("grover", help="run Grover search")
    p_grover.add_argument("--qubits", type=int, required=True)
    p_grover.add_argument(
        "--marked",
        type=int,
        action="append",
        required=True,
        help="marked basis-state index; repeat for several",
    )
    p_grover.add_argument("--iterations", type=int, default=None)

    p_vqe = sub.add_parser("vqe", help="toy VQE parameter sweep")
    p_vqe.add_argument(
        "--term",
        action="append",
        required=True,
        help="Hamiltonian term as coefficient:PAULI, e.g. -1:Z or 0.5:XX",
    )
    p_vqe.add_argument("--rounds", type=int, default=6)

    p_qaoa = sub.add_parser("qaoa", help="QAOA on a QUBO JSON file (exact simulation)")
    p_qaoa.add_argument("file")
    p_qaoa.add_argument("--layers", type=int, default=1)
    p_qaoa.add_argument("--rounds", type=int, default=6)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "qubo":
            data = _load_json(args.file)
            problem = QuboProblem.from_matrix(data["matrix"])
            print(json.dumps(_solve_qubo(problem, args), indent=2))
        elif args.command == "maxcut":
            data = _load_json(args.file)
            graph = MaxCutProblem.from_edges(data["n"], data["edges"])
            out = _solve_qubo(to_qubo(graph), args)
            out["cut_value"] = cut_value(graph, out["assignment"])
            print(json.dumps(out, indent=2))
        elif args.command == "grover":
            result = grover(args.qubits, args.marked, args.iterations)
            print(
                json.dumps(
                    {
                        "n_qubits": result.n_qubits,
                        "marked": list(result.marked),
                        "iterations": result.iterations,
                        "success_probability": result.success_probability,
                        "most_likely": result.most_likely,
                    },
                    indent=2,
                )
            )
        elif args.command == "vqe":
            terms = []
            for raw in args.term:
                coeff, _, pauli = raw.partition(":")
                if not pauli:
                    raise ValueError(f"term {raw!r} must look like -1:Z")
                terms.append(PauliTerm(float(coeff), pauli.upper()))
            result = sweep(terms, len(terms[0].pauli), rounds=args.rounds)
            print(
                json.dumps(
                    {
                        "parameters": list(result.parameters),
                        "energy": result.energy,
                        "evaluations": result.evaluations,
                    },
                    indent=2,
                )
            )
        elif args.command == "qaoa":
            data = _load_json(args.file)
            problem = QuboProblem.from_matrix(data["matrix"])
            result = optimize_qaoa(
                problem, layers=args.layers, rounds=args.rounds
            )
            out = {
                "gammas": list(result.gammas),
                "betas": list(result.betas),
                "expected_energy": result.expected_energy,
                "most_likely_assignment": list(result.most_likely_assignment),
                "most_likely_energy": energy(
                    problem, result.most_likely_assignment
                ),
                "most_likely_probability": result.most_likely_probability,
                "evaluations": result.evaluations,
            }
            if problem.n <= 22:
                exact = brute_force(problem)
                out["exact_energy"] = exact.energy
                out["expected_gap"] = result.expected_energy - exact.energy
            print(json.dumps(out, indent=2))
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
