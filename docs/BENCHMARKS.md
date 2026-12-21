# Benchmarks

Measured locally on 2026-12-21 (Python 3.12, single machine, synthetic/local workloads). These are reproducibility checks, not production capacity claims; rerun the command on your hardware before quoting a number.

`python scripts/benchmark.py`

```
anneal n=18: energy -26.2303, exact -26.2303, gap 0.0000
anneal n=120, 300 sweeps x 4 restarts: 3.838s -> -430.00237748768325
  37,524 proposals/s
brute force n=20: 13.294s -> -47.219739104736334
maxcut n=60, 144 edges, annealed: 1.153s -> 146.1809362784724
grover 12 qubits, 1 marked: 0.029s -> 0.9999
vqe 3 qubits, ZZ+ZI+IZ terms: 0.015s -> -2.0
```

Annealing matches the exact optimum at n=18 (gap 0.0000); larger sizes have no exact reference, so treat them as heuristic results. Test suite: `35 passed in 0.52s`.
