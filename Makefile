.PHONY: test bench demo

test:
	python -m pytest tests -q

bench:
	python scripts/benchmark.py

demo:
	python -m quantumlab qubo examples/qubo.json --seed 7
	python -m quantumlab maxcut examples/maxcut.json --seed 7
	python -m quantumlab grover --qubits 4 --marked 5
	python -m quantumlab vqe --term=1:Z --term=0.5:X
