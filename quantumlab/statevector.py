"""A small exact statevector simulator.

Qubit 0 is the most significant bit of the basis-state index, so the
basis state ``|q0 q1 ...>`` lives at index ``sum(q_i * 2**(n-1-i))``.
Memory is ``2**n`` complex amplitudes; ``MAX_QUBITS`` keeps an accidental
large request from exhausting RAM. This is a teaching-scale simulator,
not a competitor to compiled simulators.
"""

from __future__ import annotations

import math

MAX_QUBITS = 20

_SQRT2_INV = 1.0 / math.sqrt(2.0)
HADAMARD = ((_SQRT2_INV, _SQRT2_INV), (_SQRT2_INV, -_SQRT2_INV))
PAULI_X = ((0, 1), (1, 0))
PAULI_Y = ((0, -1j), (1j, 0))
PAULI_Z = ((1, 0), (0, -1))
IDENTITY = ((1, 0), (0, 1))


def ry(theta: float):
    """Rotation about the Y axis by ``theta`` radians."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return ((c, -s), (s, c))


class Statevector:
    def __init__(self, n_qubits: int):
        if not 1 <= n_qubits <= MAX_QUBITS:
            raise ValueError(f"n_qubits must be in [1, {MAX_QUBITS}]")
        self.n = n_qubits
        self.amplitudes: list[complex] = [0j] * (1 << n_qubits)
        self.amplitudes[0] = 1.0 + 0j

    @classmethod
    def uniform(cls, n_qubits: int) -> "Statevector":
        state = cls(n_qubits)
        amp = 1.0 / math.sqrt(1 << n_qubits)
        state.amplitudes = [complex(amp, 0.0)] * (1 << n_qubits)
        return state

    def copy(self) -> "Statevector":
        other = Statevector.__new__(Statevector)
        other.n = self.n
        other.amplitudes = list(self.amplitudes)
        return other

    def _bit(self, qubit: int) -> int:
        if not 0 <= qubit < self.n:
            raise ValueError("qubit index out of range")
        return 1 << (self.n - 1 - qubit)

    def apply_single(self, gate, qubit: int) -> None:
        bit = self._bit(qubit)
        (a, b), (c, d) = gate
        amps = self.amplitudes
        for index in range(len(amps)):
            if index & bit:
                continue
            partner = index | bit
            v0, v1 = amps[index], amps[partner]
            amps[index] = a * v0 + b * v1
            amps[partner] = c * v0 + d * v1

    def apply_cnot(self, control: int, target: int) -> None:
        if control == target:
            raise ValueError("control and target must differ")
        cbit = self._bit(control)
        tbit = self._bit(target)
        amps = self.amplitudes
        for index in range(len(amps)):
            if index & cbit and not index & tbit:
                partner = index | tbit
                amps[index], amps[partner] = amps[partner], amps[index]

    def probabilities(self) -> list[float]:
        return [abs(a) ** 2 for a in self.amplitudes]

    def norm(self) -> float:
        return math.sqrt(sum(p for p in self.probabilities()))

    def expectation_pauli(self, pauli: str) -> float:
        """Expectation of a Pauli string such as ``"ZXI"`` (length = n)."""
        if len(pauli) != self.n:
            raise ValueError("Pauli string length must equal n_qubits")
        gates = {"I": IDENTITY, "X": PAULI_X, "Y": PAULI_Y, "Z": PAULI_Z}
        acted = self.copy()
        for qubit, symbol in enumerate(pauli):
            if symbol not in gates:
                raise ValueError(f"unknown Pauli symbol {symbol!r}")
            if symbol != "I":
                acted.apply_single(gates[symbol], qubit)
        value = sum(
            a.conjugate() * b
            for a, b in zip(self.amplitudes, acted.amplitudes)
        )
        # Hermitian operator: expectation is real up to rounding.
        return value.real
