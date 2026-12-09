from qiskit import QuantumCircuit
import numpy as np
import random
from qiskit.quantum_info import Statevector, random_statevector

class States: 
    def __init__(self, num_qubits):
        self.num_qubits = num_qubits
        self.dim = 2**num_qubits

    def _check_state(self, state):
        norm = np.linalg.norm(state.data)
        if norm != 1:
            return f'invalid norm'
        if state.dim != self.dim:
            return f'different dim of 2^n'

    def GHZ(self):
        qc = QuantumCircuit(self.num_qubits)
        qc.h(0)
        for i in range(self.num_qubits - 1):
            qc.cx(i, i+1)
        state = Statevector.from_instruction(qc)
        return self._check_state(state)

    def random_haar(self):
        rng = np.random.default_rng()
        real = rng.standard_normal((self.dim, self.dim))
        imag = rng.standard_normal((self.dim, self.dim))
        complex_gauss_matrix = (real + 1j * imag) / np.sqrt(2)
        q, r = np.linalg.qr(complex_gauss_matrix)
        d = np.diagonal(r)
        ph = d / np.abs(d)
        haar_unitary = q @ np.diag(ph)
        state = Statevector(haar_unitary[:, 0])
        return self._check_state(state)

    def random_sv(self):
        state = random_statevector(self.dim)
        return self._check_state(state)
