import argparse
import sys
from pathlib import Path

import numpy as np
from qiskit import qasm2, transpile
from qiskit.visualization import circuit_drawer

PROJECT_ROOT = Path(__file__).resolve().parents[2]     # .../SCMPA/q-xyz
sys.path.append(str(PROJECT_ROOT))

from xyz import (
    D_state,
    quantize_state,
    prepare_state,
    stopwatch,
    simulate_circuit,
    to_qiskit,
    Statevector,
)

parser = argparse.ArgumentParser(description='Synthesize Dicke state.')
parser.add_argument('--num_qubits', type=int, default=3, help='Number of qubits')
parser.add_argument('--k', type=int, default=1, help='Number of excitations')
args = parser.parse_args()

if __name__ == "__main__":

    # synthesize the state
    state_vector = D_state(args.num_qubits, args.k)

    with stopwatch("synthesis", verbose=True) as timer:
        circuit = prepare_state(state_vector, verbose_level=0)
    n_cnot = circuit.get_cnot_cost()
    l_cnot = circuit.get_level()
    print(f"cnot cost: {n_cnot}, level: {l_cnot}")

    # now we measure the distance between the target state and the actual state
    state_vector_act = simulate_circuit(circuit)
    dist = np.linalg.norm(abs(state_vector_act) - abs(state_vector))
    print("target state: ", quantize_state(state_vector))
    print("actual state: ", quantize_state(state_vector_act))
    # write the circuit to a file
    qc = to_qiskit(circuit)
    print(f'之前的电路:\n{qc}')

    basis = ['cx', 'u', 'rz', 'rx']
    qc = transpile(
        qc,
        basis_gates=basis,
        optimization_level=3
    )
    print(f'编译后电路:\n{qc}')

    state_vector = Statevector(qc).data
    print(quantize_state(state_vector))

    print(f"电路深度: {qc.depth()}")
    print(f"CX门数量: {qc.count_ops().get('cx', 0)}")
    assert dist < 1e-6
