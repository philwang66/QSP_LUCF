import pickle
import numpy as np
import sys
sys.path.append('/home/zqq/workspace/q-xyz')
from xyz  import prepare_state,quantize_state, simulate_circuit, to_qiskit, my_bfs


with open("r34.pkl", "rb") as f:
    loaded_dataset = pickle.load(f)
    for data  in  loaded_dataset:
        print(data)
        norm = np.linalg.norm(data)
        state_vector = np.array(data)/norm
        state = quantize_state(np.array(data))
        circuit = prepare_state(state, verbose_level=0)
        qc = to_qiskit(circuit)
        print(qc)
        n_cnot = circuit.get_cnot_cost()
        l_cnot = circuit.get_level()
        print(f'n_cnot:{n_cnot},l_cnot:{l_cnot}')
        state_vector_act = simulate_circuit(circuit)
        dist = np.linalg.norm(abs(state_vector_act) - abs(state_vector))
        print("target state: ", state_vector)
        print("actual state: ", state_vector_act)
        print("target state: ", quantize_state(state_vector))
        print("actual state: ", quantize_state(state_vector_act))
        # assert dist < 1e-6