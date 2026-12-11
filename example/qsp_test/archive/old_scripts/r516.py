import pickle
import numpy as np
import sys
sys.path.append('/home/zqq/workspace/q-xyz')
from xyz  import prepare_state,quantize_state

file_name = 'r516'
with open(f"{file_name}.pkl", "rb") as f:
    with open(f'{file_name}',mode='w') as w:
        loaded_dataset = pickle.load(f)
        for i,data in enumerate(loaded_dataset):
            state = quantize_state(np.array(data))
            print(state)
            circuit = prepare_state(state, verbose_level=0)
            n_cnot = circuit.get_cnot_cost()
            l_cnot = circuit.get_level()
            print(f'n_cnot:{n_cnot},l_cnot:{l_cnot}')
            w.write(f'{n_cnot} {l_cnot}\n')