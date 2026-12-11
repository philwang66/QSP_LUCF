import pickle
import numpy as np
import sys
sys.path.append('/home/zqq/workspace/q-xyz')
sys.path.append('/home/zqq/workspace/benchmark/qsp')
from xyz  import prepare_state,quantize_state
import argparse
parser = argparse.ArgumentParser(description='Synthesize state.')
parser.add_argument('--f', type=str, default='r33', help='File name')
args = parser.parse_args()

file_name = args.f
with open(f"/home/zqq/workspace/benchmark/qsp/{file_name}.pkl", "rb") as f:
    with open(f'/home/zqq/workspace/q-xyz/example/aaa/result/{file_name}',mode='w') as w:
        loaded_dataset = pickle.load(f)
        for i,data in enumerate(loaded_dataset):
            state = quantize_state(np.array(data))
            print(state)
            circuit = prepare_state(state, verbose_level=0)
            n_cnot = circuit.get_cnot_cost()
            l_cnot = circuit.get_level()
            print(f'n_cnot:{n_cnot},l_cnot:{l_cnot}')
            w.write(f'{n_cnot} {l_cnot}\n')
            w.flush()