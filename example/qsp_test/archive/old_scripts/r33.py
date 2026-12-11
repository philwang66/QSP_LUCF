import pickle
import numpy as np
import sys
import os
sys.path.append('/home/zqq/workspace/q-xyz')
from xyz  import prepare_state,quantize_state,to_qiskit
from qiskit import qpy

sub_file ='r33'

result_dir  = f"/home/zqq/workspace/q-xyz/example/aaa/result/qc_{sub_file}"
os.makedirs(result_dir , exist_ok=True)



file_name = f'/home/zqq/workspace/benchmark/qsp/{sub_file}.pkl'
with open(f"{file_name}", "rb") as f:
    loaded_dataset = pickle.load(f)

for i, data in enumerate(loaded_dataset):
    state = quantize_state(np.array(data))
    print(state)

    circuit = prepare_state(state, verbose_level=0)
    qc = to_qiskit(circuit)
    print(qc)
    # 每个 circuit 单独存一个文件
    circuit_path = os.path.join(result_dir, f"circuit_{i}.qpy")
    with open(circuit_path, "wb") as cf:
        qpy.dump(qc, cf)
    print(f"saved: {circuit_path}")
    break
# with open(f"{file_name}.pkl", "rb") as f:
#     with open(f'{file_name}',mode='w') as w:
#         loaded_dataset = pickle.load(f)
#         for i,data in enumerate(loaded_dataset):
#             state = quantize_state(np.array(data))
#             print(state)
#             circuit = prepare_state(state, verbose_level=0)
#             n_cnot = circuit.get_cnot_cost()
#             l_cnot = circuit.get_level()
#             print(f'n_cnot:{n_cnot},l_cnot:{l_cnot}')
#             w.write(f'{n_cnot} {l_cnot}\n')