import numpy as np
from qiskit import QuantumCircuit,transpile
from src.state_circuit_generator import MHSTreeGeneratorExhaustive
import math
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import math
from itertools import combinations
import numpy as np
from qiskit import qasm2
from qiskit import transpile
import argparse
import sys
sys.path.append('/home/zqq/workspace/q-xyz')
from xyz import (
    D_state,
    quantize_state,
    prepare_state,
    stopwatch,
    simulate_circuit,
    to_qiskit,
    my_exact_cnot_synthesis,
    quantize_state,
    QCircuit,
    support_reduction,

)

def generate_dicke_state(n: int, m: int) -> dict[str, complex]:
    """
    生成 n 量子比特的 Dicke 态，其中 m 个比特为 1。
    
    Args:
        n: 量子比特数量
        m: 为 1 的比特数量
    
    Returns:
        dict: 量子态字典，键为二进制字符串，值为振幅
    
    Example:
        generate_dicke_state(3, 1) 返回:
        {'001': 0.5773502691896258, '010': 0.5773502691896258, '100': 0.5773502691896258}
    """
    # 计算总的基态数量
    total_states = math.comb(n, m)
    
    # 计算归一化系数
    norm_factor = 1.0 / math.sqrt(total_states)
    
    # 生成所有包含 m 个 1 的二进制字符串
    state_dict = {}
    for indices in combinations(range(n), m):
        # 创建一个长度为 n 的列表，初始化为 '0'
        bits = ['0'] * n
        # 将指定索引位置设为 '1'
        for idx in indices:
            bits[idx] = '1'
        # 将列表转换为字符串并添加到字典中
        state_str = ''.join(bits)
        state_dict[state_str] = norm_factor
    
    return state_dict



def generate_circuit_from_state(target_state: dict[str, complex]) -> QuantumCircuit:
    """
    根据输入的量子态生成对应的量子电路。
    
    Args:
        target_state: 目标量子态，格式为 {'000': amplitude1, '001': amplitude2, ...}
    
    Returns:
        QuantumCircuit: 生成的量子电路
    """
    # 创建状态生成器
    circuit_generator = MHSTreeGeneratorExhaustive(change_basis=True, multiedge=True)
    
    # 生成电路
    circuit = circuit_generator.generate_circuit(target_state)
    basis = ['cx', 'u']
    circuit = transpile(
        circuit,
        basis_gates=basis,
        optimization_level=0
    )
    return circuit


def split_circuit_by_cnot(qc, max_cnot):
    """
    按 CNOT 出现次数切分电路（只在 cx 时计数）
    
    Returns
    -------
    qc_prefix : QuantumCircuit
        从起始到第 max_cnot 个 CNOT（包含）
    qc_suffix : QuantumCircuit
        剩余部分
    """
    qc_prefix = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    qc_suffix = QuantumCircuit(qc.num_qubits, qc.num_clbits)

    cnot_count = 0
    split_done = False

    for instr, qargs, cargs in qc.data:
        if not split_done:
            qc_prefix.append(instr, qargs, cargs)
            if instr.name == "cx":
                cnot_count += 1
                if cnot_count == max_cnot:
                    split_done = True
        else:
            qc_suffix.append(instr, qargs, cargs)

    return qc_prefix, qc_suffix

def test_dicke_states_cnot_count():
    """
    测试所有指定范围内的 Dicke 态的 CNOT 门数量。
    
    Returns:
        dict: 结果字典，格式为 {(n, m): cnot_count}
    """
    results = {}
    
    # 遍历 n 从 3 到 6
    for n in range(3, 7):
        # 遍历 m 从 1 到 floor(n/2)
        max_m = math.floor(n / 2)
        for m in range(1, max_m + 1):
            # 生成 Dicke 态
            target_state = generate_dicke_state(n, m)
            print(target_state)
            # 生成电路
            circuit = generate_circuit_from_state(target_state)
            # 打印电路信息
            print("生成的量子电路:")
            print(circuit)
            # 计算 CNOT 门数量
            cnot_count = circuit.count_ops().get('cx', 0)

            # print(f"电路深度: {circuit.depth()}")
            # print(f"CX门数量: {circuit.count_ops().get('cx', 0)}")

            
            # 保存结果
            results[(n, m)] = cnot_count
            
            # 打印进度信息
            print(f"n={n}, m={m}: CNOT count = {cnot_count}")
    
    return results
if __name__ == "__main__":
    num_qubits = 6
    target_state = generate_dicke_state(num_qubits,3)
    # 生成电路
    circuit = generate_circuit_from_state(target_state)
    # qc_mid,qc_back = split_circuit_by_cnot(circuit, max_cnot=5)
    qc_prefix, qc_suffix = split_circuit_by_cnot(circuit, max_cnot=5)
    print(f'init_part_circuit:\n{qc_prefix}')
    psi_mid = Statevector.from_instruction(qc_prefix)
    # print(qc_mid)
    # print('psi_mid',psi_mid)
    # print(np.array(psi_mid).reshape(psi_mid.dims()))
    print(f'mid_state:{quantize_state(np.array(psi_mid))}')

    # n = 3
    # psi_nd = psi_mid.data.reshape([2]*n)
    # psi_nd = np.transpose(psi_nd, axes=[2,1,0])  # 翻转 qubit 顺序
    # psi_correct = psi_nd.reshape(-1)

    # print(quantize_state(psi_correct))

    circuit = QCircuit(num_qubits, map_gates=True)
    gates = my_exact_cnot_synthesis(circuit,quantize_state(np.array(psi_mid)))
    circuit.add_gates(gates)
    print(circuit)

    state_vector_act = simulate_circuit(circuit)
    print("actual state: ", quantize_state(state_vector_act))
    new_qc = to_qiskit(circuit)
    print(f'new_part_circuit:\n{new_qc}')


    total_circuit = new_qc.compose(qc_suffix)
    basis = ['cx', 'u', 'rz', 'rx']
    total_circuit = transpile(
        total_circuit,
        basis_gates=basis,
        optimization_level=3
    )
    print(f'total_circuit:\n{total_circuit}')



    sv = Statevector.from_instruction(total_circuit)
    print(f'final_state:{quantize_state(sv)}')
    # 打印电路信息
    print("生成的量子电路:")
    print(total_circuit)
    print(f"电路深度: {total_circuit.depth()}")
    print(f"CX门数量: {total_circuit.count_ops().get('cx', 0)}")
    
    # # 保存电路为图片（需要安装matplotlib）
    # try:
    #     circuit.draw(output='mpl', filename='generated_circuit.png')
    #     print("电路图已保存为 generated_circuit.png")
    # except:
    #     print("无法保存电路图，请确保安装了matplotlib")
