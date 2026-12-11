import numpy as np
from qiskit import QuantumCircuit,transpile
from src.state_circuit_generator import MHSTreeGeneratorExhaustive
import math

from qiskit.quantum_info import Statevector
import math
from itertools import combinations
import pickle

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


def parse_pkl_to_state_dict(obj, n_qubits=3):
    """
    将从 .pkl 文件中读取的 obj 解析为 state_dict 格式，并进行标准化。
    
    Args:
        obj: 从 .pkl 文件中读取的对象，格式为 List[List[complex]]
             其中每个内层列表代表一个 n_qubits 量子比特态的振幅。
        n_qubits: 量子比特数量，默认为 3。
    
    Returns:
        List[dict]: 包含所有态的 state_dict 列表。
                   每个字典的键为二进制字符串，值为对应的振幅。
    """
    state_dicts = []
    
    for state_amplitudes in obj:
        # 计算归一化系数
        # 使用 np.linalg.norm 计算向量的范数，确保概率和为 1
        norm_factor = np.linalg.norm(state_amplitudes)
        
        # 如果范数为 0，跳过这个态
        if norm_factor == 0:
            continue
            
        # 归一化振幅
        normalized_amplitudes = [amp / norm_factor for amp in state_amplitudes]
        
        state_dict = {}
        for i, amplitude in enumerate(normalized_amplitudes):
            # 跳过零振幅（归一化后可能非常小）
            if abs(amplitude) > 1e-10:
                # 生成对应的二进制字符串，例如 0 -> '000', 1 -> '001', ..., 7 -> '111'
                basis_state = format(i, f'0{n_qubits}b')
                state_dict[basis_state] = amplitude
        state_dicts.append(state_dict)
    
    return state_dicts


def test_all_states_cnot_count(obj, n_qubits=3):
    """
    测试 obj 中所有态的 CNOT 门数量（包含标准化）。
    
    Args:
        obj: 从 .pkl 文件中读取的对象
        n_qubits: 量子比特数量
    
    Returns:
        List[int]: 每个态对应的 CNOT 门数量列表
    """
    state_dicts = parse_pkl_to_state_dict(obj, n_qubits)
    cnot_counts = []
    
    for i, state_dict in enumerate(state_dicts):
        circuit = generate_circuit_from_state(state_dict)
        cnot_count = circuit.count_ops().get('cx', 0)
        cnot_counts.append(cnot_count)
        
        # 打印进度信息
        print(f"态 {i+1}/{len(state_dicts)}: CNOT count = {cnot_count}")
    
    return cnot_counts


if __name__ == "__main__":

    n_qubits = 5
    # 读取 .pkl 文件
    with open("/home/zqq/workspace/benchmark/qsp/r58.pkl", "rb") as f:
        obj = pickle.load(f)
    
    cnot_counts = test_all_states_cnot_count(obj,n_qubits=n_qubits)
    print(cnot_counts)
    print(sum(cnot_counts))
    # # 解析为 state_dict 格式
    # state_dicts = parse_pkl_to_state_dict(obj, n_qubits=3)

    # # 打印第一个态
    # print("第一个态的 state_dict:")
    # print(state_dicts[0])

    # # 打印第一个态的电路信息
    # circuit = generate_circuit_from_state(state_dicts[0])
    # print(f"第一个态的 CNOT 门数量: {circuit.count_ops().get('cx', 0)}")


   
    # # 生成电路
    # circuit = generate_circuit_from_state(target_state)
    # sv = Statevector.from_instruction(circuit)
    # print(sv)
    # # 打印电路信息
    # print("生成的量子电路:")
    # print(circuit)
    # print(f"电路深度: {circuit.depth()}")
    # print(f"CX门数量: {circuit.count_ops().get('cx', 0)}")
    
    # # 保存电路为图片（需要安装matplotlib）
    # try:
    #     circuit.draw(output='mpl', filename='generated_circuit.png')
    #     print("电路图已保存为 generated_circuit.png")
    # except:
    #     print("无法保存电路图，请确保安装了matplotlib")
