import numpy as np
from qiskit import QuantumCircuit,transpile,qpy
from src.state_circuit_generator import MHSTreeGeneratorExhaustive
import math
from qiskit.visualization import circuit_drawer
from qiskit.circuit.library import MCXGate
from qiskit.quantum_info import Statevector
import math
from itertools import combinations
from qiskit.qasm2 import dumps, dump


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
    basis = ['cx', 'u', 'rz', 'rx'] 
    circuit = transpile(
        circuit,
        basis_gates=basis,
        optimization_level=3
    )
    return circuit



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
    # test_dicke_states_cnot_count()
    # 示例：创建一个简单的3量子比特态
    # print(generate_dicke_state(6,3))

    # target_state = {
    #     '100': 1/math.sqrt(3),
    #     '010': 1/math.sqrt(3),
    #     '001': 1/math.sqrt(3),
    # }
    target_state = generate_dicke_state(6,3)
    # 生成电路
    circuit = generate_circuit_from_state(target_state)
    sv = Statevector.from_instruction(circuit)
    print(sv)
    # 打印电路信息
    print("生成的量子电路:")
    print(circuit)
    print(f"电路深度: {circuit.depth()}")
    print(f"CX门数量: {circuit.count_ops().get('cx', 0)}")
    
    # circuit.measure_all()
    # # 导出为 QASM 2 字符串
    # qasm2_str = dumps(circuit)
    # print(qasm2_str)

    # # 直接写入文件
    # with open("walk_d31.qasm", "w") as f:
    #     f.write(qasm2_str)

    # with open("circuit.qpy", "wb") as f:
    #     qpy.dump(circuit, f)
    # 保存电路为图片（需要安装matplotlib）
    # try:
    #     circuit.draw(output='mpl', filename='generated_circuit.png')
    #     print("电路图已保存为 generated_circuit.png")
    # except:
    #     print("无法保存电路图，请确保安装了matplotlib")
    # latex_code = circuit_drawer(circuit, output='latex_source', style={'name': 'iqp'})
    # print(circuit)
    # print(latex_code)