import os
from qiskit import qpy, transpile
import numpy as np
from scipy.optimize import minimize
from itertools import product
from qiskit import QuantumCircuit
from qiskit.visualization import circuit_drawer
import matplotlib.pyplot as plt
from qiskit.quantum_info import Statevector
import os
import _pickle as pickle
from qiskit import qasm2
from qiskit.qasm2 import *
from qiskit import qpy


def U2(theta, phi, lam):
    return np.array([
        [np.cos(theta/2), -np.exp(1j*lam)*np.sin(theta/2)],
        [np.exp(1j*phi)*np.sin(theta/2), np.exp(1j*(phi+lam))*np.cos(theta/2)]
    ])


def apply_single_qubit(state, U, qubit, n):
    state = state.reshape([2]*n)
    axes = list(range(n))
    
    state = np.moveaxis(state, qubit, 0)
    state = np.tensordot(U, state, axes=([1],[0]))
    state = np.moveaxis(state, 0, qubit)
    
    return state.reshape(-1)


def apply_cnot(state, control, target, n):
    state = state.reshape([2] * n)
    new_state = np.zeros_like(state)
    
    for idx in np.ndindex(*([2] * n)):
        idx = list(idx)
        
        # 保存原始索引（关键！）
        orig_idx = idx.copy()
        
        # 只有控制位=1，才翻转目标位得到新索引
        if idx[control] == 1:
            idx[target] ^= 1
        
        # 正确赋值：原始位置 → 计算后的位置
        new_state[tuple(idx)] = state[tuple(orig_idx)]
    
    return new_state.reshape(-1)

def enumerate_cnot_sequences(n, k):
    # 1. 生成所有合法的 (控制, 目标) 对
    pairs = [(i,j) for i in range(n) for j in range(n) if i != j]

    sequences = []
    
    # 2. 生成所有长度为 k 的序列，但**过滤掉连续相同的 pair**
    for seq in product(pairs, repeat=k):
        # 检查：是否有任意两个连续元素相等
        valid = True
        for i in range(len(seq)-1):
            if seq[i] == seq[i+1]:
                valid = False
                break
        if valid:
            sequences.append(seq)
    
    return sequences


# def apply_circuit(state, sequence, params, n):
#     """
#     sequence: [(i,j), ...]
#     params: 每层 6 个参数（两个 U2）
#     """
    
#     s = state.copy()
#     for layer_idx, (control, target) in enumerate(sequence):
        
#         p = params[layer_idx]
        
#         Uc = U2(*p[:3])
#         Ut = U2(*p[3:])
        
#         # 应用 U2
#         s = apply_single_qubit(s, Uc, control, n)
#         s = apply_single_qubit(s, Ut, target, n)
        
#         # CNOT
#         s = apply_cnot(s, control, target, n)

#     return s


def apply_circuit(state, sequence, params, n):
    
    params_layers, final_layer = params
    
    s = state.copy()
    
    # 前 k 层
    for layer_idx, (control, target) in enumerate(sequence):
        
        p = params_layers[layer_idx]
        
        Uc = U2(*p[:3])
        Ut = U2(*p[3:])
        
        s = apply_single_qubit(s, Uc, control, n)
        s = apply_single_qubit(s, Ut, target, n)
        
        s = apply_cnot(s, control, target, n)

    # ✅ 新增：最后一层 local U2
    for qubit in range(n):
        U = U2(*final_layer[qubit])
        s = apply_single_qubit(s, U, qubit, n)

    return s


def fidelity(state, target):
    return np.abs(np.vdot(state, target))**2


def search_best_circuit(initial_state, target_state, n, k, tol=1e-8):
    
    sequences = enumerate_cnot_sequences(n, k)
    # sequences = [((0, 1), (0, 2), (0, 1))]
    best_global = {
        "fidelity": -1,
        "sequence": None,
        "params": None
    }
    
    print(f"Total sequences: {len(sequences)}")
    
    for idx, seq in enumerate(sequences):
        
        print(f"[k={k}] trying sequence {idx+1}/{len(sequences)}: {seq}")
        
        fid, params = optimize_with_restarts(
            initial_state,
            target_state,
            seq,
            n,
        )
        
        # 更新最优
        if fid > best_global["fidelity"]:
            best_global = {
                "fidelity": fid,
                "sequence": seq,
                "params": params
            }
            
            print("New best:", fid, seq)
        
        # ✅ 关键：同一 k 内提前停止
        if abs(1 - fid) < tol:
            print(f"[k={k}] Early stop inside k! fid = {fid}")
            break
    
    return best_global


def flatten_params(params):
    return np.concatenate(params)


# def unflatten_params(x, k):
#     return [x[6*i:6*(i+1)] for i in range(k)]

def unflatten_params(x, k, n):
    params_layers = [x[6*i:6*(i+1)] for i in range(k)]
    
    # 最后一层：每个 qubit 3 个参数
    final_layer = x[6*k:].reshape(n, 3)
    
    return params_layers, final_layer


def loss_function(x, initial_state, target_state, sequence, n):
    
    k = len(sequence)
    params = unflatten_params(x, k, n)
    
    final_state = apply_circuit(initial_state, sequence, params, n)
    
    diff = final_state - target_state
    return np.real(np.vdot(diff, diff))  # ||ψ_f - ψ_t||^2


def optimize_params_gradient(initial_state, target_state, sequence, n):
    
    k = len(sequence)
    
    # 初始化
    # x0 = np.random.uniform(-np.pi, np.pi, 6*k)
    x0 = np.random.uniform(-np.pi, np.pi, 6*k + 3*n)
    # x0 = np.zeros_like(x0)

    result = minimize(
        loss_function,
        x0,
        args=(initial_state, target_state, sequence, n),
        method='L-BFGS-B',
        options={'maxiter': 500}
    )
    
    best_x = result.x
    best_loss = result.fun
    
    return 1 - best_loss, unflatten_params(best_x, k, n)


def optimize_with_restarts(initial_state, target_state, sequence, n, restarts=5):
    
    best_fid = -1
    best_params = None
    
    for _ in range(restarts):
        
        fid, params = optimize_params_gradient(
            initial_state, target_state, sequence, n
        )

        if fid > best_fid:
            best_fid = fid
            best_params = params
    
    return best_fid, best_params


def search_with_increasing_k(initial_state, target_state, n, k_max=5, tol=1e-8):
    
    best_global = {
        "fidelity": -1,
        "sequence": None,
        "params": None,
        "k": None
    }
    
    for k in range(1, k_max + 1):
        print(f"\n===== Searching k = {k} =====")
        
        result = search_best_circuit(
            initial_state=initial_state,
            target_state=target_state,
            n=n,
            k=k
        )
        
        fid = result["fidelity"]
        print(f"[k={k}] best fidelity = {fid}")
        
        # 更新全局最优
        if fid > best_global["fidelity"]:
            best_global = {
                "fidelity": fid,
                "sequence": result["sequence"],
                "params": result["params"],
                "k": k
            }
        
        # ✅ 提前终止条件
        if abs(1 - fid) < tol:
            print(f"Early stopping at k = {k}, fidelity = {fid}")
            break
    
    return best_global


def build_circuit_from_best(best_global, n_qubits):
    """
    从 best_global 构建 Qiskit 量子电路
    n_qubits: 量子比特数（默认3比特）
    """
    seq = best_global["sequence"]
    params_layers, final_layer = best_global["params"]
    
    # 创建量子电路
    qc = QuantumCircuit(n_qubits)
    
    # 按顺序遍历每一层 CNOT + U2 结构
    for i, (ctrl, tgt) in enumerate(seq):
        # 获取当前层的 6 个参数
        p = params_layers[i]
        u2_ctrl = p[0:3]  # 前3个: control 比特的 U2 参数
        u2_tgt = p[3:6]   # 后3个: target 比特的 U2 参数
        
        # --------------- 电路顺序：U2 → U2 → CNOT ---------------
        # 1. U2 门作用在 control 比特
        qc.u(u2_ctrl[0], u2_ctrl[1], u2_ctrl[2], ctrl)
        # 2. U2 门作用在 target 比特
        qc.u(u2_tgt[0], u2_tgt[1], u2_tgt[2], tgt)
        # 3. CNOT 门 (control, target)
        qc.cx(ctrl, tgt)
    
    # ✅ 最后一层 全U层
    for q in range(n_qubits):
        p = final_layer[q]
        qc.u(p[0], p[1], p[2], q)
    
    return qc

def dicke_3_1():
    state = np.zeros(8, dtype=complex)
    state[1] = 1
    state[2] = 1
    state[4] = 1
    return state / np.linalg.norm(state)

def bell_state():
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    state[3] = 1
    return state / np.linalg.norm(state)

def dicke(n: int, m: int) -> np.ndarray:
    """
    生成 n 量子比特、m 个激发态的归一化 Dicke 态
    参数：
        n: 量子比特总数 (正整数)
        m: 激发态数量 (0 ≤ m ≤ n)
    返回：
        归一化的 Dicke 态向量 (numpy复数数组)
    """
    # 1. 计算态空间维度：n 量子比特 = 2^n 维
    dim = 2 ** n
    state = np.zeros(dim, dtype=complex)
    
    # 2. 遍历所有二进制态，筛选恰好 m 个 1 的态
    for i in range(dim):
        # 把数字转为 n 位二进制字符串，统计 1 的个数
        binary = bin(i)[2:].zfill(n)  # bin(1)→'0b1'，[2:]去掉前缀，zfill补前导0
        if binary.count('1') == m:
            state[i] = 1.0  # 符合条件的态赋值为1

    return state / np.linalg.norm(state)



# 电路分块
def slice_and_simulate(qc, k_level):
    blocks = []
    states = []

    current_qc = QuantumCircuit(qc.num_qubits)
    qubit_map = {old: new for old, new in zip(qc.qubits, current_qc.qubits)}
    cx_count = 0

    # 初始态 |0...0>
    state = Statevector.from_label('0' * qc.num_qubits)

    for instr, qargs, cargs in qc.data:
        
        # 加入当前 block
        # current_qc.append(instr, qargs, cargs)
        mapped_qargs = [qubit_map[q] for q in qargs]
        current_qc.append(instr, mapped_qargs, cargs)

        # 如果是 CNOT
        if instr.name == 'cx':
            cx_count += 1

            # 达到 k 个 CNOT → 切分 + 演化
            if cx_count % k_level == 0:
                # 保存 block
                blocks.append(current_qc)

                # 演化态
                state = state.evolve(current_qc)
                states.append(state)

                # 新 block
                current_qc = QuantumCircuit(qc.num_qubits)

    # 处理最后一块
    if len(current_qc.data) > 0:
        blocks.append(current_qc)
        state = state.evolve(current_qc)
        states.append(state)

    return blocks, states


def count_cnot(qc):
    return sum(1 for instr, _, _ in qc.data if instr.name == 'cx')

def optimize_blocks(blocks, states, n, k, tol=1e-8):
    """
    blocks: List[QuantumCircuit]
    states: List[Statevector]  (φ1, φ2, ...)
    n: 参数（传给 search_best_circuit）
    k: 参数（传给 search_best_circuit）
    """

    n_qubits = blocks[0].num_qubits
    final_circuit = QuantumCircuit(n_qubits)

    # 初始态 φ0 = |0...0>
    prev_state = Statevector.from_label('0' * n_qubits)
    # prev_state = states[0].__class__.from_label('0' * n_qubits)

    for i, block in enumerate(blocks):
        target_state = states[i]

        # 调用优化器
        best_global = search_with_increasing_k(
            np.array(prev_state),
            np.array(target_state),
            n,
            k,
            tol=tol
        )

        fid = best_global["fidelity"]

        # 判断是否成功
        if abs(fid - 1) < tol:
            print(f"[Block {i}] Optimization SUCCESS, fidelity={fid}")

            # 构造优化电路
            optimized_block = build_circuit_from_best(
                best_global,
                n_qubits
            )

            final_circuit.compose(optimized_block, inplace=True)

        else:
            print(f"[Block {i}] Optimization FAILED, fidelity={fid}")

            # 保留原 block
            final_circuit.compose(block, inplace=True)

        # 更新 prev_state（用于下一个 block）
        prev_state = target_state

    return final_circuit


def count_cx(qc):
    return qc.count_ops().get("cx", 0)


def analyze_qpy_dir(dir_path):
    total_cx_before = 0
    total_cx_after = 0
    circuit_num = 0

    basis = ['cx', 'u', 'rz', 'rx']

    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".qpy"):
            continue

        fpath = os.path.join(dir_path, fname)

        # === 加载 QPY ===
        with open(fpath, "rb") as f:
            circuits = qpy.load(f)

        # 一个 qpy 文件里可能有多个电路（保险起见）
        for qc in circuits:
            circuit_num += 1

            # 原始 CX
            cx_before = count_cx(qc)
            total_cx_before += cx_before

            # transpile
            qc_trans = transpile(
                qc,
                basis_gates=basis,
                optimization_level=3
            )

            # 编译后 CX
            cx_after = count_cx(qc_trans)
            # if cx_after > cx_before:
            #     print(f'befor:{cx_before}\n\n', qc,'\n',qc.count_ops())
            #     print(f'after:{cx_after}\n\n', qc_trans)
            #     return 
            total_cx_after += cx_after

    return circuit_num, total_cx_before, total_cx_after





def analyze_qpy_dir_with_block_optimization(dir_path, save_dir, k_max=4,tol=1e-8):
    total_cx_before = 0
    total_cx_after = 0
    circuit_num = 0

    for idx,fname in enumerate(sorted(os.listdir(dir_path))):
        if not fname.endswith(".qpy"):
            continue

        fpath = os.path.join(dir_path, fname)

        # === 加载 QPY ===
        with open(fpath, "rb") as f:
            circuits = qpy.load(f)

        for qc in circuits:
            circuit_num += 1

            # =========================
            # 原始 CX 数量
            # =========================
            cx_before = count_cx(qc)
            total_cx_before += cx_before

            # =========================
            # 分块 + 中间态
            # =========================
            blocks, states = slice_and_simulate(qc, k_max+1)

            # =========================
            # 分块优化
            # =========================
            n = qc.num_qubits

            try:
                optimized_qc = optimize_blocks(
                    blocks,
                    states,
                    n=n,
                    k=k_max,
                    tol=tol
                )
            except Exception as e:
                print(f"[WARNING] 优化失败，使用原电路: {fname}, error={e}")
                optimized_qc = qc


            dump(optimized_qc,f'{save_dir}/{idx}.qasm')
            # # =========================
            # # 优化后 CX 数量
            # # =========================
            cx_after = count_cx(optimized_qc)
            total_cx_after += cx_after

            # （可选）调试输出
            # print(f"{fname} | before: {cx_before}, after: {cx_after}")

    return circuit_num, total_cx_before, total_cx_after

sub_file = f'r58'
dir_path = f"/home/zqq/workspace/q-xyz/example/aaa/result/qc_{sub_file}"
save_dir = f'/home/zqq/workspace/qsp_k=3_result/{sub_file}'
x,y,z = analyze_qpy_dir_with_block_optimization(dir_path,save_dir,k_max=3)
print(f'电路总数:{x},之前算法CX数量:{y},优化后数量:{z}')
# sub_file = f'r34'
# dir_path = f"/home/zqq/workspace/q-xyz/example/aaa/result/qc_{sub_file}"

# num, cx_before, cx_after = analyze_qpy_dir(dir_path)

# print(f"电路总数: {num}")
# print(f"编译前 CX 总数: {cx_before}")
# print(f"编译后 CX 总数: {cx_after}")


# if __name__ == "__main__":
    
#     n = 3
#     k_max = 4
#     initial = np.zeros(2**n)
#     initial[0] = 1  # |000>

#     save_dir = "/home/zqq/workspace/qsp_ai_result/r34"
#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)

#     total_cnot = 0
#     not_success = []
#     with open(f"/home/zqq/workspace/benchmark/qsp/{save_dir}.pkl", "rb") as f:
#         data = pickle.load(f)
#         for idx,state in enumerate(data):
#             state = np.array(state)
#             state = state/np.linalg.norm(state)
#             print(state)
            
#             qc = ...
#             blocks, states = slice_and_simulate(qc, k)


#             best = search_with_increasing_k(initial_state=initial,target_state=state,n=n,k_max=k_max,)# 你可以试 k=2,3,4 慢慢加
#             if not abs(1-best['fidelity'])<1e-6: not_success.append(idx)
#             final_state = apply_circuit(initial, best["sequence"], best["params"], n)
#             print('final_state:',final_state)
#             print(best)
#             # 构建电路
#             qc = build_circuit_from_best(best, n)

#             # 写成文件
#             dump(qc,f'{save_dir}/{idx}.qasm')


#             psi0 = Statevector.from_label('0'*n)
#             phi1 = psi0.evolve(qc)
#             phi1 = phi1.reverse_qargs() # 改成q0q1a2顺序
#             print("phi1 = ",phi1)
#             # 打印电路
#             print("量子电路结构：")
#             print(qc.draw(output="text", fold=-1))  # fold=-1 不换行

#             cx_count = qc.count_ops().get('cx', 0)
#             print(f'CNOT 门数: {cx_count}')
#             total_cnot += cx_count

#         print(f'pkl总CNOT 门数: {total_cnot}')
#         print(f'失败次数:{len(not_success)}')
#         print(f'失败下标:{not_success}')