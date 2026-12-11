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
from multiprocessing import Pool, cpu_count
from concurrent.futures import ProcessPoolExecutor
import torch

'''工具函数'''
def combine_blocks(blocks, n):
    qc = QuantumCircuit(n)
    for b in blocks:
        qc.compose(b, inplace=True)
    return qc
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
def build_circuit_from_result(result, n):

    qc = QuantumCircuit(n)

    sequence = result["sequence"]
    params_layers, final_layer = result["params"]

    for layer_idx, (control, target) in enumerate(sequence):

        p = params_layers[layer_idx]

        # 👉 转 float（关键修复）
        qc.u(float(p[0]), float(p[1]), float(p[2]), control)
        qc.u(float(p[3]), float(p[4]), float(p[5]), target)

        qc.cx(control, target)

    # 最后一层
    for qubit in range(n):
        p = final_layer[qubit]

        qc.u(float(p[0]), float(p[1]), float(p[2]), qubit)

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

def count_cnot(qc):
    return sum(1 for instr, _, _ in qc.data if instr.name == 'cx')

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

'''torch函数'''
def U2_torch(theta, phi, lam):
    """
    theta, phi, lam: torch.Tensor (标量 or batch)
    返回: shape (..., 2, 2) 的复数矩阵
    """

    cos = torch.cos(theta / 2)
    sin = torch.sin(theta / 2)

    e_lam = torch.exp(1j * lam)
    e_phi = torch.exp(1j * phi)
    e_phi_lam = torch.exp(1j * (phi + lam))

    row1 = torch.stack([cos, -e_lam * sin], dim=-1)
    row2 = torch.stack([e_phi * sin, e_phi_lam * cos], dim=-1)

    return torch.stack([row1, row2], dim=-2)

# def apply_single_qubit_torch(state, U, qubit, n):
#     """
#     state: (B, 2^n)
#     U:     (B, 2, 2)
#     """

#     B = state.shape[0]

#     # reshape → (B, 2,2,...,2)
#     state = state.view(B, *([2] * n))

#     # 把目标 qubit 移到最后
#     perm = list(range(n))
#     perm[qubit], perm[-1] = perm[-1], perm[qubit]

#     state = state.permute(0, *(p + 1 for p in perm))

#     # 👉 shape: (B, ..., 2)

#     # matmul
#     state = torch.matmul(state, U.transpose(-1, -2))

#     # 还原顺序
#     inv_perm = [0] * n
#     for i, p in enumerate(perm):
#         inv_perm[p] = i

#     state = state.permute(0, *(p + 1 for p in inv_perm))

#     # reshape 回去
#     state = state.reshape(B, -1)

#     return state
def apply_single_qubit_torch(state, U, qubit, n):
    """
    state: (B, 2^n)
    U:     (B, 2, 2)
    qubit: int (LSB, q0 是最低位)
    """

    B, dim = state.shape
    device = state.device

    idx = torch.arange(dim, device=device)

    # 找到 bit=0 的 index（只处理一半，避免重复）
    mask0 = ((idx >> qubit) & 1) == 0
    idx0 = idx[mask0]              # (...0...)
    idx1 = idx0 ^ (1 << qubit)     # 对应 (...1...)

    # 取振幅
    a0 = state[:, idx0]  # (B, K)
    a1 = state[:, idx1]  # (B, K)

    # U 分量
    U00 = U[:, 0, 0].unsqueeze(1)
    U01 = U[:, 0, 1].unsqueeze(1)
    U10 = U[:, 1, 0].unsqueeze(1)
    U11 = U[:, 1, 1].unsqueeze(1)

    # 计算新振幅
    new0 = U00 * a0 + U01 * a1
    new1 = U10 * a0 + U11 * a1

    # 写回
    # new_state = state.clone()
    new_state = torch.empty_like(state)
    new_state[:, idx0] = new0
    new_state[:, idx1] = new1

    return new_state
# ===== 全局缓存 =====
_cnot_index_cache = {}

def _get_cnot_index(n, control, target, device):
    """
    返回 CNOT 对应的 index 映射（缓存）
    """
    key = (n, control, target, device)

    if key not in _cnot_index_cache:
        dim = 2 ** n

        idx = torch.arange(dim, device=device)

        control_mask = ((idx >> control) & 1).bool()
        flipped_idx = idx ^ (1 << target)

        final_idx = torch.where(control_mask, flipped_idx, idx)

        _cnot_index_cache[key] = final_idx

    return _cnot_index_cache[key]


def apply_cnot_torch(state, control, target, n):
    """
    state: (B, 2^n)
    control: int
    target: int
    qubit ordering: LSB (q0 is least significant bit)
    """

    # ===== 基本检查 =====
    assert state.dim() == 2, "state must be (B, 2^n)"
    assert control != target, "control and target must be different"

    device = state.device

    # ===== 取缓存 index =====
    final_idx = _get_cnot_index(n, control, target, device)

    # ===== 应用置换 =====
    new_state = state[:, final_idx]

    return new_state
# def apply_cnot_torch(state, control, target, n):
#     """
#     state: (B, 2^n)
#     control: int
#     target: int
#     qubit ordering: LSB (q0 is least significant bit)
#     """

#     # ===== 基本检查 =====
#     assert state.dim() == 2, "state must be (B, 2^n)"
#     assert control != target, "control and target must be different"

#     B, dim = state.shape
#     device = state.device

#     # ===== 构造 basis index =====
#     idx = torch.arange(dim, device=device)

#     # ===== control = 1 的位置 =====
#     control_mask = ((idx >> control) & 1).bool()

#     # ===== 翻转 target 位 =====
#     flipped_idx = idx ^ (1 << target)

#     # ===== 构造最终映射 =====
#     final_idx = torch.where(control_mask, flipped_idx, idx)

#     # ===== 应用置换 =====
#     new_state = state[:, final_idx]

#     return new_state

def apply_circuit_torch(state, sequence, params, n):
    """
    state: (B, 2^n)
    params:
        params_layers: (B, k, 6)
        final_layer:   (B, n, 3)
    sequence: list of (control, target)
    """

    # ===== unpack =====
    params_layers, final_layer = params

    B, dim = state.shape
    k = len(sequence)

    # ===== 基本检查（强烈建议保留）=====
    assert params_layers.shape == (B, k, 6)
    assert final_layer.shape == (B, n, 3)

    s = state.clone()

    # ========= 前 k 层 =========
    for layer_idx, (control, target) in enumerate(sequence):

        # (B, 6)
        p = params_layers[:, layer_idx, :]

        # 拆参数
        theta_c, phi_c, lam_c = p[:, 0], p[:, 1], p[:, 2]
        theta_t, phi_t, lam_t = p[:, 3], p[:, 4], p[:, 5]

        # 构造门 (B,2,2)
        Uc = U2_torch(theta_c, phi_c, lam_c)
        Ut = U2_torch(theta_t, phi_t, lam_t)

        # 作用门
        s = apply_single_qubit_torch(s, Uc, control, n)
        s = apply_single_qubit_torch(s, Ut, target, n)

        s = apply_cnot_torch(s, control, target, n)

    # ========= 最后一层 =========
    for qubit in range(n):

        # (B, 3)
        p = final_layer[:, qubit, :]

        U = U2_torch(p[:, 0], p[:, 1], p[:, 2])

        s = apply_single_qubit_torch(s, U, qubit, n)

    return s


def fidelity_loss_torch(state, target_state):
    """
    maximize fidelity → minimize (1 - fidelity)
    """

    inner = torch.sum(torch.conj(state) * target_state, dim=-1)
    fidelity = torch.abs(inner) ** 2

    return 1 - fidelity

def search_best_circuit_torch(
    initial_state,
    target_state,
    n,
    k,
    batch_size=32,
    steps=200,
    lr=0.05,
    device="cuda",
    tol=1e-8
):
    sequences = enumerate_cnot_sequences(n, k)

    print(f"Total sequences: {len(sequences)}")

    best_global = {
        "fidelity": -1,
        "sequence": None,
        "params": None
    }

    # ===== 转 tensor =====
    initial_state = torch.tensor(initial_state, dtype=torch.complex64, device=device)
    target_state = torch.tensor(target_state, dtype=torch.complex64, device=device)

    # 👉 固定 batch 输入
    initial_batch = initial_state.unsqueeze(0).expand(batch_size, -1)

    for idx, seq in enumerate(sequences):

        print(f"[k={k}] sequence {idx+1}/{len(sequences)}: {seq}")

        # ========= 初始化 =========
        param_dim = 6*k + 3*n

        params = torch.randn(
            batch_size,
            param_dim,
            device=device,
            requires_grad=True
        )

        optimizer = torch.optim.Adam([params], lr=lr)

        # 👉 记录该 sequence 的最优
        best_local_fid = -1
        best_local_params = None

        # ========= 优化 =========
        for step in range(steps):

            optimizer.zero_grad()

            params_layers = params[:, :6*k].view(batch_size, k, 6)
            final_layer = params[:, 6*k:].view(batch_size, n, 3)

            # ===== forward =====
            final_state = apply_circuit_torch(
                initial_batch,
                seq,
                (params_layers, final_layer),
                n
            )

            # ===== loss per batch =====
            loss = fidelity_loss_torch(final_state, target_state)  # (B,)
            fid = 1 - loss

            # ===== 当前 batch 最优 =====
            max_fid, max_idx = torch.max(fid, dim=0)

            # ===== 更新 local 最优 =====
            if max_fid.item() > best_local_fid:
                best_local_fid = max_fid.item()
                best_local_params = (
                    params_layers[max_idx].detach().clone(),
                    final_layer[max_idx].detach().clone()
                )

            # ===== 更新 global 最优 =====
            if best_local_fid > best_global["fidelity"]:
                best_global = {
                    "fidelity": best_local_fid,
                    "sequence": seq,
                    "params": (
                        best_local_params[0].cpu(),
                        best_local_params[1].cpu()
                    )
                }

                print("New best:", best_local_fid, seq)

            # ===== early stop（关键！）=====
            if best_local_fid > 1 - tol:
                print(f"[k={k}] Early stop at step {step}, fid={best_local_fid}")
                break

            # ===== backward（关键修改）=====
            loss.sum().backward()

            optimizer.step()

        # ===== sequence 级 early stop =====
        if best_global["fidelity"] > 1 - tol:
            print(f"[k={k}] Sequence-level early stop")
            break

    return best_global

def search_with_increasing_k_torch(
    initial_state,
    target_state,
    n,
    k_max=5,
    tol=1e-8,
    device="cuda"
):
    """
    自动搜索最小 k，使得可以达到高保真度

    返回:
        {
            "fidelity": ...,
            "sequence": ...,
            "params": ...,
            "k": ...
        }
    """

    best_overall = {
        "fidelity": -1,
        "sequence": None,
        "params": None,
        "k": None
    }

    for k in range(1, k_max + 1):

        print(f"\n===== Searching k = {k} =====")

        # ===== 可以做一点策略调整 =====
        # 小 k 更努力，大 k 降低成本
        if k <= 2:
            batch_size = 64
            steps = 300
        elif k == 3:
            batch_size = 64
            steps = 200
        else:
            batch_size = 32
            steps = 100

        result = search_best_circuit_torch(
            initial_state=initial_state,
            target_state=target_state,
            n=n,
            k=k,
            batch_size=batch_size,
            steps=steps,
            lr=0.05,
            device=device,
            tol=tol
        )

        # ===== 更新全局最优 =====
        if result["fidelity"] > best_overall["fidelity"]:
            best_overall = {
                "fidelity": result["fidelity"],
                "sequence": result["sequence"],
                "params": result["params"],
                "k": k
            }

        print(f"[k={k}] best fidelity = {result['fidelity']}")

        # ===== 提前停止（关键）=====
        if result["fidelity"] > 1 - tol:
            print(f"\n🎉 Found solution at k = {k}")
            break

    return best_overall

def optimize_circuit_by_blocks(qc, k_level, n, tol=1e-6):

    blocks, states = slice_and_simulate(qc, k_level)

    new_blocks = []

    # 初始态
    psi_prev = Statevector.from_label('0' * n)

    for i, block in enumerate(blocks):

        psi_target = states[i]

        print(f"\nOptimizing block {i}")

        # ===== 原 block 的 CNOT 数 =====
        original_k = count_cnot(block)

        # ===== 尝试优化 =====
        result = search_with_increasing_k_torch(
            initial_state=psi_prev.data,
            target_state=psi_target.data,
            n=n,
            k_max=original_k - 1,
            tol=tol
        )

        # ===== 判断是否替换 =====
        if result["fidelity"] > 1 - tol:
            print("✔ Found better block with k =", result["k"])
            new_block = build_circuit_from_result(result, n)
            new_blocks.append(new_block)

        else:
            print("✘ Keep original block")
            new_blocks.append(block)

        # 更新 psi_prev
        psi_prev = psi_target

    return new_blocks

def optimize_single_block(args):
    i, psi_in, psi_out, n, k_max, tol = args

    print(f"Optimizing block {i}")

    result = search_with_increasing_k_torch(
        initial_state=psi_in,
        target_state=psi_out,
        n=n,
        k_max=k_max,
        tol=tol
    )

    return i, result

def optimize_circuit_by_blocks_parallel(qc, k_level, n, tol=1e-6):

    blocks, states = slice_and_simulate(qc, k_level)

    # ===== 构造任务 =====
    tasks = []

    psi_prev = Statevector.from_label('0' * n)

    for i, block in enumerate(blocks):

        psi_in = psi_prev.data
        psi_out = states[i].data

        original_k = count_cnot(block)

        tasks.append((
            i,
            psi_in,
            psi_out,
            n,
            original_k - 1,
            tol
        ))

        psi_prev = states[i]

    # ===== 并行执行 =====
    results = [None] * len(blocks)

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(optimize_single_block, t) for t in tasks]

        for f in futures:
            i, result = f.result()
            results[i] = result

    # ===== 构建新电路 =====
    new_blocks = []

    for i, block in enumerate(blocks):

        result = results[i]
        original_k = count_cnot(block)

        if result["fidelity"] > 1 - tol and result["k"] < original_k:
            print(f"✔ Replace block {i}")
            new_blocks.append(build_circuit_from_result(result, n))
        else:
            print(f"✘ Keep block {i}")
            new_blocks.append(block)

    return new_blocks

def analyze_qpy_dir_with_block_optimization(
    dir_path,
    save_dir,
    k_max=3,
    k_level=2,   # 👉 新增：控制切片粒度
    tol=1e-8
):
    total_cx_before = 0
    total_cx_after = 0
    circuit_num = 0

    os.makedirs(save_dir, exist_ok=True)

    for idx, fname in enumerate(sorted(os.listdir(dir_path))):

        if not fname.endswith(".qpy"):
            continue

        fpath = os.path.join(dir_path, fname)

        # ===== 加载 QPY =====
        with open(fpath, "rb") as f:
            circuits = qpy.load(f)

        for qc_id, qc in enumerate(circuits):

            circuit_num += 1

            print(f"\n=== Processing {fname} | circuit {qc_id} ===")

            # =========================
            # 原始 CX 数量
            # =========================
            cx_before = count_cnot(qc)
            total_cx_before += cx_before

            # =========================
            # 分块
            # =========================
            blocks, states = slice_and_simulate(qc, k_level)

            n = qc.num_qubits

            try:
                # =========================
                # 并行 block 优化
                # =========================
                new_blocks = optimize_circuit_by_blocks_parallel(
                    qc,
                    k_level=k_level,
                    n=n,
                    tol=tol
                )

                # =========================
                # 拼接新电路
                # =========================
                optimized_qc = combine_blocks(new_blocks, n)

            except Exception as e:
                print(f"[WARNING] 优化失败，使用原电路: {fname}, error={e}")
                optimized_qc = qc

            # =========================
            # 保存
            # =========================
            save_path = os.path.join(save_dir, f"{idx}_{qc_id}.qasm")
            dump(optimized_qc, save_path)

            # =========================
            # 优化后 CX 数量
            # =========================
            cx_after = count_cnot(optimized_qc)
            total_cx_after += cx_after

            print(f"CX: {cx_before} → {cx_after}")

    return circuit_num, total_cx_before, total_cx_after





sub_file = f'r58'
dir_path = f"/home/zqq/workspace/q-xyz/example/aaa/result/qc_{sub_file}"
save_dir = f'/home/zqq/workspace/qsp_k=2_result/{sub_file}'
x,y,z = analyze_qpy_dir_with_block_optimization(dir_path,save_dir,k_max=2)
print(f'电路总数:{x},之前算法CX数量:{y},优化后数量:{z}')












# def optimize_circuit_with_torch(qc, k_max=3, tol=1e-6, device="cuda"):

#     n = qc.num_qubits

#     # 分块
#     blocks, states = slice_and_simulate(qc, k_max + 1)

#     final_qc = QuantumCircuit(n)

#     for i, block in enumerate(blocks):

#         print(f"\n=== Optimizing block {i} ===")

#         # initial / target
#         if i == 0:
#             initial_state = np.array(Statevector.from_label('0'*n))
#         else:
#             initial_state = np.array(states[i-1])

#         target_state = np.array(states[i])

#         # 搜索最优结构
#         best = search_best_circuit_torch(
#             initial_state,
#             target_state,
#             n=n,
#             k=k_max,
#             batch_size=32,
#             steps=200,
#             device=device
#         )

#         fid = best["fidelity"]

#         print(f"[Block {i}] fidelity = {fid}")

#         if abs(1 - fid) < tol:
#             optimized_block = build_circuit_from_best(best, n)
#             final_qc.compose(optimized_block, inplace=True)
#         else:
#             final_qc.compose(block, inplace=True)

#     return final_qc


# def optimize_single_block(args):
#     i, blocks, states, n, k, tol = args

#     n_qubits = blocks[0].num_qubits

#     if i == 0:
#         initial_state = Statevector.from_label('0' * n_qubits)
#     else:
#         initial_state = states[i-1]

#     target_state = states[i]

#     best_global = search_with_increasing_k(
#         np.array(initial_state),
#         np.array(target_state),
#         n=n,
#         k_max=k,
#         tol=tol
#     )

#     return i, best_global

# def optimize_blocks_parallel(blocks, states, n, k, tol=1e-8):

#     n_qubits = blocks[0].num_qubits

#     tasks = [
#         (i, blocks, states, n, k, tol)
#         for i in range(len(blocks))
#     ]

#     with Pool(cpu_count()) as pool:
#         results = pool.map(optimize_single_block, tasks)

#     # 🔥 按 block 顺序恢复
#     results.sort(key=lambda x: x[0])

#     final_circuit = QuantumCircuit(n_qubits)

#     for i, best_global in results:

#         fid = best_global["fidelity"]

#         if abs(fid - 1) < tol:
#             optimized_block = build_circuit_from_best(
#                 best_global,
#                 n_qubits
#             )
#             final_circuit.compose(optimized_block, inplace=True)
#         else:
#             final_circuit.compose(blocks[i], inplace=True)

#     return final_circuit

# def optimize_single_block_task(args):
#     i, block, states, n, k_max, tol = args

#     n_qubits = block.num_qubits

#     # initial state
#     if i == 0:
#         initial_state = Statevector.from_label('0' * n_qubits)
#     else:
#         initial_state = states[i - 1]

#     target_state = states[i]

#     best_global = search_with_increasing_k(
#         np.array(initial_state),
#         np.array(target_state),
#         n=n,
#         k_max=k_max,
#         tol=tol
#     )

#     return i, best_global

# def analyze_qpy_dir_with_block_optimization_parallel(
#     dir_path,
#     save_dir,
#     k_max=3,
#     tol=1e-8,
#     num_workers=None
# ):
#     import os
#     from qiskit import qpy
#     from qiskit import QuantumCircuit

#     if num_workers is None:
#         num_workers = max(1, cpu_count() - 1)  # 留1个核给系统

#     total_cx_before = 0
#     total_cx_after = 0
#     circuit_num = 0

#     os.makedirs(save_dir, exist_ok=True)

#     for idx, fname in enumerate(sorted(os.listdir(dir_path))):

#         if not fname.endswith(".qpy"):
#             continue

#         fpath = os.path.join(dir_path, fname)

#         # === 加载 QPY ===
#         with open(fpath, "rb") as f:
#             circuits = qpy.load(f)

#         for qc in circuits:
#             circuit_num += 1

#             # =========================
#             # 原始 CX
#             # =========================
#             cx_before = count_cx(qc)
#             total_cx_before += cx_before

#             # =========================
#             # 分块 + 中间态
#             # =========================
#             blocks, states = slice_and_simulate(qc, k_max + 1)

#             n = qc.num_qubits

#             # =========================
#             # 构造并行任务
#             # =========================
#             tasks = [
#                 (i, blocks[i], states, n, k_max, tol)
#                 for i in range(len(blocks))
#             ]

#             try:
#                 # =========================
#                 # 并行优化 block
#                 # =========================
#                 with Pool(processes=num_workers) as pool:
#                     results = pool.map(optimize_single_block_task, tasks)

#                 # =========================
#                 # 按顺序拼接
#                 # =========================
#                 results.sort(key=lambda x: x[0])

#                 optimized_qc = QuantumCircuit(qc.num_qubits)

#                 for i, best_global in results:

#                     fid = best_global["fidelity"]

#                     if abs(fid - 1) < tol:
#                         optimized_block = build_circuit_from_best(
#                             best_global,
#                             qc.num_qubits
#                         )
#                         optimized_qc.compose(optimized_block, inplace=True)
#                     else:
#                         optimized_qc.compose(blocks[i], inplace=True)

#             except Exception as e:
#                 print(f"[WARNING] 并行优化失败，使用原电路: {fname}, error={e}")
#                 optimized_qc = qc

#             # =========================
#             # 保存结果
#             # =========================
#             dump(optimized_qc, f'{save_dir}/{idx}.qasm')

#             # =========================
#             # 统计 CX
#             # =========================
#             cx_after = count_cx(optimized_qc)
#             total_cx_after += cx_after

#     return circuit_num, total_cx_before, total_cx_after



# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# file_name = "/home/zqq/workspace/q-xyz/example/aaa/result/qc_r55/circuit_0.qpy"
# with open(file_name, "rb") as f:
#     circuits = qpy.load(f)

# qc = circuits[0]
# optimized_qc = optimize_circuit_with_torch(
#     qc,
#     k_max=3,
#     tol=1e-6,
#     device="cuda"   # 如果没有GPU改成 "cpu"
# )

# # === 3. 查看效果 ===
# print("Before CX:", qc.count_ops().get("cx", 0))
# print("After  CX:", optimized_qc.count_ops().get("cx", 0))

# === 4. 保存结果 ===
# from qiskit.qasm2 import dump
# dump(optimized_qc, "optimized.qasm")