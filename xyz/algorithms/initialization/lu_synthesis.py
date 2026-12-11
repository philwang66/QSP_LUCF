import sys
import time
sys.path.append('/home/zqq/workspace/SCMPA/q-xyz')
from xyz.circuit.qcircuit import QCircuit, QGateType
from xyz.circuit.qgate import CX, QBit, U, X, RY
# from xyz import simulate_circuit, to_qiskit, quantize_state 
from xyz.external.simulate_circuit import simulate_circuit
from xyz.external.to_qiskit import *
from xyz.circuit.qstate import *
from collections import deque
from itertools import permutations, product
import numpy as np
from scipy.linalg import svd, eigh, qr

# 论文中的方法 判断是否处于统一轨道
def mode_unfold(tensor, mode):
    """
    展开张量 (tensor) 到 mode 模式下的矩阵形式。
    """
    tensor_shape = tensor.shape
    order = len(tensor_shape)
    # 把mode放到第一个轴
    new_order = (mode,) + tuple(i for i in range(order) if i != mode)
    unfolded = np.transpose(tensor, new_order).reshape(tensor_shape[mode], -1)
    return unfolded


# def local_unitary_normalization(tensor):
#     """
#     假设特征值均不同
#     输入：n比特张量 tensor ∈ (C^2)^{⊗n}
#     输出：标准化后的核心张量 Omega，以及局部酉变换列表 Us
#     """
#     n_qubits = len(tensor.shape)
#     Us = []

#     # Step 1: 对每个qubit进行模式展开，计算 Φ(i)Φ(i)*，特征值分解
#     for mode in range(n_qubits):
#         unfolded = mode_unfold(tensor, mode)
#         gram_matrix = unfolded @ unfolded.conj().T  # 计算 Φ(i)Φ(i)*

#         # 特征值分解 (eigh: 适合Hermitian矩阵)
#         eigenvalues, eigenvectors = eigh(gram_matrix)

#         # 按特征值降序排列
#         idx = np.argsort(-np.real(eigenvalues))
#         U = eigenvectors[:, idx]

#         Us.append(U)

#     # Step 2: 组装整体局部变换
#     total_U = Us[0]
#     for U in Us[1:]:
#         total_U = np.kron(total_U, U)  # Kronecker积扩展到所有比特

#     # Step 3: 应用整体变换，得到核心张量
#     tensor_flat = tensor.flatten()
#     Omega_flat = np.linalg.inv(total_U) @ tensor_flat  # 逆变换作用
#     Omega = Omega_flat.reshape(tensor.shape)

#     # Step 4: 局部相位标准化
#     Omega = normalize_phases(Omega)

#     return Omega, Us

def local_unitary_normalization(tensor):
    """Return a legacy LU core and its local factors in the original axis order."""
    n_qubits = len(tensor.shape)
    Us = []

    # Step 1: 计算各模式的酉矩阵 (与原代码相同)
    for mode in range(n_qubits):
        unfolded = mode_unfold(tensor, mode)
        gram_matrix = unfolded @ unfolded.conj().T
        _, eigenvectors = eigh(gram_matrix)
        Us.append(eigenvectors[:, np.argsort(-np.real(_))])

    # Step 2: 逐个轴应用逆变换（核心优化）
    Omega = tensor.copy()
    for mode, unitary in enumerate(Us):
        moved = np.moveaxis(Omega, mode, 0)
        transformed = unitary.conj().T @ moved.reshape(moved.shape[0], -1)
        Omega = np.moveaxis(transformed.reshape(moved.shape), 0, mode)

    # 相位标准化 (假设 normalize_phases 已优化)
    Omega = normalize_phases(Omega)
    return Omega, Us

def local_unitary_normalization_with_canonical(tensor, tol=1e-8, *, return_info=False):
    """Canonicalize a tensor under local unitaries, or report residual blocks.

    Mode eigenvalues are sorted in descending order and grouped relative to
    the squared tensor norm, using an absolute tolerance of ``tol`` after
    normalizing the tensor. Within repeated eigenspaces, the ordered covariant
    family consists of conditional Gram matrices: project every other mode
    onto one of its current spectral blocks, then contract those modes. Block
    tuples are visited lexicographically, and refinement repeats until stable.
    This finite family need not resolve every LU orbit.

    Singleton phases are fixed using nonzero core entries in C order. Integer
    elimination retains discrete phase branches, including for sparse support.
    Its worst-case cost can be exponential in the number of phase variables.

    Returns ``(Omega, Us)`` by default, where ``Omega`` is the canonical core
    tensor (original norm restored) and ``Us`` the per-mode local unitaries,
    so ``tensor = (U_0 x ... x U_n) Omega``. When every spectral block is
    one-dimensional the representative is fully canonical, which makes orbit
    hashing of ``Omega`` reliable even with degenerate (repeated) eigenvalues.

    With ``return_info=True``, return a dictionary containing ``status``,
    ``key`` (a hashable canonical orbit key, or None if unresolved), ``core``,
    ``unitaries``, ``signature``, ``blocks``, and ``residual_group``. The
    signature contains the shape, norm, normalized mode spectra, block
    partition, and block squared norms; it is an invariant filter, not a
    complete test of LU equivalence. ``residual_group[k]`` lists tuples of core
    indices and represents the block-diagonal group ``direct_sum(U(len(block)))``
    on mode k - remaining basis freedom in the unresolved case, not the
    tensor's stabilizer group.
    Neither tensor norm nor mode order is discarded, and input is not mutated.
    Keys are tolerance-quantized: comparisons near rounding or spectral-block
    boundaries require a numerical equivalence check.
    """
    tensor = np.asarray(tensor, dtype=np.complex128)
    if tensor.ndim == 0 or tensor.size == 0 or not np.all(np.isfinite(tensor)):
        raise ValueError("tensor must have nonempty modes and finite entries")
    if not np.isscalar(tol) or not np.isfinite(tol) or not 0 < tol < 1:
        raise ValueError("tol must be finite and strictly between zero and one")

    def mode_product(value, matrix, mode):
        moved = np.moveaxis(value, mode, 0)
        transformed = matrix @ moved.reshape(moved.shape[0], -1)
        return np.moveaxis(transformed.reshape(moved.shape), 0, mode)

    def eigenblocks(values):
        groups = []
        start = 0
        for stop in range(1, len(values) + 1):
            if stop == len(values) or abs(values[stop] - values[start]) > tol:
                groups.append(tuple(range(start, stop)))
                start = stop
        return groups

    def diagonalize(matrix):
        values, vectors = np.linalg.eigh((matrix + matrix.conj().T) / 2)
        return values[::-1], vectors[:, ::-1]

    def quantize(values):
        return tuple(int(np.rint(value / tol)) for value in np.ravel(values))

    # Scale before taking a norm to avoid underflow for very small tensors.
    scale = float(np.max(np.abs(tensor)))
    scaled = tensor / scale if scale else tensor.copy()
    scaled_norm = float(np.linalg.norm(scaled))
    norm = scale * scaled_norm
    if not np.isfinite(norm):
        raise ValueError("tensor norm must be finite")
    core = scaled / scaled_norm if scaled_norm else scaled
    spectra, unitaries, blocks = [], [], []
    for mode, dimension in enumerate(tensor.shape):
        unfolded = np.moveaxis(core, mode, 0).reshape(dimension, -1)
        values, vectors = diagonalize(unfolded @ unfolded.conj().T)
        spectra.append(values)
        unitaries.append(vectors)
        blocks.append(eigenblocks(values))

    for mode, unitary in enumerate(unitaries):
        core = mode_product(core, unitary.conj().T, mode)

    changed = True
    while changed:
        changed = False
        for mode, dimension in enumerate(tensor.shape):
            if all(len(block) == 1 for block in blocks[mode]):
                continue
            other_modes = [axis for axis in range(tensor.ndim) if axis != mode]
            rotation = np.eye(dimension, dtype=np.complex128)
            for selection in product(*(blocks[axis] for axis in other_modes)):
                indices = [tuple(range(size)) for size in tensor.shape]
                for axis, block in zip(other_modes, selection):
                    indices[axis] = block
                restricted = core[np.ix_(*indices)]
                unfolded = np.moveaxis(restricted, mode, 0).reshape(dimension, -1)
                operator = unfolded @ unfolded.conj().T
                refined = []
                for block in blocks[mode]:
                    if len(block) == 1:
                        refined.append(block)
                        continue
                    frame = rotation[:, block]
                    values, vectors = diagonalize(frame.conj().T @ operator @ frame)
                    subblocks = eigenblocks(values)
                    if len(subblocks) == 1:
                        refined.append(block)
                        continue
                    rotation[:, block] = frame @ vectors
                    refined.extend(tuple(block[i] for i in part) for part in subblocks)
                    changed = True
                blocks[mode] = refined
                if all(len(block) == 1 for block in refined):
                    break
            core = mode_product(core, rotation.conj().T, mode)
            unitaries[mode] = unitaries[mode] @ rotation

    def bezout(a, b):
        """Return positive gcd and integer coefficients, including signed inputs."""
        old_r, r, old_s, s, old_t, t = abs(a), abs(b), 1, 0, 0, 1
        while r:
            quotient = old_r // r
            old_r, r = r, old_r - quotient * r
            old_s, s = s, old_s - quotient * s
            old_t, t = t, old_t - quotient * t
        return old_r, old_s * (1 if a >= 0 else -1), old_t * (1 if b >= 0 else -1)

    singletons = [
        (mode, block[0])
        for mode, partition in enumerate(blocks)
        for block in partition
        if len(block) == 1
    ]
    phase_dimension = 1 + len(singletons)
    # Columns of this integer lattice parameterize continuous phase freedom.
    # Unimodular column operations preserve its full 2*pi-periodic lattice.
    lattice = np.eye(phase_dimension, dtype=object)
    candidates = np.zeros((1, phase_dimension))
    for index in np.ndindex(core.shape):
        amplitude = core[index]
        if abs(amplitude) <= tol:
            continue
        character = np.array(
            [1] + [int(index[mode] == entry) for mode, entry in singletons],
            dtype=object,
        )
        weights = character @ lattice
        if any(weights):
            # Reduce the next character to (gcd, 0, ...), without a floating
            # rank decision. A gcd > 1 leaves several discrete phase choices.
            for column in range(1, lattice.shape[1]):
                a, b = int(weights[0]), int(weights[column])
                if b == 0:
                    continue
                divisor, x, y = bezout(a, b)
                first, current = lattice[:, 0].copy(), lattice[:, column].copy()
                lattice[:, 0] = x * first + y * current
                lattice[:, column] = (-b // divisor) * first + (a // divisor) * current
                weights[0], weights[column] = divisor, 0
            if weights[0] < 0:
                weights[0] = -weights[0]
                lattice[:, 0] = -lattice[:, 0]
            divisor = int(weights[0])
            phases = np.angle(amplitude) + candidates @ np.asarray(character, float)
            offsets = (
                -phases[:, None] + 2 * np.pi * np.arange(divisor)[None, :]
            ) / divisor
            candidates = (
                candidates[:, None, :]
                + offsets[:, :, None] * np.asarray(lattice[:, 0], float)
            ).reshape(-1, phase_dimension)
            candidates = (candidates + np.pi) % (2 * np.pi) - np.pi
            lattice = lattice[:, 1:]
        elif len(candidates) > 1:
            entries = amplitude * np.exp(
                1j * (candidates @ np.asarray(character, float))
            )
            entry_keys = [quantize([entry.real, entry.imag]) for entry in entries]
            best = min(entry_keys)
            candidates = candidates[[key == best for key in entry_keys]]

    phases = candidates[0]
    core = core * np.exp(1j * phases[0])
    unitaries[0] = unitaries[0] * np.exp(-1j * phases[0])
    for phase, (mode, entry) in zip(phases[1:], singletons):
        multiplier = np.ones(tensor.shape[mode], dtype=np.complex128)
        multiplier[entry] = np.exp(1j * phase)
        shape = [1] * tensor.ndim
        shape[mode] = len(multiplier)
        core = core * multiplier.reshape(shape)
        unitaries[mode][:, entry] *= np.exp(-1j * phase)

    partition = tuple(tuple(mode_blocks) for mode_blocks in blocks)
    digits = max(1, int(np.ceil(-np.log10(tol))))
    norm_key = float(format(norm, f".{digits}g"))
    block_weights = []
    for selection in product(*blocks):
        restricted = core[np.ix_(*selection)]
        block_weights.append(float(np.vdot(restricted, restricted).real))
    signature = (
        tensor.shape,
        float(tol),
        norm_key,
        tuple(quantize(values) for values in spectra),
        partition,
        quantize(block_weights),
    )
    resolved = all(len(block) == 1 for mode_blocks in blocks for block in mode_blocks)
    key = None
    if resolved:
        key_core = np.where(np.abs(core) > tol, core, 0)
        key = (
            tensor.shape, float(tol), norm_key,
            quantize(key_core.real), quantize(key_core.imag),
        )
    info = {
        "status": "canonical" if resolved else "unresolved",
        "key": key,
        "core": core * norm,
        "unitaries": unitaries,
        "signature": signature,
        "blocks": partition,
        "residual_group": () if resolved else partition,
    }
    if return_info:
        return info
    return info["core"], info["unitaries"]


# NOTE: the canonical implementation above is the ONLY definition of
# local_unitary_normalization_with_canonical. A previous QR-only variant was
# removed because Python's last-definition-wins made it shadow this one (its
# orbit representatives are arbitrary inside degenerate eigenspaces, which
# breaks LU-orbit hashing). The duplicate mode_unfold below was also removed;
# the module-level mode_unfold defined at the top is used instead.

# def local_unitary_normalization_with_canonical(tensor, tol=1e-8):
#     """
#     考虑退化（重复特征值）情况
#     处理任意比特数，且考虑特征值退化的局部酉归一化。
#     输入：张量
#     输出：核心张量 Omega 和局部酉变换 Us
#     """
#     n_qubits = len(tensor.shape)
#     Us = []

#     for mode in range(n_qubits):
#         unfolded = mode_unfold(tensor, mode)
#         gram_matrix = unfolded @ unfolded.conj().T  # Gram矩阵

#         # 特征值分解
#         eigenvalues, eigenvectors = eigh(gram_matrix)

#         # 降序排列
#         idx = np.argsort(-np.real(eigenvalues))
#         eigenvalues = eigenvalues[idx]
#         eigenvectors = eigenvectors[:, idx]

#         # 检查退化情况，按特征值分组
#         U = np.zeros_like(eigenvectors, dtype=complex)
#         i = 0
#         while i < len(eigenvalues):
#             # 查找所有相近的特征值（退化子空间）
#             j = i
#             while j+1 < len(eigenvalues) and np.abs(eigenvalues[j+1] - eigenvalues[i]) < tol:
#                 j += 1

#             # 对退化子空间的特征向量正交化
#             subspace = eigenvectors[:, i:j+1]
#             Q, _ = qr(subspace, mode='economic')  # QR正交化
#             U[:, i:j+1] = Q

#             i = j + 1

#         Us.append(U)

#     # 组合整体U矩阵
#     total_U = Us[0]
#     for U in Us[1:]:
#         total_U = np.kron(total_U, U)

#     # 作用归一化
#     tensor_flat = tensor.flatten()
#     Omega_flat = np.linalg.inv(total_U) @ tensor_flat
#     Omega = Omega_flat.reshape(tensor.shape)

#     # 最后标准化相位
#     Omega = normalize_phases(Omega)

#     return Omega, Us


def normalize_phases(tensor, tol=1e-8):
    """
    向量化优化版相位标准化：
    1. 使用 NumPy 向量化操作替代循环
    2. 原地修改数据避免内存拷贝
    3. 增加容差参数提高鲁棒性
    """
    flat = tensor.reshape(-1)  # 视图而非拷贝（如果可能）
    abs_flat = np.abs(flat)
    
    # 找第一个显著非零元素的索引
    significant = (abs_flat > tol)
    non_zero_indices = np.flatnonzero(significant)
    
    if non_zero_indices.size > 0:
        first_idx = non_zero_indices[0]
        phase = np.angle(flat[first_idx])
        np.multiply(flat, np.exp(-1j * phase), out=flat)  # 原地计算,忽略虚部
        
    return flat.reshape(tensor.shape)

# def normalize_phases(tensor):
#     """
#     标准化核心张量的局部相位：确保第一个非零元素为正实数
#     """
#     flat = tensor.flatten()
#     for idx, val in enumerate(flat):
#         if np.abs(val) > 1e-8:
#             phase = np.angle(val)
#             flat = flat * np.exp(-1j * phase)
#             break
#     return flat.reshape(tensor.shape)


# 添加CNOT


# def apply_CNOT(tensor, control, target):
#     """
#     在n-qubit张量上应用单个CNOT门
#     control: 控制qubit的索引
#     target: 目标qubit的索引
#     """
#     n_qubits = len(tensor.shape)
#     I = np.eye(2)
#     X = np.array([[0, 1], [1, 0]])

#     # 构建总Hilbert空间上的CNOT门
#     ops = []
#     for i in range(n_qubits):
#         if i == control:
#             ops.append(np.array([[1, 0], [0, 0]]))  # 投影到0态
#         else:
#             ops.append(I)
#     P0 = ops[0]
#     for op in ops[1:]:
#         P0 = np.kron(P0, op)

#     ops = []
#     for i in range(n_qubits):
#         if i == control:
#             ops.append(np.array([[0, 0], [0, 1]]))  # 投影到1态
#         elif i == target:
#             ops.append(X)  # 在目标qubit上X操作
#         else:
#             ops.append(I)
#     P1 = ops[0]
#     for op in ops[1:]:
#         P1 = np.kron(P1, op)

#     # 总CNOT操作
#     CNOT_gate = P0 + P1

#     tensor_vec = tensor.flatten()
#     new_tensor_vec = CNOT_gate @ tensor_vec
#     new_tensor = new_tensor_vec.reshape(tensor.shape)

#     return new_tensor
# 添加CNOT
def apply_CNOT(tensor, control, target): # qubit q0q1q2
    """
    在多维张量上施加 CNOT(control, target) 门
    tensor: np.ndarray, shape (2, 2, ..., 2)
    control: 控制位索引（int）
    target: 目标位索引（int）
    返回: 操作后的张量
    """
    tensor_flat = tensor.flatten()
    n = tensor.ndim
    size = 2 ** n
    result = tensor_flat.copy()

    for idx in range(size):
        b = np.binary_repr(idx, width=n)
        # if b[n - 1 - control] == '1':
        if b[control] == '1':
            flipped = idx ^ (1 << (n - 1 - target))
            # print(idx,flipped)
            result[flipped], result[idx] = tensor_flat[idx], tensor_flat[flipped]

    return result.reshape(tensor.shape)

def generate_all_CNOT_variations(tensor):
    """
    生成在给定量子态上作用所有CNOT变换后得到的新量子态集合
    """
    n_qubits = len(tensor.shape)
    support = get_support_qubits(tensor)
    cnot_variations = []

    # 有顺序，control ≠ target
    for control, target in permutations(support, 2):
        new_tensor = apply_CNOT(tensor, control, target)
        cnot_variations.append((control, target, new_tensor))

    return cnot_variations


# BFS


# def is_target_tensor(tensor):
#     target_tensor = np.zeros_like(tensor)
#     target_tensor[(0,) * tensor.ndim] = 1
#     return np.allclose(tensor, target_tensor)


# def bfs_tensor_traversal(initial_tensor):
#     """
#     BFS遍历Tensor，从初始Tensor开始，直到找到目标Tensor（第一个点为1，其余全0）
#     """
#     level = 0  # CNOT数量
#     back_trace = {}
#     visited = {}
#     Omega, Us = local_unitary_normalization_with_canonical(initial_tensor)

#     # 初始化队列、路径和访问记录
#     queue = deque()
#     queue.append(Omega)  # (当前tensor # , 到达该tensor的路径)
#     back_trace[str(Omega)] = [Us]

#     while queue:
#         level_size = len(queue)
#         print(level_size)
#         # 处理当前层的所有节点
#         for _ in range(level_size):
#             current_tensor = queue.popleft()
#             if is_target_tensor(current_tensor):
#                 return level, back_trace[str(current_tensor)]

#             # 生成所有可能的后续tensor
#             next_tensors = generate_all_CNOT_variations(current_tensor)

#             # 更新队列、路径和访问记录
#             for control_qubit, target_qubitm, next_tensor in next_tensors:
#                 # 标准化
#                 Omega, Us = local_unitary_normalization_with_canonical(
#                     next_tensor)
                
#                 ## 提前判断下一个节点，不用入队
#                 if is_target_tensor(Omega):
#                     return level+1, back_trace[str(current_tensor)] + [Us]
#                 queue.append(Omega)
#                 back_trace[str(Omega)] = back_trace[str(current_tensor)] + [Us]

                

#         level += 1
#     # 如果没有找到目标tensor
#     return None


# 记录CNOT

import numpy as np

def build_full_CNOT(n_qubits, control, target):
    """
    向量化优化版CNOT门构造，支持大规模量子比特
    优化策略：
    1. 用位运算替代二进制字符串操作
    2. 使用向量化计算替代循环
    3. 支持稀疏矩阵表示（可选）
    """
    # 验证控制位和目标位不同
    if control == target:
        raise ValueError("Control and target qubits must be different")
    
    # 计算位掩码（注意量子比特索引顺序）
    c_mask = 1 << (n_qubits - 1 - control)  # 控制位掩码
    t_mask = 1 << (n_qubits - 1 - target)   # 目标位掩码
    
    # 生成所有可能的输入状态 (0 到 2^n - 1)
    all_states = np.arange(2**n_qubits, dtype=np.uint64)
    
    # 筛选需要翻转的索引 (控制位为1的态)
    flip_mask = (all_states & c_mask) != 0
    output_states = np.where(flip_mask, all_states ^ t_mask, all_states)
    
    # 构建稀疏矩阵表示 (COO格式)
    rows = output_states
    cols = all_states
    data = np.ones_like(rows, dtype=np.complex128)
    
    # 转换为稠密矩阵（如果必须要求返回稠密矩阵）
    dim = 2**n_qubits
    full_matrix = np.zeros((dim, dim), dtype=np.complex128)
    full_matrix[rows, cols] = data
    
    return full_matrix
# def build_full_CNOT(n_qubits, control, target):
#     """
#     构造n-qubit系统上完整的CNOT门矩阵
#     control: 控制比特索引
#     target: 目标比特索引
#     返回：一个 2^n x 2^n 的整体矩阵
#     """
#     dim = 2 ** n_qubits
#     full_matrix = np.zeros((dim, dim), dtype=complex)

#     for i in range(dim):
#         bits = list(np.binary_repr(i, width=n_qubits))
#         bits = [int(b) for b in bits]

#         if bits[control] == 1:
#             # 控制比特是1，则翻转目标比特
#             bits[target] ^= 1

#         j = int(''.join(map(str, bits)), 2)
#         full_matrix[j, i] = 1.0  # 从i映射到j

#     return full_matrix


SINGLE_QUBIT_IDENTITY = np.eye(2, dtype=np.complex128)
SINGLE_QUBIT_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SINGLE_QUBIT_H = (1 / np.sqrt(2)) * np.array(
    [[1, 1], [1, -1]], dtype=np.complex128
)
SINGLE_QUBIT_S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
DEFAULT_RY_GRID_SIZE = 8


def ry_matrix(theta):
    return np.array(
        [
            [np.cos(theta / 2), -np.sin(theta / 2)],
            [np.sin(theta / 2), np.cos(theta / 2)],
        ],
        dtype=np.complex128,
    )


def _matrix_global_phase_key(matrix, tol=1e-8):
    matrix = np.asarray(matrix, dtype=np.complex128)
    flat = matrix.reshape(-1)
    nz = np.flatnonzero(np.abs(flat) > tol)
    normalized = matrix.copy()
    if nz.size:
        normalized *= np.exp(-1j * np.angle(flat[nz[0]]))

    decimals = max(0, int(-np.log10(tol)))
    return (
        tuple(np.round(normalized.real.reshape(-1), decimals=decimals)),
        tuple(np.round(normalized.imag.reshape(-1), decimals=decimals)),
    )


def build_active_pair_local_gate_grid(ry_angles=None):
    """
    Build the local gate grid used before each candidate CNOT.

    The grid is intentionally small and explicit: I, X, H, S, plus a uniform
    RY angle grid.  Duplicate matrices up to global phase are removed so that
    RY(0) does not create a second identity edge.
    """
    if ry_angles is None:
        ry_angles = np.linspace(0, 2 * np.pi, DEFAULT_RY_GRID_SIZE, endpoint=False)

    candidates = [
        ("I", SINGLE_QUBIT_IDENTITY),
        ("X", SINGLE_QUBIT_X),
        ("H", SINGLE_QUBIT_H),
        ("S", SINGLE_QUBIT_S),
    ]
    # candidates.extend((f"RY({theta})", ry_matrix(theta)) for theta in ry_angles)

    grid = []
    seen = set()
    for name, matrix in candidates:
        key = _matrix_global_phase_key(matrix)
        if key in seen:
            continue
        seen.add(key)
        grid.append({"name": name, "matrix": np.asarray(matrix, dtype=np.complex128)})
    return grid


def build_full_local_matrix(n_qubits, local_gates):
    """
    Construct a full n-qubit matrix from per-axis single-qubit gates.

    local_gates maps tensor-axis qubit indices to 2x2 matrices.  Qubit index
    ordering matches build_full_CNOT and tensor.flatten(): axis 0 is the most
    significant bit.
    """
    ops = [
        np.asarray(local_gates.get(qubit, SINGLE_QUBIT_IDENTITY), dtype=np.complex128)
        for qubit in range(n_qubits)
    ]
    return tensor_product(ops)


def make_symbolic_edge(n_qubits, control, target, local_grid_info=None):
    return {
        'type': 'cnot_local_edge',
        'n_qubits': n_qubits,
        'cnot_sequence': [(control, target)],
        'local_gate_grid': local_grid_info,
    }


def is_symbolic_edge(gate):
    return isinstance(gate, dict) and gate.get('type') == 'cnot_local_edge'


def edge_record_to_matrix(edge_record):
    """Reconstruct the reverse edge matrix from a symbolic edge record."""
    if isinstance(edge_record, tuple):
        return edge_record[0]
    if not is_symbolic_edge(edge_record):
        raise ValueError("Not a symbolic CNOT/local edge record")

    n_qubits = edge_record['n_qubits']
    control, target = edge_record['cnot_sequence'][0]
    full_CNOT = build_full_CNOT(n_qubits, control, target)

    local_grid_info = edge_record.get('local_gate_grid')
    if local_grid_info:
        local_gates = {
            qubit: np.asarray(matrix, dtype=np.complex128)
            for qubit, _, matrix in local_grid_info['gates']
        }
        full_local = build_full_local_matrix(n_qubits, local_gates)
        return full_local.conj().T @ full_CNOT
    return full_CNOT


def generate_all_CNOT_variations_with_full_matrices(
    tensor,
    use_local_gate_grid=True,
    local_gate_grid=None,
    ry_angles=None,
):
    """
    给定一个量子态，逐个生成所有CNOT作用后的新态
    每次同时记录：
        - 生成的新量子态
        - 应用边的符号记录（不在路径中保存完整全局矩阵）
    """
    n_qubits = len(tensor.shape)
    tensor_vec = tensor.flatten()

    if use_local_gate_grid:
        if local_gate_grid is None:
            local_gate_grid = build_active_pair_local_gate_grid(ry_angles)
    else:
        local_gate_grid = [{"name": "I", "matrix": SINGLE_QUBIT_IDENTITY}]

    for control, target in permutations(range(n_qubits), 2):
        # 构建完整的CNOT矩阵
        full_CNOT = build_full_CNOT(n_qubits, control, target)

        for control_gate, target_gate in product(local_gate_grid, repeat=2):
            local_gates = {
                control: control_gate["matrix"],
                target: target_gate["matrix"],
            }
            full_local = build_full_local_matrix(n_qubits, local_gates)

            # Forward graph expansion: CNOT after the active-pair local grid.
            forward_edge = full_CNOT @ full_local
            new_tensor_vec = forward_edge @ tensor_vec
            new_tensor = new_tensor_vec.reshape(tensor.shape)

            uses_nontrivial_grid = (
                control_gate["name"] != "I" or target_gate["name"] != "I"
            )
            local_grid_info = {
                'n_qubits': n_qubits,
                'gates': [
                    (control, control_gate["name"], control_gate["matrix"]),
                    (target, target_gate["name"], target_gate["matrix"]),
                ],
            } if uses_nontrivial_grid else None

            yield {
                'new_tensor': new_tensor,
                'cnot_sequence': [(control, target)],
                'local_gate_grid': local_grid_info,
                'edge_record': make_symbolic_edge(
                    n_qubits,
                    control,
                    target,
                    local_grid_info,
                ),
            }


# 新的BFS，可以追踪CNOT矩阵


def is_target_tensor(tensor,target_tensor=None):
    if target_tensor is None:
        target_tensor = np.zeros_like(tensor)
        target_tensor[(0,) * tensor.ndim] = 1
    # target_tensor_2,us2= local_unitary_normalization(target_tensor)
    return np.allclose(tensor, target_tensor) # or np.allclose(tensor, target_tensor_2)

# from math import sqrt
# def is_target_tensor(tensor,target_tensor = None):
#     target_tensors = []
#     num_qubits = tensor.ndim
#     for i in range(num_qubits):
#         target_tensor = np.zeros_like(tensor)
#         target_tensor[(0,) * num_qubits] = 1/sqrt(2)
#         target_tensor[(0,) * (num_qubits-i)+(1,)*i] = 1/sqrt(2)
#         target_tensors.append(target_tensor)
#     for  target_tensor in target_tensors:
#         if np.allclose(tensor,target_tensor):return True
#     return False
from collections import deque
import numpy as np
import hashlib

def tensor_hash(tensor, tol=1e-6):
    """生成张量的唯一哈希标识（优化内存和比较效率）"""
    # 1. 数值稳定性处理：四舍五入到指定精度
    decimal_places = int(-np.log10(tol))
    rounded_real = np.round(tensor.real, decimals=decimal_places)
    rounded_imag = np.round(tensor.imag, decimals=decimal_places)
    
    # 2. 内存优化：使用numpy缓冲区避免数据复制
    combined = np.empty(2 * rounded_real.size, dtype=rounded_real.dtype)
    combined[0::2] = rounded_real.flatten()
    combined[1::2] = rounded_imag.flatten()

    # Equal numerical zeros must have one byte representation for hashing.
    combined[combined == 0] = 0.0
    
    # 3. 快速哈希：使用SHA1算法生成160位哈希值
    return hashlib.sha1(combined).hexdigest()


def entanglement_measure(tensor, tol=1e-12):
    """
    Sum of single-qubit linear entropies: sum_i (1 - Tr(rho_i^2)).

    This is invariant under local unitaries and is therefore suitable for
    pruning LU-orbit search edges. Product states have value 0.
    """
    norm_sq = np.vdot(tensor.reshape(-1), tensor.reshape(-1)).real
    if norm_sq < tol:
        return 0.0

    total = 0.0
    for mode in range(tensor.ndim):
        unfolded = mode_unfold(tensor, mode)
        rho = unfolded @ unfolded.conj().T
        rho /= norm_sq
        purity = np.trace(rho @ rho).real
        total += max(0.0, 1.0 - purity)
    return float(total)


def _raw_node_tensor(tensor):
    """Keep amplitudes and their norm intact, with identity backtrace factors."""
    return np.array(tensor, copy=True), [
        np.eye(size, dtype=complex) for size in tensor.shape
    ]


def _node_normalizer(node_representation, lu_normalizer=None):
    if node_representation == 'raw':
        return _raw_node_tensor
    if node_representation == 'lu':
        return (
            local_unitary_normalization_with_canonical
            if lu_normalizer is None else lu_normalizer
        )
    raise ValueError("node_representation must be 'lu' or 'raw'")


def normalize_and_prune_orbit_candidates(
    current_tensor,
    next_tensors,
    normalize_fn,
    target_tensor=None,
    keep_reducing_only=False,
    orbit_keep_limit=None,
    measure_tol=1e-10,
):
    """
    Apply the chosen node representation, deduplicate, and rank by entanglement.

    Neutral and increasing edges remain eligible by default. The optional
    orbit limit retains the lowest scores. Setting keep_reducing_only=True
    restores the legacy filter when at least one reducing edge exists.
    """
    current_measure = entanglement_measure(current_tensor)
    reducing_orbit_candidates = {}
    fallback_orbit_candidates = {}
    target_candidates = []

    for tensor_info in next_tensors:
        next_tensor = tensor_info['new_tensor']
        edge_measure = entanglement_measure(next_tensor)
        reduces_entanglement = edge_measure < current_measure - measure_tol

        Omega, Us = normalize_fn(next_tensor)
        orbit_measure = entanglement_measure(Omega)
        tensor_info = dict(tensor_info)
        tensor_info['Omega'] = Omega
        tensor_info['Us'] = Us
        tensor_info['entanglement_measure'] = orbit_measure

        if is_target_tensor(Omega, target_tensor):
            target_candidates.append(tensor_info)
            continue

        orbit_hash = tensor_hash(Omega)
        prev = fallback_orbit_candidates.get(orbit_hash)
        if prev is None or orbit_measure < prev['entanglement_measure'] - measure_tol:
            fallback_orbit_candidates[orbit_hash] = tensor_info

        if reduces_entanglement:
            prev = reducing_orbit_candidates.get(orbit_hash)
            if prev is None or orbit_measure < prev['entanglement_measure'] - measure_tol:
                reducing_orbit_candidates[orbit_hash] = tensor_info

    if target_candidates:
        target_candidates.sort(key=lambda item: item['entanglement_measure'])
        return target_candidates

    if keep_reducing_only and reducing_orbit_candidates:
        candidates = list(reducing_orbit_candidates.values())
    else:
        candidates = list(fallback_orbit_candidates.values())
    candidates.sort(key=lambda item: item['entanglement_measure'])
    if orbit_keep_limit is not None:
        candidates = candidates[:orbit_keep_limit]
    return candidates


def _record_frontier_candidate(next_frontier, hash_value, tensor, path, score):
    prev = next_frontier.get(hash_value)
    if prev is None or score < prev['score']:
        next_frontier[hash_value] = {
            'tensor': tensor,
            'path': path,
            'score': score,
        }


def _enqueue_next_frontier(queue, back_trace, visited, next_frontier, frontier_cap):
    candidates = sorted(next_frontier.values(), key=lambda item: item['score'])
    if frontier_cap is not None:
        candidates = candidates[:max(0, frontier_cap)]

    for item in candidates:
        tensor = item['tensor']
        hash_value = tensor_hash(tensor)
        queue.append(tensor)
        visited[hash_value] = 1
        back_trace[str(tensor)] = item['path']


def _make_local_gate_grid(use_local_gate_grid, ry_angles):
    return (
        build_active_pair_local_gate_grid(ry_angles)
        if use_local_gate_grid
        else None
    )


def _iter_normalized_candidates(
    current_tensor,
    local_gate_grid,
    normalize_fn,
    target_tensor=None,
    use_local_gate_grid=True,
    keep_reducing_only=False,
    orbit_keep_limit=None,
):
    next_tensors = generate_all_CNOT_variations_with_full_matrices(
        current_tensor,
        use_local_gate_grid=use_local_gate_grid,
        local_gate_grid=local_gate_grid,
    )
    return normalize_and_prune_orbit_candidates(
        current_tensor,
        next_tensors,
        normalize_fn,
        target_tensor=target_tensor,
        keep_reducing_only=keep_reducing_only,
        orbit_keep_limit=orbit_keep_limit,
    )



def bfs_tensor_traversal(
    initial_tensor,
    use_local_gate_grid=True,
    ry_angles=None,
    keep_reducing_only=False,
    orbit_keep_limit=20,
    frontier_cap=None,
    node_representation='lu',
):
    """
    BFS遍历Tensor，从初始Tensor开始，直到找到目标Tensor（第一个点为1，其余全0）
    """
    level = 0  # CNOT数量
    back_trace = {}
    visited = {}
    initial_normalize = _node_normalizer(node_representation)
    normalize_fn = _node_normalizer(node_representation, local_unitary_normalization)
    Omega, Us = initial_normalize(initial_tensor)
    # Omega, Us = local_unitary_normalization(initial_tensor)

    # 初始化队列、路径和访问记录
    queue = deque()
    queue.append(Omega)  # (当前tensor # , 到达该tensor的路径)
    back_trace[str(Omega)] = [Us]
    hash_value = tensor_hash(Omega) # 避免重复
    visited[hash_value] = 1
    local_gate_grid = (
        build_active_pair_local_gate_grid(ry_angles)
        if use_local_gate_grid
        else None
    )


    while queue:
        level_size = len(queue)
        print(level_size)
        next_frontier = {}
        # 处理当前层的所有节点
        for _ in range(level_size):
            current_tensor = queue.popleft()
            if is_target_tensor(current_tensor):
                return level, back_trace[str(current_tensor)]

            # 生成所有可能的后续tensor
            next_tensors = generate_all_CNOT_variations_with_full_matrices(
                current_tensor,
                use_local_gate_grid=use_local_gate_grid,
                local_gate_grid=local_gate_grid,
            )
            candidates = normalize_and_prune_orbit_candidates(
                current_tensor,
                next_tensors,
                normalize_fn,
                keep_reducing_only=keep_reducing_only,
                orbit_keep_limit=orbit_keep_limit,
            )

            # 更新队列、路径和访问记录
            for tensor_info in candidates:
                # 标准化
                next_tensor, edge_record = tensor_info[
                    'new_tensor'], tensor_info['edge_record']
                Omega, Us = tensor_info['Omega'], tensor_info['Us']
                # 提前判断下一个节点，不用入队
                if is_target_tensor(Omega):
                    return level+1, back_trace[str(current_tensor)] + [edge_record] + [Us]
                

                hash_value = tensor_hash(Omega) # 避免重复
                if hash_value not in visited:
                    path = back_trace[str(current_tensor)] + [
                        edge_record
                    ] + [Us]
                    _record_frontier_candidate(
                        next_frontier,
                        hash_value,
                        Omega,
                        path,
                        tensor_info['entanglement_measure'],
                    )

        _enqueue_next_frontier(queue, back_trace, visited, next_frontier, frontier_cap)
        level += 1
    # 如果没有找到目标tensor
    return None


# 反向计算是否正确


# 定义张量积函数
def tensor_product(matrices):
    result = matrices[0]
    for mat in matrices[1:]:
        result = np.kron(result, mat)
    return result


def compute_unitary(gate_sequence):
    """
    计算量子门的最终酉矩阵（自动适应比特数）。

    参数:
        gate_sequence: 门序列，可以是以下两种形式之一：
            1. 单比特门列表，如 [U0, U1, U2]（每个 U 是 2x2 矩阵）
            2. 双比特门元组，如 (8x8矩阵, [(control, target)])

    返回:
        最终的酉矩阵（维度根据输入自动确定）。
    """
    # 初始化为单位矩阵（维度由输入决定）
    U_total = None
    if isinstance(gate_sequence[0], list):
        # 单比特门：通过张量积组合
        num_qubits = len(gate_sequence[0])
        dim = 2 ** num_qubits
        U_total = np.eye(dim, dtype=np.complex128)
        # U_gate = tensor_product(gate_sequence)
    elif isinstance(gate_sequence[0], tuple) or is_symbolic_edge(gate_sequence[0]):
        # 双比特门：使用给定矩阵，或从符号边记录重建矩阵
        U_gate = edge_record_to_matrix(gate_sequence[0])
        dim = U_gate.shape[0]
        U_total = np.eye(dim, dtype=np.complex128)
    else:
        raise ValueError(
            "Invalid gate format. Expected list of 2x2 matrices or tuple (8x8 matrix, [(control, target)]).")

    # 逆序遍历门序列
    for gate in reversed(gate_sequence):
        if isinstance(gate, list):
            # 单比特门：3个2x2矩阵的张量积
            U_gate = tensor_product(gate)
        elif isinstance(gate, tuple) or is_symbolic_edge(gate):
            # 双比特门：直接使用旧矩阵，或从符号记录按需重建
            U_gate = edge_record_to_matrix(gate)
        else:
            raise ValueError("Unknown gate format")

        # 左乘到总矩阵
        U_total = U_gate @ U_total
    return U_total


# 查看所用中间态
def compute_middle_state(gate_sequence, init_tensor=None):
    """
    计算量子门的最终酉矩阵（自动适应比特数）。

    参数:
        gate_sequence: 门序列，可以是以下两种形式之一：
            1. 单比特门列表，如 [U0, U1, U2]（每个 U 是 2x2 矩阵）
            2. 双比特门元组，如 (8x8矩阵, [(control, target)])

    返回:
        最终的酉矩阵（维度根据输入自动确定）。
    """
    # 初始化为单位矩阵（维度由输入决定）
    U_total = None
    if isinstance(gate_sequence[0], list):
        # 单比特门：通过张量积组合
        num_qubits = len(gate_sequence[0])
        dim = 2 ** num_qubits
        init_tensor = [1] + [0]*(2**num_qubits-1)
        # init_tensor = np.array(([1]+[0]*(2**dim-1))).reshape((2,)*dim)
        U_total = np.eye(dim, dtype=np.complex128)
        # U_gate = tensor_product(gate_sequence)
    elif isinstance(gate_sequence[0], tuple) or is_symbolic_edge(gate_sequence[0]):
        # 双比特门：使用给定矩阵，或从符号边记录重建矩阵
        U_gate = edge_record_to_matrix(gate_sequence[0])
        dim = U_gate.shape[0]
        U_total = np.eye(dim, dtype=np.complex128)
    else:
        raise ValueError(
            "Invalid gate format. Expected list of 2x2 matrices or tuple (8x8 matrix, [(control, target)]).")

    # 逆序遍历门序列
    for gate in reversed(gate_sequence):
        if isinstance(gate, list):
            # 单比特门：3个2x2矩阵的张量积
            U_gate = tensor_product(gate)
        elif isinstance(gate, tuple) or is_symbolic_edge(gate):
            # 双比特门：直接使用旧矩阵，或从符号记录按需重建
            U_gate = edge_record_to_matrix(gate)
        else:
            raise ValueError("Unknown gate format")

        # 左乘到总矩阵
        U_total = U_gate @ U_total
        print(U_total@init_tensor)
    return U_total


# 求RY的角度


def decompose_real_unitary(U):
    """
    将二维实数酉矩阵分解为RY(theta)和可能的X门组合。
    返回参数 (theta弧度值, 是否需要X门)
    """
    # 提取实部并验证维度
    U_real = np.real(U)
    assert U_real.shape == (2, 2), "输入必须为2x2矩阵"

    # 计算行列式
    det = np.linalg.det(U_real)
    need_x = bool(np.isclose(det, -1.0, atol=1e-8))

    # 计算旋转角度theta
    if not need_x:
        # 纯旋转情况: theta = 2*arctan2(sin(theta), cos(theta))
        theta = 2 * np.arctan2(U_real[1, 0], U_real[0, 0])
    else:
        # 反射+旋转情况: theta = 2*arctan2(-U[0,0], U[0,1])
        theta = 2 * np.arctan2(-U_real[0, 0], U_real[0, 1])

    return theta, need_x

    # # 重构验证
    # if need_x:
    #     reconstructed = RY(theta) @ np.array([[0,1],[1,0]])
    # else:
    #     reconstructed = RY(theta)


# 转换成quantum-xyz-master中的形式


def _remove_global_phase(matrix, tol=1e-8):
    matrix = np.asarray(matrix, dtype=np.complex128)
    flat = matrix.reshape(-1)
    nz = np.flatnonzero(np.abs(flat) > tol)
    if nz.size == 0:
        return matrix
    return matrix * np.exp(-1j * np.angle(flat[nz[0]]))


def local_unitary_to_instruction(matrix, tol=1e-8):
    """
    Convert a 2x2 local unitary into an instruction understood by this module.

    Real orthogonal gates keep the legacy [theta, need_x] representation.
    Complex local gates, introduced by the H/S grid and LU normalization, are
    represented by the existing generic U gate.
    """
    matrix = _remove_global_phase(matrix, tol)
    if np.allclose(matrix.imag, 0.0, atol=tol):
        theta, need_x = decompose_real_unitary(matrix.real)
        return [float(theta), bool(need_x)]
    return ("U", matrix)


def _is_u_instruction(instruction):
    return (
        isinstance(instruction, tuple)
        and len(instruction) == 2
        and instruction[0] == "U"
    )


def _is_identity_instruction(instruction, tol=1e-8):
    if _is_u_instruction(instruction):
        return np.allclose(instruction[1], SINGLE_QUBIT_IDENTITY, atol=tol)
    if isinstance(instruction, list) and len(instruction) == 2:
        theta, add_x = instruction
        return bool(add_x) is False and np.isclose(theta, 0.0, atol=tol)
    return False


def _inverse_local_grid_instruction(local_grid_info):
    if not local_grid_info:
        return None

    n_qubits = local_grid_info['n_qubits']
    instruction = [[0.0, False] for _ in range(n_qubits)]
    for qubit, _, matrix in local_grid_info['gates']:
        instruction[qubit] = local_unitary_to_instruction(
            np.asarray(matrix, dtype=np.complex128).conj().T
        )

    if all(_is_identity_instruction(item) for item in instruction):
        return None
    return instruction


def trans_to_xyz(gate_sequence):
    ret = []
    for gate in reversed(gate_sequence):
        cur_thetas = []
        # print(gate,type(gate))
        if isinstance(gate, list):
            for single_gate in gate:
                cur_thetas.append(local_unitary_to_instruction(single_gate))
        if isinstance(gate, tuple):
            cnot = gate[1][0]
            ret.append(cnot)
            local_grid_instruction = (
                _inverse_local_grid_instruction(gate[2])
                if len(gate) > 2
                else None
            )
            if local_grid_instruction is not None:
                ret.append(local_grid_instruction)
            continue
        if is_symbolic_edge(gate):
            cnot = gate['cnot_sequence'][0]
            ret.append(cnot)
            local_grid_instruction = _inverse_local_grid_instruction(
                gate.get('local_gate_grid')
            )
            if local_grid_instruction is not None:
                ret.append(local_grid_instruction)
            continue
        ret.append(cur_thetas)
    return ret


# 实现到xyz的电路



def process_instructions(circuit, instructions):
    """Build the circuit from LU-synthesis instructions.

    Instruction qubit indices follow the tensor-axis (big-endian) order (axis 0
    = most significant bit), but ``simulate_circuit`` / ``to_qiskit`` use the
    Qiskit little-endian convention (qubit 0 = least significant bit), so each
    index must be reversed when addressing circuit qubits. Reflections are
    decomposed as ``U = RY(theta) . X``, so the X gate precedes the RY gate.
    Gate construction is delegated to ``instruction_to_gates`` so the two paths
    cannot diverge.
    """
    for instruction in instructions:
        if isinstance(instruction, list):
            if len(instruction) != circuit.get_num_qubits():
                raise ValueError(
                    "List instruction must have exactly as many elements as there are qubits.")
            for local_instruction in instruction:
                if _is_u_instruction(local_instruction):
                    continue
                theta, add_x = local_instruction
                if not isinstance(theta, float):
                    raise ValueError("RY angle must be a float.")
                if not isinstance(add_x, bool):
                    raise ValueError("X gate flag must be a boolean.")
        elif isinstance(instruction, tuple):
            if len(instruction) != 2:
                raise ValueError("Tuple instruction must have exactly two elements.")
            control, target = instruction
            if not isinstance(control, int) or not isinstance(target, int):
                raise ValueError("CNOT control and target must be integers.")
        else:
            raise ValueError("Instruction must be a list or a tuple.")

    circuit.add_gates(instruction_to_gates(circuit, instructions))


def instruction_to_gates(circuit:QCircuit,instructions):
    gates = []
    num_qubits = circuit.get_num_qubits()
    for instruction in instructions:
        if isinstance(instruction, list):
            for i, local_instruction in enumerate(instruction):
                q_idx = num_qubits - i - 1
                if _is_u_instruction(local_instruction):
                    if not _is_identity_instruction(local_instruction):
                        gates.append(
                            U(
                                unitary=local_instruction[1],
                                target_qubit=circuit.qubit_at(q_idx),
                            )
                        )
                    continue

                theta, add_x = local_instruction
                if add_x:
                    gates.append(X(target_qubit=circuit.qubit_at(q_idx)))
                    # gates.append(X(target_qubit=circuit.qubit_at(i)))
                gates.append(RY(theta=theta, target_qubit=circuit.qubit_at(q_idx)))
        elif isinstance(instruction, tuple):
            control_qubit = num_qubits - instruction[0] - 1
            target_qubit = num_qubits - instruction[1] - 1
            gates.append(CX(control_qubit=circuit.qubit_at(control_qubit), target_qubit=circuit.qubit_at(target_qubit), phase=True))
            # gates.append(CX(control_qubit=circuit.qubit_at(instruction[0]), target_qubit=circuit.qubit_at(instruction[1]), phase=True))
    return gates


import numpy as np

def get_support_qubits(tensor):
    """
    返回张量表示的量子态中参与纠缠的 qubit 索引列表（support）。
    
    Args:
        tensor (np.ndarray): 量子态的张量表示（形状为 (2, 2, ..., 2)）。
    
    Returns:
        list: 参与纠缠的 qubit 索引列表（按升序排列）。
    """
    # print(f'当前报错tensor为{tensor}')
    n_qubits = len(tensor.shape)
    support = []  # 记录参与纠缠的 qubit 索引
    
    # 获取所有非零振幅的基态索引
    non_zero_indices = np.transpose(np.nonzero(tensor))
    
    if len(non_zero_indices) == 0:
        return []  # 全零态，无 support
    
    # 检查每个 qubit 是否可分离
    for qubit in range(n_qubits):
        # 提取该 qubit 在所有非零基态中的取值
        qubit_values = non_zero_indices[:, qubit]
        
        # 如果该 qubit 在所有非零基态中取值不一致，则加入 support
        if not (np.all(qubit_values == 0) or np.all(qubit_values == 1)):
            support.append(qubit)
    
    return support


def qubit_separate(
    initial_tensor,
    use_local_gate_grid=True,
    ry_angles=None,
    keep_reducing_only=False,
    orbit_keep_limit=20,
    frontier_cap=None,
    node_representation='lu',
):
    """
    BFS遍历Tensor，从初始Tensor开始，直到找到目标Tensor（第一个点为1，其余全0）
    """
    level = 0  # CNOT数量
    back_trace = {}
    visited = {}
    normalize_fn = _node_normalizer(node_representation)
    Omega, Us = normalize_fn(initial_tensor)
    tangle_qubits = get_support_qubits(Omega)

    # 初始化队列、路径和访问记录
    queue = deque()
    queue.append(Omega)  # (当前tensor # , 到达该tensor的路径)
    back_trace[str(Omega)] = [Us]
    hash_value = tensor_hash(Omega) # 避免重复
    visited[hash_value] = 1
    local_gate_grid = (
        build_active_pair_local_gate_grid(ry_angles)
        if use_local_gate_grid
        else None
    )


    while queue:
        level_size = len(queue)
        print(level_size)
        next_frontier = {}
        # 处理当前层的所有节点
        for _ in range(level_size):
            current_tensor = queue.popleft()
            if len(get_support_qubits(current_tensor)) < len(tangle_qubits):
                print(f'current_tensor:{current_tensor}')
                # return level, back_trace[str(current_tensor)]
                return current_tensor
            # 生成所有可能的后续tensor
            next_tensors = generate_all_CNOT_variations_with_full_matrices(
                current_tensor,
                use_local_gate_grid=use_local_gate_grid,
                local_gate_grid=local_gate_grid,
            )
            candidates = normalize_and_prune_orbit_candidates(
                current_tensor,
                next_tensors,
                normalize_fn,
                keep_reducing_only=keep_reducing_only,
                orbit_keep_limit=orbit_keep_limit,
            )

            # 更新队列、路径和访问记录
            for tensor_info in candidates:
                # 标准化
                next_tensor, edge_record = tensor_info[
                    'new_tensor'], tensor_info['edge_record']
                Omega, Us = tensor_info['Omega'], tensor_info['Us']
                # 提前判断下一个节点，不用入队
                if is_target_tensor(Omega):
                    # return level+1, back_trace[str(current_tensor)] + [(full_CNOT, cnot_sequence)] + [Us]
                    return Omega

                hash_value = tensor_hash(Omega) # 避免重复
                if hash_value not in visited:
                    path = back_trace[str(current_tensor)] + [
                        edge_record
                    ] + [Us]
                    _record_frontier_candidate(
                        next_frontier,
                        hash_value,
                        Omega,
                        path,
                        tensor_info['entanglement_measure'],
                    )

        _enqueue_next_frontier(queue, back_trace, visited, next_frontier, frontier_cap)
        level += 1
    # 如果没有找到目标tensor
    return None


# */

def my_bfs(
    initial_tensor,
    target_tensor=None,
    max_level=4,
    use_local_gate_grid=False,
    ry_angles=None,
    keep_reducing_only=False,
    orbit_keep_limit=None,
    frontier_cap=None,
    time_limit=None,
    node_representation='lu',
):
    """
    BFS遍历Tensor，从初始Tensor开始，直到找到目标Tensor（第一个点为1，其余全0）

    Entanglement ranks candidates; nonreducing edges are eligible by default.
    node_representation='raw' stores the original coordinates and norm instead
    of LU-normalized cores. Hash rounding affects deduplication, not amplitudes.
    The edge set and exact target are unchanged: with the local grid disabled,
    raw CNOT edges only permute amplitudes and cannot erase a superposition.
    """
    # print(initial_tensor)
    # if target_tensor is None:
    #     target_tensor = np.zeros_like(initial_tensor)
    #     target_tensor[(0,)* initial_tensor.ndim] = 1
    # else:target_tensor,target_us = local_unitary_normalization_with_canonical(target_tensor)
    level = 0  # CNOT数量
    back_trace = {}
    visited = {}
    normalize_fn = _node_normalizer(node_representation)
    Omega, Us = normalize_fn(initial_tensor)
    tangle_qubits = get_support_qubits(Omega)

    # 初始化队列、路径和访问记录
    queue = deque()
    queue.append(Omega)  # (当前tensor # , 到达该tensor的路径)
    back_trace[str(Omega)] = [Us]
    hash_value = tensor_hash(Omega) # 避免重复
    visited[hash_value] = 1
    local_gate_grid = (
        build_active_pair_local_gate_grid(ry_angles)
        if use_local_gate_grid
        else None
    )
    if is_target_tensor(Omega,target_tensor):
        return level, back_trace[str(Omega)]

    # cooperative per-case search timeout
    _start_time = time.time()

    def _timed_out():
        return time_limit is not None and (time.time() - _start_time) > time_limit

    while queue:
        if _timed_out():
            print(f'[SEARCH TIMEOUT] exceeded {time_limit:.0f}s, '
                  f'fall back to unoptimized result')
            return False
        level_size = len(queue)
        print(f'当前层次为:{level},当前层元素数量:{level_size}')
        if level > max_level: # 如果搜索层次超过5，则结束，认为找不到
            return False
        next_frontier = {}
        # 处理当前层的所有节点
        for _ in range(level_size):
            current_tensor = queue.popleft()
            # print(f'当前tensor为{current_tensor}')
            next_tensors = generate_all_CNOT_variations_with_full_matrices(
                current_tensor,
                use_local_gate_grid=use_local_gate_grid,
                local_gate_grid=local_gate_grid,
            )
            candidates = normalize_and_prune_orbit_candidates(
                current_tensor,
                next_tensors,
                normalize_fn,
                target_tensor=target_tensor,
                keep_reducing_only=keep_reducing_only,
                orbit_keep_limit=orbit_keep_limit,
            )
            # 更新队列、路径和访问记录
            for tensor_info in candidates:
                if _timed_out():
                    print(f'[SEARCH TIMEOUT] exceeded {time_limit:.0f}s, '
                          f'fall back to unoptimized result')
                    return False
                # 标准化
                next_tensor, edge_record = tensor_info[
                    'new_tensor'], tensor_info['edge_record']
                Omega, Us = tensor_info['Omega'], tensor_info['Us']
                # 提前判断下一个节点，不用入队
                if is_target_tensor(Omega,target_tensor):
                    return level+1, back_trace[str(current_tensor)] + [edge_record] + [Us]
                    # return Omega

                hash_value = tensor_hash(Omega) # 避免重复
                if hash_value not in visited:
                    path = back_trace[str(current_tensor)] + [
                        edge_record
                    ] + [Us]
                    _record_frontier_candidate(
                        next_frontier,
                        hash_value,
                        Omega,
                        path,
                        tensor_info['entanglement_measure'],
                    )

        _enqueue_next_frontier(queue, back_trace, visited, next_frontier, frontier_cap)
        level += 1
    # 如果没有找到目标tensor
    return None


def _depth_limited_lu_dfs(
    current_tensor,
    current_path,
    path_seen,
    depth_remaining,
    local_gate_grid,
    target_tensor=None,
    use_local_gate_grid=False,
    keep_reducing_only=False,
    orbit_keep_limit=None,
    node_representation='lu',
):
    normalize_fn = _node_normalizer(node_representation)
    if is_target_tensor(current_tensor, target_tensor):
        return current_path
    if depth_remaining == 0:
        return None

    candidates = _iter_normalized_candidates(
        current_tensor,
        local_gate_grid,
        normalize_fn,
        target_tensor=target_tensor,
        use_local_gate_grid=use_local_gate_grid,
        keep_reducing_only=keep_reducing_only,
        orbit_keep_limit=orbit_keep_limit,
    )

    for tensor_info in candidates:
        Omega, Us = tensor_info['Omega'], tensor_info['Us']
        edge_record = tensor_info['edge_record']
        next_path = current_path + [edge_record] + [Us]

        if is_target_tensor(Omega, target_tensor):
            return next_path

        hash_value = tensor_hash(Omega)
        if hash_value in path_seen:
            continue

        path_seen.add(hash_value)
        result = _depth_limited_lu_dfs(
            Omega,
            next_path,
            path_seen,
            depth_remaining - 1,
            local_gate_grid,
            target_tensor=target_tensor,
            use_local_gate_grid=use_local_gate_grid,
            keep_reducing_only=keep_reducing_only,
            orbit_keep_limit=orbit_keep_limit,
            node_representation=node_representation,
        )
        path_seen.remove(hash_value)

        if result is not None:
            return result

    return None


def my_iddfs(
    initial_tensor,
    target_tensor=None,
    max_level=10,
    use_local_gate_grid=False,
    ry_angles=None,
    keep_reducing_only=False,
    orbit_keep_limit=None,
    node_representation='lu',
):
    """
    Iterative deepening DFS over LU-normalized or unchanged raw tensors.

    It keeps only the current recursion path and a path-local cycle set, so it
    uses much less memory than BFS. Entanglement orders candidates by default;
    a finite gate grid or optional pruning can still make the search incomplete.
    """
    normalize_fn = _node_normalizer(node_representation)
    Omega, Us = normalize_fn(initial_tensor)
    if is_target_tensor(Omega, target_tensor):
        return 0, [Us]

    local_gate_grid = _make_local_gate_grid(use_local_gate_grid, ry_angles)
    initial_hash = tensor_hash(Omega)

    for depth_limit in range(1, max_level + 1):
        print(f'IDDFS depth_limit:{depth_limit}')
        result_path = _depth_limited_lu_dfs(
            Omega,
            [Us],
            {initial_hash},
            depth_limit,
            local_gate_grid,
            target_tensor=target_tensor,
            use_local_gate_grid=use_local_gate_grid,
            keep_reducing_only=keep_reducing_only,
            orbit_keep_limit=orbit_keep_limit,
            node_representation=node_representation,
        )
        if result_path is not None:
            return depth_limit, result_path

    return False


def my_lu_search(
    initial_tensor,
    target_tensor=None,
    max_level=4,
    use_local_gate_grid=False,
    ry_angles=None,
    keep_reducing_only=False,
    orbit_keep_limit=None,
    frontier_cap=None,
    search_method="bfs",
    node_representation='lu',
):
    """Search LU cores (default) or raw coordinates, with the same edge set."""
    if search_method == "bfs":
        return my_bfs(
            initial_tensor,
            target_tensor=target_tensor,
            max_level=max_level,
            use_local_gate_grid=use_local_gate_grid,
            ry_angles=ry_angles,
            keep_reducing_only=keep_reducing_only,
            orbit_keep_limit=orbit_keep_limit,
            frontier_cap=frontier_cap,
            node_representation=node_representation,
        )
    if search_method == "iddfs":
        return my_iddfs(
            initial_tensor,
            target_tensor=target_tensor,
            max_level=max_level,
            use_local_gate_grid=use_local_gate_grid,
            ry_angles=ry_angles,
            keep_reducing_only=keep_reducing_only,
            orbit_keep_limit=orbit_keep_limit,
            node_representation=node_representation,
        )
    raise ValueError(f"Unknown search_method: {search_method}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Synthesize Dicke state.')
    parser.add_argument('--num_qubits', type=int, default=4, help='Number of qubits')
    parser.add_argument('--k', type=int, default=2, help='Number of excitations')
    parser.add_argument(
        '--frontier_cap',
        type=int,
        default=None,
        help='Maximum number of graph nodes kept for the next BFS level.',
    )
    parser.add_argument(
        '--node_representation', '--node-representation',
        choices=['lu', 'raw'],
        default='lu',
        help='Graph nodes: LU-normalized cores (lu) or unchanged amplitudes (raw). '
             'Raw mode with the local gate grid off has CNOT-only transitions.',
    )
    parser.add_argument(
        '--max_level', type=int, default=10,
        help='Search depth bound (BFS retains its legacy parent-level bound).',
    )
    parser.add_argument(
        '--search_method',
        choices=['bfs', 'iddfs'],
        default='bfs',
        help='Search method: bfs keeps a level frontier; iddfs uses iterative deepening DFS.',
    )
    args = parser.parse_args()
    state_vector = D_state(args.num_qubits, args.k)
    # 准备Dicke_state
    n = args.num_qubits
    k = args.k
    state = D_state(n,k).reshape((2,)*n)
    print(f'D({n},{k}):',state)
    # print(local_unitary_normalization_with_canonical(state))
    # print(f'算法结束？{my_alg(state)}')
    # BFS
    result = my_lu_search(
        state,
        max_level=args.max_level,
        frontier_cap=args.frontier_cap,
        use_local_gate_grid=False,
        search_method=args.search_method,
        node_representation=args.node_representation,
    )
    if not result:
        raise RuntimeError(
            f"No synthesis path found for node_representation={args.node_representation!r} "
            "within the current max_level/pruning settings."
        )
    level, gate_sequence = result
    print(f'CNOT数量为:{level}')


    # 转为xyz
    instructions = trans_to_xyz(gate_sequence)
    # print(instructions)

    # Create qubits
    num_qubits = n
    qubits = [QBit(i) for i in range(num_qubits)]
    circuit = QCircuit(num_qubits=num_qubits)

    # Process instructions
    process_instructions(circuit, instructions)

    qc = to_qiskit(circuit)
    print(qc)

    # Simulate the circuit
    state_vector_act = simulate_circuit(circuit)
    print("End state: ",state_vector_act)
    print("actual state: ", quantize_state(state_vector_act))

    # Verify the reconstructed state matches the target Dicke state.
    # simulate_circuit returns the Qiskit state vector. For this project's
    # tensor convention (axis 0 = most significant bit, big-endian) the index
    # ordering coincides with Qiskit's, so no bit reversal is needed here.
    # Converting each local gate strips its global phase, so the circuit
    # reproduces the state up to one overall global phase; align it before
    # comparing (global phase is physically irrelevant for state preparation).
    target = D_state(n, k).flatten()
    overlap = np.vdot(target, state_vector_act)
    aligned = state_vector_act * np.exp(-1j * np.angle(overlap))
    recon_err = np.max(np.abs(aligned - target))
    fidelity = abs(overlap)
    print("reconstruction fidelity: ", fidelity)
    print("reconstruction max error (up to global phase): ", recon_err)
    assert recon_err < 1e-6, (
        "Reconstructed state does not match the target Dicke state!"
    )


#     #保存为qasm
#     # print("writing dicke.qasm")
#     # qasm2.dump(qc, f'D({n},{k}).qasm')
