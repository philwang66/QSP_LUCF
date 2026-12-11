import copy
import numpy as np
from scipy.linalg import svd, eigh, qr
from xyz.circuit import get_ap_ry_angles, QCircuit, QState, RY, X

def mode_unfold(tensor, mode):
    """将张量沿指定模式展开为矩阵"""
    return np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1))

def local_unitary_normalization_with_degeneracy(tensor, tol=1e-8):
    """
    考虑退化（重复特征值）情况
    处理任意比特数，且考虑特征值退化的局部酉归一化。
    输入：张量
    输出：核心张量 Omega 和局部酉变换 Us
    """
    n_qubits = len(tensor.shape)
    Us = []

    for mode in range(n_qubits):
        unfolded = mode_unfold(tensor, mode)
        gram_matrix = unfolded @ unfolded.conj().T  # Gram矩阵

        # 特征值分解
        eigenvalues, eigenvectors = eigh(gram_matrix)

        # 降序排列
        idx = np.argsort(-np.real(eigenvalues))
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # 检查退化情况，按特征值分组
        U = np.zeros_like(eigenvectors, dtype=complex)
        i = 0
        while i < len(eigenvalues):
            # 查找所有相近的特征值（退化子空间）
            j = i
            while j+1 < len(eigenvalues) and np.abs(eigenvalues[j+1] - eigenvalues[i]) < tol:
                j += 1

            # 对退化子空间的特征向量正交化
            subspace = eigenvectors[:, i:j+1]
            Q, _ = qr(subspace, mode='economic')  # QR正交化
            U[:, i:j+1] = Q

            i = j + 1

        Us.append(U)

    # 组合整体U矩阵
    total_U = Us[0]
    for U in Us[1:]:
        total_U = np.kron(total_U, U)

    # 作用归一化
    tensor_flat = tensor.flatten()
    Omega_flat = np.linalg.inv(total_U) @ tensor_flat
    Omega = Omega_flat.reshape(tensor.shape)

    # 最后标准化相位
    Omega = normalize_phases(Omega)

    return Omega, Us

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

def is_multiple_of_2pi(x, tol=1e-10):
    """判断 x 是否是 2π 的倍数,tol 是允许的误差"""
    remainder = np.abs(np.mod(x, 2 * np.pi))  # 计算 x 对 2π 取模的余数
    return np.isclose(remainder, 0, atol=tol) or np.isclose(remainder, 2 * np.pi, atol=tol)

def qstate_to_tensor(state: QState) -> np.ndarray:
    """
    Convert QState to a np.array with shape [2, 2, ..., 2].

    :param state: QState object
    :type state: QState
    :return: np.array with shape [2, 2, ..., 2]
    :rtype: np.ndarray
    """
    num_qubits = state.num_qubits
    array = np.zeros(2**num_qubits, dtype=complex)
    for index, weight in state.index_to_weight.items():
        array[index] = weight

    # Reshape the array to [2, 2, ..., 2]
    reshaped_array = array.reshape((2,) * num_qubits)
    return reshaped_array

def my_reduction(circuit: QCircuit, state: QState):
    gates = []
    new_state = copy.deepcopy(state)

    cur_tensor = qstate_to_tensor(state)
    # print(cur_tensor)
    Omega, Us = local_unitary_normalization_with_degeneracy(cur_tensor)
    # Omega = abs(Omega)
    # print(Omega,'-'*100)
    for qubit_idx,gate in enumerate(reversed(Us)):
        qubit_idx = state.num_qubits - qubit_idx -1 # 注意反向
        theta, need_cnot = decompose_real_unitary(gate)
        if need_cnot:
            gate = X(circuit.qubit_at(qubit_idx))
            gates.append(gate)
            new_state = gate.apply(new_state)
        if not is_multiple_of_2pi(theta):
            gate = RY(theta,circuit.qubit_at(qubit_idx))
            gates.append(gate)
            new_state = gate.conjugate().apply(new_state)

    return new_state, gates
