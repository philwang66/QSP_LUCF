import numpy as np
import random
from typing import List
import sys
sys.path.append('/home/zqq/workspace/q-xyz')
from xyz.circuit.qstate import QState
from xyz import quantize_state
def generate_fixed_dataset(
    num_qubit: int,
    sparsity: int,
    dataset_size: int,
    random_coefficients: bool = False,
    seed: int = 42  # 设置随机种子，确保可重复性
) -> List[QState]:
    """
    生成一个固定的随机量子态数据集
    
    Args:
        num_qubit: 量子比特数
        sparsity: 支持集大小
        dataset_size: 数据集大小
        random_coefficients: 是否使用随机幅度
        seed: 随机种子
    
    Returns:
        List[QState]: 量子态列表
    """
    # 设置随机种子
    np.random.seed(seed)
    random.seed(seed)
    
    dataset = []
    for _ in range(dataset_size):
        # 生成随机态
        if random_coefficients:
            state_array = [0 for i in range((2**num_qubit) - sparsity)] + [
                random.random() for i in range(sparsity)
            ]
        else:
            state_array = [0 for i in range((2**num_qubit) - sparsity)] + [
                1 for i in range(sparsity)
            ]
        np.random.shuffle(state_array)
        
        # 转换为QState并添加到数据集
        # qstate = quantize_state(state_array)
        dataset.append(state_array)
    
    return dataset

# 使用示例
if __name__ == "__main__":
    # 生成数据集
    num_qubit = 4
    sparsity = 5
    dataset = generate_fixed_dataset(
        num_qubit=num_qubit,      # 3个量子比特
        sparsity=sparsity,       # 支持集大小为4
        dataset_size=100, # 生成100个量子态
        random_coefficients=True,  # 使用随机幅度
        seed=77           # 固定随机种子
    )
    
    # 保存数据集（可选）
    import pickle
    with open(f"r{num_qubit}{sparsity}-2.pkl", "wb") as f:
        pickle.dump(dataset, f)
    
    # 加载数据集（可选）
    with open(f"r{num_qubit}{sparsity}-2.pkl", "rb") as f:
        loaded_dataset = pickle.load(f)