# Examples

本文件夹包含 `xyz` 算法的示例脚本与实验数据。

## 目录结构

```
example/
├── README.md
├── scripts/          # 命令行示例脚本
├── output/           # 脚本生成的 QASM 电路
├── qsp_benchmark/    # 量子态制备基准测试（数据集 + 合成 + 分析）
└── static/           # 上游仓库的历史实验数据（DATE'24 / ICCAD'24 等）
```

## 脚本（scripts/）

| 脚本 | 作用 |
|---|---|
| `synthesize_dicke.py` | 用 `prepare_state`（DATE'24 算法）合成 Dicke 态 |
| `my_alg.py` | 用 `my_exact_cnot_synthesis`（LU 轨道搜索）合成 Dicke 态，输出到 `output/` |
| `resynthesize_circuit.py` | 用 `resynthesis`（ICCAD'24 算法）重合成 QSP 电路 |
| `run_simulation.py` | 读取 QASM 文件并打印最终量子态（验证用） |
| `balancing.py` | 稀疏态合成 / 映射 / 重合成对比 demo |

用法（从项目根目录运行）：

```bash
/home/zqq/miniconda3/envs/qsp/bin/python example/scripts/synthesize_dicke.py --num_qubits 4 --k 1
/home/zqq/miniconda3/envs/qsp/bin/python example/scripts/my_alg.py --num_qubits 3 --k 1
/home/zqq/miniconda3/envs/qsp/bin/python example/scripts/run_simulation.py -f example/output/dicke_n3_k1.qasm
```

## 输出（output/）

QASM 电路文件，命名 `dicke_n{n}_k{k}[_opt{i}][_v2].qasm`：
`n` 个 qubit、`k` 个激发（Dicke 态），`_opt{i}` 为优化版本，`_v2` 为同一 (n,k) 的另一种实现。

如 `dicke_n4_k1_opt1.qasm` = 4 qubit / 1 激发的优化版电路。

## 基准测试（qsp_benchmark/）

见 [qsp_benchmark/README.md](./qsp_benchmark/README.md)。

## 历史数据（static/）

来自原 quantum-xyz 仓库的论文实验数据（DATE'24、ICCAD'24、resynthesis、RZ、zone-arch、C-vs-Python 等），仅作参考，不参与本项目算法。
