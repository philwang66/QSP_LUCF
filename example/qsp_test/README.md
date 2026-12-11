# qsp_benchmark — 量子态制备基准测试

对 `xyz.prepare_state` 合成管线做基准测试：用随机稀疏态数据集生成电路，统计 CNOT 数并验证保真度。

## 目录结构

```
qsp_benchmark/
├── README.md
├── datasets/     # 输入数据集（.pkl）
├── results/
│   ├── circuits/ # 每个数据集的合成电路（.qpy），qc_<name>/
│   └── metrics/  # 指标：<name>.csv / <name>.txt（每行 n_cnot l_cnot）
├── scripts/      # 运行脚本
└── archive/      # 已删除文件的备份（参数优化算法、旧脚本等）
```

## 数据集命名

`n{n}_m{m}[-v{k}].pkl`

- `n` = qubit 数，`m` = 非零振幅数（稀疏度）
- 可选变体后缀 `v{k}`，如 `n4_m5_v2` 是 4 qubit / 5 稀疏的另一个随机版本
- 每个文件含 100 个态；每个态是 `2**n` 个实振幅的列表，系数随机、**未归一化**（脚本运行时会自动归一化）

当前数据集：`n3_m3, n3_m4, n4_m4, n4_m5, n4_m5_v2, n4_m6, n4_m7, n4_m8, n5_m5 … n5_m16, n6_m6`。

旧命名对照（仅供参考，旧文件已归档在 `archive/`）：

| 旧名 | 新名 |
|---|---|
| r33 | n3_m3 |
| r45 | n4_m5 |
| r45-2 | n4_m5_v2 |
| r516 | n5_m16 |
| r66 | n6_m6 |

## 用法

### 1. 跑基准（合成电路 + 验证保真度）

```bash
cd /home/zqq/workspace/SCMPA/q-xyz
/home/zqq/miniconda3/envs/qsp/bin/python example/qsp_benchmark/scripts/run_benchmark.py --dataset n3_m3
/home/zqq/miniconda3/envs/qsp/bin/python example/qsp_benchmark/scripts/run_benchmark.py --dataset n5_m10 --limit 5
/home/zqq/miniconda3/envs/qsp/bin/python example/qsp_benchmark/scripts/run_benchmark.py --dataset n4_m5_v2 --no-save-qpy
```

输出：

- `results/circuits/qc_n3_m3/circuit_{i}.qpy`（每态一个电路）
- `results/metrics/n3_m3.csv`（index, n_cnot, l_cnot, fidelity, max_err）
- `results/metrics/n3_m3.txt`（兼容旧格式：每行 `n_cnot l_cnot`）

### 2. 生成数据集

```bash
python example/qsp_benchmark/scripts/generate_dataset.py --num-qubits 4 --sparsity 5 \
    --size 100 --seed 77 --output datasets/n4_m5_v2.pkl
```

### 3. 统计 transpile 前后 CNOT 数

```bash
python example/qsp_benchmark/scripts/analyze_results.py --dataset n5_m8
python example/qsp_benchmark/scripts/analyze_results.py --dataset n5_m8 --pad-to 100
```

## 重构说明

- 原 `example/aaa`（命名随意）已重命名为本文件夹 `qsp_benchmark`
- 数据集由 `r{n}{m}` 改为 `n{n}_m{m}`，n/m 含义一目了然
- 旧 13 个 `r*.py` + `test.py` + `a.py` + `r516.py` 合并为 `scripts/run_benchmark.py`
- 参数优化算法文件（`ai_optimize.py` / `qsp_torch.py` / `qsp_torch.ipynb`）已删除（备份在 `archive/`）
- 无用文件（`qsp_db_*.pkl`、`__pycache__`）已归档/删除
- 脚本路径由硬编码改为从脚本位置推导（`FOLDER = parents[1]`）

## 注意

- `datasets/n4_m5_v2.pkl` 为 4 qubit/5 稀疏的官方版本，内容与 `/home/zqq/workspace/benchmark/qsp/r45-2.pkl` 一致
- 原本地 `benchmark/r45-2.pkl`（另一变体）在迁移中因同名覆盖丢失，若确实需要可用 `generate_dataset.py` 重新生成（随机种子未知，无法保证逐位一致）
