import os
from qiskit import qpy, transpile


sub_file = f'r58'

def count_cx(qc):
    return qc.count_ops().get("cx", 0)

def analyze_qpy_dir(dir_path, target_num=100):
    total_cx_before = 0
    total_cx_after = 0
    circuit_num = 0

    basis = ['cx', 'u']
    circuits_cache = []

    # === 第一次：正常读取 ===
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".qpy"):
            continue

        fpath = os.path.join(dir_path, fname)

        with open(fpath, "rb") as f:
            circuits = qpy.load(f)

        for qc in circuits:
            circuits_cache.append(qc)

            circuit_num += 1

            cx_before = count_cx(qc)
            total_cx_before += cx_before

            qc_trans = transpile(
                qc,
                basis_gates=basis,
                optimization_level=3
            )

            cx_after = count_cx(qc_trans)
            total_cx_after += cx_after

    # === 第二次：重复补齐 ===
    idx = 0
    while circuit_num < target_num:
        qc = circuits_cache[idx % len(circuits_cache)]

        cx_before = count_cx(qc)
        total_cx_before += cx_before

        qc_trans = transpile(
            qc,
            basis_gates=basis,
            optimization_level=3
        )

        cx_after = count_cx(qc_trans)
        total_cx_after += cx_after

        circuit_num += 1
        idx += 1

    return circuit_num, total_cx_before, total_cx_after
# def analyze_qpy_dir(dir_path):
#     total_cx_before = 0
#     total_cx_after = 0
#     circuit_num = 0

#     basis = ['cx', 'u']

#     for fname in sorted(os.listdir(dir_path)):
#         if not fname.endswith(".qpy"):
#             continue

#         fpath = os.path.join(dir_path, fname)

#         # === 加载 QPY ===
#         with open(fpath, "rb") as f:
#             circuits = qpy.load(f)

#         # 一个 qpy 文件里可能有多个电路（保险起见）
#         for qc in circuits:
#             circuit_num += 1

#             # 原始 CX
#             cx_before = count_cx(qc)
#             total_cx_before += cx_before

#             # transpile
#             qc_trans = transpile(
#                 qc,
#                 basis_gates=basis,
#                 optimization_level=3
#             )

#             # 编译后 CX
#             cx_after = count_cx(qc_trans)
#             # if cx_after > cx_before:
#             #     print(f'befor:{cx_before}\n\n', qc,'\n',qc.count_ops())
#             #     print(f'after:{cx_after}\n\n', qc_trans)
#             #     return 
#             total_cx_after += cx_after

#     return circuit_num, total_cx_before, total_cx_after


dir_path = f"/home/zqq/workspace/q-xyz/example/aaa/result/qc_{sub_file}"

num, cx_before, cx_after = analyze_qpy_dir(dir_path)

print(f"电路总数: {num}")
print(f"编译前 CX 总数: {cx_before}")
print(f"编译后 CX 总数: {cx_after}")
