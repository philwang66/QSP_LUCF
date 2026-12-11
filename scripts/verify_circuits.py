#!/usr/bin/env python3
"""Verify synthesized circuits reproduce the target states.

Reads a benchmark dataset (pkl) and the corresponding generated circuits (qpy),
simulates each circuit, and checks the output state matches the (normalized)
target state up to a global phase.

Usage:
    python verify_circuits.py --dataset n5_m5                  # 全部 100 个态
    python verify_circuits.py --dataset n5_m5 --index 0 3 7    # 只检查指定态
    python verify_circuits.py --dataset n3_m4 --tol 1e-8
    python verify_circuits.py --dataset n4_m8 --no-assert      # 只报告, 不报错退出
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy
from qiskit.quantum_info import Statevector

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../SCMPA/q-xyz
FOLDER = Path(__file__).resolve().parents[1]         # example/
sys.path.append(str(PROJECT_ROOT))

DATA_DIR = FOLDER / 'qsp_test' / 'datasets'
CIRC_DIR = FOLDER / 'qsp_test' / 'results' / 'circuits'


def load_targets(dataset):
    with open(DATA_DIR / f'{dataset}.pkl', 'rb') as f:
        states = pickle.load(f)
    return [np.asarray(s, dtype=float) for s in states]


def simulate(qc):
    qc.remove_final_measurements(inplace=True)   # 兼容含 measure 的电路
    return Statevector(qc).data


def compare(sv, target):
    target = target / np.linalg.norm(target)      # pkl 中的态未归一化
    overlap = np.vdot(target, sv)
    aligned = sv * np.exp(-1j * np.angle(overlap))  # 对齐整体相位
    max_err = float(np.max(np.abs(aligned - target)))
    fidelity = float(abs(overlap))
    return fidelity, max_err


def main():
    parser = argparse.ArgumentParser(
        description='Verify qpy circuits reproduce the pkl target states.')
    parser.add_argument('--dataset', required=True,
                        help='dataset id, e.g. n5_m5')
    parser.add_argument('--index', type=int, nargs='*', default=None,
                        help='state indices to check; default = all')
    parser.add_argument('--tol', type=float, default=1e-6,
                        help='max allowed reconstruction error (default 1e-6)')
    parser.add_argument('--no-assert', action='store_true',
                        help='report only; do not exit with error on failures')
    args = parser.parse_args()

    targets = load_targets(args.dataset)
    circ_dir = CIRC_DIR / f'qc_{args.dataset}'
    if not circ_dir.exists():
        raise FileNotFoundError(f'circuit directory not found: {circ_dir}')

    indices = list(range(len(targets))) if args.index is None else args.index
    n_fail = 0
    for i in indices:
        qpy_path = circ_dir / f'circuit_{i}.qpy'
        if not qpy_path.exists():
            print(f'[{i}] MISSING circuit: {qpy_path}')
            n_fail += 1
            continue
        with open(qpy_path, 'rb') as f:
            qc = qpy.load(f)[0]
        sv = simulate(qc)
        if sv.size != targets[i].size:
            print(f'[{i}] SIZE MISMATCH: circuit dim {sv.size} vs target {targets[i].size}')
            n_fail += 1
            continue
        fid, err = compare(sv, targets[i])
        ok = err < args.tol
        if not ok:
            n_fail += 1
        print(f'[{i}] fidelity={fid:.10f} max_err={err:.2e} {"OK" if ok else "FAIL"}')

    print(f'\nsummary: {len(indices)} states checked, {n_fail} failed (tol={args.tol})')
    if n_fail and not args.no_assert:
        sys.exit(1)


if __name__ == '__main__':
    main()
