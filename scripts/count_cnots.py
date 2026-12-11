#!/usr/bin/env python3
"""Count total CNOT gates across completed synthesized circuits.

Reads every circuit_*.qpy in results/circuits/qc_<dataset>/ and counts the
two-qubit CNOT gates (both normal 'cx' and open-control 'cx_o0', which are
both physical CNOTs).

Usage:
    python count_cnots.py --datasets n5_m5              # 单个数据集
    python count_cnots.py --datasets n4_m8 n5_m5 n5_m6  # 多个数据集
    python count_cnots.py --all                          # 全部有电路的数据集
    python count_cnots.py --datasets n5_m5 --per-state   # 打印逐态 CNOT 数
"""

import argparse
import sys
from pathlib import Path

from qiskit import qpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

CIRC_ROOT = FOLDER / 'qsp_test' / 'results' / 'circuits'

# 物理上都是 CNOT: 普通 cx 与 open-control 翻转控制态的 cx_o0
CNOT_NAMES = ('cx', 'cx_o0')


def count_cnot(qc):
    ops = qc.count_ops()
    return sum(ops.get(name, 0) for name in CNOT_NAMES)


def analyze_dataset(dataset):
    d = CIRC_ROOT / f'qc_{dataset}'
    if not d.exists():
        raise FileNotFoundError(f'circuit directory not found: {d}')
    qpy_files = sorted(d.glob('circuit_*.qpy'))
    counts = []
    for p in qpy_files:
        with open(p, 'rb') as f:
            qcs = qpy.load(f)
        counts.append(sum(count_cnot(qc) for qc in qcs))
    return qpy_files, counts


def main():
    parser = argparse.ArgumentParser(
        description='Count total CNOT gates in completed circuits.')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='dataset ids, e.g. n5_m5')
    parser.add_argument('--all', action='store_true',
                        help='count every dataset that has circuits')
    parser.add_argument('--per-state', action='store_true',
                        help='print per-state CNOT counts')
    args = parser.parse_args()

    if args.all:
        datasets = sorted(d.name[3:] for d in CIRC_ROOT.iterdir()
                          if d.is_dir() and d.name.startswith('qc_'))
    else:
        if not args.datasets:
            parser.error('please provide --datasets or --all')
        datasets = args.datasets

    print('%-10s %5s | %8s | %9s | %8s | %9s | %8s' % (
        '数据集', 'n', '文件数', 'CNOT总数', '平均', 'min', 'max'))
    print('-' * 72)

    grand_total = 0
    grand_files = 0
    for ds in datasets:
        files, counts = analyze_dataset(ds)
        n_files = len(counts)
        if n_files == 0:
            print('%-10s %5s | %8d | %9s |' % (ds, '-', 0, 'N/A'))
            continue
        n_q = int(ds.split('_')[0][1:])
        total = sum(counts)
        avg = total / n_files
        mn, mx = min(counts), max(counts)
        grand_total += total
        grand_files += n_files
        print('%-10s %5d | %8d | %9d | %8.2f | %9d | %8d' % (
            ds, n_q, n_files, total, avg, mn, mx))
        if args.per_state:
            for i, c in enumerate(counts):
                print('    [%3d] CNOT=%d' % (i, c))

    print('-' * 72)
    print('TOTAL: %d circuits, %d CNOT gates' % (grand_files, grand_total))


if __name__ == '__main__':
    main()
