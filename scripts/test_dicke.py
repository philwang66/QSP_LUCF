#!/usr/bin/env python3
"""Test prepare_state on Dicke states D(n, k).

Default scope (corrected): n in {3, 4, 5, 6}, k in 1 .. floor(n/2).
By Dicke symmetry D(n, n-k) = X^{otimes n} D(n, k), so the remaining
excitation counts are obtained by appending an X gate on every qubit.

For each case:
  - prepare_state -> circuit
  - simulate and verify the output matches D(n,k) (up to a global phase)
  - verify the complement relation: circuit + X on all qubits == D(n, n-k)
  - report CNOT count / depth

Usage:
    python test_dicke.py                        # n=3..6; k=1..ceil(n/2)
    python test_dicke.py --n 4                  # 只测 n=4
    python test_dicke.py --n 4 5 --k 2          # 指定 k
    python test_dicke.py --time-limit 600       # 每个 case 搜索上限(秒)
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from xyz import prepare_state, simulate_circuit, to_qiskit
from xyz.circuit import X, QCircuit
from xyz.circuit.qstate import D_state

OUT_ROOT = FOLDER / 'qsp_test' / 'results' / 'dicke'


def prepare_and_verify(n, k, time_limit):
    target = D_state(n, k)
    circuit = prepare_state(target, verbose_level=0,
                            search_time_limit=time_limit)

    sv = simulate_circuit(circuit)
    overlap = np.vdot(target, sv)
    aligned = sv * np.exp(-1j * np.angle(overlap))
    fid = abs(overlap)
    err = float(np.max(np.abs(aligned - target)))
    nc = circuit.get_cnot_cost()
    lc = circuit.get_level()

    # 保存电路
    d = OUT_ROOT / f'n{n}_k{k}'
    d.mkdir(parents=True, exist_ok=True)
    qc = to_qiskit(circuit)
    with open(d / 'circuit_0.qpy', 'wb') as f:
        qpy.dump(qc, f)

    # 补足验证: 电路后加全 X 门 -> D(n, n-k)
    qc2 = QCircuit(n)
    qc2.add_gates(circuit.get_gates())
    for i in range(n):
        qc2.add_gate(X(target_qubit=qc2.qubit_at(i)))
    sv2 = simulate_circuit(qc2)
    comp = D_state(n, n - k)
    ov2 = np.vdot(comp, sv2)
    a2 = sv2 * np.exp(-1j * np.angle(ov2))
    err_comp = float(np.max(np.abs(a2 - comp)))

    return dict(n=n, k=k, nc=nc, lc=lc, fid=fid, err=err, err_comp=err_comp)


def default_ks(n):
    return list(range(1, n // 2 + 1))


def main():
    parser = argparse.ArgumentParser(
        description='Test Dicke state preparation with prepare_state.')
    parser.add_argument('--n', type=int, nargs='+', default=[3, 4, 5, 6],
                        help='qubit counts to test (default 3 4 5 6)')
    parser.add_argument('--k', type=int, nargs='+', default=None,
                        help='excitation counts; default = 1..floor(n/2)')
    parser.add_argument('--time-limit', type=float, default=1800,
                        help='per-case search time limit in seconds (default 1800)')
    parser.add_argument('--tol', type=float, default=1e-6)
    args = parser.parse_args()

    cases = []
    for n in args.n:
        ks = args.k if args.k is not None else default_ks(n)
        for k in ks:
            cases.append((n, k))

    print('%-8s %-8s | %-6s %-6s | %-12s %-10s | %-8s' % (
        'n', 'k', 'CNOT', 'depth', 'fidelity', 'max_err', 'comp_err'), flush=True)
    print('-' * 78, flush=True)

    n_fail = 0
    for n, k in cases:
        r = prepare_and_verify(n, k, args.time_limit)
        ok = r['err'] < args.tol and r['err_comp'] < args.tol
        if not ok:
            n_fail += 1
        print('n=%-4d k=%-4d | %-6d %-6d | %-12.10f %-10.2e | %-8.2e %s' % (
            r['n'], r['k'], r['nc'], r['lc'], r['fid'], r['err'],
            r['err_comp'], 'OK' if ok else 'FAIL'), flush=True)

    print('-' * 78, flush=True)
    print('summary: %d cases checked, %d failed' % (len(cases), n_fail), flush=True)
    print('circuits saved under:', OUT_ROOT, flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == '__main__':
    main()
