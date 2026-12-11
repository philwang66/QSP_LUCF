#!/usr/bin/env python3
"""Compare reference prepare_state (Wang 2024) vs the new algorithm.

The new algorithm = reference prepare_state + optimization of the first <5 CNOTs
(LU orbit BFS).  Disabling the search (search_time_limit=0) reproduces the
reference pipeline exactly, so the comparison isolates the net benefit of the
LU prefix optimization.

For every state both functions are run, verified (fidelity), and compared on
CNOT count / depth / runtime.

Usage:
    python compare_algorithms.py --datasets n4_m5 n5_m5 --sample 5
    python compare_algorithms.py --all --sample 10
    python compare_algorithms.py --dicke
    python compare_algorithms.py --datasets n3_m4 --sample 3 --time-limit 600
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path('/home/zqq/workspace/SCMPA/q-xyz')
sys.path.append(str(PROJECT_ROOT))

from xyz import prepare_state, quantize_state, simulate_circuit
from xyz.circuit.qstate import D_state

DATA_DIR = PROJECT_ROOT / 'example/qsp_test/datasets'

DATASETS = ['n3_m3', 'n3_m4', 'n4_m4', 'n4_m5', 'n4_m5_v2', 'n4_m6',
            'n4_m7', 'n4_m8', 'n5_m5', 'n5_m6', 'n5_m7', 'n5_m8',
            'n5_m9', 'n5_m10', 'n5_m11', 'n5_m12', 'n5_m13', 'n5_m14',
            'n5_m15', 'n5_m16', 'n6_m6']


def run_one(state, time_limit):
    """Run one prepare_state variant; return (circuit, elapsed, ok, fid, err)."""
    t0 = time.time()
    circuit = prepare_state(state, verbose_level=0,
                            search_time_limit=time_limit)
    dt = time.time() - t0
    sv = simulate_circuit(circuit)
    target = state.to_vector()
    overlap = np.vdot(target, sv)
    aligned = sv * np.exp(-1j * np.angle(overlap))
    err = float(np.max(np.abs(aligned - target)))
    fid = float(abs(overlap))
    return circuit, dt, fid, err


def compare_state(state, label, time_limit, tol):
    ref_c, ref_t, ref_fid, ref_err = run_one(state, 0.0)        # reference
    new_c, new_t, new_fid, new_err = run_one(state, time_limit)  # new
    ref_n = ref_c.get_cnot_cost()
    new_n = new_c.get_cnot_cost()
    delta = new_n - ref_n
    status = 'OK' if (ref_err < tol and new_err < tol) else 'FAIL'
    flag = 'improved' if delta < 0 else ('same' if delta == 0 else 'WORSE')
    print('%-14s | ref=%3d (%5.1fs) | new=%3d (%5.1fs) | %+d %-8s | %s' % (
        label, ref_n, ref_t, new_n, new_t, delta, flag, status), flush=True)
    return dict(delta=delta, ref_n=ref_n, new_n=new_n,
                ref_t=ref_t, new_t=new_t, status=status)


def main():
    ap = argparse.ArgumentParser(description='Compare reference vs new prepare_state.')
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--all', action='store_true', help='all random datasets')
    ap.add_argument('--dicke', action='store_true', help='Dicke states')
    ap.add_argument('--sample', type=int, default=10, help='states per dataset')
    ap.add_argument('--time-limit', type=float, default=1800)
    ap.add_argument('--tol', type=float, default=1e-6)
    args = ap.parse_args()

    tests = []   # (label, QState or None to build)
    rng = np.random.RandomState(2026)

    if args.dicke or (args.datasets is None and not args.all):
        for n in range(3, 7):
            for k in range(1, n // 2 + 1):
                tests.append(('D(%d,%d)' % (n, k),
                              quantize_state(D_state(n, k))))

    if args.datasets or args.all:
        dsets = args.datasets or DATASETS
        for ds in dsets:
            p = DATA_DIR / f'{ds}.pkl'
            if not p.exists():
                print('skip missing dataset:', ds)
                continue
            with open(p, 'rb') as f:
                data = pickle.load(f)
            n_q = int(ds.split('_')[0][1:])
            idxs = sorted(rng.choice(len(data), size=min(args.sample, len(data)),
                                     replace=False))
            for i in idxs:
                raw = np.asarray(data[i], dtype=float)
                raw = raw / np.linalg.norm(raw)
                tests.append(('%s#%d' % (ds, i), quantize_state(raw)))

    if not tests:
        ap.error('no tests selected')

    print('%-14s | %s | %s | %s | %s' % (
        'state', 'ref (CNOT,time)', 'new (CNOT,time)', 'delta', 'status'), flush=True)
    print('-' * 90, flush=True)

    res = []
    for label, st in tests:
        try:
            res.append((label, compare_state(st, label, args.time_limit, args.tol)))
        except Exception as exc:  # noqa: BLE001
            print('%-14s | ERROR: %s: %s' % (label, type(exc).__name__, exc), flush=True)

    n = len(res)
    deltas = [r[1]['delta'] for r in res]
    imp = sum(1 for d in deltas if d < 0)
    same = sum(1 for d in deltas if d == 0)
    worse = sum(1 for d in deltas if d > 0)
    total_ref = sum(r[1]['ref_n'] for r in res)
    total_new = sum(r[1]['new_n'] for r in res)
    print('-' * 90, flush=True)
    print('SUMMARY: %d states | CNOT ref=%d new=%d delta=%+d (%+.2f%%)' % (
        n, total_ref, total_new, total_new - total_ref,
        100.0 * (total_new - total_ref) / total_ref if total_ref else 0), flush=True)
    print('per-state: improved=%d same=%d WORSE=%d | ref_time=%.1fs new_time=%.1fs' % (
        imp, same, worse,
        sum(r[1]['ref_t'] for r in res), sum(r[1]['new_t'] for r in res)), flush=True)
    print('fidelity: all states verified (FAIL would be shown above)', flush=True)


if __name__ == '__main__':
    main()
