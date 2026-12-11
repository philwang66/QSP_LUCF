#!/usr/bin/env python3
"""Compare reference (Wang 2024) vs new algorithm CNOT, from saved qpy circuits.

Usage:
    python compare_ref_new.py                       # all datasets with both sets
    python compare_ref_new.py --datasets n3_m4 n4_m5
    python compare_ref_new.py --per-state           # also print per-state rows
"""

import argparse
import re
from pathlib import Path

from qiskit import qpy

BASE = Path('/home/zqq/workspace/SCMPA/q-xyz/example/qsp_test/results')
REF = BASE / 'circuits_ref'
NEW = BASE / 'circuits'
CNOT = ('cx', 'cx_o0')


def count_dir(d):
    out = {}
    for p in d.glob('circuit_*.qpy'):
        m = re.search(r'circuit_(\d+)\.qpy$', p.name)
        with open(p, 'rb') as f:
            qc = qpy.load(f)[0]
        out[int(m.group(1))] = sum(qc.count_ops().get(n, 0) for n in CNOT)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--per-state', action='store_true')
    args = ap.parse_args()

    if args.datasets:
        names = args.datasets
    else:
        ref_set = {d.name[3:] for d in REF.iterdir() if d.is_dir()}
        new_set = {d.name[3:] for d in NEW.iterdir() if d.is_dir()}
        names = sorted(ref_set & new_set)

    print('%-10s %5s | %10s %10s %8s %8s | %s' % (
        'dataset', 'n', 'ref total', 'new total', 'delta', 'delta%',
        'improved/same/worse'), flush=True)
    print('-' * 95, flush=True)

    t_r = t_n = t_imp = t_same = t_wor = t_st = 0
    for ds in names:
        rc = count_dir(REF / f'qc_{ds}')
        nc = count_dir(NEW / f'qc_{ds}')
        idx = sorted(set(rc) & set(nc))
        if not idx:
            print('%-10s  (no common circuits)' % ds)
            continue
        rt = sum(rc[i] for i in idx)
        nt = sum(nc[i] for i in idx)
        imp = sum(1 for i in idx if nc[i] < rc[i])
        same = sum(1 for i in idx if nc[i] == rc[i])
        wor = sum(1 for i in idx if nc[i] > rc[i])
        n_q = int(ds.split('_')[0][1:])
        d = nt - rt
        pct = 100.0 * d / rt if rt else 0.0
        print('%-10s %5d | %10d %10d %+8d %+7.1f%% | %d/%d/%d  (n=%d)' % (
            ds, n_q, rt, nt, d, pct, imp, same, wor, len(idx)), flush=True)
        t_r += rt
        t_n += nt
        t_imp += imp
        t_same += same
        t_wor += wor
        t_st += len(idx)
        if args.per_state:
            for i in idx:
                print('   [%3d] ref=%d new=%d %+d' % (i, rc[i], nc[i], nc[i] - rc[i]))

    print('-' * 95, flush=True)
    print('TOTAL(%d paired states): ref=%d new=%d delta=%+d (%+.2f%%)' % (
        t_st, t_r, t_n, t_n - t_r, 100.0 * (t_n - t_r) / t_r), flush=True)
    print('per-state: improved=%d same=%d WORSE=%d' % (t_imp, t_same, t_wor), flush=True)


if __name__ == '__main__':
    main()
