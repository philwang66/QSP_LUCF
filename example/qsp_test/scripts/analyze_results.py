#!/usr/bin/env python3
"""Count CNOT gates for the reference (Wang 2024) and the new algorithm.

Reads the synthesized circuits saved as QPY:
    new: results/circuits/qc_<dataset>/circuit_<i>.qpy
    ref: results/circuits_ref/qc_<dataset>/circuit_<i>.qpy

Both 'cx' and open-control 'cx_o0' are counted as physical CNOT gates.

Usage:
    python analyze_results.py                       # all datasets, ref vs new
    python analyze_results.py --datasets n3_m4 n4_m5
    python analyze_results.py --algo new            # only the new algorithm
    python analyze_results.py --algo ref            # only the reference
    python analyze_results.py --per-state           # print per-state CNOT
    python analyze_results.py --no-transpile      # count raw qpy (no decomposition)
"""

import argparse
import re
import sys
from pathlib import Path

from qiskit import qpy, transpile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

NEW_ROOT = FOLDER / 'results' / 'circuits'
REF_ROOT = FOLDER / 'results' / 'circuits_ref'

BASIS = ['cx', 'u']

# CNOT cost by gate name. Single-qubit gates cost 0.
# Counted explicitly so a circuit that still contains controlled rotations
# (e.g. when prepare_state was run with map_gates=False) cannot be silently
# under-counted.
CNOT_COST = {
    'cx': 1, 'cx_o0': 1,
    'cry': 2, 'crx': 2, 'crz': 2,
    'ccx': 6,            # Toffoli = 6 CNOTs
}
SINGLE_QUBIT = {
    'ry', 'rx', 'rz', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg',
    'u', 'u1', 'u2', 'u3', 'unitary', 'id', 'p', 'sx', 'sxdg',
    'measure', 'barrier', 'reset',
}


def count_cnot(qc):
    total = 0
    unknown = {}
    for name, n in qc.count_ops().items():
        if name in CNOT_COST:
            total += int(n) * CNOT_COST[name]
        elif name in SINGLE_QUBIT:
            continue
        else:
            unknown[name] = int(n)
    if unknown:
        raise ValueError(
            'count_cnot: unsupported gates %s; CNOT cost cannot be counted '
            'safely (basis decomposition to {cx,u} is on by default)' % unknown)
    return total


def collect(root, dataset, do_transpile=True):
    """Return {state_index: cnot_count} for one algorithm's dataset."""
    d = root / f'qc_{dataset}'
    if not d.exists():
        return {}
    out = {}
    for p in d.glob('circuit_*.qpy'):
        m = re.search(r'circuit_(\d+)\.qpy$', p.name)
        if not m:
            continue
        with open(p, 'rb') as f:
            qcs = qpy.load(f)
        total = 0
        for qc in qcs:
            if do_transpile:
                # opt level 0: decompose to the CX basis WITHOUT re-optimizing,
                # so the count reflects the algorithm's circuit, not Qiskit's
                # further optimization.
                qc = transpile(qc, basis_gates=BASIS, optimization_level=0)
            total += count_cnot(qc)
        out[int(m.group(1))] = total
    return out


def available_datasets():
    names = set()
    for root in (NEW_ROOT, REF_ROOT):
        if root.exists():
            names |= {d.name[3:] for d in root.iterdir()
                      if d.is_dir() and d.name.startswith('qc_')}
    return sorted(names)


def main():
    ap = argparse.ArgumentParser(
        description='Count CNOT gates for the reference and new algorithms.')
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--all', action='store_true',
                    help='all datasets that have saved circuits')
    ap.add_argument('--algo', choices=['both', 'new', 'ref'], default='both')
    ap.add_argument('--per-state', action='store_true')
    ap.add_argument('--no-transpile', action='store_true',
                    help='disable transpile-to-{cx,u} before counting '
                         '(default: decompose to {cx,u}, which is safer)')
    args = ap.parse_args()

    if args.datasets:
        datasets = args.datasets
    elif args.all:
        datasets = available_datasets()
    else:
        datasets = available_datasets()

    if args.algo == 'both':
        print('%-10s %5s | %9s %9s %8s %8s | %s' % (
            'dataset', 'n', 'ref CNOT', 'new CNOT', 'delta', 'delta%',
            'improved/same/worse'), flush=True)
    else:
        print('%-10s %5s | %9s %9s | %s' % (
            'dataset', 'n', 'states', 'CNOT', 'avg'), flush=True)
    print('-' * 88, flush=True)

    t_ref = t_new = t_imp = t_same = t_wor = t_states = 0
    do_transpile = not args.no_transpile

    for ds in datasets:
        n_q = int(ds.split('_')[0][1:]) if ds.startswith('n') else -1
        new_c = collect(NEW_ROOT, ds, do_transpile)
        ref_c = collect(REF_ROOT, ds, do_transpile)

        if args.algo == 'new':
            if not new_c:
                continue
            tot = sum(new_c.values())
            print('%-10s %5d | %9d %9d | %.2f' % (
                ds, n_q, len(new_c), tot, tot / len(new_c)), flush=True)
            if args.per_state:
                for i in sorted(new_c):
                    print('   [%3d] CNOT=%d' % (i, new_c[i]))
            continue
        if args.algo == 'ref':
            if not ref_c:
                continue
            tot = sum(ref_c.values())
            print('%-10s %5d | %9d %9d | %.2f' % (
                ds, n_q, len(ref_c), tot, tot / len(ref_c)), flush=True)
            if args.per_state:
                for i in sorted(ref_c):
                    print('   [%3d] CNOT=%d' % (i, ref_c[i]))
            continue

        # both
        idx = sorted(set(new_c) & set(ref_c))
        if not idx:
            have = []
            if ref_c:
                have.append('ref=%d' % sum(ref_c.values()))
            if new_c:
                have.append('new=%d' % sum(new_c.values()))
            print('%-10s %5d | (no common circuits; %s)' % (
                ds, n_q, ', '.join(have) if have else 'none'), flush=True)
            continue
        rt = sum(ref_c[i] for i in idx)
        nt = sum(new_c[i] for i in idx)
        imp = sum(1 for i in idx if new_c[i] < ref_c[i])
        same = sum(1 for i in idx if new_c[i] == ref_c[i])
        wor = sum(1 for i in idx if new_c[i] > ref_c[i])
        d = nt - rt
        pct = 100.0 * d / rt if rt else 0.0
        print('%-10s %5d | %9d %9d %+8d %+7.1f%% | %d/%d/%d  (n=%d)' % (
            ds, n_q, rt, nt, d, pct, imp, same, wor, len(idx)), flush=True)
        if args.per_state:
            for i in idx:
                print('   [%3d] ref=%d new=%d %+d' % (i, ref_c[i], new_c[i],
                                                      new_c[i] - ref_c[i]))
        t_ref += rt
        t_new += nt
        t_imp += imp
        t_same += same
        t_wor += wor
        t_states += len(idx)

    print('-' * 88, flush=True)
    if args.algo == 'both' and t_states:
        print('TOTAL(%d paired states): ref=%d new=%d delta=%+d (%+.2f%%)' % (
            t_states, t_ref, t_new, t_new - t_ref,
            100.0 * (t_new - t_ref) / t_ref), flush=True)
        print('per-state: improved=%d same=%d WORSE=%d' % (
            t_imp, t_same, t_wor), flush=True)
    print('note: CNOT cost = cx/cx_o0 (1) + cry/crx/crz (2) + ccx (6); '
          'unknown multi-controlled gates raise instead of under-counting'
          + (' [raw qpy, no decomposition]' if args.no_transpile else ''),
          flush=True)


if __name__ == '__main__':
    main()
