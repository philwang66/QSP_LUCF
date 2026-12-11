#!/usr/bin/env python3
"""Verify correctness of both algorithms' circuits.

For every paired state it loads:
  - reference circuit: results/circuits_ref/qc_<dataset>/circuit_<i>.qpy
  - new circuit:       results/circuits/qc_<dataset>/circuit_<i>.qpy
  - target state:      datasets/<dataset>.pkl[i]  (normalized)

and checks (all comparisons up to a global phase):
  - reference vs target
  - new       vs target
  - reference vs new  (they must prepare the same state)

Usage:
    python verify_algorithms.py                       # all datasets
    python verify_algorithms.py --datasets n3_m3 n4_m5
    python verify_algorithms.py --datasets n3_m3 --per-state
    python verify_algorithms.py --all --tol 1e-6
"""

import argparse
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy
from qiskit.quantum_info import Statevector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

DATA_DIR = FOLDER / 'qsp_test' / 'datasets'
NEW_ROOT = FOLDER / 'qsp_test' / 'results' / 'circuits'
REF_ROOT = FOLDER / 'qsp_test' / 'results' / 'circuits_ref'


def circuit_indices(root, ds):
    d = root / f'qc_{ds}'
    if not d.exists():
        return set()
    return {int(m.group(1)) for p in d.glob('circuit_*.qpy')
            for m in [re.search(r'circuit_(\d+)\.qpy$', p.name)] if m}


def load_circuit(root, ds, i):
    with open(root / f'qc_{ds}' / f'circuit_{i}.qpy', 'rb') as f:
        qc = qpy.load(f)[0]
    qc.remove_final_measurements(inplace=True)
    return qc


def simulate(qc):
    return Statevector(qc).data


def aligned_compare(sv, ref):
    """(fidelity, max_err) between sv and ref, up to a global phase."""
    ref = np.asarray(ref, dtype=complex)
    ref = ref / np.linalg.norm(ref)
    overlap = np.vdot(ref, sv)
    aligned = sv * np.exp(-1j * np.angle(overlap))
    return float(abs(overlap)), float(np.max(np.abs(aligned - ref)))


def load_targets(ds):
    with open(DATA_DIR / f'{ds}.pkl', 'rb') as f:
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser(description="Verify both algorithms' circuits.")
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--per-state', action='store_true')
    ap.add_argument('--tol', type=float, default=1e-6)
    args = ap.parse_args()

    if args.datasets:
        datasets = args.datasets
    else:
        datasets = sorted({d.name[3:] for d in NEW_ROOT.iterdir() if d.is_dir()}
                          & {d.name[3:] for d in REF_ROOT.iterdir() if d.is_dir()})

    print('%-10s %3s %7s | %12s %12s %12s | %s' % (
        'dataset', 'n', 'states', 'ref-target', 'new-target', 'ref-vs-new', 'status'),
        flush=True)
    print('-' * 84, flush=True)

    tot = {'states': 0, 'fail': 0}
    for ds in datasets:
        targets = load_targets(ds)
        idxs = sorted(circuit_indices(NEW_ROOT, ds) & circuit_indices(REF_ROOT, ds))
        if not idxs:
            print('%-10s  (no paired circuits)' % ds)
            continue
        n_q = int(ds.split('_')[0][1:])
        w = [0.0, 0.0, 0.0]
        ds_fail = 0
        for i in idxs:
            t = np.asarray(targets[i], dtype=float)
            sv_ref = simulate(load_circuit(REF_ROOT, ds, i))
            sv_new = simulate(load_circuit(NEW_ROOT, ds, i))
            _, e_r = aligned_compare(sv_ref, t)
            _, e_n = aligned_compare(sv_new, t)
            _, e_x = aligned_compare(sv_ref, sv_new)
            if not (e_r < args.tol and e_n < args.tol and e_x < args.tol):
                ds_fail += 1
                if args.per_state:
                    print('  [%3d] FAIL ref=%.2e new=%.2e cross=%.2e' % (i, e_r, e_n, e_x))
            elif args.per_state:
                print('  [%3d] ref=%.2e new=%.2e cross=%.2e OK' % (i, e_r, e_n, e_x))
            w[0] = max(w[0], e_r)
            w[1] = max(w[1], e_n)
            w[2] = max(w[2], e_x)
        tot['states'] += len(idxs)
        tot['fail'] += ds_fail
        print('%-10s %3d %7d | %12.2e %12.2e %12.2e | %s' % (
            ds, n_q, len(idxs), w[0], w[1], w[2],
            'OK' if ds_fail == 0 else '%d FAIL' % ds_fail), flush=True)

    print('-' * 84, flush=True)
    print('TOTAL: %d paired states verified, %d failed (tol=%g), '
          'errors are max over states, phase-aligned' % (
              tot['states'], tot['fail'], args.tol), flush=True)
    if tot['fail']:
        sys.exit(1)


if __name__ == '__main__':
    main()
