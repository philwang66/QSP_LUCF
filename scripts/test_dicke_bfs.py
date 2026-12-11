#!/usr/bin/env python3
"""Pure BFS LU-orbit synthesis of a Dicke state (no prepare_state pipeline).

Searches the LU-orbit graph from D(n, k) down to the product state |0..0>
using ONLY my_bfs. The reported level is the exact CNOT count.

To avoid memory explosion the search supports:
  --max-level        depth cap (the smaller the safer)
  --orbit-keep-limit cap on candidate orbits kept per node (beam width)
  --frontier-cap     cap on the next-level frontier size

Recommended for the Dicke cases:
  D(5,1): --max-level 8  --orbit-keep-limit 40
  D(5,2): --max-level 8  --orbit-keep-limit 40

Usage:
    python test_dicke_bfs.py --n 5 --k 1 --max-level 8 --orbit-keep-limit 40
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from xyz.algorithms.initialization import lu_synthesis as lu
from xyz.circuit import QCircuit
from xyz.circuit.qstate import D_state
from xyz.external.simulate_circuit import simulate_circuit
from xyz.external.to_qiskit import to_qiskit

OUT_ROOT = FOLDER / 'qsp_test' / 'results' / 'dicke'


def main():
    parser = argparse.ArgumentParser(
        description='Pure BFS LU-orbit synthesis of a Dicke state.')
    parser.add_argument('--n', type=int, default=4)
    parser.add_argument('--k', type=int, default=1)
    parser.add_argument('--max-level', type=int, default=6,
                        help='max CNOT search depth (default 6)')
    parser.add_argument('--orbit-keep-limit', type=int, default=None,
                        help='max candidate orbits kept per node (beam width)')
    parser.add_argument('--frontier-cap', type=int, default=None,
                        help='max orbits kept in the next-level frontier')
    parser.add_argument('--time-limit', type=float, default=1800,
                        help='search time limit in seconds (default 1800)')
    parser.add_argument('--tol', type=float, default=1e-6)
    args = parser.parse_args()

    n, k = args.n, args.k
    state = D_state(n, k).reshape((2,) * n)
    target = D_state(n, k)
    print('target: D(%d,%d)' % (n, k), flush=True)
    print('settings: max_level=%d orbit_keep_limit=%s frontier_cap=%s time_limit=%.0fs'
          % (args.max_level, args.orbit_keep_limit, args.frontier_cap,
             args.time_limit), flush=True)

    result = lu.my_bfs(state, None, max_level=args.max_level,
                       keep_reducing_only=True,
                       orbit_keep_limit=args.orbit_keep_limit,
                       frontier_cap=args.frontier_cap,
                       time_limit=args.time_limit)
    if not result:
        print('NOT FOUND within %d CNOTs (gave up / timed out / beam too narrow)'
              % args.max_level, flush=True)
        sys.exit(1)

    level, gate_sequence = result
    print('found: %d CNOTs' % level, flush=True)

    instructions = lu.trans_to_xyz(gate_sequence)
    circuit = QCircuit(num_qubits=n)
    lu.process_instructions(circuit, instructions)
    sv = simulate_circuit(circuit)

    overlap = np.vdot(target, sv)
    aligned = sv * np.exp(-1j * np.angle(overlap))
    max_err = float(np.max(np.abs(aligned - target)))
    fidelity = float(abs(overlap))
    print('fidelity=%.10f  max_err=%.2e  %s'
          % (fidelity, max_err, 'OK' if max_err < args.tol else 'FAIL'), flush=True)

    d = OUT_ROOT / 'bfs'
    d.mkdir(parents=True, exist_ok=True)
    qc = to_qiskit(circuit)
    path = d / f'n{n}_k{k}_bfs_{level}cn.qpy'
    with open(path, 'wb') as f:
        qpy.dump(qc, f)
    print('circuit saved:', path, flush=True)

    if max_err >= args.tol:
        sys.exit(1)


if __name__ == '__main__':
    main()
