#!/usr/bin/env python3
"""D(6,3): run exact_cnot_synthesis directly, save its circuit, then try to
reduce the first <5 CNOTs with the LU BFS optimizer.

Step 1: exact_cnot_synthesis(D(6,3))  (bypasses prepare_state's n_qubits_max=5)
Step 2: save circuit + verify fidelity
Step 3: split first <5 CNOTs, run my_exact_cnot_synthesis on the middle state,
        splice it back, verify and compare CNOT counts.
"""

import sys
import time
from pathlib import Path

import numpy as np
from qiskit import qpy

PROJECT_ROOT = Path('/home/zqq/workspace/SCMPA/q-xyz')
OUT = PROJECT_ROOT / 'example/qsp_test/results/dicke/exact'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.append(str(PROJECT_ROOT))

from xyz import quantize_state, simulate_circuit, to_qiskit
from xyz.circuit import CX, CRY, QCircuit
from xyz.circuit.qstate import D_state
from xyz.algorithms.initialization.exact_cnot_synthesis import exact_cnot_synthesis
from xyz.algorithms.initialization.my_exact import my_exact_cnot_synthesis

N, K = 6, 3
TARGET = D_state(N, K)


def verify(circuit, label):
    sv = simulate_circuit(circuit)
    ov = np.vdot(TARGET, sv)
    aligned = sv * np.exp(-1j * np.angle(ov))
    err = float(np.max(np.abs(aligned - TARGET)))
    print('%s: n_cnot=%d l_cnot=%d fidelity=%.10f max_err=%.2e %s' % (
        label, circuit.get_cnot_cost(), circuit.get_level(), abs(ov), err,
        'OK' if err < 1e-6 else 'FAIL'), flush=True)
    return err


def split_prefix(gates, limit=5):
    """Same split as prepare_state: cumulative CNOT cost (CX=1, CRY=2) < limit."""
    pre, last = [], []
    cnot_num = 0
    for g in gates:
        if isinstance(g, CX):
            cnot_num += 1
        if isinstance(g, CRY):
            cnot_num += 2
        if cnot_num < limit:
            pre.append(g)
        else:
            last.append(g)
    return pre, last


def main():
    state = quantize_state(TARGET)

    # ---- Step 1: exact_cnot_synthesis directly ----
    print('=== Step 1: exact_cnot_synthesis on D(6,3) ===', flush=True)
    circuit = QCircuit(N, map_gates=True)
    t0 = time.time()
    try:
        gates = exact_cnot_synthesis(circuit, state, verbose_level=0, cnot_limit=None)
    except ValueError as e:
        print('exact_cnot_synthesis failed:', e, flush=True)
        return
    print('exact_cnot_synthesis: %d gates, %.1fs' % (len(gates), time.time() - t0), flush=True)

    # ---- Step 2: build, verify, save ----
    exact_circuit = QCircuit(N, map_gates=True)
    exact_circuit.add_gates(gates)
    err = verify(exact_circuit, 'EXACT circuit')
    path = OUT / 'n6_k3_exact.qpy'
    with open(path, 'wb') as f:
        qpy.dump(to_qiskit(exact_circuit), f)
    print('saved:', path, flush=True)

    # ---- Step 3: optimize first <5 CNOTs ----
    pre, last = split_prefix(gates, limit=5)
    pre_cx = sum(1 for g in pre if isinstance(g, CX))
    pre_cry = sum(1 for g in pre if isinstance(g, CRY))
    print('\n=== Step 2: optimize first <5 CNOTs (prefix: CX=%d CRY=%d) ===' % (
        pre_cx, pre_cry), flush=True)

    mid_circuit = QCircuit(N, map_gates=True)
    mid_circuit.add_gates(pre)
    middle = quantize_state(simulate_circuit(mid_circuit))

    opt_synth = QCircuit(N, map_gates=True)
    opt = my_exact_cnot_synthesis(opt_synth, middle, time_limit=1800)
    if not opt:
        print('my_exact_cnot_synthesis: no path found (fallback, no change)', flush=True)
        return

    new_circuit = QCircuit(N, map_gates=True)
    new_circuit.add_gates(opt)
    new_circuit.add_gates(last)
    verify(new_circuit, 'OPTIMIZED circuit')
    new_path = OUT / 'n6_k3_optimized.qpy'
    with open(new_path, 'wb') as f:
        qpy.dump(to_qiskit(new_circuit), f)
    print('saved:', new_path, flush=True)
    print('\nCNOT: exact=%d -> optimized=%d (delta %+d)' % (
        exact_circuit.get_cnot_cost(), new_circuit.get_cnot_cost(),
        new_circuit.get_cnot_cost() - exact_circuit.get_cnot_cost()), flush=True)


if __name__ == '__main__':
    main()
