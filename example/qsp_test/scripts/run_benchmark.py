#!/usr/bin/env python3
"""
Benchmark the xyz.prepare_state pipeline over a dataset.

Consolidates the former example/aaa r*.py / test.py / a.py / r516.py scripts:
  - load datasets/<name>.pkl   (list of states; each state = 2**n real amplitudes)
  - normalize each state, quantize to a QState, run prepare_state
  - save each synthesized circuit as results/circuits/qc_<name>/circuit_<i>.qpy
  - verify fidelity and write metrics to results/metrics/<name>.csv (+ <name>.txt)

Dataset naming: n{n}_m{m}[-v{k}]  ->  n qubits, m nonzero amplitudes, optional variant.
Examples: n3_m3 (3 qubits / 3 nonzeros), n5_m10 (5 qubits / 10 nonzeros), n4_m5_v2.

Usage:
    python run_benchmark.py --dataset n3_m3
    python run_benchmark.py --dataset n5_m10 --limit 5
    python run_benchmark.py --dataset n4_m5_v2 --no-save-qpy
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy

PROJECT_ROOT = Path(__file__).resolve().parents[3]          # .../SCMPA/q-xyz
FOLDER = Path(__file__).resolve().parents[1]                # this folder
sys.path.append(str(PROJECT_ROOT))

from xyz import prepare_state, quantize_state, simulate_circuit, to_qiskit


def load_dataset(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Run prepare_state benchmark on a dataset."
    )
    parser.add_argument("--dataset", default="n3_m3",
                        help="dataset id; naming n{n}_m{m}: n qubits, m nonzero amplitudes "
                             "(e.g. n3_m3, n5_m10; variant n4_m5_v2)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N states")
    parser.add_argument("--no-save-qpy", action="store_true",
                        help="do not save .qpy circuit files")
    parser.add_argument("--no-normalize", action="store_true",
                        help="do not normalize states before synthesis "
                             "(datasets in this folder are unnormalized)")
    parser.add_argument("--max-err", type=float, default=1e-6,
                        help="warn when reconstructed max error exceeds this")
    parser.add_argument("--search-time-limit", type=float, default=1800,
                        help="total LU optimization budget per state in seconds "
                             "(default 1800 = 30 min)")
    parser.add_argument("--lu-mode", choices=["blocks", "prefix", "none"], default="blocks",
                        help="optimize every CNOT window, only the legacy prefix, or neither")
    parser.add_argument("--lu-block-size", type=int, default=5,
                        help="CNOT gates per optimization window (default 5)")
    parser.add_argument("--lu-block-time-limit", type=float, default=60,
                        help="search budget per window in seconds (default 60)")
    parser.add_argument("--reference", action="store_true",
                        help="use the reference prepare_state (Wang 2024): disable the "
                             "LU optimization; save to results/circuits_ref/ and "
                             "results/metrics_ref/")
    args = parser.parse_args()

    name = args.dataset
    data_path = FOLDER / "datasets" / f"{name}.pkl"
    if not data_path.exists():
        raise FileNotFoundError(f"dataset not found: {data_path}")

    if args.reference:
        circuit_dir = FOLDER / "results" / "circuits_ref" / f"qc_{name}"
        metrics_dir = FOLDER / "results" / "metrics_ref"
    else:
        circuit_dir = FOLDER / "results" / "circuits" / f"qc_{name}"
        metrics_dir = FOLDER / "results" / "metrics"
    circuit_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    states = load_dataset(data_path)
    n_states = len(states)
    indices = range(n_states if args.limit is None else min(args.limit, n_states))

    rows = []
    for i in indices:
        raw = np.asarray(states[i], dtype=float)
        if not args.no_normalize:
            norm = np.linalg.norm(raw)
            if norm > 0:
                raw = raw / norm
        target = quantize_state(raw)
        print(f"[{i}] target: {target}")

        time_limit = 0.0 if args.reference else args.search_time_limit
        circuit = prepare_state(target, verbose_level=0,
                               search_time_limit=time_limit,
                               lu_optimization="none" if args.reference else args.lu_mode,
                               lu_block_size=args.lu_block_size,
                               lu_block_time_limit=args.lu_block_time_limit)
        n_cnot = circuit.get_cnot_cost()
        l_cnot = circuit.get_level()

        if not args.no_save_qpy:
            qc = to_qiskit(circuit)
            circuit_path = circuit_dir / f"circuit_{i}.qpy"
            with open(circuit_path, "wb") as cf:
                qpy.dump(qc, cf)

        # verification (up to a global phase)
        sv = simulate_circuit(circuit)
        overlap = np.vdot(raw, sv)
        aligned = sv * np.exp(-1j * np.angle(overlap))
        max_err = float(np.max(np.abs(aligned - raw)))
        fidelity = float(abs(overlap))
        print(f"[{i}] n_cnot={n_cnot} l_cnot={l_cnot} "
              f"fidelity={fidelity:.8f} max_err={max_err:.2e}")

        rows.append((i, n_cnot, l_cnot, fidelity, max_err))
        if max_err > args.max_err:
            print(f"[WARNING] state {i}: max_err={max_err:.2e} "
                  f"exceeds {args.max_err}")

    # metrics output
    with open(metrics_dir / f"{name}.csv", "w") as w:
        w.write("index,n_cnot,l_cnot,fidelity,max_err\n")
        for i, nc, lc, fid, me in rows:
            w.write(f"{i},{nc},{lc},{fid:.10f},{me:.2e}\n")
    with open(metrics_dir / f"{name}.txt", "w") as w:
        for _, nc, lc, _, _ in rows:
            w.write(f"{nc} {lc}\n")
    print(f"done: {len(rows)}/{n_states} states -> {metrics_dir}")


if __name__ == "__main__":
    main()
