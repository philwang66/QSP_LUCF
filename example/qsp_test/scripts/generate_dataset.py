#!/usr/bin/env python3
"""
Generate a fixed random benchmark dataset.

Consolidates the former generate_dataset.py. Datasets follow the
n{n}_m{m}[-v{k}] naming: n qubits, m nonzero amplitudes, optional variant.

Usage:
    python generate_dataset.py --num-qubits 4 --sparsity 5 --size 100 --seed 77 \
        --output datasets/n4_m5_v2.pkl
    python generate_dataset.py --num-qubits 5 --sparsity 8 --size 100 --seed 42 \
        --uniform --output datasets/n5_m8.pkl
"""

import argparse
import pickle
import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


def generate_fixed_dataset(num_qubit, sparsity, dataset_size,
                           random_coefficients=True, seed=42):
    """Generate a fixed (seeded) random sparse state dataset.

    Each state is a list of 2**num_qubit amplitudes with exactly `sparsity`
    nonzero entries at random positions. Coefficients are either i.i.d.
    random in [0, 1) or all equal to 1. States are NOT normalized.
    """
    np.random.seed(seed)
    random.seed(seed)
    dataset = []
    for _ in range(dataset_size):
        if random_coefficients:
            amplitudes = [0.0] * ((2 ** num_qubit) - sparsity) + \
                         [random.random() for _ in range(sparsity)]
        else:
            amplitudes = [0.0] * ((2 ** num_qubit) - sparsity) + [1.0] * sparsity
        np.random.shuffle(amplitudes)
        dataset.append(amplitudes)
    return dataset


def main():
    parser = argparse.ArgumentParser(
        description="Generate a random benchmark dataset."
    )
    parser.add_argument("--num-qubits", type=int, required=True)
    parser.add_argument("--sparsity", type=int, required=True)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--uniform", action="store_true",
                        help="use equal coefficients instead of random ones")
    parser.add_argument("--output", required=True,
                        help="output path relative to this folder "
                             "(e.g. datasets/n4_m5_v2.pkl)")
    args = parser.parse_args()

    dataset = generate_fixed_dataset(
        args.num_qubits, args.sparsity, args.size,
        random_coefficients=not args.uniform, seed=args.seed,
    )
    out = FOLDER / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(dataset, f)
    print(f"saved {len(dataset)} states to {out}")


if __name__ == "__main__":
    main()
