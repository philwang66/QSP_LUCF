"""State-preserving LU optimization of consecutive CNOT windows."""

import time

import numpy as np
from qiskit.quantum_info import Statevector

from xyz.circuit import QCircuit, QState, quantize_state
from xyz.external.to_qiskit import to_qiskit
from ..initialization.my_exact import my_exact_cnot_synthesis


def _split_cnot_blocks(gates, block_size):
    block, count = [], 0
    for gate in gates:
        cost = gate.get_cnot_cost()
        if cost not in (0, 1):
            raise ValueError("LU blocks require gates mapped to CNOTs and local gates")
        if cost and count == block_size:
            yield block
            block, count = [], 0
        block.append(gate)
        count += cost
    if block:
        yield block


def _state_error(expected, actual):
    if not np.all(np.isfinite(actual)):
        return float("inf")
    overlap = np.vdot(expected, actual)
    aligned = actual * np.exp(-1j * np.angle(overlap))
    return float(np.max(np.abs(aligned - expected)))


def optimize_lu_blocks(
    circuit,
    block_size=5,
    time_limit=None,
    block_time_limit=60.0,
    frontier_cap=200,
    orbit_keep_limit=40,
    verification_tol=1e-7,
    stats=None,
    verbose_level=0,
    node_representation="lu",
):
    """Optimize every CNOT window on the state produced by its preceding prefix.

    Windows contain exactly ``block_size`` CNOTs, except the final remainder;
    local gates following the last CNOT stay in the same window. The circuit
    is a state-preparation circuit starting at |0...0>, not an arbitrary
    unitary whose action on all inputs must be retained. Every replacement
    must reduce CNOT cost and match the original window's output state up to
    global phase. ``time_limit`` is shared by all windows; a timed-out window
    retains its original gates. Optional ``stats`` receives per-window records.
    Raw nodes bypass LU standardization and quantize_state's norm/phase changes;
    with the local gate grid disabled, replacements use CNOT-only transitions.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit < 0):
        raise ValueError("time_limit must be finite and nonnegative, or None")
    if block_time_limit is not None and (
        not np.isfinite(block_time_limit) or block_time_limit <= 0
    ):
        raise ValueError("block_time_limit must be positive and finite, or None")
    if not np.isfinite(verification_tol) or verification_tol <= 0:
        raise ValueError("verification_tol must be positive and finite")
    if node_representation not in ("lu", "raw"):
        raise ValueError("node_representation must be 'lu' or 'raw'")

    start = time.perf_counter()
    n = circuit.get_num_qubits()
    baseline = QCircuit(n, map_gates=True)
    baseline.add_gates(circuit.get_gates())
    optimized = QCircuit(n, map_gates=True)
    reference = Statevector.from_label("0" * n)
    records = []

    def search_state(vector):
        if node_representation == "raw":
            return QState(dict(enumerate(vector)), n)
        return quantize_state(vector)

    for index, block in enumerate(_split_cnot_blocks(baseline.get_gates(), block_size)):
        block_start = time.perf_counter()
        original = QCircuit(n, map_gates=True)
        original.add_gates(block)
        expected = reference.evolve(to_qiskit(original))
        cost = original.get_cnot_cost()
        record = dict(index=index, input_cnot=cost, output_cnot=cost, status="kept",
                      node_representation=node_representation)
        remaining = None if time_limit is None else max(
            0.0, time_limit - (time.perf_counter() - start)
        )
        budget = block_time_limit
        if remaining is not None:
            budget = remaining if budget is None else min(budget, remaining)
        chosen = block
        if cost == 0:
            record["status"] = "local_only"
        elif budget is not None and budget <= 0:
            record["status"] = "budget_exhausted"
        else:
            try:
                # Later windows start from their entangled prefix state, not |0...0>.
                candidate = my_exact_cnot_synthesis(
                    optimized,
                    search_state(expected.data),
                    middle_state=None if index == 0 else search_state(reference.data),
                    max_level=cost - 1,
                    cnot_limit=cost - 1,
                    time_limit=budget,
                    frontier_cap=frontier_cap,
                    orbit_keep_limit=orbit_keep_limit,
                    node_representation=node_representation,
                )
                if candidate is False or candidate is None:
                    record["status"] = "search_failed_or_timeout"
                else:
                    replacement = QCircuit(n, map_gates=True)
                    replacement.add_gates(candidate)
                    new_cost = replacement.get_cnot_cost()
                    if new_cost >= cost:
                        record["status"] = "no_improvement"
                    else:
                        actual = reference.evolve(to_qiskit(replacement)).data
                        error = _state_error(expected.data, actual)
                        record["max_err"] = error
                        if error <= verification_tol:
                            chosen = replacement.get_gates()
                            record.update(status="accepted", output_cnot=new_cost)
                        else:
                            record["status"] = "validation_failed"
            except (ValueError, np.linalg.LinAlgError) as exc:
                record.update(status="numerical_failure", error=str(exc))
        optimized.add_gates(chosen)
        reference = expected
        record["elapsed_s"] = time.perf_counter() - block_start
        records.append(record)
        if verbose_level:
            print("LU block {index}: {input_cnot} -> {output_cnot} CNOTs ({status})".format(**record))

    actual = Statevector(to_qiskit(optimized)).data
    final_error = _state_error(reference.data, actual)
    if final_error > verification_tol or optimized.get_cnot_cost() > baseline.get_cnot_cost():
        for record in records:
            if record["status"] == "accepted":
                record.update(status="rolled_back", output_cnot=record["input_cnot"])
        optimized = baseline
    if stats is not None:
        stats.extend(records)
    return optimized
