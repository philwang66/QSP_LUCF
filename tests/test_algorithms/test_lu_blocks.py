import importlib

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from xyz.circuit import CX, QCircuit, QState, RY, RZ, U, X, quantize_state
from xyz.external.to_qiskit import to_qiskit

blocks = importlib.import_module("xyz.algorithms.optimization.lu_blocks")
exact = importlib.import_module("xyz.algorithms.initialization.my_exact")
prepare = importlib.import_module("xyz.algorithms.initialization.prepare_state")


def error(expected, actual):
    return blocks._state_error(expected, actual)


def idle_cnots(count):
    circuit = QCircuit(2)
    for _ in range(count):
        circuit.add_gate(CX(circuit.qubit_at(0), True, circuit.qubit_at(1)))
    return circuit


def test_exact_five_cnot_windows_keep_tail_locals():
    circuit = idle_cnots(11)
    circuit.get_gates().insert(5, RY(0.3, circuit.qubit_at(1)))
    circuit.add_gate(X(circuit.qubit_at(0)))
    groups = list(blocks._split_cnot_blocks(circuit.get_gates(), 5))
    assert [sum(g.get_cnot_cost() for g in b) for b in groups] == [5, 5, 1]
    assert groups[0][-1] is circuit.get_gates()[5]
    assert [g for b in groups for g in b] == circuit.get_gates()


def test_visits_every_window_and_passes_entangled_input(monkeypatch):
    circuit = QCircuit(2)
    circuit.add_gate(RY(0.6, circuit.qubit_at(0)))
    circuit.add_gates(idle_cnots(11).get_gates())
    calls = []

    def search(*args, **kwargs):
        calls.append(kwargs)
        return False

    monkeypatch.setattr(blocks, "my_exact_cnot_synthesis", search)
    records = []
    result = blocks.optimize_lu_blocks(circuit, stats=records)
    assert len(calls) == 3
    assert calls[0]["middle_state"] is None
    middle = calls[1]["middle_state"]
    assert middle is not None and middle.get_sparsity() == 2
    assert calls[0]["cnot_limit"] == 4
    assert calls[2]["cnot_limit"] == 0
    assert result.get_cnot_cost() == circuit.get_cnot_cost()
    assert error(Statevector(to_qiskit(circuit)).data, Statevector(to_qiskit(result)).data) < 1e-12


def test_empty_gate_replacement_is_a_valid_improvement(monkeypatch):
    monkeypatch.setattr(blocks, "my_exact_cnot_synthesis", lambda *a, **kw: [])
    records = []
    result = blocks.optimize_lu_blocks(idle_cnots(5), stats=records)
    assert result.get_cnot_cost() == 0
    assert records[0]["status"] == "accepted"


def test_invalid_lower_cost_replacement_is_rejected(monkeypatch):
    monkeypatch.setattr(blocks, "my_exact_cnot_synthesis",
                        lambda circuit, *a, **kw: [X(circuit.qubit_at(0))])
    records = []
    result = blocks.optimize_lu_blocks(idle_cnots(5), stats=records)
    assert result.get_cnot_cost() == 5
    assert records[0]["status"] == "validation_failed"


def test_equal_cost_replacement_is_rejected(monkeypatch):
    monkeypatch.setattr(blocks, "my_exact_cnot_synthesis",
                        lambda *a, **kw: idle_cnots(5).get_gates())
    records = []
    result = blocks.optimize_lu_blocks(idle_cnots(5), stats=records)
    assert result.get_cnot_cost() == 5
    assert records[0]["status"] == "no_improvement"


def test_zero_budget_preserves_all_blocks(monkeypatch):
    def unexpected(*a, **kw):
        pytest.fail("Search must not run with an exhausted budget")

    monkeypatch.setattr(blocks, "my_exact_cnot_synthesis", unexpected)
    records = []
    result = blocks.optimize_lu_blocks(idle_cnots(11), time_limit=0, stats=records)
    assert result.get_cnot_cost() == 11
    assert [r["status"] for r in records] == ["budget_exhausted"] * 3


@pytest.mark.parametrize("size", [0, -1, True, 2.5])
def test_invalid_block_size(size):
    with pytest.raises(ValueError):
        blocks.optimize_lu_blocks(idle_cnots(1), block_size=size)


def test_zero_cnot_mapping_preserves_complex_input_basis():
    source = np.array([np.sqrt(0.8), 0, 0, 1j * np.sqrt(0.2)])
    local = QCircuit(2)
    local.add_gate(U(np.array([[1, -1j], [-1j, 1]]) / np.sqrt(2), local.qubit_at(1)))
    target = Statevector(source).evolve(to_qiskit(local)).data
    gates = exact.my_exact_cnot_synthesis(
        local, quantize_state(target), middle_state=quantize_state(source),
        cnot_limit=0, time_limit=2,
    )
    assert gates is not False
    replacement = QCircuit(2)
    replacement.add_gates(gates)
    assert replacement.get_cnot_cost() == 0
    assert error(target, Statevector(source).evolve(to_qiskit(replacement)).data) < 1e-10


def test_entanglement_decreasing_block_uses_reverse_search():
    source = np.array([np.sqrt(0.8), 0, 0, 1j * np.sqrt(0.2)])
    original = idle_cnots(1)
    target = Statevector(source).evolve(to_qiskit(original)).data
    gates = exact.my_exact_cnot_synthesis(
        original, quantize_state(target), middle_state=quantize_state(source),
        cnot_limit=1, time_limit=2,
    )
    assert gates is not False
    result = QCircuit(2)
    result.add_gates(gates)
    assert result.get_cnot_cost() == 1
    assert error(target, Statevector(source).evolve(to_qiskit(result)).data) < 1e-10


def test_hard_cnot_limit_prevents_extra_bfs_level():
    target = np.array([np.sqrt(0.8), 0, 0, np.sqrt(0.2)])
    assert exact.my_exact_cnot_synthesis(
        QCircuit(2), quantize_state(target), cnot_limit=0, time_limit=2
    ) is False


def test_prepare_state_reference_skips_optimizer(monkeypatch):
    monkeypatch.setattr(prepare, "_prepare_state_rec",
                        lambda *a, **kw: (idle_cnots(5).get_gates(), 5))
    monkeypatch.setattr(blocks, "optimize_lu_blocks",
                        lambda *a, **kw: pytest.fail("Reference must skip LU"))
    result = prepare.prepare_state(np.array([1, 0, 0, 0]), lu_optimization="none")
    assert result.get_cnot_cost() == 5


def test_prepare_state_defaults_to_every_block(monkeypatch):
    monkeypatch.setattr(prepare, "_prepare_state_rec",
                        lambda *a, **kw: (idle_cnots(11).get_gates(), 11))
    calls = []

    def optimize(circuit, **kwargs):
        calls.append(kwargs)
        return circuit

    monkeypatch.setattr(blocks, "optimize_lu_blocks", optimize)
    result = prepare.prepare_state(np.array([1, 0, 0, 0]), search_time_limit=3)
    assert result.get_cnot_cost() == 11
    assert calls[0]["block_size"] == 5
    assert calls[0]["time_limit"] == 3


@pytest.mark.parametrize('with_middle_state', [False, True])
def test_raw_exact_wrapper_preserves_coordinates_norm_and_phase(monkeypatch, with_middle_state):
    vector = (2 + 3j) * np.array([np.sqrt(0.8), 0, 0, np.sqrt(0.2)])
    state = QState(dict(enumerate(vector)), 2)
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail('raw wrapper must not standardize any tensor')

    def search(initial, middle, **kwargs):
        calls.append((initial.copy(), None if middle is None else middle.copy(), kwargs))
        return False

    monkeypatch.setattr(exact, 'local_unitary_normalization_with_canonical', forbidden)
    monkeypatch.setattr(exact, 'my_bfs', search)
    result = exact.my_exact_cnot_synthesis(QCircuit(2), state,
        middle_state=state if with_middle_state else None, node_representation='raw')
    assert result is False
    np.testing.assert_array_equal(calls[0][0].flatten(), vector)
    if with_middle_state:
        np.testing.assert_array_equal(calls[0][1].flatten(), vector)
    else:
        assert calls[0][1] is None
    assert calls[0][2]['node_representation'] == 'raw'


def test_raw_blocks_bypass_quantizer_and_preserve_intermediate_phase(monkeypatch):
    circuit = QCircuit(2)
    circuit.add_gate(RZ(0.6, circuit.qubit_at(0)))
    circuit.add_gates(idle_cnots(5).get_gates())
    expected = Statevector(to_qiskit(circuit)).data
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail('raw blocks must not call quantize_state')

    def search(circuit, state, **kwargs):
        calls.append((state, kwargs))
        return False

    monkeypatch.setattr(blocks, 'quantize_state', forbidden)
    monkeypatch.setattr(blocks, 'my_exact_cnot_synthesis', search)
    stats = []
    result = blocks.optimize_lu_blocks(circuit, block_size=4,
        node_representation='raw', stats=stats)
    assert len(calls) == 2
    for state, options in calls:
        vector = np.array([state.index_to_weight.get(j, 0) for j in range(4)])
        np.testing.assert_allclose(vector, expected, atol=1e-12)
        assert options['node_representation'] == 'raw'
    middle = calls[1][1]['middle_state']
    np.testing.assert_allclose(middle.index_to_weight[0], expected[0], atol=1e-12)
    assert all(r['node_representation'] == 'raw' for r in stats)
    assert result.get_cnot_cost() == 5


def test_raw_blocks_can_remove_redundant_cnot_windows_without_lu(monkeypatch):
    monkeypatch.setattr(exact, 'local_unitary_normalization_with_canonical',
                        lambda *a, **kw: pytest.fail('raw mode must bypass LU'))
    records = []
    result = blocks.optimize_lu_blocks(idle_cnots(5), block_size=4,
        time_limit=2, node_representation='raw', stats=records)
    assert result.get_cnot_cost() == 0
    assert [r['status'] for r in records] == ['accepted', 'accepted']


def test_raw_blocks_do_not_replace_local_state_preparation_with_lu_gates():
    circuit = QCircuit(2)
    circuit.add_gate(RY(0.6, circuit.qubit_at(0)))
    circuit.add_gates(idle_cnots(4).get_gates())
    raw = blocks.optimize_lu_blocks(circuit, block_size=4, time_limit=2,
        node_representation='raw')
    canonical = blocks.optimize_lu_blocks(circuit, block_size=4, time_limit=2)
    assert raw.get_cnot_cost() == 4
    assert canonical.get_cnot_cost() == 0
    assert error(Statevector(to_qiskit(circuit)).data, Statevector(to_qiskit(raw)).data) < 1e-10


@pytest.mark.parametrize('function', [blocks.optimize_lu_blocks, exact.my_exact_cnot_synthesis])
def test_optimizer_rejects_invalid_node_representation(function):
    args = (QCircuit(2),) if function is blocks.optimize_lu_blocks else (
        QCircuit(2), quantize_state(np.array([1, 0, 0, 0])))
    with pytest.raises(ValueError, match='node_representation'):
        function(*args, node_representation='unknown')
