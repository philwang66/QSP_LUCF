"""Regression coverage for LU orbit hashing and ranked search policies."""
import importlib
import inspect

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Statevector

from xyz.circuit import QCircuit, quantize_state
from xyz.external.to_qiskit import to_qiskit

lu = importlib.import_module("xyz.algorithms.initialization.lu_synthesis")
exact = importlib.import_module("xyz.algorithms.initialization.my_exact")


@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 2), (2, 3, 2)])
def test_legacy_lu_factors_reconstruct_original_axis_order(shape):
    rng = np.random.default_rng(7)
    tensor = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    original = tensor.copy()

    core, factors = lu.local_unitary_normalization(tensor)
    reconstructed = lu.tensor_product(factors) @ core.flatten()
    overlap = np.vdot(original, reconstructed)

    np.testing.assert_array_equal(tensor, original)
    assert core.shape == tensor.shape
    np.testing.assert_allclose(
        reconstructed * np.exp(-1j * np.angle(overlap)),
        original.flatten(), rtol=0, atol=1e-12,
    )


def schmidt_state(probability):
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = np.sqrt(1 - probability)
    state[1, 1] = np.sqrt(probability)
    return state


def identity_normalize(tensor):
    return tensor.copy(), []


def scored_candidates():
    return [
        {"new_tensor": schmidt_state(0.5), "label": "higher"},
        {"new_tensor": schmidt_state(0.25), "label": "neutral"},
        {"new_tensor": schmidt_state(0.1), "label": "lower"},
    ]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("magnitude", [0.0, 1e-9])
def test_hash_normalizes_signed_and_rounded_zeros_without_mutating_input(
    dtype, magnitude
):
    original = schmidt_state(0.25).astype(dtype)
    altered = original.copy()
    altered.real[0, 1] = -magnitude
    altered.imag[1, 0] = -magnitude
    before = altered.tobytes()
    assert lu.tensor_hash(altered) == lu.tensor_hash(original)
    assert altered.tobytes() == before


def test_hash_preserves_nonzero_distinctions():
    state = schmidt_state(0.25)
    altered = state.copy()
    altered[0, 0] += 1e-3
    assert lu.tensor_hash(altered) != lu.tensor_hash(state)


def test_signed_zero_candidates_share_an_orbit_hash():
    first = schmidt_state(0.25)
    second = first.copy()
    second.imag[0, 1] = -0.0
    result = lu.normalize_and_prune_orbit_candidates(
        schmidt_state(0.5),
        [{"new_tensor": first}, {"new_tensor": second}],
        identity_normalize,
    )
    assert len(result) == 1


def test_default_policy_ranks_reducing_neutral_and_increasing_candidates():
    result = lu.normalize_and_prune_orbit_candidates(
        schmidt_state(0.25), iter(scored_candidates()), identity_normalize,
    )
    assert [item["label"] for item in result] == ["lower", "neutral", "higher"]
    assert [item["entanglement_measure"] for item in result] == sorted(
        item["entanglement_measure"] for item in result
    )


def test_ranked_policy_keeps_orbit_cap():
    result = lu.normalize_and_prune_orbit_candidates(
        schmidt_state(0.25), scored_candidates(), identity_normalize,
        orbit_keep_limit=2,
    )
    assert [item["label"] for item in result] == ["lower", "neutral"]


def test_reducing_only_remains_an_explicit_opt_in():
    result = lu.normalize_and_prune_orbit_candidates(
        schmidt_state(0.25), scored_candidates(), identity_normalize,
        keep_reducing_only=True,
    )
    assert [item["label"] for item in result] == ["lower"]


def test_reducing_only_keeps_legacy_fallback_when_no_edge_improves():
    result = lu.normalize_and_prune_orbit_candidates(
        schmidt_state(0.1), scored_candidates()[:2], identity_normalize,
        keep_reducing_only=True,
    )
    assert [item["label"] for item in result] == ["neutral", "higher"]


def test_target_still_bypasses_orbit_cap():
    ground = np.zeros((2, 2), dtype=complex)
    ground[0, 0] = 1
    result = lu.normalize_and_prune_orbit_candidates(
        schmidt_state(0.25),
        scored_candidates() + [{"new_tensor": ground, "label": "target"}],
        identity_normalize, orbit_keep_limit=0,
    )
    assert [item["label"] for item in result] == ["target"]


@pytest.mark.parametrize("name", [
    "normalize_and_prune_orbit_candidates", "_iter_normalized_candidates",
    "bfs_tensor_traversal", "qubit_separate", "my_bfs",
    "_depth_limited_lu_dfs", "my_iddfs", "my_lu_search",
])
def test_all_search_defaults_use_ranking(name):
    parameter = inspect.signature(getattr(lu, name)).parameters["keep_reducing_only"]
    assert parameter.default is False


def ghz_state(probability):
    state = np.zeros((2, 2, 2), dtype=complex)
    state[0, 0, 0] = np.sqrt(1 - probability)
    state[1, 1, 1] = np.sqrt(probability)
    return state


@pytest.mark.parametrize("name, options", [
    ("my_bfs", {"max_level": 3}),
    ("my_iddfs", {"max_level": 3}),
    ("my_lu_search", {"max_level": 3, "search_method": "bfs"}),
    ("my_lu_search", {"max_level": 3, "search_method": "iddfs"}),
    ("bfs_tensor_traversal", {}),
    ("qubit_separate", {}),
])
def test_search_can_cross_uphill_and_neutral_edges(monkeypatch, name, options):
    root, uphill = ghz_state(0.2), ghz_state(1 / 3)
    neutral = np.zeros((2, 2, 2), dtype=complex)
    neutral.reshape(-1)[[1, 2, 4]] = 1 / np.sqrt(3)
    dead_end, other_dead_end = ghz_state(0.05), ghz_state(0.1)
    ground = np.zeros((2, 2, 2), dtype=complex)
    ground[0, 0, 0] = 1
    assert lu.entanglement_measure(uphill) > lu.entanglement_measure(root)
    assert lu.entanglement_measure(uphill) == pytest.approx(
        lu.entanglement_measure(neutral)
    )
    graph = {
        lu.tensor_hash(root): [dead_end, uphill],
        lu.tensor_hash(uphill): [other_dead_end, neutral],
        lu.tensor_hash(neutral): [ground],
    }

    def expand(tensor, **kwargs):
        for successor in graph.get(lu.tensor_hash(tensor), []):
            yield {"new_tensor": successor.copy(), "edge_record": "mock-edge"}

    monkeypatch.setattr(
        lu, "local_unitary_normalization_with_canonical", identity_normalize
    )
    monkeypatch.setattr(lu, "local_unitary_normalization", identity_normalize)
    monkeypatch.setattr(
        lu, "generate_all_CNOT_variations_with_full_matrices", expand
    )
    result = getattr(lu, name)(root, **options)
    assert result is not None and result is not False
    if name == "qubit_separate":
        np.testing.assert_allclose(result, ground)
    else:
        assert result[0] == 3


@pytest.mark.parametrize("inverse_step", [4, 5])
def test_dicke_ap_uphill_and_plateau_edges_survive_ranking(inverse_step):
    target = np.zeros(32, dtype=complex)
    target[[1, 2, 4, 8, 16]] = 1 / np.sqrt(5)
    # The inverse AP witness has an uphill fourth CNOT and a neutral fifth CNOT.
    prefix = QuantumCircuit(5)
    prefix.append(CXGate(ctrl_state=0), [3, 4])
    prefix.cx(4, 3)
    prefix.ry(-np.pi / 4, 3)
    prefix.cx(4, 3)
    prefix.ry(-np.pi / 4, 3)
    if inverse_step == 5:
        prefix.cx(1, 0)
    before = Statevector(target).evolve(prefix)
    after = before.evolve(
        CXGate(), qargs=[1, 0] if inverse_step == 4 else [0, 1]
    )
    current, _ = lu.local_unitary_normalization_with_canonical(
        before.data.reshape((2,) * 5)
    )
    desired, _ = lu.local_unitary_normalization_with_canonical(
        after.data.reshape((2,) * 5)
    )

    def successors(**kwargs):
        return lu.normalize_and_prune_orbit_candidates(
            current,
            lu.generate_all_CNOT_variations_with_full_matrices(
                current, use_local_gate_grid=False
            ),
            lu.local_unitary_normalization_with_canonical,
            **kwargs,
        )

    matches = lambda item: np.allclose(item["Omega"], desired, atol=1e-7, rtol=0)
    assert any(matches(item) for item in successors())
    assert not any(matches(item) for item in successors(keep_reducing_only=True))


@pytest.mark.parametrize("with_middle_state", [False, True])
def test_exact_wrapper_does_not_reenable_hard_entanglement_pruning(
    monkeypatch, with_middle_state
):
    calls = []

    def search(*args, **kwargs):
        calls.append(kwargs)
        return False

    monkeypatch.setattr(exact, "my_bfs", search)
    state = quantize_state(schmidt_state(0.25).flatten())
    result = exact.my_exact_cnot_synthesis(
        QCircuit(2), state, middle_state=state if with_middle_state else None,
    )
    assert result is False
    assert calls[0]["keep_reducing_only"] is False


@pytest.mark.parametrize("method", ["bfs", "iddfs"])
def test_ranked_search_returns_a_valid_entangled_circuit(method):
    target = schmidt_state(0.25)
    result = lu.my_lu_search(target, max_level=1, search_method=method)
    assert result is not None and result is not False
    assert result[0] == 1
    circuit = QCircuit(2, map_gates=True)
    circuit.add_gates(
        lu.instruction_to_gates(circuit, lu.trans_to_xyz(result[1]))
    )
    actual = Statevector(to_qiskit(circuit)).data
    expected = target.flatten()
    overlap = np.vdot(expected, actual)
    assert np.max(
        np.abs(actual * np.exp(-1j * np.angle(overlap)) - expected)
    ) < 1e-7
    assert circuit.get_cnot_cost() == 1


def test_raw_node_preserves_complex_amplitudes_norm_and_input():
    tensor = (2.0 + 3.0j) * schmidt_state(0.25)
    before = tensor.tobytes()
    node, factors = lu._node_normalizer('raw')(tensor)
    np.testing.assert_array_equal(node, tensor)
    assert node.dtype == tensor.dtype
    assert not np.shares_memory(node, tensor)
    assert tensor.tobytes() == before
    assert np.linalg.norm(node) == pytest.approx(np.sqrt(13.0))
    assert len(factors) == tensor.ndim
    for factor in factors:
        np.testing.assert_array_equal(factor, np.eye(2))
    np.testing.assert_array_equal(lu.tensor_product(factors) @ node.flatten(), tensor.flatten())


def test_raw_nodes_do_not_merge_lu_equivalent_states():
    tensor = schmidt_state(0.25)
    rotated = tensor.copy()
    rotated[1, 1] *= -1
    successors = [{'new_tensor': tensor}, {'new_tensor': rotated}]
    raw = lu.normalize_and_prune_orbit_candidates(
        tensor, successors, lu._node_normalizer('raw'),
    )
    canonical = lu.normalize_and_prune_orbit_candidates(
        tensor, successors, lu._node_normalizer('lu'),
    )
    assert len(raw) == 2
    assert len(canonical) == 1


@pytest.mark.parametrize('name, options', [
    ('my_bfs', {'max_level': 1}),
    ('my_iddfs', {'max_level': 1}),
    ('my_lu_search', {'max_level': 1, 'search_method': 'bfs'}),
    ('my_lu_search', {'max_level': 1, 'search_method': 'iddfs'}),
    ('bfs_tensor_traversal', {}),
    ('qubit_separate', {}),
])
def test_raw_search_skips_all_lu_normalization(monkeypatch, name, options):
    root = (2.0 + 3.0j) * schmidt_state(0.25)
    child = (2.0 + 3.0j) * schmidt_state(0.1)
    seen = []

    def fail(*args, **kwargs):
        raise AssertionError('raw nodes must never invoke LU normalization')

    def expand(tensor, **kwargs):
        seen.append(tensor.copy())
        if np.array_equal(tensor, root):
            yield {'new_tensor': child.copy(), 'edge_record': 'mock-edge'}

    monkeypatch.setattr(lu, 'local_unitary_normalization_with_canonical', fail)
    monkeypatch.setattr(lu, 'local_unitary_normalization', fail)
    monkeypatch.setattr(lu, 'generate_all_CNOT_variations_with_full_matrices', expand)
    result = getattr(lu, name)(root, node_representation='raw', **options)
    assert result is None or result is False
    assert seen
    np.testing.assert_array_equal(seen[0], root)
    assert all(np.array_equal(node, root) or np.array_equal(node, child) for node in seen)


@pytest.mark.parametrize('method', ['bfs', 'iddfs'])
def test_raw_search_reconstructs_reachable_explicit_target(method):
    root = np.zeros((2, 2), dtype=complex)
    root[1, 1] = 1
    target = np.zeros((2, 2), dtype=complex)
    target[1, 0] = 1
    result = lu.my_lu_search(root, target_tensor=target, max_level=1,
                            search_method=method, node_representation='raw')
    assert result is not None and result is not False
    assert result[0] == 1
    circuit = QCircuit(2, map_gates=True)
    circuit.add_gates(lu.instruction_to_gates(circuit, lu.trans_to_xyz(result[1])))
    actual = Statevector(target.flatten()).evolve(to_qiskit(circuit)).data
    np.testing.assert_allclose(actual, root.flatten(), atol=1e-8)
    assert circuit.get_cnot_cost() == 1


def test_raw_mode_keeps_explicit_local_gate_grid_functional(monkeypatch):
    root = np.zeros((2, 2), dtype=complex)
    root[1, 0] = 1

    def fail(*args, **kwargs):
        raise AssertionError('no LU standardization is allowed in raw mode')

    monkeypatch.setattr(lu, 'local_unitary_normalization_with_canonical', fail)
    result = lu.my_bfs(root, max_level=0, use_local_gate_grid=True,
                       node_representation='raw')
    assert result is not None and result is not False
    assert result[0] == 1
    circuit = QCircuit(2, map_gates=True)
    circuit.add_gates(lu.instruction_to_gates(circuit, lu.trans_to_xyz(result[1])))
    np.testing.assert_allclose(Statevector(to_qiskit(circuit)).data, root.flatten(), atol=1e-8)


def test_raw_mode_does_not_implicitly_map_a_product_state_to_zero():
    tensor = np.full((2, 2), 0.5, dtype=complex)
    assert lu.my_bfs(tensor, max_level=0)[0] == 0
    result = lu.my_bfs(tensor, max_level=0, node_representation='raw')
    assert result is None or result is False


@pytest.mark.parametrize('name', [
    'bfs_tensor_traversal', 'qubit_separate', 'my_bfs', 'my_iddfs', 'my_lu_search',
])
def test_node_representation_rejects_unknown_modes(name):
    tensor = np.zeros((2, 2), dtype=complex)
    tensor[0, 0] = 1
    with pytest.raises(ValueError, match='node_representation'):
        getattr(lu, name)(tensor, node_representation='unknown')


@pytest.mark.parametrize('name', [
    'bfs_tensor_traversal', 'qubit_separate', 'my_bfs', '_depth_limited_lu_dfs',
    'my_iddfs', 'my_lu_search',
])
def test_node_representation_defaults_to_lu(name):
    assert inspect.signature(getattr(lu, name)).parameters['node_representation'].default == 'lu'


def test_raw_cnot_successors_preserve_amplitude_multiset():
    tensor = (2.0 + 3.0j) * ghz_state(0.25)
    expected = np.sort_complex(tensor.flatten())
    candidates = lu.normalize_and_prune_orbit_candidates(
        tensor,
        lu.generate_all_CNOT_variations_with_full_matrices(tensor, use_local_gate_grid=False),
        lu._node_normalizer('raw'),
    )
    assert candidates
    for candidate in candidates:
        np.testing.assert_array_equal(np.sort_complex(candidate['Omega'].flatten()), expected)
