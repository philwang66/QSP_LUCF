import pickle
from queue import PriorityQueue

import numpy as np

from xyz.circuit import CRY, CX, from_set, get_ap_cry_angles, QCircuit, QState, X
from .support_reduction import support_reduction
from .support_reduction import my_reduction
from .lu_synthesis import *


class QSPDatabase:
    N_QUBIT_MAX: int = 4

    def __init__(self, verbose_level: int = 0) -> None:
        self.verbose_level = verbose_level
        self.databases = {}

    @staticmethod
    def get_db_filename(n_qubits: int):
        return f"qsp_db_{n_qubits}.pkl"

    def load_database(self, n_qubits: int):
        try:
            with open(self.get_db_filename(n_qubits), "rb") as f:
                self.databases[n_qubits] = pickle.load(f)
        except FileNotFoundError:
            self.init_database(n_qubits)
            self.save_database(n_qubits)

    def lookup(self, state: QState):
        num_qubits = state.num_qubits
        if num_qubits > self.N_QUBIT_MAX:
            return 0
        if num_qubits not in self.databases:
            # load the database
            self.load_database(state.num_qubits)
        assert num_qubits in self.databases
        assert state.repr() in self.databases[num_qubits], f"{state.repr()}"
        return self.databases[num_qubits][state.repr()]

    def save_database(self, n_qubits: int):
        with open(self.get_db_filename(n_qubits), "wb") as f:
            pickle.dump(self.databases[n_qubits], f)

    @staticmethod
    def get_repr(index_set: set, n_qubits: int):
        qstate = from_set(index_set, n_qubits)
        return qstate.repr()

    @staticmethod
    def get_next_set(index_set: set, n_qubits: int):
        ret = []

        # try X gate
        for qubit in range(n_qubits):
            new_set = set()
            for index in index_set:
                new_set.add(index ^ (1 << qubit))
            ret.append([new_set, 0])

        # try Ry gate
        for qubit in range(n_qubits):
            new_set = set()
            is_valid: bool = True
            for index in index_set:
                ridx = index ^ (1 << qubit)
                if ridx in index_set:
                    # this is not an AP transition
                    is_valid = False
                    break
                new_set.add(index)
                new_set.add(index ^ (1 << qubit))
            if is_valid:
                ret.append([new_set, 0])

        # try CX gate
        for control_qubit in range(n_qubits):
            for target_qubit in range(n_qubits):
                if control_qubit == target_qubit:
                    continue
                for phase in [True, False]:
                    new_set = set()
                    for index in index_set:
                        if (index >> control_qubit) & 1 == phase:
                            new_set.add(index ^ (1 << target_qubit))
                        else:
                            new_set.add(index)
                    ret.append([new_set, 1])

        # try CRY gate
        for control_qubit in range(n_qubits):
            for target_qubit in range(n_qubits):
                if control_qubit == target_qubit:
                    continue
                for phase in [True, False]:
                    new_set = set()
                    is_valid = True
                    for index in index_set:
                        if (index >> control_qubit) & 1 == phase:
                            ridx = index ^ (1 << target_qubit)
                            if ridx in index_set:
                                # this is not an AP transition
                                is_valid = False
                                break
                            new_set.add(index)
                            new_set.add(index ^ (1 << target_qubit))
                        else:
                            new_set.add(index)
                    if is_valid:
                        ret.append([new_set, 2])
        return ret

    def init_database(self, n_qubits: int):
        database = {}

        if self.verbose_level >= 1:
            print("Initializing database...")

        enqueued_set = {}
        visited_repr = set()
        queue = PriorityQueue()
        queue.put([0, set([0])])

        while not queue.empty():
            if self.verbose_level >= 1:
                if len(database) % 100 == 0:
                    print(
                        f"Database size: {len(database)}, Queue size: {queue.qsize()}, Enqueued size: {len(enqueued_set)}"
                    )

            curr_cost, curr_set = queue.get()
            curr_repr = self.get_repr(curr_set, n_qubits)

            visited_repr.add(curr_repr)

            if curr_repr in database:
                continue

            if curr_repr not in database:
                database[curr_repr] = curr_cost

            for next_set, cnot_cost in self.get_next_set(curr_set, n_qubits):
                next_repr = self.get_repr(next_set, n_qubits)
                if next_repr in visited_repr:
                    continue
                if next_repr in enqueued_set:
                    if enqueued_set[next_repr] <= curr_cost:
                        continue
                enqueued_set[next_repr] = curr_cost + cnot_cost
                queue.put([curr_cost + cnot_cost, next_set])

        if self.verbose_level >= 1:
            print("Database initialized.")
            print(f"Database size: {len(database)}")

        self.databases[n_qubits] = database


class AStarCost:
    def __init__(self, cnot_cost: float, lower_bound: float) -> None:
        self.cnot_cost = cnot_cost
        self.lower_bound = lower_bound

    def __lt__(self, other: "AStarCost"):
        return self.cnot_cost + self.lower_bound < other.cnot_cost + other.lower_bound

    def __ge__(self, other: "AStarCost"):
        return not self < other

    def __str__(self) -> str:
        return f"{self.cnot_cost}(+{self.lower_bound})"


class Explorer:
    def __init__(self, verbose_level: int = 0):
        # now we start the search
        self.visited_states = set()
        self.state_queue = PriorityQueue()
        self.enqueued = {}
        self.record = {}
        self.verbose_level = verbose_level
        self.enqueued_states_of_cost = {}
        # self.qsp_database = QSPDatabase(verbose_level)

    

    def add_state(self, state: QState, cost: AStarCost = None):
        self.state_queue.put((cost, state))
        self.enqueued[state.repr()] = cost

    def reset(self):
        self.state_queue = PriorityQueue()
        self.enqueued = {}
        self.visited_states = set()

    def visit_state(self, state: QState):
        self.visited_states.add(state.repr())

    def is_done(self):
        return self.state_queue.empty()

    def get_state(self):
        return self.state_queue.get()

    def get_n_front(self, n_cnot: int):
        if n_cnot not in self.enqueued_states_of_cost:
            return 0
        return self.enqueued_states_of_cost[n_cnot]

    def report(self):
        print(f"queue size: {self.state_queue.qsize()}")
        print(f"visited states: {len(self.visited_states)}")
        print(f"enqueued states: {len(self.enqueued)}")

    def explore_state(
        self,
        curr_state: QState,
        gates: list,
        curr_cost: AStarCost,
        next_state: QState = None,
    ) -> QState:
        """Explore a state in a transition graph."""

        if next_state is None:
            for gate in gates[::-1]:
                if isinstance(gate, X):
                    next_state = gate.apply(curr_state)
                else:
                    next_state = gate.conjugate().apply(curr_state)

        cnot_cost = sum([gate.get_cnot_cost() for gate in gates])
        next_cost = None
        repr_next = next_state.repr()

        # we skip the state if it is already visited
        if repr_next in self.visited_states:
            return None

        # we skip the state if it is already enquened and the cost is higher
        # if repr_next in self.enqueued and next_cost >= self.enqueued[repr_next]:
        #     return None

        # now we add the state to the queue
        self.state_queue.put((next_cost, next_state))
        self.enqueued[repr_next] = next_cost


        # we record the gate
        gates_to_record: list = gates[:]

        # and record the quantum_operator
        if self.verbose_level >= 3:
            gates_str = ", ".join([str(gate) for gate in gates_to_record])
            print(f"recording [{next_state}] <- {curr_state}, gate: {gates_str}")
        self.record[hash(next_state)] = hash(curr_state), gates_to_record
        return next_state


def my_get_state_transitions(circuit: QCircuit, curr_state: QState, supports: list = None):
    # LU normal
    lu_state, lu_gates = my_reduction(circuit, curr_state)
    if supports is None:
        supports = lu_state.get_supports()


    # try dependency analysis # 这里是尝试分离qubit
    # new_state, gates = support_reduction(circuit, lu_state)
    # if len(gates) > 0:
    #     return [[new_state, lu_gates + gates]]

    
    transitions = []
    # apply CRY
    # for target_qubit in supports:
    #     for control_qubit in supports:
    #         if control_qubit == target_qubit:
    #             continue
    #         for phase in [True, False]:
    #             cry_angle = get_ap_cry_angles(
    #                 curr_state, control_qubit, target_qubit, phase
    #             )
    #             if cry_angle is None:
    #                 continue
    #             transitions.append(
    #                 [
    #                     None,
    #                     [
    #                         CRY(
    #                             cry_angle,
    #                             circuit.qubit_at(control_qubit),
    #                             phase,
    #                             circuit.qubit_at(target_qubit),
    #                         )
    #                     ],
    #                 ]
    #             )

    #             transitions.append(
    #                 [
    #                     None,
    #                     [
    #                         CRY(
    #                             cry_angle - np.pi,
    #                             circuit.qubit_at(control_qubit),
    #                             phase,
    #                             circuit.qubit_at(target_qubit),
    #                         )
    #                     ],
    #                 ]
    #             )

    # if len(transitions) > 0 and curr_state.num_qubits > 4:
    #     # To speed up the search, we only consider the first CRY gate
    #     return transitions

    # apply CNOT
    for target_qubit in supports:
        for control_qubit in supports:
            if control_qubit == target_qubit:
                continue 
            # for phase in [True, False]:
            for phase in [True]:
                gate = CX(
                    circuit.qubit_at(control_qubit),
                    phase,
                    circuit.qubit_at(target_qubit),
                )
                transitions.append([None, lu_gates + [gate]])
    return transitions


N_FRONT_MAX = 1e7
N_ENQUEUED_MAX = 1e6


def backtrace(state: QState, record: dict):
    gates = []
    backtraced_states: set = set()
    curr_hash = hash(state)
    while curr_hash in record:
        if curr_hash in backtraced_states:
            raise ValueError("Loop found")
        backtraced_states.add(curr_hash)
        prev_hash, _gates = record[curr_hash]
        gates += _gates
        curr_hash = prev_hash

    return gates


# def my_exact_cnot_synthesis(
#     circuit: QCircuit,
#     target_state: QState,
#     verbose_level: int = 0,
#     cnot_limit: int = None,
# ):
#     """This function prepares the state by finding the shortest path ."""

#     explorer = Explorer(verbose_level)
#     explorer.add_state(target_state)

#     # begin of the exact synthesis algorithm
#     initial_state = QState.ground_state(target_state.num_qubits)

#     n_init, m_init = len(target_state.get_supports()), target_state.get_sparsity()
#     best_state = target_state
#     best_score = 0
#     best_cost = AStarCost(0, explorer.get_lower_bound(target_state))

#     # This function is called by the search loop.
#     solution_reached: bool = False
#     while not explorer.is_done():
#         curr_state: QState
#         curr_cost: AStarCost
#         curr_cost, curr_state = explorer.get_state()
#         n_cnot_at_front = explorer.get_n_front(curr_cost.cnot_cost)

#         if verbose_level >= 2:
#             print(f"curr_state: {curr_state}, cost: {curr_cost}")
#             explorer.report()
#             print(f"n_cnot_at_front: {n_cnot_at_front}")

#         if n_cnot_at_front > N_FRONT_MAX or len(explorer.enqueued) > N_ENQUEUED_MAX:
#             if best_score > 0:
#                 print(f"best_state: {best_state}, best_score: {best_score}")
#                 n_init, m_init = (
#                     len(best_state.get_supports()),
#                     best_state.get_sparsity(),
#                 )
#                 best_score = 0
#                 explorer.reset()
#                 explorer.add_state(best_state, best_cost)
#                 continue

#         if cnot_limit is not None and curr_cost.cnot_cost > cnot_limit:
#             # this will then raise an ValueError
#             break
        
#         print(curr_state)
#         if curr_state == initial_state:
#             # then we have found the solution
#             solution_reached = True
#             break

#         if curr_state.repr() in explorer.visited_states:
#             continue

#         explorer.visit_state(curr_state)

#         supports = curr_state.get_supports()
#         _curr_n, _curr_m = len(supports), curr_state.get_sparsity()
#         curr_score = float(n_init * m_init - _curr_n * _curr_m) / (
#             curr_cost.cnot_cost + 1
#         )
#         if curr_score > best_score:
#             best_score = curr_score
#             best_state = curr_state
#             best_cost = curr_cost

#         transitions = my_get_state_transitions(circuit, curr_state, supports)
#         for next_state, gates in transitions:
#             explorer.explore_state(curr_state, gates, curr_cost, next_state)

#     if not solution_reached:
#         raise ValueError("No solution found")
#     return backtrace(curr_state, explorer.record)


def my_exact_cnot_synthesis(
    circuit: QCircuit,
    target_state: QState,
    verbose_level: int = 0,
    cnot_limit: int = None,
    middle_state = None,
    max_level = 5,
    time_limit = None,
    frontier_cap = None,
    orbit_keep_limit = None,
    node_representation = "lu",
):
    """Synthesize between states using LU cores or unchanged raw coordinates."""
    if node_representation not in ("lu", "raw"):
        raise ValueError("node_representation must be 'lu' or 'raw'")
    num_qubits = target_state.num_qubits
    if circuit.get_num_qubits() != num_qubits:
        raise ValueError("circuit and target_state must have the same qubit count")
    if middle_state is not None and middle_state.num_qubits != num_qubits:
        raise ValueError("middle_state and target_state must have the same qubit count")
    if time_limit is not None and time_limit <= 0:
        return False
    if cnot_limit is not None and cnot_limit < 0:
        return False

    def state_tensor(state):
        # QState.to_vector currently casts complex weights to real numbers.
        vector = np.zeros(1 << num_qubits, dtype=np.complex128)
        for index, weight in state.index_to_weight.items():
            vector[index] = weight
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("state must have a finite, nonzero norm")
        if node_representation == "lu":
            vector /= norm
        return vector.reshape((2,) * num_qubits)

    initial_tensor = state_tensor(target_state)
    middle_tensor = None if middle_state is None else state_tensor(middle_state)
    reverse_search = middle_tensor is not None and (
        entanglement_measure(middle_tensor) > entanglement_measure(initial_tensor) + 1e-10
    )
    if reverse_search:
        initial_tensor, middle_tensor = middle_tensor, initial_tensor
    inverse_input_basis = None
    if middle_tensor is not None and node_representation == "lu":
        middle_tensor, input_basis = local_unitary_normalization_with_canonical(middle_tensor)
        inverse_input_basis = [unitary.conj().T for unitary in input_basis]
    search_level = max_level
    if cnot_limit is not None:
        # Legacy BFS expands children at max_level; enforce the hard cost bound.
        search_level = min(search_level, cnot_limit - 1)
    result = my_bfs(
        initial_tensor, middle_tensor, max_level=search_level, time_limit=time_limit,
        keep_reducing_only=False,
        frontier_cap=frontier_cap, orbit_keep_limit=orbit_keep_limit,
        node_representation=node_representation,
    )
    if not result:
        return False
    level, gate_sequence = result
    if inverse_input_basis is not None:
        gate_sequence = gate_sequence + [inverse_input_basis]
    instructions = trans_to_xyz(gate_sequence)
    gates = instruction_to_gates(circuit,instructions)
    if reverse_search:
        inverted = []
        for gate in reversed(gates):
            if isinstance(gate, U):
                inverted.append(U(gate.unitary.conj().T, gate.target_qubit))
            elif isinstance(gate, X):
                inverted.append(X(gate.target_qubit))
            else:
                inverted.append(gate.conjugate())
        gates = inverted
    if cnot_limit is not None and sum(gate.get_cnot_cost() for gate in gates) > cnot_limit:
        return False
    return gates
