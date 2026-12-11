# Quantum XYZ

Quantum XYZ is a Python toolkit for quantum state preparation and circuit
synthesis. This repository includes standalone entanglement-guided graph search
over local-unitary (LU) representatives, hybrid state preparation with optional
LU post-optimization, and a bundled continuous-time quantum walk (CTQW) baseline.

Reference: [Entanglement-aware Quantum States Preparation via Local-Unitary Normalization and Graph Search](https://arxiv.org/abs/2612.10810), arXiv preprint arXiv:2612.10810 (2026).

## Installation

Use Python 3.10, the tested version. From the repository root, on Linux or macOS:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The instructions run the current checkout as `xyz`, not the published
`quantum-xyz` package. Use the requirements above rather than the older Poetry
dependency constraints for this workflow. The core examples use Qiskit's
`Statevector`; they need neither Qiskit Aer nor IBM Runtime credentials.
Keep the CTQW environment separate (see below).

## Standalone Dicke State Search

Prepare the three-qubit, one-excitation Dicke state `D(3,1)` with canonical LU nodes:

```sh
python -m xyz.algorithms.initialization.lu_synthesis \
  --num_qubits 3 --k 1 --search_method bfs \
  --node_representation lu --max_level 6 --frontier_cap 300
```

The example prints the CNOT count and checks the reconstructed state up to a
global phase. Use `--help` to list the available CLI options.

| CLI option | Default | Meaning |
| --- | --- | --- |
| `--num_qubits`, `--k` | `4`, `2` | Number of qubits and excitations. |
| `--search_method` | `bfs` | Breadth-first search, or `iddfs` for iterative deepening DFS. |
| `--frontier_cap` | Unset | Maximum number of nodes retained per BFS level; ignored by IDDFS. |
| `--max_level` | `10` | IDDFS CNOT-count bound; BFS may generate children at `max_level + 1`. |
| `--node_representation` | `lu` | `lu` uses the canonical normalizer; `raw` leaves node amplitudes unchanged. |

For direct BFS, the Python API also accepts `time_limit` (cooperative, in
seconds), `orbit_keep_limit` (successors retained per parent), and
`use_local_gate_grid`. The optional grid uses `I`, `X`, `H`, and `S` on the active
CNOT pair; `ry_angles` does not add gates in the current implementation. The
standalone CLI leaves this grid off. With the grid off, raw nodes have CNOT-only
edges, so a target with several nonzero amplitudes cannot reach the zero basis
state. Raw mode is useful as an ablation, not as a general synthesis method.

Entanglement ranks successors by default; an uphill step is not automatically
rejected. Finite caps, gate grids, and time limits can miss solutions. A frontier
cap limits the retained width, not total memory. The corrected noncanonical
`local_unitary_normalization` routine is not a separate CLI mode.

## Hybrid Preparation and LU Windows

The hybrid `prepare_state` pipeline can run without post-optimization
(`lu_optimization="none"`), optimize the legacy prefix (`"prefix"`), or optimize
successive windows (`"blocks"`, the default). For direct control of the window
search, prepare the baseline first and call `optimize_lu_blocks` explicitly:

```python
import numpy as np
from qiskit.quantum_info import Statevector
from xyz import D_state, prepare_state, to_qiskit
from xyz.algorithms.optimization.lu_blocks import optimize_lu_blocks

target = D_state(3, 1)
baseline = prepare_state(target, lu_optimization="none")
windows = []
optimized = optimize_lu_blocks(
    baseline,
    block_size=4,
    time_limit=60,
    block_time_limit=15,
    frontier_cap=200,
    orbit_keep_limit=40,
    node_representation="lu",  # Use "raw" for the raw-node ablation.
    stats=windows,
)
actual = Statevector.from_instruction(to_qiskit(optimized)).data
phase = np.angle(np.vdot(target, actual))
np.testing.assert_allclose(actual * np.exp(-1j * phase), target, atol=1e-8, rtol=0)
print(baseline.get_cnot_cost(), "->", optimized.get_cnot_cost(), "CNOTs")
print(windows)
```

Windows count **CNOT gates**, not parallel depth layers. The default is five
CNOTs; the example requests four. The optimizer starts from the state prepared
by the preceding prefix. It accepts a replacement only when it reduces CNOT
cost and preserves that window's output state up to global phase; it does not
require preserving the unitary on all possible inputs. Unsuccessful windows
keep the original gates. `time_limit` is the shared cooperative budget and
`block_time_limit` caps each window. Neither is a hard process timeout.


## Citation

```bibtex
@article{wang2026entanglement,
  title   = {Entanglement-aware Quantum States Preparation via Local-Unitary Normalization and Graph Search},
  author  = {Wang, Yuanfeng and Zheng, Qiang and Xu, Yongzhen and Su, Zhaofeng and
             Li, Keren and Qin, Qi and Zhang, Jiaxi and Zheng, Shenggen},
  journal = {arXiv preprint arXiv:2612.10810},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.10810}
}
```
