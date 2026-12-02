# Matrix-form CFR on the GPU: reproduction and optimization

A reimplementation of the matrix-form vanilla CFR of J. Kim,
[*GPU-Accelerated Counterfactual Regret Minimization*](https://arxiv.org/pdf/2408.14778) (arXiv:2408.14778),
in NumPy/SciPy (CPU) and CuPy (GPU), together with an optimized GPU
implementation (O1–O4) that removes the baseline's per-call overhead. Games come from OpenSpiel.

| Time per iteration (ms, fp64) | Kuhn poker | Leduc poker | Liar's Dice |
|---|---:|---:|---:|
| cpu64 (SciPy, one core) | 0.27 | 1.69 | 49.7 |
| gpu64 baseline (cuSPARSE) | 2.98 | 4.76 | 6.05 |
| O1–O4 | **0.024** | **0.034** | **0.234** |

Measured on an NVIDIA TITAN RTX; see `results/summary.md` for all configurations.

## Files

| File | Contents |
|---|---|
| `cfr_matrix.py` | Tree → matrices, the matrix-form CFR iteration (`MatrixCFR`, CPU or GPU), exploitability |
| `cfr_optimized.py` | Optimized GPU solver (`OptimizedCFR`): the same iteration with custom CUDA kernels |
| `experiments.py` | Subcommands `validate`, `runtime`, `convergence`, `plot` |
| `run_gpu.sh` | sbatch script running all experiments on one GPU node (`class2` partition) |
| `results/` | CSV results, figures (PNG/PDF), `summary.md`, `validation.txt`, environment |

## Usage

```bash
python3 -m venv --without-pip .venv                       # the server has no python3-venv/pip
curl -sSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
.venv/bin/pip install -r requirements.txt

sbatch run_gpu.sh                                         # everything, on a GPU node (under 1 hour)

PY=.venv/bin/python                                       # or step by step:
$PY experiments.py validate                               # correctness checks
$PY experiments.py runtime                                # time per iteration, memory, phase profile
$PY experiments.py convergence                            # exploitability over 4,096 iterations
$PY experiments.py plot                                   # figures and results/summary.md
```

Configurations (`--configs`): `cpu64`, `cpu32`, the cuSPARSE baseline `gpu64`, `gpu32`, and the optimized
solver `gpu64-o<digits>` / `gpu32-o<digits>` with optimizations enabled cumulatively (`o1`, `o12`,
`o123`, `o1234`). OpenSpiel's C++ and Python CFR solvers are timed as external baselines. GPU
configurations are skipped where no GPU is available. Result CSVs are append-only; empty `results/` for a
fresh run.

## Optimizations

The matrices only encode the tree (one parent per node, contiguous children in breadth-first order), so
the optimized solver keeps integer arrays instead and replaces each sparse product with a kernel.

| | What it does |
|---|---|
| O1 | One custom kernel per level instead of a cuSPARSE call (Lᵀ as a width-one ELL, L as CSR with implicit columns) |
| O2 | Path-parallel traversal: one launch per pass; terminals add to their ancestors with warp-aggregated atomics |
| O3 | The update (average strategy, regrets, regret matching) fused into one kernel; buffers preallocated |
| O4 | The whole iteration captured once as a CUDA Graph and replayed |

## Validation

`validate` checks that, after 100 iterations, the average strategy matches OpenSpiel's vanilla CFR
(simultaneous updates) and that every configuration matches `cpu64` (1e-9 in fp64, 1e-3 in fp32),
including two runs of each O2 configuration, whose atomic additions vary in order.

Over thousands of iterations, configurations drift apart slightly even in fp64, because regret matching
amplifies rounding differences (on Leduc poker, exploitability 0.0185 for cpu64 versus 0.0167 for gpu64 at
T=4096). Compare implementations by their rate of convergence, not by exact values.
