# Matrix-form (GPU-accelerated) CFR: reproduction and optimization

This project reimplements Section 3 of J. Kim, *GPU-Accelerated Counterfactual Regret Minimization*
(arXiv:2408.14778) with NumPy/SciPy (CPU) and CuPy (GPU) only, **without the noregret package**, and adds
an optimized GPU implementation (O1–O4). The experiments measure runtime versus game size, CPU versus
GPU, the effect of each optimization, exploitability convergence, and setup, memory, and overhead costs.
As in the paper, games are defined by OpenSpiel.

## Files

| File | Contents |
|---|---|
| `cfr_matrix.py` | Game tree → matrices (paper Section 3.1), CFR iteration shared by CPU and GPU (Section 3.2), exploitability by best response |
| `cfr_optimized.py` | Optimized GPU implementation (report Section 3.3, O1–O4): the same iteration as `MatrixCFR`, computed with custom CUDA kernels |
| `experiments.py` | Subcommands `validate`, `runtime`, `convergence`, `plot` |
| `run_gpu.sh` | sbatch script that runs every experiment on one GPU node (`class2` partition) |
| `results/` | Results: CSV files, figures (PNG and PDF), `summary.md`, environment JSON, `validation.txt` |

## Installation

The server has no `pip` or `python3-venv`, so pip is installed with `get-pip.py` (skip this if `.venv`
already exists):

```bash
cd ~/comp2_32027/Project
python3 -m venv --without-pip .venv
curl -sSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
.venv/bin/pip install -r requirements.txt
```

`cupy-cuda13x` matches the driver of the GPU nodes (CUDA 13, TITAN RTX). Where no GPU is available, such
as on the login node, GPU configurations are skipped with a warning.

## Running

Run the full set of experiments on a GPU node. CPU configurations are measured on the same node, so CPU
and GPU timings share hardware. The job fits within the one-hour limit of the `class2` partition.

```bash
sbatch run_gpu.sh          # log: slurm-<jobid>.out, results: results/
```

Individual commands:

```bash
PY=.venv/bin/python
$PY experiments.py validate                                  # correctness checks
$PY experiments.py runtime --iters 1000 --baseline-iters 50   # runtime, memory, phase profile
$PY experiments.py convergence --iters 4096                   # cpu64, gpu64, gpu32, gpu64-o1234, gpu32-o1234
$PY experiments.py plot                                       # figures and summary.md (see below)
```

- `--games`: comma-separated OpenSpiel game names (default `kuhn_poker,leduc_poker,liars_dice`). The other
  games of the paper (`tiny_hanabi`, `kuhn_poker(players=3)`, `first_sealed_auction`, `tiny_bridge_2p`,
  `tic_tac_toe`) can be passed as well.
- `--configs`: `cpu64`, `cpu32`, `gpu64`, `gpu32` (the number is the floating-point precision; `gpu*` is the
  cuSPARSE baseline). The optimized implementation is `gpu64-o<digits>` / `gpu32-o<digits>`, where the
  digits are the enabled optimizations: `o1`, `o12`, `o123`, `o1234` (all), and `o134` (graph without O2).
- `--baselines`: OpenSpiel CFR baselines `openspiel-cpp`, `openspiel-python` (empty string to skip).
- Result CSV files are append-only, and `plot` uses the last row for each (game, configuration). Empty
  `results/` to start a fresh measurement.
- `class2` jobs are limited to one hour. For many more iterations (e.g. the paper's 16,384-iteration
  convergence runs), submit separate jobs per game or configuration.

`plot` writes the following to `results/`:

| File | Contents |
|---|---|
| `summary.md` | All tables: games, runtime ± SEM, speedups, ablation, one-time costs, memory, phase profile, exploitability |
| `runtime.{png,pdf}` | Time per iteration of each implementation for the three games (report Figure, Section 4.4) |
| `ablation_gpu64.{png,pdf}`, `ablation_gpu32.{png,pdf}` | Time per iteration as O1–O4 are added (Section 4.3) |
| `convergence.{png,pdf}` | Exploitability of the average strategy versus iterations (Section 4.5) |

## Implementation (`cfr_matrix.py`)

**Setup (paper Section 3.1, done once).** The OpenSpiel game tree is traversed once in breadth-first order
to number the nodes and build the constant matrices of the paper.

| Paper | Code | Format |
|---|---|---|
| G | `G` | V×V CSR |
| L^(1..D) | `L[l-1]` | CSR, only the depth (l−1)×l block |
| M^(Q+,V), M^(H+,Q+) | `M_QV`, `M_HQ` | CSR |
| M^(V,I+) | `M_VI` | dense |
| s^(σ0), terminal utilities | `s_chance`, `u_terminal` | dense |

**Iteration (paper Section 3.2).** Each CFR iteration is a fixed sequence of matrix and vector operations:

1. s = (M^(Q+,V))ᵀσ + s^(σ0)
2. Eq. 11: expected utilities Ǔ, bottom-up (`_expected_payoffs`)
3. Eq. 12–13: reach probabilities Π̌ and Π̂, top-down (`_reach_probabilities`)
4. Eq. 14: average strategy update
5. Eq. 7, 15: instantaneous and average counterfactual regrets
6. Eq. 9: next strategy by regret matching

The same code runs with `xp = numpy` or `xp = cupy`. The algorithm is vanilla CFR (Zinkevich et al.,
2007) with simultaneous updates of both players and uniform averaging.

Differences from the paper that do not change the mathematics:

- **Storage of L^(l).** The paper defines V×V matrices, but their only nonzeros lie in the depth
  l−1 → l block, which is contiguous in breadth-first order, so only that block is stored. This directly
  implements the in-place update of the newly visited nodes at each depth described below Eqs. 11 and 13.
- **(L^(l) ⊙ S)Ǔ.** Computed as the equal L^(l)(s ⊙ Ǔ), so S is never materialized (as in the paper).
- **Reach probabilities.** Π̌ and Π̂ are stacked into one V×2I matrix and computed in a single top-down pass.

**Exploitability.** Best responses are computed on the sequence form of each player, deepest information
sets first, on the host in float64 and outside all timings. The definition is OpenSpiel's NashConv divided
by the number of players.

## Optimized implementation (`cfr_optimized.py`)

The matrices of `MatrixCFR` only encode the tree: every node has one parent, its children are contiguous in
breadth-first order, its incoming edge belongs to at most one infoset–action pair, and the actions of an
information set are contiguous. Viewed as sparse formats, Lᵀ has one unit entry per row (a width-one ELL
matrix whose column indices are the parents) and L is a CSR matrix with implicit column indices. The
optimized solver therefore keeps integer arrays (`parent`, `child_ptr`, `q_of`, `owner`, a pair→node CSR,
and infoset→pair ranges) and replaces each matrix product with a kernel that follows them. Only the
summation order changes.

| Optimization | What it does | Launches per iteration |
|---|---|---|
| O1 | One custom kernel per level (parent gather / segmented sum over children); the update uses three kernels (per pair, per infoset, per pair) | 2D + 3 (+ allocations) |
| O2 | Path-parallel traversal: one thread per node walks up to the root to compute π̌ and π̂; one thread per terminal walks up and adds to each ancestor's U with atomics. Lanes of a warp that reach the same ancestor first combine their values by a segmented reduction, so only one lane issues the atomic | 2 + 3 |
| O3 | The update (average strategy, regrets, regret matching) is fused into one kernel with a tile of four threads per information set; all buffers are preallocated | 3 kernels + 1 copy |
| O4 | The whole iteration is captured once as a CUDA Graph and replayed; the iteration counter T lives in device memory | 1 graph |

- O4 requires O3, since allocation is not allowed during capture. `o134` replays the level-by-level
  kernels as a graph without O2.
- The order of O2's atomic additions varies between runs, so results may differ in the last digits from
  run to run (`validate` runs such configurations twice and compares them).
- The warp-level segmented reduction relies on terminals being in breadth-first order: at every step the
  lanes' ancestors are nondecreasing in lane order, so equal ancestors occupy contiguous lanes.
- The tile size (4) was the fastest of 1, 2, …, 32 on Liar's Dice and tied for fastest on Leduc poker,
  whose information sets have 2.0 and 2.3 actions on average (1–12 on Liar's Dice).
- The TITAN RTX runs fp64 at 1/32 of the fp32 rate, so the arithmetic-heavy kernels (O2's Value pass and
  O3's fused update) are relatively slower in fp64.

## Differences from noregret (reference library)

The proposal planned to check which CFR variant and data flow the library implements and to record its
version. The noregret checkout used for reference is `../noregret`, commit `197d0ed`.

- **Data flow.** The current `nr.CFR` in noregret does not use the paper's node-level matrices (G, L,
  M^(V,I+), …). It represents a two-player zero-sum game by a **sequence-form payoff matrix** (`to_efg`) and
  **sequence-form polytopes** (`SequenceFormPolytope`), computes the utility gradient (A y), and obtains
  counterfactual regrets from per-depth operations on the polytope. Its data flow therefore differs from
  the implementation of the 2024 paper.
- **Updates.** noregret's `gpu_cfr.py` example uses `alternation=True` (alternating updates); the paper and
  this implementation use simultaneous updates.
- **Conclusion.** This code **reproduces the node-level matrix formulation of Section 3 of the paper**.
  Results should be compared with noregret by performance trends rather than by exact values.

## Measurement (`experiments.py runtime`)

- **Setup time** (`setup_s`): the one-time cost of traversing the tree and building the matrices, recorded
  separately from the iterations (paper Appendix D).
- **Transfer time** (`transfer_s`): constructing the solver and moving its data to the device. For the
  optimized solver this also includes compiling and loading the CUDA kernels when they are not cached yet.
- **First iteration** (`first_iter_ms`): includes one-time costs such as CuPy kernel compilation and, with
  O4, CUDA Graph capture, so it is recorded separately. The following warm-up iterations are not timed.
- **Time per iteration**: measured with a device synchronization after every iteration, so that
  asynchronous kernels are included; reported as mean ± standard error (as in Table 2 of the paper).
- **Pipelined time** (`pipelined_iter_ms`): the same number of iterations run back to back with a single
  synchronization at the end. The host can queue the next iteration ahead of the GPU, which is closer to the
  throughput of an actual training loop.
- **Memory** (`mem_mb`):
  - GPU: total bytes allocated by the CuPy memory pool (Table 4 of the paper)
  - CPU: peak bytes allocated by NumPy while building a fresh solver and running two iterations
    (tracemalloc)
- **Phase profile** (`*_ms`): each iteration is split into traverse_up (Eq. 11), traverse_down
  (Eq. 12–13), average (Eq. 14), and regret (Eq. 7, 9, 15), synchronizing at every phase boundary, to locate
  the GPU overhead. The optimized solver performs average and regret in one kernel and reports their sum as
  `update` (the baseline also records `update` = average + regret). In graph mode (O4), kernels are launched
  individually while profiling.
- **OpenSpiel baselines**: as in the paper, `pyspiel.CFRSolver` (C++) and
  `open_spiel.python.algorithms.cfr.CFRSolver` (Python). Both use alternating updates and thus traverse the
  tree once per player per iteration.
- **CPU threads**: SciPy sparse products and NumPy element-wise operations run on a single thread.

## Validation (`experiments.py validate`)

1. **Iterates versus OpenSpiel CFR.** After the same number of iterations as OpenSpiel's Python vanilla CFR
   (configured for simultaneous updates), the average strategies agree to within 1e-9.
2. **Exploitability.** Our exploitability agrees with OpenSpiel's `exploitability.exploitability`.
3. **Across configurations.** The average strategy and expected utilities of `cpu32`, `gpu64`, `gpu32`, and
   every optimized configuration agree with `cpu64` within a tolerance (1e-9 in float64, 1e-3 in float32).
   Configurations with O2 are also run twice and compared with each other (run-to-run).
4. **Kuhn poker game value.** Player 0's value converges to −1/18.

**Note on differences between backends over long runs.** The comparison across configurations (check 3)
uses 100 iterations for a reason: CFR (regret matching) dynamics are sensitive to small perturbations.
SciPy, cuSPARSE, and the optimized kernels add in different orders, so even float64 results differ
slightly in rounding, and these differences grow over the iterations.

Comparing `cpu64` and `gpu64` on Leduc poker:

- The strategies differ by 3e-13 at T=100 and by more than 1e-6 around T≈600.
- At T=4096 the exploitability is 0.0185 versus 0.0167.

On the CPU alone, adding a relative error of 1e-15 to the regrets at T=10 changes the exploitability at
T=4096 from 0.0185 to 0.0171. The differences are therefore a property of the algorithm, not an error of the
GPU implementation, and convergence should be compared by its rate (slope) rather than by exact values.
