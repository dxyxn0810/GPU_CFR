#!/usr/bin/env python3
"""Experiments for the matrix-form CFR reproduction (see README.md).

    python experiments.py validate      # correctness vs. OpenSpiel and across backends
    python experiments.py runtime       # setup cost, per-iteration runtime, memory, phase profile
    python experiments.py convergence   # exploitability vs. iterations
    python experiments.py plot          # figures and summary tables from results/*.csv

Configurations: cpu64, cpu32 (NumPy/SciPy) and gpu64, gpu32 (CuPy, cuSPARSE); the
number is the floating-point precision. gpu64-o<digits> / gpu32-o<digits> are the
optimized implementation (cfr_optimized.py) with the listed optimizations, e.g.
gpu64-o1234 = O1-O4. GPU configurations are skipped if no GPU is found.
"""
import argparse
import csv
from collections import defaultdict
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import sys
import time
import tracemalloc

import numpy as np
import pyspiel

from cfr_matrix import (
    encode_game,
    exploitability,
    from_openspiel_policy,
    gpu_available,
    MatrixCFR,
    to_openspiel_policy,
)

# baseline (cuSPARSE) and optimized GPU configurations: name -> (device, dtype, optimizations)

CONFIGS = {
    'cpu64': ('cpu', np.float64, None),
    'cpu32': ('cpu', np.float32, None),
    'gpu64': ('gpu', np.float64, None),
    'gpu32': ('gpu', np.float32, None),
}
ABLATION = ['1', '12', '123', '1234']  # O1..O4 enabled cumulatively

for _opts in ABLATION:
    CONFIGS[f'gpu64-o{_opts}'] = ('gpu', np.float64, _opts)
    CONFIGS[f'gpu32-o{_opts}'] = ('gpu', np.float32, _opts)

ALL_GPU64 = ','.join(['gpu64'] + [f'gpu64-o{o}' for o in ABLATION])
ALL_GPU32 = ','.join(['gpu32'] + [f'gpu32-o{o}' for o in ABLATION])
# phases of MatrixCFR.iterate; the optimized solver reports traverse_up, traverse_down
# and update (= average + regret, which its kernels do not separate)
PHASES = ['traverse_up', 'traverse_down', 'average', 'regret', 'update']
RUNTIME_FIELDS = [
    'game', 'nodes', 'infosets', 'impl', 'config', 'setup_s', 'transfer_s',
    'first_iter_ms', 'mean_iter_ms', 'sem_iter_ms', 'iters', 'total_iter_s',
    'pipelined_iter_ms', 'end_to_end_s', 'mem_mb', *(f'{p}_ms' for p in PHASES),
]
CONVERGENCE_FIELDS = [
    'game', 'config', 'iteration', 'exploitability', 'utility_p0', 'iter_time_s',
]


def log(*args):
    print(*args, flush=True)


def parse_list(text):
    return [item for item in text.split(',') if item]


def parse_configs(text):
    configs = parse_list(text)

    for config in configs:
        if config not in CONFIGS:
            sys.exit(f'unknown config {config!r}; choose from {", ".join(CONFIGS)}')

    if any(CONFIGS[c][0] == 'gpu' for c in configs) and not gpu_available():
        log('WARNING: no GPU found, skipping GPU configurations')
        configs = [c for c in configs if CONFIGS[c][0] == 'cpu']

    return configs


def make_solver(enc, config):
    device, dtype, opts = CONFIGS[config]

    if opts is None:
        return MatrixCFR(enc, device, dtype)

    from cfr_optimized import OptimizedCFR

    return OptimizedCFR(enc, dtype, opts)


def append_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with path.open() as file:
            header = next(csv.reader(file), None)

        if header != list(fields):
            # columns changed since the file was written: rewrite it with the new header
            old = read_rows(path)

            with path.open('w', newline='') as file:
                writer = csv.DictWriter(file, fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(old)

    new = not path.exists()

    with path.open('a', newline='') as file:
        writer = csv.DictWriter(file, fields, extrasaction='ignore')

        if new:
            writer.writeheader()

        writer.writerows(rows)


def read_rows(path):
    if not path.exists():
        return []

    with path.open() as file:
        return list(csv.DictReader(file))


def save_environment(out):
    """Record hardware and library versions next to the results."""
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    cpu = next(
        (line.split(':', 1)[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name')),
        platform.processor(),
    )
    env = {
        'host': socket.gethostname(),
        'cpu': cpu,
        'cpu_count': os.cpu_count(),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scipy': version('scipy'),
        'open_spiel': version('open_spiel'),
        'cupy': version('cupy-cuda13x'),
        'gpu': None,
    }

    if gpu_available():
        import cupy

        props = cupy.cuda.runtime.getDeviceProperties(0)
        env['gpu'] = props['name'].decode()
        env['cuda_runtime'] = cupy.cuda.runtime.runtimeGetVersion()

    out.mkdir(parents=True, exist_ok=True)
    (out / f'environment_{env["host"]}.json').write_text(json.dumps(env, indent=2))
    log('environment:', env)


def gpu_memory_pool():
    import cupy

    return cupy.get_default_memory_pool()


class PhaseTimer:
    """Accumulates wall time per phase, synchronizing the device at each tick
    so that asynchronous GPU work is attributed to the right phase."""

    def __init__(self, synchronize):
        self.synchronize = synchronize
        self.totals = defaultdict(float)
        self.last = None

    def start(self):
        self.synchronize()
        self.last = time.perf_counter()

    def __call__(self, phase):
        self.synchronize()
        now = time.perf_counter()
        self.totals[phase] += now - self.last
        self.last = now


def run_iterations(solver, count):
    for _ in range(count):
        solver.iterate()

    solver.synchronize()


# --------------------------------------------------------------------------- validate


def validate(args):
    configs = parse_configs(args.configs)
    failures = 0
    lines = []

    def report(ok, message):
        nonlocal failures
        failures += not ok
        line = f'[{"PASS" if ok else "FAIL"}] {message}'
        lines.append(line)
        log(line)

    for name in parse_list(args.games):
        log(f'== {name}')
        enc = encode_game(name)
        game = pyspiel.load_game(name)
        log(enc.stats())

        # 1) identical iterates to OpenSpiel's (simultaneous-update) vanilla CFR
        from open_spiel.python.algorithms import cfr
        from open_spiel.python.algorithms import exploitability as openspiel_exploitability

        reference = cfr._CFRSolver(
            game,
            alternating_updates=False,
            linear_averaging=False,
            regret_matching_plus=False,
        )
        ours = MatrixCFR(enc, 'cpu', np.float64)

        for _ in range(args.iters):
            reference.evaluate_and_update_policy()
            ours.iterate()

        sigma_bar = ours.average_strategy()
        diff = np.abs(sigma_bar - from_openspiel_policy(enc, reference.average_policy())).max()
        report(diff < 1e-9, f'{name}: average strategy vs OpenSpiel CFR after {args.iters} iterations, max|diff| = {diff:.2e}')

        # 2) our exploitability (matrix best response) vs OpenSpiel's tree-walking one
        if game.num_players() == 2:
            ours_eps = exploitability(enc, sigma_bar)
            reference_eps = openspiel_exploitability.exploitability(
                game, to_openspiel_policy(enc, sigma_bar, game),
            )
            diff = abs(ours_eps - reference_eps)
            report(diff < 1e-9, f'{name}: exploitability {ours_eps:.6f} vs OpenSpiel {reference_eps:.6f}, |diff| = {diff:.2e}')

        # 3) every backend/precision gives the same average strategy and utility as cpu64
        cpu_sigma_bar = sigma_bar
        cpu_utility = ours.expected_utilities()

        for config in configs:
            if config == 'cpu64':
                continue

            device, dtype, opts = CONFIGS[config]
            solver = make_solver(enc, config)
            run_iterations(solver, args.iters)
            tolerance = 1e-9 if dtype == np.float64 else 1e-3
            sigma_bar_config = solver.average_strategy()
            diff_sigma = np.abs(sigma_bar_config - cpu_sigma_bar).max()
            diff_utility = np.abs(solver.expected_utilities() - cpu_utility).max()
            report(
                max(diff_sigma, diff_utility) < tolerance,
                f'{name}: {config} vs cpu64, max|diff| strategy = {diff_sigma:.2e}, utility = {diff_utility:.2e} (tol {tolerance:g})',
            )

            # O2 adds with atomics in a run-dependent order: compare two identical runs
            if opts and '2' in opts:
                again = make_solver(enc, config)
                run_iterations(again, args.iters)
                diff_runs = np.abs(again.average_strategy() - sigma_bar_config).max()
                report(
                    diff_runs < tolerance,
                    f'{name}: {config} run-to-run max|diff| strategy = {diff_runs:.2e} (tol {tolerance:g})',
                )

        # 4) Kuhn poker has a known game value of -1/18 for player 0
        if name == 'kuhn_poker':
            run_iterations(ours, 2000)
            value = ours.expected_utilities()[0]
            report(abs(value + 1 / 18) < 1e-3, f'kuhn_poker: value after {ours.T} iterations = {value:.5f} (exact -1/18 = {-1 / 18:.5f})')

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'validation.txt').write_text('\n'.join(lines) + '\n')
    log(f'{failures} failure(s)')
    sys.exit(1 if failures else 0)


# --------------------------------------------------------------------------- runtime


def time_ours(enc, config, iters, warmup, profile_iters):
    device, dtype, opts = CONFIGS[config]
    on_gpu = device == 'gpu'

    if on_gpu:
        gpu_memory_pool().free_all_blocks()

    start = time.perf_counter()
    solver = make_solver(enc, config)
    solver.synchronize()
    transfer = time.perf_counter() - start

    # the first iteration includes one-time costs (e.g. CuPy kernel compilation/loading,
    # CUDA Graph capture)
    start = time.perf_counter()
    run_iterations(solver, 1)
    first = time.perf_counter() - start
    run_iterations(solver, max(warmup - 1, 0))

    times = []

    for _ in range(iters):
        start = time.perf_counter()
        solver.iterate()
        solver.synchronize()
        times.append(time.perf_counter() - start)

    # throughput without a host synchronization after every iteration, so that the
    # host can enqueue the next iteration while the device still runs this one
    start = time.perf_counter()
    run_iterations(solver, iters)
    pipelined = (time.perf_counter() - start) / iters

    # per-phase profile; synchronizing at every phase boundary adds overhead, and the
    # optimized solver launches its kernels individually here even in graph mode
    timer = PhaseTimer(solver.synchronize)

    for _ in range(profile_iters):
        timer.start()
        solver.iterate(timer)

    if on_gpu:
        mem = gpu_memory_pool().total_bytes()
    else:
        # peak host memory of a fresh solver (constant matrices + one iteration's temporaries)
        del solver
        tracemalloc.start()
        solver = make_solver(enc, config)
        run_iterations(solver, 2)
        mem = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

    del solver
    row = {
        'impl': 'ours',
        'config': config,
        'transfer_s': transfer,
        'first_iter_ms': first * 1e3,
        **summarize(times),
        'pipelined_iter_ms': pipelined * 1e3,
        'mem_mb': mem / 2 ** 20,
    }

    for phase in PHASES:
        if phase in timer.totals:
            row[f'{phase}_ms'] = timer.totals[phase] / max(profile_iters, 1) * 1e3

    if 'average' in timer.totals:
        row['update_ms'] = row['average_ms'] + row['regret_ms']

    return row


def time_openspiel(name, impl, iters):
    """OpenSpiel's own CFR (alternating updates, as used in the paper's baselines)."""
    from open_spiel.python.algorithms import cfr

    game = pyspiel.load_game(name)
    start = time.perf_counter()
    solver = pyspiel.CFRSolver(game) if impl == 'openspiel-cpp' else cfr.CFRSolver(game)
    setup = time.perf_counter() - start
    start = time.perf_counter()
    solver.evaluate_and_update_policy()
    first = time.perf_counter() - start
    times = []

    for _ in range(iters):
        start = time.perf_counter()
        solver.evaluate_and_update_policy()
        times.append(time.perf_counter() - start)

    return {
        'impl': impl,
        'config': 'cpu',
        'setup_s': setup,
        'transfer_s': 0.0,
        'first_iter_ms': first * 1e3,
        **summarize(times),
    }


def summarize(times):
    mean = statistics.fmean(times)
    sem = statistics.stdev(times) / math.sqrt(len(times)) if len(times) > 1 else 0.0

    return {
        'mean_iter_ms': mean * 1e3,
        'sem_iter_ms': sem * 1e3,
        'iters': len(times),
        'total_iter_s': sum(times),
    }


def runtime(args):
    configs = parse_configs(args.configs)
    save_environment(args.out)

    for name in parse_list(args.games):
        log(f'== {name}')
        enc = encode_game(name)
        stats = enc.stats()
        log(stats)
        append_rows(args.out / 'games.csv', list(stats), [stats])
        base = {'game': name, 'nodes': enc.num_nodes, 'infosets': enc.num_infosets}

        for config in configs:
            row = {**base, 'setup_s': enc.setup_seconds, **time_ours(enc, config, args.iters, args.warmup, args.profile_iters)}
            row['end_to_end_s'] = row['setup_s'] + row['transfer_s'] + row['total_iter_s']
            append_rows(args.out / 'runtime.csv', RUNTIME_FIELDS, [row])
            log(f'  {config:16s} {row["mean_iter_ms"]:10.3f} ± {row["sem_iter_ms"]:.3f} ms/iter, '
                f'first {row["first_iter_ms"]:.1f} ms, transfer {row["transfer_s"]:.3f} s, mem {row["mem_mb"]:.3f} MB')

        for impl in parse_list(args.baselines):
            row = {**base, **time_openspiel(name, impl, args.baseline_iters)}
            row['end_to_end_s'] = row['setup_s'] + row['total_iter_s']
            append_rows(args.out / 'runtime.csv', RUNTIME_FIELDS, [row])
            log(f'  {impl:16s} {row["mean_iter_ms"]:10.3f} ± {row["sem_iter_ms"]:.3f} ms/iter')


# --------------------------------------------------------------------------- convergence


def convergence(args):
    configs = parse_configs(args.configs)
    save_environment(args.out)
    checkpoints = sorted({2 ** k for k in range(int(math.log2(args.iters)) + 1)} | {args.iters})

    for name in parse_list(args.games):
        log(f'== {name}')
        enc = encode_game(name)

        for config in configs:
            solver = make_solver(enc, config)
            elapsed = 0.0
            rows = []

            for t in range(1, args.iters + 1):
                start = time.perf_counter()
                solver.iterate()

                if t in checkpoints:
                    solver.synchronize()

                elapsed += time.perf_counter() - start

                if t in checkpoints:
                    sigma_bar = solver.average_strategy()
                    rows.append({
                        'game': name,
                        'config': config,
                        'iteration': t,
                        'exploitability': exploitability(enc, sigma_bar),
                        'utility_p0': solver.expected_utilities()[0],
                        'iter_time_s': elapsed,
                    })

            append_rows(args.out / 'convergence.csv', CONVERGENCE_FIELDS, rows)
            log(f'  {config}: exploitability {rows[0]["exploitability"]:.4g} (T=1) -> '
                f'{rows[-1]["exploitability"]:.4g} (T={args.iters}), {elapsed:.1f} s')


# --------------------------------------------------------------------------- plot


def latest(rows, key):
    """Keep the last row for each key (results files are append-only)."""
    return list({key(row): row for row in rows}.values())


def plot(args):
    import matplotlib

    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42  # embed TrueType fonts in the PDF figures
    import matplotlib.pyplot as plt

    # rows of configurations that no longer exist (e.g. from older runs) are ignored
    runtime_rows = [r for r in latest(read_rows(args.out / 'runtime.csv'), lambda r: (r['game'], r['impl'], r['config']))
                    if r['impl'] != 'ours' or r['config'] in CONFIGS]
    convergence_rows = [r for r in latest(read_rows(args.out / 'convergence.csv'),
                                          lambda r: (r['game'], r['config'], r['iteration']))
                        if r['config'] in CONFIGS]
    game_rows = latest(read_rows(args.out / 'games.csv'), lambda r: r['game'])
    summary = []

    def label(row):
        return row['config'] if row['impl'] == 'ours' else row['impl']

    def number(row, key):
        value = row.get(key) if row else None
        return float(value) if value not in (None, '') else None

    def cell(value, fmt='.3f'):
        return '-' if value is None else format(value, fmt)

    if game_rows:
        summary += [
            '## Games (cf. Tables 7-9)', '',
            '| game | nodes | terminals | infosets | depth | setup (s) | sparsity M_QV / M_HQ / L / G (%) |',
            '|---|---:|---:|---:|---:|---:|---|',
        ]

        for r in sorted(game_rows, key=lambda r: int(r['nodes'])):
            sparsities = ' / '.join(f'{100 * float(r[k]):.2f}' for k in ['sparsity_M_QV', 'sparsity_M_HQ', 'sparsity_L_mean', 'sparsity_G'])
            summary.append(f'| {r["game"]} | {int(r["nodes"]):,} | {int(r["terminals"]):,} | {int(r["infosets"]):,} '
                           f'| {r["depth"]} | {float(r["setup_s"]):.3f} | {sparsities} |')

        summary.append('')

    if runtime_rows:
        by_key = {(r['game'], label(r)): r for r in runtime_rows}
        names = sorted({label(r) for r in runtime_rows})
        games = sorted({r['game'] for r in runtime_rows},
                       key=lambda g: next(int(r['nodes']) for r in runtime_rows if r['game'] == g))

        def ms(game, name, key='mean_iter_ms'):
            return number(by_key.get((game, name)), key)

        # main comparison: CPU, cuSPARSE baseline, fully optimized, OpenSpiel
        main = [n for n in ['cpu64', 'cpu32', 'gpu64', 'gpu32', 'gpu64-o1234', 'gpu32-o1234',
                            'openspiel-cpp', 'openspiel-python'] if n in names]
        # sized for half the text width: one line per implementation, labeled at its right end
        plotted = [('cpu64', 'cpu64'), ('gpu64', 'gpu64 (cuSPARSE)'), ('gpu64-o1234', 'O1–O4 fp64'),
                   ('gpu32-o1234', 'O1–O4 fp32'), ('openspiel-cpp', 'OpenSpiel C++'),
                   ('openspiel-python', 'OpenSpiel Python')]
        short = {'kuhn_poker': 'Kuhn poker', 'leduc_poker': 'Leduc poker', 'liars_dice': "Liar's Dice"}
        # games are equally spaced in order of size (not on a log-V axis)
        sizes = sorted({(int(r['nodes']), r['game']) for r in runtime_rows})
        position = {game: k for k, (_, game) in enumerate(sizes)}
        fig, ax = plt.subplots(figsize=(4.2, 2.6))

        for k, (name, text) in enumerate(n for n in plotted if n[0] in names):
            rows = sorted((r for r in runtime_rows if label(r) == name), key=lambda r: int(r['nodes']))
            x = [position[r['game']] for r in rows]
            y = [float(r['mean_iter_ms']) for r in rows]
            line, = ax.plot(x, y, marker='o', markersize=3, linewidth=1.2, color=f'C{k}')
            ax.annotate(text, (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points',
                        va='center', fontsize=8, color=line.get_color(), annotation_clip=False)

        ax.set(yscale='log', ylabel='Time per iteration (ms)', xlim=(-0.15, len(sizes) - 0.85))
        ax.set_xticks(range(len(sizes)), [f'{short.get(g, g)}\n{v:,}' for v, g in sizes], fontsize=8)
        # one tick per decade covering every point, so the fastest lines can be read too
        all_y = [float(r['mean_iter_ms']) for r in runtime_rows if label(r) in dict(plotted)]
        decades = range(math.floor(math.log10(min(all_y))), math.ceil(math.log10(max(all_y))) + 1)
        ax.set_yticks([10.0 ** d for d in decades])
        ax.minorticks_off()
        ax.tick_params(axis='y', labelsize=8)
        ax.yaxis.label.set_size(9)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        fig.subplots_adjust(right=0.72)
        # trimmed to the drawn content, so that LaTeX can match its height to a table exactly
        for ext in ['png', 'pdf']:
            fig.savefig(args.out / f'runtime.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.02)
        log('wrote', args.out / 'runtime.png')

        summary += ['## Per-iteration runtime, ms (mean ± SEM, synchronized every iteration; cf. Table 2)', '',
                    '| config | ' + ' | '.join(games) + ' |', '|---|' + '---:|' * len(games)]

        for name in names:
            cells = []

            for game in games:
                r = by_key.get((game, name))
                cells.append(f'{float(r["mean_iter_ms"]):.3f} ± {float(r["sem_iter_ms"]):.3f}' if r else '-')

            summary.append(f'| {name} | ' + ' | '.join(cells) + ' |')

        summary += ['', '## Speedup over cpu64 / OpenSpiel (× faster; <1 means slower; cf. Table 3)', '']
        references = [n for n in ['cpu64', 'openspiel-cpp', 'openspiel-python'] if n in names]
        mine = [n for n in main if not n.startswith('openspiel')]
        header = [f'{game} vs {ref}' for ref in references for game in games]
        summary += ['| config | ' + ' | '.join(header) + ' |', '|---|' + '---:|' * len(header)]

        for name in mine:
            cells = []

            for ref in references:
                for game in games:
                    a, b = ms(game, name), ms(game, ref)
                    cells.append(cell(b / a if a and b and name != ref else None, '.2f'))

            summary.append(f'| {name} | ' + ' | '.join(cells) + ' |')

        # ablation of O1-O4 against the cuSPARSE baseline of the same precision
        steps = [('', 'baseline (cuSPARSE)'), ('-o1', '+O1 kernels'), ('-o12', '+O2 path-parallel'),
                 ('-o123', '+O3 fusion'), ('-o1234', '+O4 CUDA Graph')]

        for precision in ['gpu64', 'gpu32']:
            present = [(precision + suffix, title) for suffix, title in steps if precision + suffix in names]

            if len(present) < 2:
                continue

            summary += ['', f'## Ablation of the optimizations, {precision} (ms/iter synchronized | '
                        'pipelined; speedup over the baseline in parentheses)', '',
                        '| step | config | ' + ' | '.join(games) + ' |', '|---|---|' + '---:|' * len(games)]

            for name, title in present:
                cells = []

                for game in games:
                    synced, piped, base = ms(game, name), ms(game, name, 'pipelined_iter_ms'), ms(game, precision)

                    if synced is None:
                        cells.append('-')
                    else:
                        cells.append(f'{synced:.3f} \\| {cell(piped)} ({base / synced:.1f}×)')

                summary.append(f'| {title} | {name} | ' + ' | '.join(cells) + ' |')

            short_title = {'kuhn_poker': 'Kuhn poker', 'leduc_poker': 'Leduc poker', 'liars_dice': "Liar's Dice"}
            fig, axes = plt.subplots(1, len(games), figsize=(4 * len(games), 3.2), squeeze=False)

            for ax, game in zip(axes[0], games):
                titles = [title for name, title in present if ms(game, name) is not None]
                values = [ms(game, name) for name, _ in present if ms(game, name) is not None]
                ax.barh(range(len(values)), values, color='tab:blue')
                ax.set_yticks(range(len(values)), titles if ax is axes[0][0] else [''] * len(values))
                ax.invert_yaxis()
                ax.set(xscale='log', xlabel='ms / iteration', title=short_title.get(game, game),
                       xlim=(min(values) / 2, max(values) * 4))

                for k, value in enumerate(values):
                    ax.text(value, k, f' {value:.3g}', va='center', fontsize=8)

            fig.tight_layout()
            for ext in ['png', 'pdf']:
                fig.savefig(args.out / f'ablation_{precision}.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.02)
            log('wrote', args.out / f'ablation_{precision}.png')

        summary += ['', '## One-time costs, memory and phase profile (ours; phases measured with a '
                    'synchronization at every phase boundary)', '',
                    '| game | config | setup (s) | transfer (s) | first iter (ms) | memory (MB) | '
                    + ' | '.join(f'{p} (ms)' for p in PHASES) + ' |',
                    '|---|---|' + '---:|' * (4 + len(PHASES))]

        for game in games:
            for name in names:
                r = by_key.get((game, name))

                if r and r['impl'] == 'ours':
                    phases = ' | '.join(cell(number(r, f'{p}_ms')) for p in PHASES)
                    summary.append(f'| {game} | {name} | {float(r["setup_s"]):.3f} | {float(r["transfer_s"]):.3f} '
                                   f'| {float(r["first_iter_ms"]):.1f} | {float(r["mem_mb"]):.3f} | {phases} |')

        summary.append('')

    if convergence_rows:
        games = sorted({r['game'] for r in convergence_rows})
        fig, axes = plt.subplots(1, len(games), figsize=(4.5 * len(games), 3.8), squeeze=False)
        summary += ['## Exploitability of the average strategy (cf. Figure 3)', '',
                    '| game | config | iterations | exploitability | utility (player 0) | iteration time (s) |',
                    '|---|---|---:|---:|---:|---:|']

        # names and colors as in the report (and in runtime.png); other configs keep their own name
        style = {'cpu64': ('cpu64', 'C0'), 'gpu64': ('gpu64 (cuSPARSE)', 'C1'),
                 'gpu32': ('gpu32 (cuSPARSE)', 'C7'), 'gpu64-o1234': ('O1–O4 fp64', 'C2'),
                 'gpu32-o1234': ('O1–O4 fp32', 'C3')}
        titles = {'kuhn_poker': 'Kuhn poker', 'leduc_poker': 'Leduc poker', 'liars_dice': "Liar's Dice"}

        for ax, game in zip(axes[0], games):
            present = {r['config'] for r in convergence_rows if r['game'] == game}
            ordered = [c for c in style if c in present] + sorted(present - set(style))

            for config in ordered:
                rows = sorted((r for r in convergence_rows if r['game'] == game and r['config'] == config),
                              key=lambda r: int(r['iteration']))
                text, color = style.get(config, (config, None))
                ax.plot([int(r['iteration']) for r in rows], [float(r['exploitability']) for r in rows],
                        marker='.', label=text, color=color)
                last = rows[-1]
                summary.append(f'| {game} | {config} | {last["iteration"]} | {float(last["exploitability"]):.3e} '
                               f'| {float(last["utility_p0"]):.5f} | {float(last["iter_time_s"]):.2f} |')

            ax.set(xscale='log', yscale='log', xlabel='# iterations', ylabel='Exploitability',
                   title=titles.get(game, game))
            if ax is axes[0][0]:  # same series in every panel: one legend is enough
                ax.legend(loc='upper right')

        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(args.out / f'convergence.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.02)
        log('wrote', args.out / 'convergence.png')
        summary.append('')

    (args.out / 'summary.md').write_text('\n'.join(summary))
    log('wrote', args.out / 'summary.md')


# --------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results', help='results directory')
    commands = parser.add_subparsers(dest='command', required=True)

    p = commands.add_parser('validate', help='correctness checks')
    p.add_argument('--games', default='kuhn_poker,leduc_poker')
    p.add_argument('--configs', default=f'cpu64,cpu32,{ALL_GPU64},{ALL_GPU32}')
    p.add_argument('--iters', type=int, default=100)
    p.set_defaults(func=validate)

    p = commands.add_parser('runtime', help='runtime benchmark')
    p.add_argument('--games', default='kuhn_poker,leduc_poker,liars_dice')
    p.add_argument('--configs', default=f'cpu64,cpu32,{ALL_GPU64},{ALL_GPU32}')
    p.add_argument('--iters', type=int, default=1000, help='timed iterations (paper: 1000)')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--profile-iters', type=int, default=20, help='iterations for the per-phase profile')
    p.add_argument('--baselines', default='openspiel-cpp,openspiel-python',
                   help='OpenSpiel CFR baselines to time (empty string to skip)')
    p.add_argument('--baseline-iters', type=int, default=50)
    p.set_defaults(func=runtime)

    p = commands.add_parser('convergence', help='exploitability vs. iterations')
    p.add_argument('--games', default='kuhn_poker,leduc_poker,liars_dice')
    p.add_argument('--configs', default='cpu64,gpu64,gpu32,gpu64-o1234,gpu32-o1234')
    p.add_argument('--iters', type=int, default=4096, help='paper: 16384')
    p.set_defaults(func=convergence)

    p = commands.add_parser('plot', help='figures and summary tables')
    p.set_defaults(func=plot)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
