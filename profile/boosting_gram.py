"""Reproducible public-API benchmark for L2 boosting backends.

Set BLAS thread variables before starting Python to keep the thread budget
explicit. For example, in PowerShell::

    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    python profile/boosting_gram.py --preset medium --workers 1 --repeat 3

The benchmark reports every repetition and the median; it does not select the
fastest run. Gram phase timings are internal diagnostics attached to the debug
fit. End-to-end measurements always call :func:`eelbrain.boosting`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import platform
from statistics import median
import sys
from time import perf_counter

import numpy as np

import eelbrain
from eelbrain import NDVar, Scalar, UTS, boosting, configure


PRESETS = {
    'small': dict(n_times=2_000, n_predictors=2, n_lags=10, n_targets=1),
    'medium': dict(n_times=10_000, n_predictors=4, n_lags=20, n_targets=32),
    'large': dict(n_times=60_000, n_predictors=2, n_lags=50, n_targets=64),
}


def make_data(
        n_times: int,
        n_predictors: int,
        n_lags: int,
        n_targets: int,
        seed: int,
) -> tuple[NDVar, NDVar, float]:
    """Create fixed-seed synthetic predictor and response NDVars."""
    start = perf_counter()
    rng = np.random.default_rng(seed)
    x_array = rng.standard_normal((n_predictors, n_times))
    design = np.zeros((n_times, n_predictors * n_lags))
    for predictor in range(n_predictors):
        for lag in range(n_lags):
            design[lag:, predictor * n_lags + lag] = x_array[predictor, :n_times - lag]
    weights = rng.uniform(-0.05, 0.05, (n_predictors * n_lags, n_targets))
    y_array = (design @ weights + 0.1 * rng.standard_normal((n_times, n_targets))).T
    time = UTS(0.0, 0.01, n_times)
    x = NDVar(x_array, (Scalar('predictor', np.arange(n_predictors)), time), name='x')
    y = NDVar(y_array, (Scalar('target', np.arange(n_targets)), time), name='y')
    return y, x, perf_counter() - start


def peak_rss_bytes() -> int | None:
    """Return process peak RSS when available, otherwise current RSS."""
    try:
        import psutil
    except ImportError:
        return None
    memory = psutil.Process().memory_info()
    return int(getattr(memory, 'peak_wset', memory.rss))


def kernel_array(result) -> np.ndarray:
    """Flatten one- or multi-predictor kernels for numerical comparison."""
    if isinstance(result.h, tuple):
        return np.concatenate([h.x.ravel() for h in result.h])
    return result.h.x.ravel()


def run_backend(
        backend: str,
        y: NDVar,
        x: NDVar,
        n_lags: int,
        repeat: int,
) -> tuple[list[dict], object]:
    """Measure repeated end-to-end public API calls."""
    runs = []
    last_result = None
    for _ in range(repeat):
        rss_before = peak_rss_bytes()
        start = perf_counter()
        result = boosting(y, x, 0.0, n_lags * x.time.tstep, error='l2', delta=0.005, mindelta=0.005, partitions=3, selective_stopping=1, backend=backend, debug=True)
        end_to_end = perf_counter() - start
        evaluation_start = perf_counter()
        result.fit.evaluate_fit()
        evaluation = perf_counter() - evaluation_start
        rss_after = peak_rss_bytes()
        run = {
            'end_to_end_seconds': end_to_end,
            'fit_seconds': result.execution_context.duration,
            'evaluation_seconds': evaluation,
            'peak_rss_bytes_before': rss_before,
            'peak_rss_bytes_after': rss_after,
        }
        if result.fit.gram_timing is not None:
            run['gram_phases_seconds'] = asdict(result.fit.gram_timing)
        runs.append(run)
        last_result = result
    return runs, last_result


def benchmark(preset: str, workers: int, repeat: int, seed: int) -> dict:
    """Benchmark one workload and return JSON-serializable results."""
    workload = PRESETS[preset]
    y, x, preparation = make_data(**workload, seed=seed)
    configure(n_workers=workers)
    original_runs, original = run_backend('original', y, x, workload['n_lags'], repeat)
    gram_runs, gram = run_backend('gram', y, x, workload['n_lags'], repeat)
    original_median = median(run['end_to_end_seconds'] for run in original_runs)
    gram_median = median(run['end_to_end_seconds'] for run in gram_runs)
    return {
        'preset': preset,
        'workload': workload,
        'data_preparation_seconds': preparation,
        'workers': workers,
        'repeat': repeat,
        'original': original_runs,
        'gram': gram_runs,
        'median_end_to_end_speedup': original_median / gram_median,
        'numerical_comparison': {
            'maximum_absolute_kernel_difference': float(np.max(np.abs(kernel_array(original) - kernel_array(gram)))),
            'maximum_absolute_r_difference': float(np.max(np.abs(np.asarray(original.r) - np.asarray(gram.r)))),
            'maximum_absolute_proportion_explained_difference': float(np.max(np.abs(np.asarray(original.proportion_explained) - np.asarray(gram.proportion_explained)))),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=(*PRESETS, 'all'), default='small')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261211)
    parser.add_argument('--output', type=argparse.FileType('w'), help='JSON output file (default: stdout)')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers needs to be positive')
    if args.repeat < 1:
        parser.error('--repeat needs to be positive')

    presets = PRESETS if args.preset == 'all' else (args.preset,)
    output = {
        'environment': {
            'python': platform.python_version(),
            'eelbrain': eelbrain.__version__,
            'numpy': np.__version__,
            'platform': platform.platform(),
            'processor': platform.processor(),
            'thread_environment': {name: os.getenv(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        },
        'benchmarks': [benchmark(preset, args.workers, args.repeat, args.seed) for preset in presets],
    }
    output_file = args.output or sys.stdout
    json.dump(output, output_file, indent=2)
    print(file=output_file)


if __name__ == '__main__':
    main()
