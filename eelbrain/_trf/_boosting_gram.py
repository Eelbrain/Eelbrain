"""Gram-matrix statistics for squared-error boosting.

This module changes how candidate errors are evaluated, not the boosting
algorithm.  It constructs the same lagged predictor values that the original
Cython solver evaluates at each cross-validation boundary, precomputes their
second-order statistics, and delegates the state machine to
``_boosting_opt.gram_boosting_runs``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import _boosting_opt as opt


# Response targets are processed in chunks to bound the temporary T x V
# response arrays.  This does not affect the independently fitted targets.
TARGET_CHUNK_SIZE = 64

# Row chunks avoid materializing separate update-design matrices for the
# training and validation subsets.  The full candidate and update designs are
# still required by the first implementation of this backend.
ROW_CHUNK_SIZE = 16_384


@dataclass(frozen=True)
class GramTiming:
    """Internal timing breakdown for reproducible performance measurements."""

    design: float
    gram: float
    cross_product: float
    boosting: float


def rows_for_segments(segments: np.ndarray) -> np.ndarray:
    """Expand ``[start, stop]`` segments into ordered sample indices."""
    segments = np.asarray(segments, dtype=np.int64)
    if segments.ndim != 2 or segments.shape[1] != 2:
        raise ValueError("segments must have shape (n_segments, 2)")
    if len(segments) == 0:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.arange(start, stop, dtype=np.int64) for start, stop in segments])


def lagged_design(
        x: np.ndarray,
        x_pads: np.ndarray,
        segments: np.ndarray,
        i_start_by_x: np.ndarray,
        i_stop_by_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a segment-aware lagged design matrix.

    Parameters
    ----------
    x
        Predictor time series, shape ``(n_predictors, n_times)``.
    x_pads
        Value used for each predictor outside the current segment.
    segments
        Sample ranges whose convolution semantics define the design rows.
    i_start_by_x, i_stop_by_x
        Inclusive start and exclusive stop lag for every predictor.

    Returns
    -------
    design
        Matrix A, shape ``(n_segment_samples, n_coefficients)``. Coefficients
        are predictor-major and then lag-major, matching ``generate_options``
        in the original Cython solver.
    rows
        Absolute sample index of each design row.
    coefficient_predictors
        Predictor group for each coefficient.
    coefficient_lags
        Lag in samples for each coefficient.

    Notes
    -----
    Each segment restarts the convolution. Values whose source sample falls
    outside that segment are replaced with the predictor's padding value.
    Consequently, the design depends on the exact cross-validation segment
    boundaries, even when the selected absolute sample rows are identical.
    """
    x = np.asarray(x, dtype=np.float64)
    x_pads = np.asarray(x_pads, dtype=np.float64)
    segments = np.asarray(segments, dtype=np.int64)
    i_start_by_x = np.asarray(i_start_by_x, dtype=np.int64)
    i_stop_by_x = np.asarray(i_stop_by_x, dtype=np.int64)
    if x.ndim != 2:
        raise ValueError("x must have shape (n_predictors, n_times)")
    n_predictors, n_times = x.shape
    if x_pads.shape != (n_predictors,):
        raise ValueError("x_pads needs one entry per predictor")
    if i_start_by_x.shape != (n_predictors,) or i_stop_by_x.shape != (n_predictors,):
        raise ValueError("lag bounds need one entry per predictor")
    if np.any(i_stop_by_x <= i_start_by_x):
        raise ValueError("each predictor needs at least one lag")

    rows = rows_for_segments(segments)
    coefficient_predictors = np.repeat(np.arange(n_predictors, dtype=np.int64), i_stop_by_x - i_start_by_x)
    coefficient_lags = np.concatenate([
        np.arange(start, stop, dtype=np.int64)
        for start, stop in zip(i_start_by_x, i_stop_by_x)
    ])
    design = np.empty((len(rows), len(coefficient_lags)), dtype=np.float64)

    coefficient = 0
    for predictor in range(n_predictors):
        for shift in range(i_start_by_x[predictor], i_stop_by_x[predictor]):
            row_start = 0
            for segment_start, segment_stop in segments:
                n_rows = segment_stop - segment_start
                row_stop = row_start + n_rows
                source = np.arange(segment_start - shift, segment_stop - shift, dtype=np.int64)
                valid = (source >= segment_start) & (source < segment_stop) & (source >= 0) & (source < n_times)
                column = design[row_start:row_stop, coefficient]
                column.fill(x_pads[predictor])
                column[valid] = x[predictor, source[valid]]
                row_start = row_stop
            coefficient += 1
    return design, rows, coefficient_predictors, coefficient_lags


def _subset_positions(all_rows: np.ndarray, subset_rows: np.ndarray) -> np.ndarray:
    """Locate a split's rows in its train-and-validation design."""
    positions = np.searchsorted(all_rows, subset_rows)
    if np.any(positions == len(all_rows)) or not np.array_equal(all_rows[positions], subset_rows):
        raise RuntimeError("cross-validation rows are not a subset of train-and-validation rows")
    return positions


def _gram_statistics(
        candidate_train: np.ndarray,
        combined_update_design: np.ndarray,
        training_positions: np.ndarray,
        validation_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute predictor-only statistics for one cross-validation split.

    ``candidate_train`` is A_c from the report. ``combined_update_design`` is
    the design for the combined train-and-validation segments; A_u and A_v are
    selected from it in row chunks instead of being materialized separately.
    A_c and A_u can differ at cross-validation segment boundaries. Candidate
    selection uses the training-only design A_c, whereas accepted residual
    updates use A_u, whose segments are the train-and-validation ranges passed
    to the original solver. Keeping them separate is necessary to reproduce
    the original boosting trajectory.

    The returned row-oriented matrices are the transposes of the mathematical
    products. The update q <- q - s G[:, j] needs column j of G; storing G.T in
    C-contiguous order makes that column available as a contiguous row.
    """
    n_coefficients = candidate_train.shape[1]
    candidate_diagonal = np.einsum("ij,ij->j", candidate_train, candidate_train)
    candidate_update = np.zeros((n_coefficients, n_coefficients), dtype=np.float64)
    update_gram = np.zeros_like(candidate_update)
    for start in range(0, len(training_positions), ROW_CHUNK_SIZE):
        stop = min(start + ROW_CHUNK_SIZE, len(training_positions))
        update_train_chunk = combined_update_design[training_positions[start:stop]]
        candidate_train_chunk = candidate_train[start:stop]
        candidate_update += candidate_train_chunk.T @ update_train_chunk
        update_gram += update_train_chunk.T @ update_train_chunk

    validation_gram = np.zeros_like(candidate_update)
    for start in range(0, len(validation_positions), ROW_CHUNK_SIZE):
        positions = validation_positions[start:start + ROW_CHUNK_SIZE]
        update_validate_chunk = combined_update_design[positions]
        validation_gram += update_validate_chunk.T @ update_validate_chunk

    return (
        np.ascontiguousarray(candidate_diagonal),
        np.ascontiguousarray(candidate_update.T),
        np.ascontiguousarray(update_gram.T),
        np.ascontiguousarray(validation_gram.T),
    )


def _response_statistics(
        y: np.ndarray,
        target_slice: slice,
        training_rows: np.ndarray,
        validation_rows: np.ndarray,
        candidate_train: np.ndarray,
        combined_update_design: np.ndarray,
        training_positions: np.ndarray,
        validation_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute initial q_c, q_u, q_v and E_u, E_v for a target chunk.

    At h = 0, r = y and these cross-products are also the transposes of the
    report's target batches B_c, B_u, and B_v. Arrays are target-major for the
    Cython solver, with shape (V_chunk, P).
    """
    training_response = np.ascontiguousarray(y[target_slice][:, training_rows].T)
    validation_response = np.ascontiguousarray(y[target_slice][:, validation_rows].T)
    candidate_q = np.ascontiguousarray((candidate_train.T @ training_response).T)
    update_q = np.zeros_like(candidate_q)
    for start in range(0, len(training_positions), ROW_CHUNK_SIZE):
        stop = min(start + ROW_CHUNK_SIZE, len(training_positions))
        update_train_chunk = combined_update_design[training_positions[start:stop]]
        update_q += (update_train_chunk.T @ training_response[start:stop]).T
    validation_q = np.zeros_like(candidate_q)
    for start in range(0, len(validation_positions), ROW_CHUNK_SIZE):
        stop = min(start + ROW_CHUNK_SIZE, len(validation_positions))
        update_validate_chunk = combined_update_design[validation_positions[start:stop]]
        validation_q += (update_validate_chunk.T @ validation_response[start:stop]).T
    training_error = np.ascontiguousarray(np.einsum("ij,ij->j", training_response, training_response))
    validation_error = np.ascontiguousarray(np.einsum("ij,ij->j", validation_response, validation_response))
    return candidate_q, update_q, validation_q, training_error, validation_error


def boosting_runs(
        y: np.ndarray,
        x: np.ndarray,
        x_pads: np.ndarray,
        split_train: Sequence[np.ndarray],
        split_validate: Sequence[np.ndarray],
        split_train_and_validate: Sequence[np.ndarray],
        i_start_by_x: np.ndarray,
        i_stop_by_x: np.ndarray,
        delta: float,
        mindelta: float,
        selective_stopping: int,
        num_threads: int,
        target_chunk_size: int = TARGET_CHUNK_SIZE,
        return_timing: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, GramTiming]:
    """Fit all splits and targets with shared Gram statistics.

    Gram statistics depend only on predictors and a cross-validation split,
    not on response targets. They are therefore computed once per split.
    Target cross-products use matrix multiplication and are chunked to bound
    memory before the independent Cython state machines run in parallel.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64, order='C')
    x_pads = np.asarray(x_pads, dtype=np.float64)
    i_start_by_x = np.asarray(i_start_by_x, dtype=np.int64)
    i_stop_by_x = np.asarray(i_stop_by_x, dtype=np.int64)
    if target_chunk_size <= 0:
        raise ValueError(f"{target_chunk_size=}: needs to be positive")
    if not (len(split_train) == len(split_validate) == len(split_train_and_validate)):
        raise ValueError("split arrays need the same length")

    n_splits = len(split_train)
    n_targets = len(y)
    n_predictors = len(x)
    i_start = int(np.min(i_start_by_x))
    n_times_h = int(np.max(i_stop_by_x) - i_start)
    hs = np.zeros((n_splits, n_targets, n_predictors, n_times_h), dtype=np.float64)
    failed = np.zeros((n_splits, n_targets), dtype=bool)
    design_seconds = 0.0
    gram_seconds = 0.0
    cross_product_seconds = 0.0
    boosting_seconds = 0.0

    for split_index, (training_segments, validation_segments, update_segments) in enumerate(zip(split_train, split_validate, split_train_and_validate)):
        start = perf_counter()
        candidate_train, training_rows, coefficient_predictors, coefficient_lags = lagged_design(x, x_pads, training_segments, i_start_by_x, i_stop_by_x)
        combined_update_design, update_rows, update_predictors, update_lags = lagged_design(x, x_pads, update_segments, i_start_by_x, i_stop_by_x)
        if not np.array_equal(coefficient_predictors, update_predictors) or not np.array_equal(coefficient_lags, update_lags):
            raise RuntimeError("candidate and update coefficient orders differ")
        validation_rows = rows_for_segments(validation_segments)
        training_positions = _subset_positions(update_rows, training_rows)
        validation_positions = _subset_positions(update_rows, validation_rows)
        design_seconds += perf_counter() - start
        start = perf_counter()
        statistics = _gram_statistics(candidate_train, combined_update_design, training_positions, validation_positions)
        gram_seconds += perf_counter() - start

        for target_start in range(0, n_targets, target_chunk_size):
            target_stop = min(target_start + target_chunk_size, n_targets)
            target_slice = slice(target_start, target_stop)
            start = perf_counter()
            response_statistics = _response_statistics(
                y,
                target_slice,
                training_rows,
                validation_rows,
                candidate_train,
                combined_update_design,
                training_positions,
                validation_positions,
            )
            cross_product_seconds += perf_counter() - start
            start = perf_counter()
            weights, failed_chunk = opt.gram_boosting_runs(
                *statistics,
                *response_statistics,
                coefficient_predictors,
                delta,
                mindelta,
                selective_stopping,
                num_threads,
            )
            boosting_seconds += perf_counter() - start
            lag_indexes = coefficient_lags - i_start
            # Paired advanced indices move the coefficient axis in front of
            # the basic target slice, yielding shape (P, V_chunk).
            hs[split_index, target_slice, coefficient_predictors, lag_indexes] = weights.T
            failed[split_index, target_slice] = failed_chunk
    if return_timing:
        timing = GramTiming(design_seconds, gram_seconds, cross_product_seconds, boosting_seconds)
        return hs, failed, timing
    return hs, failed
