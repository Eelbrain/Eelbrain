"""Tests for the optional Gram-matrix L2 boosting backend."""
import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from eelbrain import boosting, configure, datasets
from eelbrain._trf import _boosting_opt
from eelbrain._trf._boosting import package_splits
from eelbrain._trf._boosting_gram import _gram_statistics, _response_statistics, _subset_positions, boosting_runs, lagged_design, rows_for_segments


def test_gram_statistics() -> None:
    """Gram formulas reproduce direct residual errors and cross-products."""
    x = np.array([
        [0.2, -0.1, 0.4, 0.3, -0.5, 0.8, 0.1, -0.2, 0.7, 0.3, -0.4, 0.5],
        [0.1, 0.6, -0.3, 0.2, 0.9, -0.7, 0.5, 0.4, -0.2, 0.8, 0.3, -0.1],
    ])
    y = np.array([[0.3, -0.4, 0.2, 0.1, -0.6, 0.7, 0.5, -0.2, 0.9, 0.1, -0.3, 0.4]])
    x_pads = np.array([0.0, -0.25])
    training_segments = np.array([[0, 4], [7, 12]], dtype=np.int64)
    validation_segments = np.array([[4, 7]], dtype=np.int64)
    update_segments = np.array([[0, 12]], dtype=np.int64)
    i_start = np.array([-1, 0], dtype=np.int64)
    i_stop = np.array([2, 3], dtype=np.int64)

    candidate_train, training_rows, _, _ = lagged_design(x, x_pads, training_segments, i_start, i_stop)
    combined_update_design, update_rows, _, _ = lagged_design(x, x_pads, update_segments, i_start, i_stop)
    validation_rows = rows_for_segments(validation_segments)
    training_positions = _subset_positions(update_rows, training_rows)
    validation_positions = _subset_positions(update_rows, validation_rows)
    candidate_diagonal, candidate_update_rows, update_gram_rows, validation_gram_rows = _gram_statistics(candidate_train, combined_update_design, training_positions, validation_positions)
    candidate_q, update_q, validation_q, training_error, validation_error = _response_statistics(y, slice(0, 1), training_rows, validation_rows, candidate_train, combined_update_design, training_positions, validation_positions)

    training_response = y[0, training_rows]
    validation_response = y[0, validation_rows]
    update_train = combined_update_design[training_positions]
    update_validate = combined_update_design[validation_positions]

    # Lock the report-to-code mapping, including the transposed row storage.
    assert_allclose(candidate_diagonal, np.diag(candidate_train.T @ candidate_train))
    assert_allclose(candidate_update_rows, (candidate_train.T @ update_train).T)
    assert_allclose(update_gram_rows, (update_train.T @ update_train).T)
    assert_allclose(validation_gram_rows, (update_validate.T @ update_validate).T)
    assert_allclose(candidate_q, (candidate_train.T @ training_response[:, None]).T)
    assert_allclose(update_q, (update_train.T @ training_response[:, None]).T)
    assert_allclose(validation_q, (update_validate.T @ validation_response[:, None]).T)

    for coordinate in range(candidate_train.shape[1]):
        for step in (-0.05, 0.05):
            direct_error = np.sum((training_response - step * candidate_train[:, coordinate]) ** 2)
            gram_error = training_error[0] - 2 * step * candidate_q[0, coordinate] + step**2 * candidate_diagonal[coordinate]
            assert_allclose(gram_error, direct_error, atol=1e-14, rtol=1e-14)

    coordinate = 2
    step = -0.05
    updated_training_residual = training_response - step * update_train[:, coordinate]
    updated_validation_residual = validation_response - step * update_validate[:, coordinate]
    assert_allclose(candidate_q[0] - step * candidate_update_rows[coordinate], candidate_train.T @ updated_training_residual, atol=1e-14)
    assert_allclose(update_q[0] - step * update_gram_rows[coordinate], update_train.T @ updated_training_residual, atol=1e-14)
    assert_allclose(validation_q[0] - step * validation_gram_rows[coordinate], update_validate.T @ updated_validation_residual, atol=1e-14)
    assert_allclose(training_error[0] - 2 * step * update_q[0, coordinate] + step**2 * update_gram_rows[coordinate, coordinate], updated_training_residual @ updated_training_residual, atol=1e-14)
    assert_allclose(validation_error[0] - 2 * step * validation_q[0, coordinate] + step**2 * validation_gram_rows[coordinate, coordinate], updated_validation_residual @ updated_validation_residual, atol=1e-14)


@pytest.mark.parametrize(('selective_stopping', 'n_workers'), [(0, 1), (1, 1), (2, 1), (1, 2)])
def test_gram_low_level_equivalence(selective_stopping: int, n_workers: int) -> None:
    """Cython solvers agree with mixed lags and distinct boundary designs."""
    rng = np.random.default_rng(20261211)
    x = np.ascontiguousarray(rng.standard_normal((2, 180)))
    x_pads = np.array([0.0, 0.15])
    i_start = np.array([-2, 0], dtype=np.int64)
    i_stop = np.array([3, 4], dtype=np.int64)
    training = np.array([[0, 60], [120, 180]], dtype=np.int64)
    validation = np.array([[60, 120]], dtype=np.int64)
    update = np.array([[0, 180]], dtype=np.int64)
    design, rows, _, _ = lagged_design(x, x_pads, update, i_start, i_stop)
    weights = rng.uniform(-0.08, 0.08, (design.shape[1], 4))
    y = np.ascontiguousarray((design @ weights + 0.03 * rng.standard_normal((len(rows), 4))).T)
    delta = 0.01
    mindelta = 0.005

    original_h, original_failed = _boosting_opt.boosting_runs(
        y,
        x,
        x_pads,
        package_splits([training]),
        package_splits([validation]),
        package_splits([update]),
        i_start,
        i_stop,
        delta,
        mindelta,
        2,
        selective_stopping,
        n_workers,
    )
    gram_h, gram_failed = boosting_runs(
        y,
        x,
        x_pads,
        [training],
        [validation],
        [update],
        i_start,
        i_stop,
        delta,
        mindelta,
        selective_stopping,
        n_workers,
        target_chunk_size=2,
    )
    assert_array_equal(gram_failed, original_failed)
    assert_allclose(gram_h, original_h, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ('seed', 'selective_stopping', 'mindelta', 'n_workers', 'target_chunk_size'),
    [
        (0, 0, 0.02, 1, 1),
        (1, 1, 0.02, 1, 2),
        (2, 2, 0.02, 1, 7),
        (3, 0, 0.005, 2, 2),
        (4, 1, 0.005, 2, 3),
        (5, 2, 0.005, 2, 7),
    ],
)
def test_gram_randomized_differential(
        seed: int,
        selective_stopping: int,
        mindelta: float,
        n_workers: int,
        target_chunk_size: int,
) -> None:
    """Gram and residual solvers agree across deterministic random workloads."""
    rng = np.random.default_rng(seed)
    n_times = 240
    x = np.ascontiguousarray(rng.standard_normal((3, n_times)))
    x_pads = np.array([0.0, 0.2, -0.15])
    i_start = np.array([-3, 0, 1], dtype=np.int64)
    i_stop = np.array([2, 4, 5], dtype=np.int64)
    split_train = [
        np.array([[0, 80], [160, 240]], dtype=np.int64),
        np.array([[40, 120], [200, 240]], dtype=np.int64),
    ]
    split_validate = [
        np.array([[80, 160]], dtype=np.int64),
        np.array([[0, 40], [120, 200]], dtype=np.int64),
    ]
    split_update = [
        np.array([[0, 240]], dtype=np.int64),
        np.array([[0, 240]], dtype=np.int64),
    ]

    design, _, _, _ = lagged_design(x, x_pads, split_update[0], i_start, i_stop)
    weights = rng.uniform(-0.08, 0.08, (design.shape[1], 7))
    y = np.ascontiguousarray(
        (design @ weights + 0.025 * rng.standard_normal((n_times, 7))).T)
    delta = 0.02

    original_h, original_failed = _boosting_opt.boosting_runs(
        y,
        x,
        x_pads,
        package_splits(split_train),
        package_splits(split_validate),
        package_splits(split_update),
        i_start,
        i_stop,
        delta,
        mindelta,
        2,
        selective_stopping,
        n_workers,
    )
    gram_h, gram_failed = boosting_runs(
        y,
        x,
        x_pads,
        split_train,
        split_validate,
        split_update,
        i_start,
        i_stop,
        delta,
        mindelta,
        selective_stopping,
        n_workers,
        target_chunk_size=target_chunk_size,
    )

    assert_array_equal(gram_failed, original_failed)
    assert_allclose(gram_h, original_h, atol=1e-12, rtol=0)


def test_gram_public_api() -> None:
    """Public dispatch is compatible and preserves held-out fit results."""
    configure(n_workers=1)
    data = datasets._get_continuous(ynd=True)
    kwargs = dict(data=data, partitions=3, test=1, selective_stopping=1)
    default = boosting('ynd', ['x1', 'x2'], -0.1, 0.2, **kwargs)
    original = boosting('ynd', ['x1', 'x2'], -0.1, 0.2, backend='original', **kwargs)
    gram = boosting('ynd', ['x1', 'x2'], -0.1, 0.2, backend='gram', **kwargs)

    for default_h, original_h in zip(default.h, original.h):
        assert_array_equal(default_h, original_h)
    for original_h, gram_h in zip(original.h, gram.h):
        assert_allclose(gram_h, original_h, atol=1e-12, rtol=0)
    assert_allclose(gram.r, original.r, atol=1e-14, rtol=0)
    assert_allclose(gram.r_rank, original.r_rank, atol=1e-14, rtol=0)
    assert_allclose(gram.l1_residual, original.l1_residual, atol=1e-12, rtol=0)
    assert_allclose(gram.l2_residual, original.l2_residual, atol=1e-12, rtol=0)
    assert_allclose(gram.proportion_explained, original.proportion_explained, atol=1e-14, rtol=0)
    assert gram.backend == 'gram'
    assert "backend='gram'" in repr(gram)
    assert pickle.loads(pickle.dumps(gram)).backend == 'gram'


def test_gram_public_api_basis_and_lag_windows() -> None:
    """Basis processing and predictor-specific lag windows remain shared."""
    configure(n_workers=1)
    data = datasets._get_continuous()
    kwargs = dict(data=data, basis=0.2, partitions=3, test=1, selective_stopping=2)
    original = boosting('y', ['x1', 'x2'], [-0.1, 0.0], [0.2, 0.4], backend='original', **kwargs)
    gram = boosting('y', ['x1', 'x2'], [-0.1, 0.0], [0.2, 0.4], backend='gram', **kwargs)
    for original_h, gram_h in zip(original.h, gram.h):
        assert_allclose(gram_h, original_h, atol=1e-12, rtol=0)
    assert_allclose(gram.r, original.r, atol=1e-14, rtol=0)


def test_gram_failed_fit() -> None:
    """A fit that never improves validation is reported and kept as zero."""
    x = np.linspace(-1.0, 1.0, 120, dtype=np.float64)[None]
    x_pads = np.zeros(1)
    training = np.array([[0, 60]], dtype=np.int64)
    validation = np.array([[60, 120]], dtype=np.int64)
    update = np.array([[0, 120]], dtype=np.int64)
    y = np.concatenate([x[0, :60], -x[0, 60:]])[None]
    i_start = np.array([0], dtype=np.int64)
    i_stop = np.array([1], dtype=np.int64)
    args = (y, x, x_pads, package_splits([training]), package_splits([validation]), package_splits([update]), i_start, i_stop, 0.01, 0.01, 2, 0, 1)
    original_h, original_failed = _boosting_opt.boosting_runs(*args)
    gram_h, gram_failed = boosting_runs(y, x, x_pads, [training], [validation], [update], i_start, i_stop, 0.01, 0.01, 0, 1)
    assert_array_equal(gram_failed, original_failed)
    assert_array_equal(gram_failed, [[True]])
    # Preserve the original failed-kernel handling. A failed kernel is marked
    # as not meaningful; it is not necessarily rewritten to zero.
    assert_array_equal(gram_h, original_h)


def test_gram_public_api_validation() -> None:
    data = datasets._get_continuous()
    with pytest.raises(ValueError, match="needs to be 'original' or 'gram'"):
        boosting('y', 'x1', 0, 0.1, data=data, partitions=3, backend='unknown')
    with pytest.raises(ValueError, match="only supports squared L2 loss"):
        boosting('y', 'x1', 0, 0.1, data=data, partitions=3, error='l1', backend='gram')
