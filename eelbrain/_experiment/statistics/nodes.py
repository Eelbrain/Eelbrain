# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""Result derivatives for statistical tests.

These derivatives orchestrate through other graph nodes, especially the
dataset-producing derivatives that correspond to the public ``Pipeline.load_x``
methods. Cache paths are internal derivative-owned artifacts; only end-product
exports own default public paths. They must not depend on injected facade
loaders or Pipeline-managed naming state, and naming-only path labels must not
be part of canonical cache identity.
"""

from __future__ import annotations

from inspect import getfullargspec
import logging
from pathlib import Path
from typing import Any

from ... import load
from ... import save
from ..._data_obj import Dataset
from ..._exceptions import ConfigurationError
from ..._io.pickle import update_subjects_dir
from ..._text import enumeration
from ..._stats.testnd import _MergedTemporalClusterDist
from ..data import DataSpec
from ..derivative_cache import Dependency, Derivative, OptionSpec, Request, UncachedDerivative
from ..pathing import MRI_SDIR, join_stem_parts, time_window_str
from ..source import ROIData
from .config import ResolvedTestNDSpec, Test

# False and None both mean no source-space baseline correction; normalize to None so that both share one cached artifact
SRC_BASELINE_OPTION = OptionSpec(None, normalize=lambda src_baseline: src_baseline or None)

RESULT_OPTION_DEFAULTS = {
    'samples': None,
    # normalize so that a request reconstructed from a manifest (offline
    # revalidation) re-parses the canonical dict form into a DataSpec
    'data': OptionSpec(None, DataSpec),
    'test': None,
    'tstart': None,
    'tstop': None,
    'pmin': None,
    'baseline': None,
    'src_baseline': SRC_BASELINE_OPTION,
    'smooth': None,
    'samplingrate': None,
    'decim': None,
}

TEST_DATA_OPTION_NAMES = (
    'data',
    'test',
    'baseline',
    'src_baseline',
    'samplingrate',
    'smooth',
)

_RESULT_COMMON_KEY_FIELDS = (
    'session', 'acquisition', 'run', 'epoch', 'raw', 'epoch_rejection',
    'equalize_evoked_count',
)
RESULT_SENSOR_GROUP_KEY_FIELDS = (
    'group', *_RESULT_COMMON_KEY_FIELDS, 'reference',
)
# Group-level artifacts key on 'mri' but not on 'mrisubject': each subject's MRI
# follows from ('mri', 'subject') and is pinned on the per-subject dependency
# edge, whereas the 'mrisubject' state at group level is that of whichever
# subject happens to be current.
RESULT_SOURCE_GROUP_KEY_FIELDS = (
    'group', *_RESULT_COMMON_KEY_FIELDS, 'cov', 'inv', 'src', 'mri',
    'parc', 'common_brain', 'adjacency',
)


def _validate_post_aggregation_test_vars(test_obj: Test):
    """Make sure user is not trying to base aggregation on test-specific vars"""
    model_vars = set(filter(None, (test_obj.model or '').split('%')))
    missing_model_vars = model_vars.intersection(test_obj.vars.vars)
    if missing_model_vars:
        vars_desc = enumeration(sorted(missing_model_vars))
        raise ConfigurationError(f"For evoked tests, Test.vars are computed after averaging. Model variable {vars_desc} can not be provided through Test.vars. Use TwoStageTest or Pipeline.variables instead.")


class ROITestResult:
    """Test results for temporal tests in one or more ROIs

    Attributes
    ----------
    subjects
        Subjects included in the test.
    samples
        ``samples`` parameter used for permutation tests.
    res
        Test result (:class:`testnd.NDTest`) for each ROI.
    n_trials_ds
        Dataset describing how many trials were used in each condition per
        subject.
    """
    subjects: tuple[str, ...]
    samples: int
    res: dict
    n_trials_ds: Dataset

    def __init__(self, subjects, samples, n_trials_ds, merged_dist, res):
        self.subjects = subjects
        self.samples = samples
        self.n_trials_ds = n_trials_ds
        self.merged_dist = merged_dist
        self.res = res

    def __getstate__(self):
        return {attr: getattr(self, attr) for attr in getfullargspec(self.__init__).args[1:]}

    def __setstate__(self, state):
        self.__init__(**state)


class GroupTestResultDerivative(Derivative[Any]):
    """Shared base for cached group-level test results.

    Subclasses define the key fields, :meth:`dependencies` and :meth:`build`.

    Options
    -------
    samples
        Permutation/sample count stored in the cache identity.
    data
        Analysis data family to use (sensor, source, ROI, ...).
    test
        Test definition to run.
    tstart, tstop
        Optional time window for the analysis.
    pmin
        Cluster-forming threshold or ``'tfce'``.
    baseline
        Sensor-space baseline correction.
    src_baseline
        Source-space baseline correction.
    disconnect_labels
        Disconnect source-space cluster adjacency across labels from the
        current ``parc`` state.
    samplingrate
        Sampling rate override for upstream cached data.
    smooth
        Optional source-space smoothing.
    """
    cache_log_level = logging.INFO
    cache_suffix = '.pickle'
    key_options = {**RESULT_OPTION_DEFAULTS, 'disconnect_labels': False}

    def __init__(
            self,
            tests: dict[str, Test],
            epochs: dict[str, Any],
            parcs: dict[str, Any],
            groups: dict[str, tuple[str, ...] | list[str]],
    ):
        self.tests = tests
        self.epochs = epochs
        self.parcs = parcs
        self.groups = groups

    def cache_label(self, ctx: Request) -> str:
        options = ctx.options
        parts = [f'test-{options["test"]}', f'epoch-{ctx.state["epoch"]}', f'data-{options["data"].string}']
        if options['pmin'] == 'tfce':
            parts.append('tfce')
        elif options['pmin'] is not None:
            parts.append(f'p-{options["pmin"]}')
        if options['tstart'] is not None or options['tstop'] is not None:
            parts.append(f'tw-{time_window_str((options["tstart"], options["tstop"]))}')
        if options['samples'] is not None:
            parts.append(f'samples-{options["samples"]}')
        return join_stem_parts(parts)

    def fingerprint(self, ctx: Request) -> dict[str, Any]:
        out = {
            'test': self.tests[ctx.options['test']]._cache_form_without_vars(),
            'epoch': self.epochs[ctx.state['epoch']],
            'subjects': self.groups[ctx.state['group']],
        }
        if ctx.options['data'].source and ctx.state['parc'] in self.parcs:
            out['parc'] = self.parcs[ctx.state['parc']]
        return out

    def normalize_stored_fingerprint(self, fingerprint: dict[str, Any]) -> None:
        fingerprint.pop('single_subject', None)  # constant entry in fingerprints stored before its removal

    def load(self, ctx: Request, path: Path) -> Any:
        res = load.unpickle(path)
        if ctx.options['data'].source:
            update_subjects_dir(res, ctx.root / MRI_SDIR, 2)
        return res

    def save(self, ctx: Request, path: Path, value: Any) -> None:
        save.pickle(value, path)


class EvokedTestDataDerivative(UncachedDerivative[Dataset | ROIData]):
    """Prepared test/report data for sensor, source, and ROI analyses.

    Options
    -------
    data
        Analysis data family to prepare.
    baseline
        Sensor-space baseline correction.
    src_baseline
        Source-space baseline correction.
    samplingrate
        Sampling rate override for upstream cached data.
    smooth
        Optional source-space smoothing.
    """
    name = 'evoked-test-data'
    key_options = {
        'data': OptionSpec(DataSpec('source'), DataSpec),
        'test': None,
        'baseline': None,
        'src_baseline': SRC_BASELINE_OPTION,
        'samplingrate': None,
        'decim': None,
        'smooth': None,
    }

    def validate_options(self, ctx: Request) -> None:
        data = ctx.options['data']
        assert data.sensor + data.source == 1
        if smooth := ctx.options['smooth']:
            if data.sensor:
                raise TypeError(f"{smooth=} for sensor tests")
            elif data.aggregate:
                raise TypeError(f"{smooth=} for ROI tests")
        if data.sensor and (src_baseline := ctx.options['src_baseline']):
            raise TypeError(f"{src_baseline=} for sensor tests")
        test_obj = self.tests[ctx.options['test']]
        if test_obj.vars:
            _validate_post_aggregation_test_vars(test_obj)

    def override_key_fields(self, ctx: Request) -> tuple[str, ...]:
        # Source-space fields identify the artifact only for source/ROI analyses
        # (see dependencies); a sensor test uses only evoked-group-dataset.
        fields = ('group', 'epoch', 'raw', 'session', 'acquisition', 'epoch_rejection', 'equalize_evoked_count')
        data = ctx.options['data']
        if data.source:
            fields += ('mri', 'cov', 'inv', 'src', 'parc', 'common_brain', 'adjacency')  # see RESULT_SOURCE_GROUP_KEY_FIELDS
        else:
            fields += ('reference',)
        return fields

    def __init__(
            self,
            tests: dict[str, Test],
            epochs: dict[str, Any],
            groups: dict[str, tuple[str, ...] | list[str]],
    ):
        self.tests = tests
        self.epochs = epochs
        self.groups = groups

    def fingerprint(self, ctx: Request) -> dict[str, Any]:
        return {'test': self.tests[ctx.options['test']]._cache_form_without_vars()}

    def dependencies(self, ctx: Request) -> tuple[Dependency, ...]:
        data = ctx.options['data']
        test_obj = self.tests[ctx.options['test']]
        model = test_obj.model or ''
        if data.sensor:
            name = 'evoked-group-dataset'
            options = ctx.options_for('evoked', 'baseline', 'samplingrate', 'decim', 'data', model=model, cat=test_obj.cat, ndvar=True)
            shell_state = {}
        else:
            name = 'evoked-stc-group-dataset'
            morph = not data.aggregate
            options = ctx.options_for('evoked-stc-group-dataset', 'baseline', 'src_baseline', 'samplingrate', 'decim', 'data', ndvar=True, model=model, morph=morph, cat=test_obj.cat)
            shell_state = {'reference': ''}  # source localization handles referencing internally (EvokedStcDerivative.fixed_state)
        deps = [Dependency(name, label='dataset', options=options)]
        if test_obj._test_vars:
            shell_options = ctx.options_for('evoked-group-dataset', 'samplingrate', 'decim', model=model)
            deps.append(Dependency('evoked-group-dataset', label='events', view='shell', state=shell_state, options=shell_options))
        return tuple(deps)

    def dependency_fingerprint_override(self, ctx: Request, dep: Dependency, dep_ctx: Request) -> dict[str, Any] | None:
        """Depend on the values the test reads, not the definitions behind them

        Restricting them to the subjects that are analyzed keeps a group membership
        change involving other subjects from invalidating the result. The shell
        already carries :attr:`Pipeline.variables`; only the test's own are applied
        on top, exactly as in :meth:`build` (see :meth:`Test._resolve_vars`).
        """
        if dep.label != 'events':
            return None
        return self.tests[ctx.options['test']]._resolve_vars(ctx.load(dep.label), self.groups)

    def build(self, ctx: Request) -> Dataset | ROIData:
        data = ctx.options['data']
        test_obj = self.tests[ctx.options['test']]
        ds = ctx.load('dataset')

        if data.source and data.aggregate:
            assert isinstance(ds, ROIData)
            test_obj._resolve_vars(ds.n_trials_ds, self.groups)
            for label_ds in ds.label_data.values():
                test_obj._resolve_vars(label_ds, self.groups)
            return ds

        assert isinstance(ds, Dataset)
        test_obj._resolve_vars(ds, self.groups)
        if data.sensor:
            return ds

        if smooth := ctx.options['smooth']:
            y = data.response_key(ds)
            ds[y] = ds[y].smooth('source', smooth, 'gaussian')
        return ds


class TestResultDerivative(GroupTestResultDerivative):
    """Cached statistical test result (options: see :class:`GroupTestResultDerivative`)."""
    name = 'test-result'

    def override_key_fields(self, ctx: Request) -> tuple[str, ...]:
        data = ctx.options['data']
        if data is None:
            raise RuntimeError(f"{self.name!r} requires the 'data' option")
        if data.source:
            return RESULT_SOURCE_GROUP_KEY_FIELDS
        return RESULT_SENSOR_GROUP_KEY_FIELDS

    def dependencies(self, ctx: Request) -> tuple[Dependency, ...]:
        return (Dependency('evoked-test-data', options=ctx.options_for('evoked-test-data', *TEST_DATA_OPTION_NAMES)),)

    def build(self, ctx: Request):
        test_obj = self.tests[ctx.options['test']]
        data = ctx.options['data']
        test_spec = ResolvedTestNDSpec.from_request(ctx)
        data_value = ctx.load('evoked-test-data')
        if isinstance(data_value, ROIData):
            subjects = list(self.groups[ctx.state['group']])
            n_per_label = {label: len(ds['subject'].cells) for label, ds in data_value.label_data.items()}
            do_mcc = len(data_value.label_data) > 1 and ctx.options['pmin'] not in (None, 'tfce') and len(set(n_per_label.values())) == 1
            label_results = {
                label: test_spec.make_result('label_tc', ds, test_obj, do_mcc)
                for label, ds in data_value.label_data.items()
            }
            merged_dist = _MergedTemporalClusterDist([res._cdist for res in label_results.values()]) if do_mcc else None
            return ROITestResult(subjects, ctx.options['samples'], data_value.n_trials_ds, merged_dist, label_results)
        if data.sensor and len(data_value.info['sensor_types']) > 1:
            desc = ', '.join(data_value.info['sensor_types'])
            raise RuntimeError(f"Data contains more than one sensor type ({desc}). Mass-univariate tests are not designed for multiple sensor types. Use the data argument to perform test on one sensor type.")
        return test_spec.make_result(test_spec.data.response_key(data_value), data_value, test_obj)
