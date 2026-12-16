# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""Test Pipeline using mne-python sample data"""
import itertools
import json
import logging
from os.path import join, exists, relpath
from os import remove, utime
from pathlib import Path
import shutil
from tempfile import mkdtemp
import tomllib
from unittest.mock import patch
import pytest
import warnings
from warnings import catch_warnings, filterwarnings

import mne
import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal

from eelbrain import *
from eelbrain import gui
from eelbrain.pipeline import *
from eelbrain._exceptions import ConfigurationError, DataError
from eelbrain._experiment.covariance import EpochCovariance
from eelbrain._experiment.derivative_cache import ALLOW_PROTECTED_OVERWRITE, DependencyTree, ProtectedArtifactError
from eelbrain._experiment.derivative_cache.garbage_collection import GCCategory
from eelbrain._experiment.parc.nodes import AnnotDerivative
from eelbrain._experiment.pathing import BIDS_ENTITY_KEYS, LOG_DIR, ica_file_path
from eelbrain._experiment.preprocessing import RawFilterElliptic, ica_input_name, raw_node_name
from eelbrain._experiment.data import DataSpec
from eelbrain._experiment.variable_def import EvalVar, LabelVar, Variables
from eelbrain.testing import assert_dataobj_equal, hide_plots, requires_mne_sample_data


def _test_result_manifest_path(
        e,
        test: str,
        tstart: float,
        tstop: float,
        pmin,
        *,
        node: str = 'test-result',
        samples: int,
        data: str,
        disconnect_labels: bool = False,
        baseline=True,
        src_baseline=None,
        smooth=None,
        samplingrate=None,
) -> Path:
    options = {
        'data': DataSpec.coerce(data),
        'samples': samples,
        'test': test,
        'tstart': tstart,
        'tstop': tstop,
        'pmin': pmin,
        'disconnect_labels': disconnect_labels,
        'baseline': baseline,
        'src_baseline': src_baseline,
        'smooth': smooth,
        'samplingrate': samplingrate,
    }
    return e._derivatives.resolve(node, state=e.state, options=options).manifest_path


def _trf_group_shell(e, x: str, tstart: float, tstop: float) -> Dataset:
    "The trf-group-dataset ``shell`` view for the pipeline's current state"
    options = {**e._trf_options(x, tstart, tstop, 'boosting', None, None, False), 'scale': None, 'smooth': None, 'trfs': True}
    return e._load_derivative('trf-group-dataset', options=options, view='shell')


@pytest.fixture(scope='session')
def _samples_templates(tmp_path_factory):
    "Per-session cache of sample-experiment templates, keyed by setup configuration"
    return tmp_path_factory.mktemp('samples_templates'), {}


def _samples_template(
        template_dir: Path,
        cache: dict,
        n_subjects: int = 3,
        n_tasks: int = 1,
        n_segments: int = 4,
        n_runs: int = 1,
        mris: bool = False,
        pick: str = 'mag',
) -> Path:
    """Session-cached dataset template for one setup configuration

    Templates for the standard single-task dataset additionally contain the
    cached ``tsss`` and ``1-40`` raw derivatives of :class:`SampleExperiment`,
    which most tests start from, and with ``mris`` the ``ico-2`` source space.
    The derivative cache is root-relative and ``copytree`` preserves mtimes, so
    each test's copy starts with cache hits.
    """
    key = (n_subjects, n_tasks, n_segments, n_runs, mris, pick)
    if key not in cache:
        template = Path(mkdtemp(prefix='template-', dir=template_dir))  # unique, so that a failed build does not block later templates
        datasets.setup_samples_experiment(template, n_subjects, n_tasks, n_segments, n_runs, mris, pick=pick)
        root = template / 'SampleExperiment'
        if (n_tasks, n_runs, pick) == (1, 1, 'mag'):
            from eelbrain._experiment.tests.sample_experiment import SampleExperiment

            set_log_level('warning', 'mne')
            e = SampleExperiment(root)
            for _ in e:
                e.load_raw(raw='1-40')
                if mris:
                    e.load_src(src='ico-2')
        cache[key] = root
    return cache[key]


@pytest.fixture
def samples_experiment(_samples_templates, tmp_path):
    """Sample-experiment dataset roots backed by per-configuration templates.

    ``datasets.setup_samples_experiment`` is expensive, so each distinct
    configuration is built only once per test session and cached. Every call
    returns a fresh copy of the relevant template, so tests stay isolated while
    the dataset is generated only once per kind.
    """
    template_dir, cache = _samples_templates
    counter = itertools.count()

    def make(
            n_subjects: int = 3,
            n_tasks: int = 1,
            n_segments: int = 4,
            n_runs: int = 1,
            mris: bool = False,
            pick: str = 'mag',
    ) -> str:
        if not mne.datasets.has_dataset("sample"):
            pytest.skip("mne sample data unavailable")
        template = _samples_template(template_dir, cache, n_subjects, n_tasks, n_segments, n_runs, mris, pick)
        root = tmp_path / f'experiment-{next(counter)}' / 'SampleExperiment'
        shutil.copytree(template, root)
        return str(root)

    return make


@pytest.fixture
def samples_trf_experiment(_samples_templates, tmp_path):
    """Configured :class:`SampleTRF` experiments backed by a warmed session template.

    Like ``samples_experiment(n_subjects=1)``, but the
    session-cached template additionally contains the ``{stim}~env.pickle``
    UTS predictor files (one 60-sample random time series per ``modality``
    stimulus, at the epochs' native tstep) and the derived raw/epoch artifacts
    for the standard TRF test state (subject R0000, epoch 'target', raw
    '1-40', no rejection, sensor space). The derivative cache is root-relative
    and ``copytree`` preserves mtimes, so each test's copy starts with cache
    hits for everything but what the test itself adds (e.g. the fit). Every
    call returns a fresh :class:`SampleTRF` instance, already set to the
    standard state, on its own copy of the template.
    """
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    template_dir, cache = _samples_templates
    counter = itertools.count()
    state = {'subject': 'R0000', 'epoch': 'target', 'epoch_rejection': '', 'raw': '1-40', 'inv': ''}

    def make():
        if not mne.datasets.has_dataset("sample"):
            pytest.skip("mne sample data unavailable")
        set_log_level('warning', 'mne')
        if 'trf' not in cache:
            base = _samples_template(template_dir, cache, n_subjects=1)
            template = Path(mkdtemp(prefix='template-', dir=template_dir)) / 'SampleExperiment'
            shutil.copytree(base, template)
            e = SampleTRF(template)
            e.set(**state)
            # warm the raw/epoch derivatives; the native (decimated) tstep is an
            # integer ratio of the raw rate, so predictors at this tstep need no resampling
            tstep = e.load_epochs(reject=False)['mag'].time.tstep
            pdir = template / 'derivatives' / 'predictors'
            pdir.mkdir(parents=True, exist_ok=True)
            rng = np.random.RandomState(0)
            for stim in ('auditory', 'visual'):
                save.pickle(NDVar(rng.normal(size=60), UTS(0, tstep, 60), name='env'), pdir / f'{stim}~env.pickle')
            cache['trf'] = template
        root = tmp_path / f'experiment-{next(counter)}' / 'SampleExperiment'
        shutil.copytree(cache['trf'], root)
        e = SampleTRF(root)
        e.set(**state)
        return e

    return make


@requires_mne_sample_data
def test_sample(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(mris=True)
    e = SampleExperiment(root)

    assert e.get('raw') == '1-40'
    assert e.get('subject') == 'R0000'
    assert e.get('subject', subject='R0002') == 'R0002'
    assert e._raw['raw'].name == 'raw'
    assert e._parcs['ac'].name == 'ac'
    assert e._parcs['lobes'].name == 'lobes'
    dep_tree = e.load_evoked(show_dependencies=True)
    assert isinstance(dep_tree, DependencyTree)
    tree = dep_tree.text(1000)
    assert 'evoked [derivative]' in tree
    # Dataset assembly is always uncached
    assert 'epochs [uncached]' in tree
    wrapped_tree = dep_tree.text(max_line_length=60)
    assert all(len(line) <= 60 for line in wrapped_tree.splitlines())

    # wildcard formatting
    with e._temporary_state:
        state = e.state
        state['subject'] = '*'
        assert str(ica_file_path(state, '*', datatype='meg')) == join('derivatives', 'mne', 'sub-*', 'meg', 'sub-*_desc-*_ica.fif')
        state['subject'] = 'R0002'
        assert str(ica_file_path(state, '*', datatype='meg')) == join('derivatives', 'mne', 'sub-R0002', 'meg', 'sub-R0002_desc-*_ica.fif')

    # events
    e.set('R0001', epoch_rejection='')
    ds = e.load_selected_events(epoch='target')
    assert ds.n_cases == 76
    ds = e.load_selected_events(epoch='auditory')
    assert ds.n_cases == 38
    ds = e.load_selected_events(epoch='av')
    assert ds.n_cases == 76

    # mrisubject
    assert e.get('mrisubject') == 'sub-R0001'

    # covariance
    with e._temporary_state:
        raw = e.load_raw(raw='1-40')
        assert isinstance(raw, mne.io.BaseRaw)
        assert exists(e._derivatives.resolve(raw_node_name('1-40'), state=e.state).manifest_path)
        e.set(cov='emptyroom', raw='tsss')
        cov = e.load_cov()
        assert isinstance(cov, mne.Covariance)
        assert exists(e._derivatives.resolve('cov', state=e.state).manifest_path)
        assert e.load_bad_channels(noise=True) == []
        e.set(cov='emptyroom', raw='1-40')
        cov = e.load_cov()
        assert isinstance(cov, mne.Covariance)
        assert exists(e._derivatives.resolve('cov', state=e.state).manifest_path)
        assert e.load_bad_channels(noise=True) == []
        e.load_cov()

    # evoked cache invalidated by change in bads
    e.set('R0001', epoch_rejection='', epoch='target')
    e.load_events()
    assert exists(e._resolve_derivative('labeled-events').manifest_path)
    ds = e.load_evoked(ndvar=False)
    assert exists(e._resolve_derivative('evoked').manifest_path)
    assert ds[0, 'evoked'].info['bads'] == []
    e.make_bad_channels(['MEG 0331'])
    ds = e.load_evoked(ndvar=False)
    assert ds[0, 'evoked'].info['bads'] == ['MEG 0331']

    e.set(epoch_rejection='manual')
    test_tree = e.load_test('a>v', tstart=0.05, tstop=0.2, pmin=0.05, samples=100, data='meg.rms', baseline=False, show_dependencies=True).text(1000)
    assert 'test-result [derivative]' in test_tree
    assert 'evoked-test-data [uncached]' in test_tree
    assert 'evoked-group-dataset [uncached]' in test_tree
    sds = []
    for _ in e:
        e.make_epoch_rejection(auto=2.5e-12)
        sds.append(e.load_evoked())
    ds_ind = combine(sds, dim_intersection=True)

    ds = e.load_evoked('all')
    ds['mag'] = ds['mag'].sub(sensor=ds['mag'].sensor.index(exclude='MEG 0331'))  # load_evoked interpolates bad channel
    assert_dataobj_equal(ds_ind, ds, decimal=19)  # make vs load evoked

    # sensor space tests
    megs = [e.load_evoked(cat='auditory', baseline=False, model='modality', interpolate_bads=True)['mag'] for _ in e]
    res = e.load_test('a>v', 0.05, 0.2, 0.05, samples=100, data='meg.rms', inv='', baseline=False)
    test_manifest = _test_result_manifest_path(e, 'a>v', 0.05, 0.2, 0.05, samples=100, data='meg.rms', baseline=False)
    assert exists(test_manifest)
    with open(test_manifest) as fid:
        test_manifest_data = json.load(fid)
    assert test_manifest_data['fingerprint']['test']['tail'] == 1
    assert test_manifest_data['fingerprint']['epoch']['tmax'] == 0.3
    assert 'dependencies' not in test_manifest_data['fingerprint']
    assert 'evoked-test-data' in test_manifest_data['dependencies']
    remove(test_manifest)
    _ = e.load_test('a>v', 0.05, 0.2, 0.05, samples=100, data='meg.rms', inv='', baseline=False)
    assert exists(test_manifest)
    # explicit sensor data selects sensor space regardless of the inv state
    e.set(inv='free-3-dSPM')
    res_inv = e.load_test('a>v', 0.05, 0.2, 0.05, samples=100, data='meg.rms', baseline=False)
    assert _test_result_manifest_path(e, 'a>v', 0.05, 0.2, 0.05, samples=100, data='meg.rms', baseline=False) == test_manifest
    assert_dataobj_equal(res_inv.c1_mean, res.c1_mean)
    evoked_mag = e.load_evoked(ndvar='mag')
    epochs_mag = e.load_epochs(ndvar='mag')
    evoked_sensor = e.load_evoked(ndvar='sensor')
    neighbor_correlation = e.load_neighbor_correlation(epoch=True)  # uses sensor data
    with pytest.raises(ValueError, match='to load source estimates'):
        e.load_evoked(ndvar='source')
    # parameters for source estimates do not apply to sensor data
    with pytest.raises(ValueError, match='only apply to source estimates'):
        e.load_evoked(ndvar='mag', src_baseline=True)
    with pytest.raises(ValueError, match='only apply to source estimates'):
        e.load_epochs(ndvar='mag', morph=True)
    e.set(inv='')
    # source data without an inverse solution can not be computed
    with pytest.raises(ValueError, match='require an inverse solution'):
        e.load_test('a>v', 0.05, 0.2, 0.05, samples=100, data='source', baseline=False)
    assert_dataobj_equal(e.load_evoked(ndvar='mag'), evoked_mag)
    assert_dataobj_equal(e.load_epochs(ndvar='mag'), epochs_mag)
    assert_dataobj_equal(e.load_evoked(), evoked_sensor)
    assert_dataobj_equal(e.load_neighbor_correlation(epoch=True), neighbor_correlation)

    meg_rms = combine(meg.rms('sensor') for meg in megs).mean('case', name='auditory')
    assert_dataobj_equal(res.c1_mean, meg_rms, decimal=21)
    res = e.load_test('a>v', 0.05, 0.2, 0.05, samples=100, data='meg.mean', inv='', baseline=False)
    meg_mean = combine(meg.mean('sensor') for meg in megs).mean('case', name='auditory')
    assert_dataobj_equal(res.c1_mean, meg_mean, decimal=21)
    res = e.load_test('a>v', 0.05, 0.2, 0.05, samples=20, inv='', baseline=False)
    assert res.p.min() == 0
    assert res.difference.max() == pytest.approx(4.47e-13, abs=1e-15)
    # return_data: the data underlying the (cached) test
    ds, res_with_data = e.load_test('a>v', 0.05, 0.2, 0.05, samples=20, inv='', baseline=False, return_data=True)
    assert isinstance(ds, Dataset)
    assert ds.n_cases == 2 * len(megs)
    assert_dataobj_equal(res_with_data.difference, res.difference)
    # post_baseline_trigger_shift
    # use multiple of tstep to shift by even number of samples
    tstep = 0.008324800548266162
    shift = -7 * tstep

    class Experiment(SampleExperiment):
        epochs = {
            **SampleExperiment.epochs,
            'visual-s': SecondaryEpoch('target', "modality == 'visual'", post_baseline_trigger_shift='shift', post_baseline_trigger_shift_max=0, post_baseline_trigger_shift_min=shift),
        }
        variables = {
            **SampleExperiment.variables,
            'shift': LabelVar('side', {'left': 0, 'right': shift}),
            'shift_t': LabelVar('value', {(1, 3): 0, (2, 4): shift})
        }
    e = Experiment(root)
    # test shift in events
    ds = e.load_events()
    assert_dataobj_equal(ds['shift_t'], ds['shift'], name=False)
    # compare against epochs (baseline correction on epoch level rather than evoked for smaller numerical error)
    ep = e.load_epochs(baseline=True, epoch='visual', epoch_rejection='').aggregate('side')
    evs = e.load_evoked(baseline=True, epoch='visual-s', epoch_rejection='', model='side')
    tstart = ep['mag'].time.tmin - shift
    assert_dataobj_equal(evs[0, 'mag'], ep[0, 'mag'].sub(time=(tstart, None)), decimal=19)
    tstop = ep['mag'].time.tstop + shift
    assert_almost_equal(evs[1, 'mag'].x, ep[1, 'mag'].sub(time=(None, tstop)).x, decimal=19)
    # baseline correction can not be deferred/disabled for post_baseline_trigger_shift epochs
    with pytest.raises(NotImplementedError):
        e.load_epochs(baseline=False, epoch='visual-s', epoch_rejection='')
    with pytest.raises(NotImplementedError):
        e.load_evoked(baseline=False, epoch='visual-s', epoch_rejection='', model='side')

    # post_baseline_trigger_shift
    class Experiment(SampleExperiment):
        epochs = {
            **SampleExperiment.epochs,
            'av_shift': SuperEpoch(
                ('visual', 'auditory'),
                post_baseline_trigger_shift="Var.from_dict(modality, {'visual': 0.0, 'auditory': 0.1})",
                post_baseline_trigger_shift_max=0.1,
                post_baseline_trigger_shift_min=0.0,
            ),
        }
        groups = {
            'group0': Group(['R0000']),
            'group1': SubGroup('all', ['R0000']),
        }
        variables = {
            'group': GroupVar(['group0', 'group1']),
            **SampleExperiment.variables,
        }
    e = Experiment(root)
    events = e.load_selected_events(epoch='av_shift')
    ds = e.load_epochs(baseline=True, epoch='av_shift')
    v = ds.sub("epoch=='visual'", 'mag')
    v_target = e.load_epochs(baseline=True, epoch='visual')['mag'].sub(time=(-0.1, v.time.tstop))
    assert_almost_equal(v.x, v_target.x)
    a = ds.sub("epoch=='auditory'", 'mag').sub(time=(-0.1, 0.099))
    a_target = e.load_epochs(baseline=True, epoch='auditory')['mag'].sub(time=(0, 0.199))
    assert_almost_equal(a.x, a_target.x, decimal=20)

    # duplicate subject
    class BadExperiment(SampleExperiment):
        groups = {'group': ('R0001', 'R0002', 'R0002')}
    with pytest.raises(ConfigurationError):
        BadExperiment(root)

    # non-existing subject
    class BadExperiment(SampleExperiment):
        groups = {'group': ('R0001', 'R0003', 'R0002')}
    with pytest.raises(ConfigurationError):
        BadExperiment(root)

    # unsorted subjects
    class Experiment(SampleExperiment):
        groups = {'group': ('R0002', 'R0000', 'R0001')}
    e = Experiment(root)
    assert [s for s in e] == ['R0000', 'R0001', 'R0002']

    class Experiment(SampleExperiment):
        groups = {
            'ab': ('R0002', 'R0000'),
            'alias': ('R0000', 'R0002'),
        }
    e = Experiment(root)
    assert e.get_field_values('subject', group='ab') == e.get_field_values('subject', group='alias') == ['R0000', 'R0002']
    # Group is part of the derivative's declared identity
    result_options = {
        'data': DataSpec.coerce('meg.rms'),
        'samples': 20,
        'test': 'a>v',
        'tstart': 0.05,
        'tstop': 0.2,
        'pmin': 0.05,
        'baseline': False,
        'src_baseline': None,
        'smooth': None,
        'samplingrate': None,
    }
    e.set(group='ab', epoch_rejection='manual')
    handle_ab = e._resolve_derivative('test-result', options=result_options)
    e.set(group='alias')
    handle_alias = e._resolve_derivative('test-result', options=result_options)
    assert handle_ab.artifact_path != handle_alias.artifact_path

    class BadExperiment(SampleExperiment):
        parcs = {'ac': 'aparc'}
    with pytest.raises(TypeError, match="need Parcellation"):
        BadExperiment(root)

    # changes
    class Changed(SampleExperiment):
        variables = {
            'event': LabelVar('value', {(1, 2, 3, 4): 'target', 5: 'smiley', 32: 'button'}),
            'side': LabelVar('value', {(1, 3): 'left', (2, 4): 'right_changed'}),
            'modality': LabelVar('value', {(1, 2): 'auditory', (3, 4): 'visual'}),
        }
        tests = {
            'twostage': TwoStageTest(
                'side_left + modality_a',
                {'side_left': EvalVar("side == 'left'"),
                 'modality_a': EvalVar("modality == 'auditory'")}),
            'novars': TwoStageTest('side + modality'),
        }
    e = Changed(root)

    # changed variable, while a test with model=None is not changed
    class Changed(Changed):
        variables = {
            'side': LabelVar('value', {(1, 3): 'left', (2, 4): 'right_changed'}),
            'modality': LabelVar('value', {(1, 2): 'auditory', (3, 4): 'visual_changed'}),
        }
    e = Changed(root)

    # changed variable, unchanged test with vardef=None
    class Changed(Changed):
        variables = {
            'side': LabelVar('value', {(1, 3): 'left', (2, 4): 'right_changed'}),
            'modality': LabelVar('value', {(1, 2): 'auditory', (3, 4): 'visual_changed'}),
        }
    e = Changed(root)

    # ICA
    # ---
    class Experiment(SampleExperiment):
        raw = {
            **SampleExperiment.raw,
            'ica': RawICA('1-40', 'sample', method='fastica', n_components=0.95),
            'apply-ica': RawApplyICA('1-40', 'ica'),
        }
    e = Experiment(root)
    ica_path = e.make_ica(raw='ica')
    ica_manifest = e._derivatives.manifest_path(ica_path, ica_input_name('ica'))
    assert exists(ica_manifest)
    ica_manifest_data = json.loads(Path(ica_manifest).read_text())
    assert ica_manifest_data['resolve_state'] == {'subject': 'R0000', 'session': '', 'acquisition': ''}
    assert ica_manifest_data['resolve_options'] == {}
    assert not [entry for entry in e._derivatives.scan_cache().entries if entry.manifest_path == Path(ica_manifest)]

    # turning the cache of a source step off does not change the data the ICA was estimated from
    class UncachedExperiment(Experiment):
        raw = {
            **Experiment.raw,
            '1-40': RawFilter('tsss', 1, 40, cache=False),
        }
    e_uncached = UncachedExperiment(root)
    assert isinstance(e_uncached.load_ica(raw='ica'), mne.preprocessing.ICA)
    assert json.loads(Path(ica_manifest).read_text()) == ica_manifest_data

    class ChangedExperiment(Experiment):
        raw = {
            **Experiment.raw,
            '1-40': RawFilter('tsss', 1, 41),
            'ica': RawICA('1-40', 'sample', method='fastica', n_components=0.95),
        }
    e_changed = ChangedExperiment(root)
    with pytest.raises(ProtectedArtifactError, match='estimated using different settings for raw step') as error:
        e_changed.load_raw(raw='ica1-40')
    assert "'1-40'" in str(error.value)
    assert 'h_freq' in str(error.value)
    assert '40' in str(error.value)
    assert '41' in str(error.value)
    assert 'revert the raw pipeline change' in str(error.value)
    assert 'accept_stale=True' in str(error.value)
    assert 'cache directory' not in str(error.value)
    manifest_data = json.loads(Path(ica_manifest).read_text())
    manifest_data['derivative_version'] += 1
    Path(ica_manifest).write_text(json.dumps(manifest_data))
    with pytest.raises(ProtectedArtifactError, match='accept_stale=True'):
        e.load_raw(raw='ica1-40')
    with pytest.raises(ProtectedArtifactError, match='choose .*incorporate'):
        e.load_ica(raw='ica')
    ica = e.load_ica(raw='ica', accept_stale=True)
    assert isinstance(ica, mne.preprocessing.ICA)
    assert isinstance(e.load_ica(raw='ica'), mne.preprocessing.ICA)
    e.set(raw='ica1-40', epoch_rejection='manual')
    e.make_epoch_rejection(auto=2e-12, overwrite=True)
    ds1 = e.load_evoked(raw='ica1-40')
    ica = e.load_ica(raw='ica')
    ica.exclude = [0, 1, 2]
    ica.save(ica_path, overwrite=True)
    ds2 = e.load_evoked(raw='ica1-40')
    assert not np.allclose(ds1['mag'].x, ds2['mag'].x, atol=1e-20), "ICA change ignored"
    # apply-ICA
    with catch_warnings():
        filterwarnings('ignore', "The measurement information indicates a low-pass frequency", RuntimeWarning)
        ds1 = e.load_evoked(raw='ica', epoch_rejection='')
        ds2 = e.load_evoked(raw='apply-ica', epoch_rejection='')
    assert_dataobj_equal(ds2, ds1)
    # Source-space forward/inverse coverage lives in test_sample_source(), so
    # this fast test stays comparable to main.

    # rename subject
    # --------------
    # e.set(subject='R0001')
    # src = Path(e._bids_path.directory)
    # dst = Path(str(src).replace('R0001', 'R0003'))
    # shutil.move(src, dst)
    # for path in dst.glob('*.fif'):
    #     shutil.move(path, dst / path.parent / path.name.replace('R0001', 'R0003'))
    # check subject list
    # e = SampleExperiment(root)
    # assert list(e) == ['R0000', 'R0002', 'R0003']
    # check that cached test got deleted
    # assert e.get('raw') == '1-40'
    # with pytest.raises(IOError):
    #     e.load_test('a>v', 0.05, 0.2, 0.05, samples=20, data='sensor', baseline=False)
    # res = e.load_test('a>v', 0.05, 0.2, 0.05, samples=20, data='sensor', baseline=False)
    # assert res.df == 2
    # assert res.p.min() == pytest.approx(.143, abs=.001)
    # assert res.difference.max() == pytest.approx(4.47e-13, 1e-15)

    # remove subject
    # --------------
    # shutil.rmtree(dst)
    # # check cache
    # e = SampleExperiment(root)
    # assert list(e) == ['R0000', 'R0002']
    # # check that cached test got deleted
    # assert e.get('raw') == '1-40'
    # with pytest.raises(IOError):
    #     e.load_test('a>v', 0.05, 0.2, 0.05, samples=20, data='sensor', baseline=False)

    # label_events
    # ------------
    class Experiment(SampleExperiment):
        def label_events(self, ds):
            ds = ds.sub("event == 'smiley'")
            ds['new_var'] = Var([i + 1 for i in ds['sample']])
            return ds

    e = Experiment(root)
    events = e.load_events()
    assert_array_equal(events['new_var'], [101092, 108976, 118102, 126124])

    # Parc
    # ----
    labels = e.load_annot(parc='ac', mrisubject='fsaverage')
    assert len(labels) == 4
    annot_handle = e._resolve_derivative('annot')
    assert exists(annot_handle.manifest_path)
    # make_annot() only materializes the annot files; it does not read the labels back
    assert annot_handle.is_valid()
    with patch.object(AnnotDerivative, 'load', autospec=True) as annot_load:
        e.make_annot(parc='ac', mrisubject='fsaverage')
    annot_load.assert_not_called()
    # change parc definition

    class Experiment(SampleExperiment):
        parcs = {
            'ac': SubParc('aparc', ('transversetemporal', 'superiortemporal')),
        }
    e = Experiment(root)
    labels = e.load_annot(parc='ac', mrisubject='fsaverage')
    assert len(labels) == 6


@requires_mne_sample_data
@hide_plots
def test_plot_evoked(samples_experiment):
    "plot_evoked with sensor data leaves the inv state unchanged"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    e = SampleExperiment(samples_experiment(n_subjects=1))
    e.set(inv='free-3-dSPM')
    inv = e.get('inv')
    ds, p = e.plot_evoked(data='meg', run=False)
    p.close()
    assert e.get('inv') == inv


@requires_mne_sample_data
def test_group_membership_cache_relevance(samples_experiment):
    """Group membership is cache-relevant only where a test reads it

    ``GroupVar`` is applied where subjects are combined, so per-subject
    artifacts are independent of it, and a group-level result is only
    invalidated when the test actually uses the groups that changed.
    """
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment()

    def experiment(g0):
        class Experiment(SampleExperiment):
            groups = {
                'g0': Group(g0),
                'g1': SubGroup('all', g0),
                'fixed': Group(['R0000', 'R0002']),  # membership unaffected by moving R0001
            }
            variables = {**SampleExperiment.variables, 'age': GroupVar(['g0', 'g1'])}
            tests = {**SampleExperiment.tests, 'g0=g1': TTestIndependent('age', 'g0', 'g1'), 'one-sample': TTestOneSample()}
        return Experiment(root)

    def test_data_dependencies(e, test, group):
        e.set(group=group, epoch='target', epoch_rejection='')
        handle = e._resolve_derivative('evoked-test-data', options={'data': DataSpec.coerce('meg.rms'), 'test': test})
        return handle.dependency_fingerprints()

    def test_data_variables(e, test, group):
        "The values the test reads, as recorded in the event-shell dependency"
        return test_data_dependencies(e, test, group)['events']['fingerprint']

    def events_identity(e):
        e.set(subject='R0002', epoch='target', epoch_rejection='')
        handle = e._resolve_derivative('labeled-events')
        return handle.artifact_path, handle.current_fingerprint()

    e = experiment(['R0000'])
    e_moved = experiment(['R0000', 'R0001'])  # R0001 moves from g1 to g0

    # per-subject events are independent of group membership
    assert events_identity(e_moved) == events_identity(e)
    # a test reading the changed groups is invalidated
    assert test_data_variables(e_moved, 'g0=g1', 'all') != test_data_variables(e, 'g0=g1', 'all')
    # a test that reads no across-subject variable is not
    assert test_data_variables(e_moved, 'a>v', 'all') == test_data_variables(e, 'a>v', 'all')
    # a test that reads no variable at all does not depend on the events in the first place
    assert set(test_data_dependencies(e, 'one-sample', 'all')) == {'dataset'}
    # neither is the group test on a group that excludes the subject that moved
    assert test_data_variables(e_moved, 'g0=g1', 'fixed') == test_data_variables(e, 'g0=g1', 'fixed')

    # a GroupVar is only present in data that combines subjects
    e.set(group='all', epoch='target', epoch_rejection='')
    assert 'age' in e.load_selected_events(-1)
    assert 'age' not in e.load_selected_events('R0000')
    assert 'age' not in e.load_events(subject='R0000')

    # a GroupVar can not group trials within subject
    with pytest.raises(ConfigurationError, match='across-subject variable'):
        e.load_evoked('R0000', model='age')

    # GroupVar referring to an undefined group, in Pipeline.variables ...
    class BadExperiment(SampleExperiment):
        variables = {**SampleExperiment.variables, 'age': GroupVar(['g0', 'g1'])}
    with pytest.raises(ConfigurationError, match='undefined group'):
        BadExperiment(root)

    # ... and in the GroupVar that TTestIndependent synthesizes
    class BadExperiment(SampleExperiment):
        tests = {'g0=g1': TTestIndependent('group', 'g0', 'g1')}
    with pytest.raises(ConfigurationError, match='undefined group'):
        BadExperiment(root)

    # across-subject variables can not be used in a two-stage test
    class BadExperiment(SampleExperiment):
        groups = {'g0': Group(['R0000']), 'g1': SubGroup('all', ['R0000'])}
        variables = {**SampleExperiment.variables, 'age': GroupVar(['g0', 'g1'])}
        tests = {'twostage-group': TwoStageTest('age_g0', vars={'age_g0': EvalVar("age == 'g0'")})}
    with pytest.raises(ConfigurationError, match='across-subject variable'):
        BadExperiment(root)


@requires_mne_sample_data
def test_test_result_tracks_event_variables(samples_experiment):
    """A result is invalidated by a change to a variable it reads

    The upstream ``evoked`` node narrows its own ``epoch-events`` dependency to the
    evaluated model, which also truncates that subtree, so nothing below it reports a
    change in a variable the test reads outside the model. The test-data node resolves
    those against each subject's events itself.
    """
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment()

    def experiment(age_labels):
        class Experiment(SampleExperiment):
            variables = {
                **SampleExperiment.variables,
                'age': LabelVar('subject', age_labels),  # between-subject, not in the model
            }
            tests = {
                **SampleExperiment.tests,
                'anova': ANOVA('modality * age * subject(age)'),
            }
        return Experiment(root)

    options = {
        'data': DataSpec.coerce('meg.rms'), 'samples': 20, 'test': 'anova',
        'tstart': 0.05, 'tstop': 0.2, 'pmin': 0.05, 'baseline': False,
        'src_baseline': None, 'smooth': None, 'samplingrate': None,
    }

    e = experiment({'R0000': 'young', 'R0001': 'old', 'R0002': 'old'})
    e.set(group='all', epoch='target', epoch_rejection='')
    assert e.tests['anova'].model == 'modality'  # 'age' enters outside the model
    handle = e._resolve_derivative('test-result', options=options)
    _ = handle.load()
    assert handle.is_valid()

    # R0001 moves from 'old' to 'young': the between-subject factor changes
    e_changed = experiment({'R0000': 'young', 'R0001': 'young', 'R0002': 'old'})
    e_changed.set(group='all', epoch='target', epoch_rejection='')
    assert not e_changed._resolve_derivative('test-result', options=options).is_valid()

    # a variable the test does not read leaves it valid
    class Unrelated(type(e)):
        variables = {
            **type(e).variables,
            'unused': LabelVar('value', {1: 'a', 2: 'b'}),
        }
    e_unrelated = Unrelated(root)
    e_unrelated.set(group='all', epoch='target', epoch_rejection='')
    assert e_unrelated._resolve_derivative('test-result', options=options).is_valid()

    # what is recorded are the values the test reads, not the definitions producing
    # them: changing a label that no retained event maps to must not invalidate the
    # result, even though it changes the definition of a variable the test does read
    e_extra = experiment({'R0000': 'young', 'R0001': 'old', 'R0002': 'old', 'R9999': 'other'})
    e_extra.set(group='all', epoch='target', epoch_rejection='')
    assert e_extra._resolve_derivative('test-result', options=options).is_valid()

    # a pipeline variable the test reads only through one of its own variables is
    # tracked as well: `score` reaches the test through `age`, and nothing between
    # the events and the result reports it
    age_codes = {1.: 'low', 2.: 'low', 3.: 'high', 4.: 'high', 5.: 'high'}

    def indirect(scores, codes=age_codes):
        class Experiment(SampleExperiment):
            variables = {**SampleExperiment.variables, 'score': LabelVar('subject', scores)}
            tests = {**SampleExperiment.tests, 'indirect': ANOVA('modality * age * subject(age)', vars={'age': LabelVar('score', codes)})}
        pipeline = Experiment(root)
        pipeline.set(group='all', epoch='target', epoch_rejection='')
        return pipeline

    indirect_options = {**options, 'test': 'indirect'}
    e_indirect = indirect({'R0000': 1., 'R0001': 3., 'R0002': 5.})
    handle = e_indirect._resolve_derivative('test-result', options=indirect_options)
    _ = handle.load()
    assert handle.is_valid()
    # R0001 crosses the threshold, so the between-subject factor changes
    assert not indirect({'R0000': 1., 'R0001': 1., 'R0002': 5.})._resolve_derivative('test-result', options=indirect_options).is_valid()
    # a score change that does not cross it leaves the result valid
    assert indirect({'R0000': 2., 'R0001': 4., 'R0002': 5.})._resolve_derivative('test-result', options=indirect_options).is_valid()
    # the same holds for the test's own variable: its values are recorded, so a code
    # that no subject maps to does not invalidate the result
    assert indirect({'R0000': 1., 'R0001': 3., 'R0002': 5.}, {**age_codes, 6.: 'high'})._resolve_derivative('test-result', options=indirect_options).is_valid()


@requires_mne_sample_data
def test_evoked_artifact_is_consumer_independent(samples_experiment):
    """The evoked cache is shared between consumers that read different variables

    An ``evoked`` artifact has a single manifest, so what a consumer reads must not
    enter it; otherwise alternating between two tests rebuilds every subject's data.
    """
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment()

    class Experiment(SampleExperiment):
        variables = {
            **SampleExperiment.variables,
            'age': LabelVar('subject', {'R0000': 'young', 'R0001': 'old', 'R0002': 'old'}),
        }
        tests = {**SampleExperiment.tests, 'anova': ANOVA('modality * age * subject(age)')}

    e = Experiment(root)
    e.set(group='all', epoch='target', epoch_rejection='')

    def load_test_data(test):
        # evoked-test-data is uncached, so it always descends to `evoked`
        e._load_derivative('evoked-test-data', options={'data': DataSpec.coerce('meg.rms'), 'test': test})

    def evoked_mtime():
        e.set(subject='R0000')
        path = e._resolve_derivative('evoked', options={'model': 'modality'}).artifact_path
        e.set(group='all')
        return path.stat().st_mtime_ns

    load_test_data('anova')
    mtime = evoked_mtime()
    load_test_data('anova')
    assert evoked_mtime() == mtime
    # 'a>v' reads 'modality' but not 'age', and must reuse the same artifact
    load_test_data('a>v')
    assert evoked_mtime() == mtime
    load_test_data('anova')
    assert evoked_mtime() == mtime
    # ... and so must a plain load_evoked(), which reads no variables at all
    e.load_evoked('R0000', model='modality')
    assert evoked_mtime() == mtime


@requires_mne_sample_data
def test_scaled_mri_from_cfg(samples_experiment):
    """A subject directory holding only MRI scaling parameters is scaled on demand"""
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1, mris=True)
    e = SampleExperiment(root)
    mri_dir = Path(root) / 'derivatives' / 'freesurfer' / 'sub-R0000'
    cfg_path = mri_dir / 'MRI scaling parameters.cfg'
    cfg = "[MRI Scaling]\nsubject_from = fsaverage\nsubject_to = sub-R0000\nn_params = 1\nscale = 0.95\nversion = 1\n\n"
    shutil.rmtree(mri_dir)
    mri_dir.mkdir()
    # a source subject that is neither present nor downloadable
    cfg_path.write_text(cfg.replace('fsaverage', 'sub-template'))
    with pytest.raises(FileNotFoundError, match='sub-template'):
        e.load_src(src='ico-2')
    assert not (mri_dir / 'surf').exists()
    cfg_path.write_text(cfg)
    # a directory with other content is never deleted
    extra = mri_dir / 'label' / 'lh.custom.annot'
    extra.parent.mkdir()
    extra.touch()
    with pytest.raises(FileExistsError, match='label'):
        e.load_src(src='ico-2')
    assert extra.exists()
    shutil.rmtree(extra.parent)

    src = e.load_src(src='ico-2')
    assert src[0]['nuse'] == 162
    assert (mri_dir / 'surf' / 'lh.white').exists()
    assert (mri_dir / 'bem' / 'sub-R0000-inner_skull-bem.fif').exists()
    assert (mri_dir / 'bem' / 'sub-R0000-ico-2-src.fif').exists()
    assert (mri_dir / 'label' / 'lh.aparc.annot').exists()
    assert cfg_path.read_text() == cfg
    # a complete MRI is left alone
    mtime = (mri_dir / 'surf' / 'lh.white').stat().st_mtime
    e.load_annot(parc='aparc')
    assert (mri_dir / 'surf' / 'lh.white').stat().st_mtime == mtime


@requires_mne_sample_data
@pytest.mark.slow
def test_sample_source(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(mris=True)  # TODO: use sample MRI which already has forward solution

    class Experiment(SampleExperiment):
        raw = {
            **SampleExperiment.raw,
            # full SSS (the default 'tsss' is tSSS-only), for the inverse operator rank checks below
            'sss': RawMaxwell('raw', ignore_ref=True),
            'sss-ica': RawICA('sss', 'sample', method='fastica', max_iter=1, n_components=0.95),
        }
    e = Experiment(root)

    # source space tests
    # ico-2 (320 vertices/hemi) keeps forward/inverse fast while still covering the transversetemporal ROI
    e.set(epoch='auditory', epoch_rejection='', src='ico-2', parc='ac', inv='free-3-dSPM', cov='empirical')
    morph = e.load_source_morph(subject='R0000')
    assert isinstance(morph, mne.SourceMorph)
    assert exists(e._resolve_derivative('source-morph').manifest_path)
    res = e.load_test('left=right', 0.05, 0.2, 0.05, samples=8)
    res_labels = e.load_test('left=right', 0.05, 0.2, 0.05, samples=8, disconnect_labels=True)
    assert exists(e._resolve_derivative('src').manifest_path)
    assert exists(e._resolve_derivative('fwd').manifest_path)
    assert exists(e._resolve_derivative('inv').manifest_path)
    # Source space files without manifest (e.g. copied with a template brain, or scaled by mne coreg) are regenerated rather than protected
    subject_src = e._derivatives.resolve('src', state=e.state)
    fsaverage_src = e._derivatives.resolve('src', state={**e.state, 'mrisubject': 'fsaverage'})
    for request in (subject_src, fsaverage_src):
        request.manifest_path.unlink()
    e.load_src()
    assert exists(subject_src.manifest_path)
    assert exists(fsaverage_src.manifest_path)
    # cat is a view option on evoked-stc: subsetting model cells
    ds_all = e.load_evoked(model='side', ndvar=False, inv='free-3-dSPM')
    ds_left = e.load_evoked(model='side', cat=('left',), ndvar=False, inv='free-3-dSPM')
    assert set(ds_all['side'].cells) == {'left', 'right'}
    assert set(ds_left['side'].cells) == {'left'}
    assert ds_left.n_cases < ds_all.n_cases
    # morph defaults to False for a single subject, and to True for a group with ndvar=True
    ds_subject = e.load_evoked('R0000', model='side')
    assert ds_subject['src'].source.subject == 'sub-R0000'
    ds_group = e.load_evoked('all', model='side')
    assert isinstance(ds_group['src'], NDVar)
    assert ds_group['src'].source.subject == 'fsaverage'
    ds_group_unmorphed = e.load_evoked('all', model='side', morph=False)
    assert isinstance(ds_group_unmorphed['src'], list)
    assert ds_group_unmorphed['src'][0].source.subject == 'sub-R0000'
    with open(_test_result_manifest_path(e, 'left=right', 0.05, 0.2, 0.05, samples=8, data='source')) as fid:
        source_manifest_data = json.load(fid)
    with open(_test_result_manifest_path(e, 'left=right', 0.05, 0.2, 0.05, samples=8, data='source', disconnect_labels=True)) as fid:
        disconnected_manifest_data = json.load(fid)
    assert source_manifest_data['fingerprint']['parc']['base'] == 'aparc'
    assert source_manifest_data['key']['parc'] == 'ac'
    assert 'dependencies' not in source_manifest_data['fingerprint']
    assert 'evoked-test-data' in source_manifest_data['dependencies']
    source_data_deps = source_manifest_data['dependencies']['evoked-test-data']['dependencies']
    assert source_data_deps['dataset']['name'] == 'evoked-stc-group-dataset'
    assert set(source_data_deps['dataset']['dependencies']) == {'R0000', 'R0001', 'R0002'}
    assert source_manifest_data['key']['options']['disconnect_labels'] is False
    assert disconnected_manifest_data['key']['options']['disconnect_labels'] is True
    assert_dataobj_equal(res.t, res_labels.t)
    # ROI tests
    e.set(epoch='target')
    ress = e.load_test('left=right', 0.05, 0.2, 0.05, samples=8, data='source.rms')
    with open(_test_result_manifest_path(e, 'left=right', 0.05, 0.2, 0.05, samples=8, data='source.rms')) as fid:
        roi_manifest_data = json.load(fid)
    assert 'evoked-test-data' in roi_manifest_data['dependencies']
    roi_deps = roi_manifest_data['dependencies']['evoked-test-data']['dependencies']
    assert set(roi_deps) == {'dataset', 'events'}  # 'events' is the shell the test's variables are resolved against
    assert roi_deps['dataset']['name'] == 'evoked-stc-group-dataset'
    group_deps = roi_deps['dataset']['dependencies']
    assert set(group_deps) == {'R0000', 'R0001', 'R0002'}
    assert all(group_deps[subject]['name'] == 'evoked-stc' for subject in group_deps)
    assert all('source-morph' not in group_deps[subject]['dependencies'] for subject in group_deps)
    res = ress.res['transversetemporal-lh']
    assert res.p.min() == 1 / 7
    with pytest.raises(TypeError, match='disconnect_labels'):
        e.load_test('left=right', 0.05, 0.2, 0.05, samples=8, data='source.rms', disconnect_labels=True)
    ress = e.load_test('twostage', 0.05, 0.2, 0.05, samples=8, data='source.rms')
    with open(_test_result_manifest_path(e, 'twostage', 0.05, 0.2, 0.05, node='two-stage-level-2', samples=8, data='source.rms')) as fid:
        two_stage_manifest_data = json.load(fid)
    assert 'two-stage-level-1' in {dep['name'] for dep in two_stage_manifest_data['dependencies'].values()}
    subject_dep = two_stage_manifest_data['dependencies']['R0000']
    with open(e._derivatives.cache_dir / subject_dep['manifest']) as fid:
        level_1_manifest_data = json.load(fid)
    assert level_1_manifest_data['dependencies']['two-stage-data']['dependencies']['data']['name'] == 'evoked-stc'
    # ds_return, _ = e.load_test('twostage', 0.05, 0.2, 0.05, samples=8, return_data=True)
    # assert isinstance(ds_return, Dataset)
    # assert 'subject' in ds_return
    res = ress.res['transversetemporal-lh']
    assert res.samples == -1
    assert res.tests['intercept'].p.min() == 1 / 7

    # Parc needs to be set
    with pytest.raises(ValueError, match='state parc'):
        e.load_test('left=right', 0.05, 0.2, 0.05, samples=8, parc='')

    # Outdated test requires make=True
    class ChangedParcExperiment(SampleExperiment):
        parcs = {
            **SampleExperiment.parcs,
            'ac': SubParc('aparc', ('superiortemporal',)),
        }

    # Inverse operator rank after full SSS (reuses the R0000 forward solution)
    e.set('R0000', raw='sss', cov='empirical', epoch='auditory', epoch_rejection='')
    inv = e.load_inv()
    raw = e.load_raw()
    cov = e._load_derivative('cov')
    header_rank = mne.compute_rank(cov, rank='info', info=raw.info)['mag']  # the sample experiment keeps magnetometers only
    n_channels = len(mne.pick_types(raw.info, meg=True, exclude='bads'))
    assert header_rank < n_channels
    # the data-driven estimate for an empirical covariance recovers the SSS rank
    assert mne.minimum_norm.compute_rank_inverse(inv) == header_rank
    # MNE's comparison of the data-driven rank with the header is suppressed, so it never reaches the warning log
    warning_log = e.root / LOG_DIR / 'inv-warnings.toml'
    assert not warning_log.exists() or 'theoretical rank' not in warning_log.read_text()

    # ICA after SSS: each excluded component removes one dimension from the data rank
    e.set(raw='sss-ica')
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        ica_path = e.make_ica()
    ica = e.load_ica()
    ica.exclude = [0, 1]
    ica.save(ica_path, overwrite=True)
    assert mne.minimum_norm.compute_rank_inverse(e.load_inv()) == header_rank - 2
    # the inverse operator follows the ICA selection
    ica.exclude = [0]
    ica.save(ica_path, overwrite=True)
    assert mne.minimum_norm.compute_rank_inverse(e.load_inv()) == header_rank - 1
    # a diagonal (ad hoc) covariance is full rank; imposing the SSS rank on it would zero arbitrary channel directions in the whitener
    assert mne.minimum_norm.compute_rank_inverse(e.load_inv(cov='ad_hoc')) == n_channels


@requires_mne_sample_data
def test_sample_tasks(monkeypatch, samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)

    class Experiment(SampleExperiment):
        defaults = {**SampleExperiment.defaults, 'epoch_rejection': 'manual'}

        raw = {
            'ica': RawICA('raw', ('sample1', 'sample2'), 'fastica', max_iter=1, cache=True),
            'av-ref': RawReReference('raw'),
            **SampleExperiment.raw,
        }

    e = Experiment(root)

    # get paths
    handle = e._resolve_derivative(raw_node_name('ica'))
    assert 'root' not in e.state
    assert handle.root == Path(root)
    assert handle.artifact_path.is_relative_to(Path(root) / 'derivatives' / 'eelbrain' / 'cache' / 'raw@ica')
    assert handle.artifact_path.suffix == '.fif'
    assert '_key-' in handle.artifact_path.name
    assert str(ica_file_path(e.state, 'ica', datatype='meg')) == join('derivatives', 'mne', 'sub-R0000', 'meg', 'sub-R0000_desc-ica_ica.fif')
    ica_handle = e._resolve_derivative(ica_input_name('ica'))
    assert ica_handle.load(view='status') == 'missing-ica'
    e.set(raw='raw')

    # bad channels are stored in derivatives, not in the BIDS source dataset
    bad_path = join(root, 'derivatives', 'mne', 'sub-R0000', 'meg', 'sub-R0000_task-sample1_channels.tsv')
    assert not exists(bad_path)
    e.make_bad_channels('MEG 0111')
    assert exists(bad_path)
    assert e.load_bad_channels() == ['MEG 0111']
    # add another bad channel
    e.make_bad_channels('MEG 0121')
    assert e.load_bad_channels() == ['MEG 0111', 'MEG 0121']
    # redo bad channels
    e.make_bad_channels([], redo=True)
    assert e.load_bad_channels() == []
    e.make_bad_channels('MEG 0111', redo=True)
    assert e.load_bad_channels() == ['MEG 0111']

    # merge bad channels for ICA
    assert e.load_bad_channels(task='sample2') == []
    e.make_bad_channels('MEG 0121')
    assert e.load_bad_channels(raw='ica') == ['MEG 0111', 'MEG 0121']
    e.set(raw='raw')
    e.show_bad_channels()

    # rejection
    for _ in e:
        for epoch in ('target1', 'target2'):
            e.set(epoch=epoch)
            e.make_epoch_rejection(auto=2e-12)

    ds = e.load_evoked('R0000', epoch='target2')
    e.set(task='sample1')
    ds2 = e.load_evoked('R0000')
    assert_dataobj_equal(ds2, ds, decimal=19)

    # super-epoch
    ds1 = e.load_epochs(epoch='target1', interpolate_bads=True)
    ds2 = e.load_epochs(epoch='target2', interpolate_bads=True)
    recording_epochs_node = e._derivatives._get_node('recording-epochs')
    recording_epochs_build = recording_epochs_node.build
    recording_epochs_builds = []

    def count_recording_epochs_builds(ctx):
        recording_epochs_builds.append(ctx.state['epoch'])
        return recording_epochs_build(ctx)

    monkeypatch.setattr(recording_epochs_node, 'build', count_recording_epochs_builds)
    ds_super = e.load_epochs(epoch='super', interpolate_bads=True)
    assert recording_epochs_builds == ['target1', 'target2']
    assert ds_super.info['epoch'] == 'super'
    assert_dataobj_equal(ds_super['mag'], combine((ds1['mag'], ds2['mag'])))
    # SuperEpoch should depend on the same sub-epoch request as direct loading.
    super_handle = e._resolve_derivative('epochs')
    super_dependencies = super_handle.dependency_fingerprints()
    target2_dependency = next(dep for dep in super_handle.node.dependencies(super_handle) if dep.label == 'target2')
    with e._temporary_state:
        e.set(epoch='target2')
        target2_entry = e._resolve_derivative('epochs', options=target2_dependency.options).describe_dependency()
    assert super_dependencies['target2'] == target2_entry
    # evoked
    dse_super = e.load_evoked(epoch='super', model='modality%side')
    ds_super_keep = e.load_epochs(epoch='super', interpolate_bads='keep')
    target = ds_super_keep.aggregate('modality%side', drop=('sample', 'onset', 'index', 'value', 'task', 'interpolate_channels', 'epoch'))
    assert_dataobj_equal(dse_super, target, 19)

    # conflicting task and epoch settings
    rej_path = join(root, 'derivatives', 'mne', 'sub-R0000', 'meg', 'sub-R0000_raw-1-40_epoch-target2_rej-manual_epoch.pickle')
    e.set(epoch='target2', raw='1-40')
    assert not exists(rej_path)
    e.set(task='sample1')
    e.make_epoch_rejection(auto=2e-12)
    assert exists(rej_path)

    # ica
    e.set('R0000', raw='ica')
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        ica_path = e.make_ica()
    assert ica_path == Path(root) / 'derivatives' / 'mne' / 'sub-R0000' / 'meg' / 'sub-R0000_desc-ica_ica.fif'

    # head position overview: recordings with the same dev_head_t share a label
    ds = e.show_head_position_overview(asds=True)
    assert ds.n_cases == 4
    assert set(ds['label']) == {'A'}
    assert '†' not in str(e.show_head_position_overview())  # the sample raw has an initial HPI measurement, but no continuous HPI


@requires_mne_sample_data
def test_make_ica_job(samples_experiment):
    "The separable, picklable ICAJob and its cache integration"
    import pickle
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    set_log_level('warning', 'mne')
    root = samples_experiment(n_subjects=1)

    class Experiment(SampleExperiment):
        raw = {
            **SampleExperiment.raw,
            'ica': RawICA('1-40', 'sample', method='fastica', n_components=0.95),
        }
    e = Experiment(root)
    e.set('R0000', raw='ica')

    spec = e._job_spec(ica_input_name('ica'))
    assert not spec.is_done

    # data-carrying, picklable job computed "off-host"
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        job = pickle.loads(pickle.dumps(spec.make_job()))
        assert job.raw.preload
        assert job.key == spec.key
        assert job.provenance is not None  # travels with the data through the round trip
        ica = spec.save_result(job, job())
    assert isinstance(ica, mne.preprocessing.ICA)
    assert spec.is_done
    assert Path(spec.path).exists()
    assert exists(e._derivatives.manifest_path(spec.path, ica_input_name('ica')))
    # make_ica sees the cached ICA and does not recompute it
    assert e.make_ica() == spec.path

    # a stale ICA file is protected: make_job() raises before loading any data
    class ChangedExperiment(Experiment):
        raw = {
            **Experiment.raw,
            '1-40': RawFilter('tsss', 1, 41),
            'ica': RawICA('1-40', 'sample', method='fastica', n_components=0.95),
        }
    e_changed = ChangedExperiment(root)
    e_changed.set('R0000', raw='ica')
    stale_spec = e_changed._job_spec(ica_input_name('ica'))
    assert not stale_spec.is_done
    with pytest.raises(ProtectedArtifactError):
        stale_spec.make_job()

    # an ICA file that appears while the fit is running is not clobbered by the result:
    # it was never the file the overwrite was authorized for
    race_spec = stale_spec.with_controls(ALLOW_PROTECTED_OVERWRITE)
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        race_job = race_spec.make_job()
    ica.save(race_spec.path, overwrite=True)  # another session writes it meanwhile
    with pytest.raises(ProtectedArtifactError, match="while this ICA was being computed"):
        race_spec.save_result(race_job, race_job())

    # ... and recomputes once the overwrite is authorized, with the cache reporting the
    # job to the experiment's own logger (which does not propagate to the root logger)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    e_changed._log.addHandler(handler)
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        overwrite_spec = stale_spec.with_controls(ALLOW_PROTECTED_OVERWRITE)
        overwrite_job = overwrite_spec.make_job()
        overwrite_spec.save_result(overwrite_job, overwrite_job())
    assert stale_spec.is_done
    # at INFO, so it reaches the terminal before the minutes-long fit
    assert [(record.levelno, record.getMessage()) for record in records if record.getMessage().startswith('Generate job for ica-input@ica:')] == [(logging.INFO, f"Generate job for ica-input@ica: {relpath(stale_spec.path, root)}")]


@requires_mne_sample_data
def test_ica_all_tasks_after_maxwell(samples_experiment):
    "task=None ICA after RawMaxwell uses all tasks and runs per subject/session/acquisition"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1, n_runs=2)

    # task=None with multiple tasks is rejected without a preceding RawMaxwell step
    class BadExperiment(SampleExperiment):
        raw = {**SampleExperiment.raw, 'ica': RawICA('1-40')}
    with pytest.raises(ConfigurationError, match='RawMaxwell'):
        BadExperiment(root)

    class Experiment(SampleExperiment):
        raw = {
            'tsss': RawMaxwell('raw', st_duration=10., ignore_ref=True, st_correlation=.9, st_only=True, st_overlap=False),
            'ica': RawICA('tsss', method='fastica', max_iter=1, n_components=0.95),
            **SampleExperiment.raw,
        }
    e = Experiment(root)
    # task=None resolves to all tasks; after RawMaxwell runs are concatenated
    assert e._raw['ica'].task == ('sample1', 'sample2')
    assert e._raw['ica']._concatenate_runs is True

    e.set('R0000', raw='ica')
    # the ICA spans all tasks/runs, so the file is per subject/session/acquisition (no task/run entity)
    assert str(ica_file_path(e.state, 'ica', ('subject', 'session', 'acquisition'), datatype='meg')) == join('derivatives', 'mne', 'sub-R0000', 'meg', 'sub-R0000_desc-ica_ica.fif')
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        ica_path = e.make_ica()
    assert ica_path == Path(root) / 'derivatives' / 'mne' / 'sub-R0000' / 'meg' / 'sub-R0000_desc-ica_ica.fif'
    assert exists(ica_path)
    assert isinstance(e.load_ica(), mne.preprocessing.ICA)
    # the ICA can be applied to an individual recording
    assert isinstance(e.load_raw(), mne.io.BaseRaw)


@requires_mne_sample_data
def test_ica_per_task(samples_experiment, monkeypatch):
    "RawICA(per_task=True) estimates and applies one ICA per task"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)

    class Experiment(SampleExperiment):
        raw = {
            'ica': RawICA('raw', method='fastica', max_iter=1, n_components=0.95, per_task=True),
            **SampleExperiment.raw,
        }
    e = Experiment(root)
    pipe = e._raw['ica']
    # per_task resolves task=None to all tasks without a RawMaxwell step; no run concatenation
    assert pipe.task == ('sample1', 'sample2')
    assert pipe._concatenate_runs is False
    assert e._resolve_derivative(ica_input_name('ica')).node.key_fields == ('subject', 'session', 'task', 'acquisition', 'run')

    e.set('R0000', raw='ica', task='sample1')
    ica_dir = Path(root) / 'derivatives' / 'mne' / 'sub-R0000' / 'meg'
    ctx = e._resolve_derivative(ica_input_name('ica'))
    assert ctx.node.path(ctx) == ica_dir / 'sub-R0000_task-sample1_desc-ica_ica.fif'
    # the fit uses the current task only
    assert pipe.fit_tasks(ctx) == ('sample1',)
    assert ctx.node._source_states(ctx) == [{'task': 'sample1', 'run': ''}]
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        path1 = e.make_ica()
        assert e.make_ica() == path1
        path2 = e.make_ica(task='sample2')
    assert path1 == ica_dir / 'sub-R0000_task-sample1_desc-ica_ica.fif'
    assert path2 == ica_dir / 'sub-R0000_task-sample2_desc-ica_ica.fif'
    ica1 = e.load_ica(task='sample1')
    ica2 = e.load_ica(task='sample2')
    assert not np.allclose(ica1.pca_components_[0], ica2.pca_components_[0])
    # each task is cleaned with its own ICA, which the epoch's task selects
    for task, path in (('sample1', path1), ('sample2', path2)):
        e.set(epoch=f'target{task[-1]}')
        assert e.get('task') == task
        ica_ctx = e._resolve_derivative(ica_input_name('ica'))
        assert ica_ctx.node.path(ica_ctx) == path
        raw_deps = e._resolve_derivative(raw_node_name('ica')).dependency_fingerprints()
        assert Path(str(raw_deps[ica_input_name('ica')]['fingerprint']['ica_path'])) == path.relative_to(root)
        assert isinstance(e.load_raw(), mne.io.BaseRaw)
    assert e.load_epochs(epoch='super').info['epoch'] == 'super'
    e.show_raw_info()
    # component selection: the task or the epoch selects the ICA (the GUI is replaced by a recorder)
    selections = []
    monkeypatch.setattr(gui, 'select_components', lambda path, data, *args, **kwargs: selections.append((path, data)))
    e.set(epoch='target2')
    e.make_ica_selection(task='sample1', subject='R0000')  # other state arguments survive the task selection
    e.make_ica_selection(epoch='target2')
    assert [path for path, _ in selections] == [path1, path2]
    assert isinstance(selections[0][1], mne.io.BaseRaw)
    assert selections[1][1].info['epoch'] == 'target2'
    with pytest.raises(ValueError, match='per_task'):
        e.make_ica_selection(task=('sample1', 'sample2'))
    with pytest.raises(TypeError, match='task='):
        e.make_ica_selection(epoch='target1', task='sample1')
    with pytest.raises(ValueError, match="epoch='super'"):
        e.make_ica_selection(epoch='super')
    with pytest.raises(ValueError, match="epoch='targt1'"):
        e.make_ica_selection(epoch='targt1')

    # without per_task, an ICA estimated from one task can be inspected with epochs from another task
    class SingleTaskICA(SampleExperiment):
        raw = {
            'ica1': RawICA('raw', 'sample1', method='fastica', max_iter=1, n_components=0.95),
            **SampleExperiment.raw,
        }
    e = SingleTaskICA(root)
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        ica1_path = e.make_ica(raw='ica1', subject='R0000')
    selections.clear()
    e.make_ica_selection(epoch='target2')
    assert selections[0][0] == ica1_path
    assert selections[0][1].info['epoch'] == 'target2'


@requires_mne_sample_data
def test_head_pos_without_chpi(samples_experiment):
    "RawMaxwell(head_pos=True) is a no-op for recordings without continuous HPI; the empty room follows the task recording"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    class Experiment(SampleExperiment):
        raw = {
            **SampleExperiment.raw,
            # full SSS: with the st_only=True default pipe, head_pos would not compensate the output
            'sss': RawMaxwell('raw', ignore_ref=True),
            'sss_hp': RawMaxwell('raw', ignore_ref=True, head_pos=True),
        }
    e = Experiment(root)
    e.set('R0000')

    # the sample data has no cHPI, so the derivative falls back to the static dev_head_t
    head_pos = e.load_head_position()
    assert head_pos.shape == (1, 10)
    assert 'raw-head-position [derivative]' in e.load_head_position(show_dependencies=True).text(1000)
    pos_request = e._derivatives.resolve('raw-head-position', state=e.state)
    assert pos_request.artifact_path.suffix == '.pos'
    assert pos_request.artifact_path.exists()
    with open(pos_request.manifest_path) as fid:
        pos_manifest = json.load(fid)
    # the coil fits exclude the bad channels, so the head positions depend on the raw source node that applies them
    assert list(pos_manifest['dependencies']) == [raw_node_name('raw')]
    assert 'bads' in pos_manifest['dependencies'][raw_node_name('raw')]['dependencies']['raw-input-bads@raw']['fingerprint']

    # with a single position sample there is nothing to compensate, so the output is unchanged
    raw_hp = e.load_raw(raw='sss_hp', preload=True)
    raw = e.load_raw(raw='sss', preload=True)
    assert raw_hp.ch_names == raw.ch_names
    assert 'chpi' not in raw_hp.get_channel_types()
    assert_array_equal(raw_hp.get_data(), raw.get_data())

    # head_pos still separates the two pipes in the cache
    manifests = {raw: e._derivatives.resolve(raw_node_name(raw), state={**e.state, 'raw': raw}, options={'noise': False}).manifest_path for raw in ('sss', 'sss_hp')}
    assert manifests['sss_hp'] != manifests['sss']
    # the Maxwell manifest records the destination that was used, not how the canonical head position was derived
    with open(manifests['sss']) as fid:
        sss_manifest = json.load(fid)
    canonical_entry = sss_manifest['dependencies']['canonical-head-position']
    assert canonical_entry['fingerprint'] == {'destination': None}
    assert 'dependencies' not in canonical_entry

    # the empty room is filtered in the task recording's head frame and retains the same SSS components
    e.set(raw='sss')
    raw_noise = e.load_raw(noise=True)
    assert_allclose(raw_noise.info['dev_head_t']['trans'], raw.info['dev_head_t']['trans'])
    sss_info, sss_info_noise = (r.info['proc_history'][-1]['max_info']['sss_info'] for r in (raw, raw_noise))
    assert_array_equal(sss_info_noise['components'], sss_info['components'])
    assert sss_info_noise['nfree'] == sss_info['nfree']
    # so the empty room covariance has exactly the rank of the task data, and MNE's header comparison holds
    cov = e.load_cov(cov='emptyroom')
    assert mne.compute_rank(cov, info=raw.info) == mne.compute_rank(cov, rank='info', info=raw.info)

    # A read-only cache scan does not build the canonical head position; with a stale canonical head position, the Maxwell artifacts are kept as unverifiable (their destination might not change)
    canonical_manifest_path = e._derivatives.resolve('canonical-head-position', state=e.state).manifest_path
    canonical_manifest = json.loads(canonical_manifest_path.read_text())
    canonical_manifest['derivative_version'] += 1
    canonical_manifest_path.write_text(json.dumps(canonical_manifest))
    report = e._derivatives.scan_cache()
    categories = {entry.manifest_path: entry.category for entry in report.entries}
    assert categories[canonical_manifest_path] == GCCategory.DERIVATIVE_VERSION
    assert categories[manifests['sss']] == GCCategory.UNVERIFIABLE
    assert categories[manifests['sss_hp']] == GCCategory.UNVERIFIABLE
    assert not report.errors
    assert json.loads(canonical_manifest_path.read_text()) == canonical_manifest  # not rebuilt by the scan
    # without the stored artifact, the destination can not be verified at all
    canonical_manifest_path.unlink()
    e._derivatives.resolve('canonical-head-position', state=e.state).artifact_path.unlink()
    report = e._derivatives.scan_cache()
    categories = {entry.manifest_path: entry.category for entry in report.entries}
    assert categories[manifests['sss']] == GCCategory.UNVERIFIABLE
    assert not report.errors
    assert e._derivatives.resolve(raw_node_name('sss'), state={**e.state, 'raw': 'sss'}, options={'noise': False}).is_valid()  # a regular load rebuilds the canonical head position and finds the destination unchanged


@requires_mne_sample_data
def test_maxwell_st_only_destination(samples_experiment):
    "With st_only=True the destination does not enter the output, so the canonical head position is not a dependency; manifests that still record it remain valid"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)
    e = SampleExperiment(root)
    e.set('R0000', raw='1-40')
    e.load_raw()

    def request(raw):
        return e._derivatives.resolve(raw_node_name(raw), state={**e.state, 'raw': raw}, options={'noise': False})

    tsss_manifest_path, filter_manifest_path = request('tsss').manifest_path, request('1-40').manifest_path
    with open(tsss_manifest_path) as fid:
        tsss_manifest = json.load(fid)
    assert 'canonical-head-position' not in tsss_manifest['dependencies']

    # manifests written while the dependency was still declared: the stale entry is dropped, in the node's own manifest and nested in a dependent's
    stale_entry = {'name': 'canonical-head-position', 'fingerprint': {}, 'dependencies': {'task-sample': {'name': 'raw-head-position', 'fingerprint': {}, 'dependencies': {}}}, 'key': 'stale', 'manifest': 'stale.json'}
    tsss_manifest['dependencies']['canonical-head-position'] = stale_entry
    with open(tsss_manifest_path, 'w') as fid:
        json.dump(tsss_manifest, fid)
    with open(filter_manifest_path) as fid:
        filter_manifest = json.load(fid)
    filter_manifest['dependencies'][raw_node_name('tsss')]['dependencies']['canonical-head-position'] = stale_entry
    with open(filter_manifest_path, 'w') as fid:
        json.dump(filter_manifest, fid)
    assert request('tsss').is_valid()
    assert request('1-40').is_valid()


@requires_mne_sample_data
def test_maxwell_origin_fallback(samples_experiment):
    "origin_fallback only invalidates the recordings that use the device origin, which the artifact metadata records"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=2)

    def experiment(subject, **kwargs):
        class Experiment(SampleExperiment):
            raw = {**SampleExperiment.raw, 'tsss': RawMaxwell('raw', st_duration=10., ignore_ref=True, st_correlation=.9, st_only=True, st_overlap=False, **kwargs)}
        e = Experiment(root)
        e.set(subject, raw='1-40')
        return e

    def request(e, raw, noise=False):
        return e._derivatives.resolve(raw_node_name(raw), state={**e.state, 'raw': raw}, options={'noise': noise})

    def is_valid(e):
        return [request(e, raw, noise).is_valid() for raw in ('tsss', '1-40') for noise in (False, True)]

    # the head shape of the sample data can be fit, so origin_fallback does not invalidate its cache
    e = experiment('R0000')
    e.load_raw()
    e.load_raw(noise=True)
    assert is_valid(experiment('R0000', origin_fallback=True)) == [True] * 4

    # a recording whose head shape can not be fit is an error, unless origin_fallback is set
    e_fallback = experiment('R0001', origin_fallback=True)
    request(e_fallback, 'tsss').artifact_path.unlink(missing_ok=True)  # the dataset template includes this cache
    with patch.object(mne.bem, 'fit_sphere_to_headshape', side_effect=ValueError("No digitization points found")):
        with pytest.raises(DataError, match="insufficient for fitting the SSS origin .*origin_fallback=True"):
            experiment('R0001').load_raw(raw='tsss')
        for noise in (False, True):
            e_fallback.load_raw(raw='tsss', noise=noise)
            e_fallback.load_raw(raw='1-40', noise=noise)
    # the task and the empty room recording record the device origin; their cache is only valid with origin_fallback, and so are its dependents
    for noise in (False, True):
        assert request(e_fallback, 'tsss', noise).artifact_metadata == {'origin': 'device'}
        assert request(e_fallback, 'tsss', noise).current_fingerprint()['origin'] == 'device'
    assert is_valid(e_fallback) == [True] * 4
    assert is_valid(experiment('R0001')) == [False] * 4
    assert is_valid(experiment('R0000', origin_fallback=True)) == [True] * 4

    # without a cache, nothing records where the device origin was used, so the option itself is part of the fingerprint
    assert 'origin_fallback' not in request(experiment('R0000', cache=False), 'tsss').current_fingerprint()
    assert request(experiment('R0000', cache=False, origin_fallback=True), 'tsss').current_fingerprint()['origin_fallback'] is True


@requires_mne_sample_data
def test_covariance_max_condition(samples_experiment):
    "max_condition regularizes only where needed, and only invalidates dependents where it did"
    from eelbrain._experiment.covariance import RawCovariance
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    def experiment(max_condition):
        class Experiment(SampleExperiment):
            noise_covariance = {'emptyroom': RawCovariance(max_condition=max_condition)}
        e = Experiment(root)
        e.set(subject='R0000', cov='emptyroom', raw='1-40')
        return e, e._derivatives.resolve('cov', state=e.state)

    e, handle = experiment(1e6)
    cov = e.load_cov()
    condition = handle.artifact_metadata['condition']['mag']
    assert 10 < condition < 1e6, "sample data covariance is expected to be well conditioned"
    assert 'regularization' not in handle.artifact_metadata
    fingerprint = handle.current_dependency_fingerprint()

    # the same covariance without the setting: the artifact is rebuilt because its own
    # definition changed, but dependents stay valid because the covariance did not
    e_off, handle_off = experiment(0)
    assert_array_equal(e_off.load_cov().data, cov.data)
    assert handle_off.artifact_metadata == {}
    assert handle_off.current_fingerprint() != handle.current_fingerprint()
    assert handle_off.current_dependency_fingerprint() == fingerprint

    # a target below the actual condition number does change the covariance, and says so
    e_reg, handle_reg = experiment(condition / 10)
    assert not np.array_equal(e_reg.load_cov().data, cov.data)
    assert handle_reg.artifact_metadata['regularization']['mag'] > 0
    assert handle_reg.current_dependency_fingerprint() != fingerprint


@requires_mne_sample_data
def test_head_pos_movement_compensation(samples_experiment):
    "RawMaxwell(head_pos=True) compensates movement, drops the CHPI channels, and keeps mixed runs concatenable"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.preprocessing.nodes import RawHeadPositionDerivative
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1, n_runs=2)

    class Experiment(SampleExperiment):
        raw = {
            'tsss': RawMaxwell('raw', ignore_ref=True, head_pos=True),
            'tsss_static': RawMaxwell('raw', ignore_ref=True),
            'ica': RawICA('tsss', method='fastica', max_iter=1, n_components=0.95),
            **SampleExperiment.raw,
        }

    def mixed_head_positions(self, ctx):
        "Tracked positions for run 1, only the static transform for run 2"
        raw = ctx.load(self._source_name)
        trans = raw.info['dev_head_t']['trans']
        quat = mne.transforms.rot_to_quat(trans[:3, :3])
        sample = [*quat, *trans[:3, 3], .99, .001, .01]
        if ctx.state['run'] != '1':
            return np.array([[raw.first_time, *sample]])
        t = np.linspace(raw.first_time, raw.times[-1] + raw.first_time, 20)
        out = np.tile([sample], (20, 1))
        out[:, 3:6] += np.linspace(0, .005, 20)[:, np.newaxis]  # move the head over the recording
        return np.column_stack([t, out])

    e = Experiment(root)
    e.set('R0000', task='sample1', run='1')
    with patch.object(RawHeadPositionDerivative, 'build', mixed_head_positions):
        assert e.load_head_position().shape == (20, 10)
        raw_hp = e.load_raw(raw='tsss', preload=True)
        raw = e.load_raw(raw='tsss_static', preload=True)
        # movement compensation changed the MEG data ...
        data, data_hp = raw.get_data(picks='meg'), raw_hp.get_data(picks='meg')
        assert np.abs(data_hp - data).max() / np.abs(data).max() > 1e-3
        # ... but not the channel layout: the 'chpi' position channels maxwell_filter appends are removed
        assert 'chpi' not in raw_hp.get_channel_types()
        assert raw_hp.ch_names == raw.ch_names
        # the Maxwell manifest records the destination (the canonical head position, which the filtered data were moved to)
        manifest_path = e._derivatives.resolve(raw_node_name('tsss_static'), state={**e.state, 'raw': 'tsss_static'}, options={'noise': False}).manifest_path
        with open(manifest_path) as fid:
            canonical_entry = json.load(fid)['dependencies']['canonical-head-position']
        assert 'dependencies' not in canonical_entry
        assert_allclose(canonical_entry['fingerprint']['destination'], raw.info['dev_head_t']['trans'], atol=1e-6)
        # the same destination is recorded for a filtered run that it is applied to
        tsss_request = e._derivatives.resolve(raw_node_name('tsss'), state={**e.state, 'raw': 'tsss'}, options={'noise': False})
        assert tsss_request.is_valid()

        assert e.load_head_position(run='2').shape == (1, 10)  # run 2 has nothing to compensate
        e.set(raw='ica')
        with catch_warnings():
            filterwarnings('ignore', "FastICA did not converge", UserWarning)
            # ICA after RawMaxwell concatenates the tracked and the untracked run, which requires matching channels
            e.make_ica()
            assert isinstance(e.load_ica(), mne.preprocessing.ICA)


@requires_mne_sample_data
def test_epoch_reference(samples_experiment):
    "EEG re-referencing after channel interpolation (the 'reference' state)"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1, pick='')  # keep EEG channels

    class Experiment(SampleExperiment):
        references = {'avg': Reference('average')}

    e = Experiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='', raw='raw')

    # default reference='' leaves EEG unreferenced
    ds0 = e.load_epochs(reference='', interpolate_bads=False)
    assert float(ds0['eeg'].mean('sensor').abs().max()) > 1e-6

    # reference='avg' drives the EEG sensor-mean to ~0, with and without
    # interpolation (the reference is applied after interpolation either way)
    for interpolate_bads in (False, True):
        ds = e.load_epochs(reference='avg', interpolate_bads=interpolate_bads)
        assert float(ds['eeg'].mean('sensor').abs().max()) < 1e-15
        # MEG is untouched by EEG re-referencing
        ds_ref0 = e.load_epochs(reference='', interpolate_bads=interpolate_bads)
        assert_dataobj_equal(ds['mag'], ds_ref0['mag'], decimal=20)

    # changing the Reference config invalidates the cache (same name)
    e.set(reference='avg')
    e.load_evoked(ndvar=False, model='modality')

    class ChangedExperiment(Experiment):
        references = {'avg': Reference(['EEG 001'])}

    e_changed = ChangedExperiment(root)
    e_changed.set(subject='R0000', epoch='target', epoch_rejection='', raw='raw', reference='avg')
    assert not e_changed._resolve_derivative('evoked', options={'model': 'modality'}).is_valid()

    # MEG-only data: a reference with no EEG to apply raises (rather than
    # silently producing a duplicate cache entry); reference='' works
    meg_root = samples_experiment(n_subjects=1)
    e_meg = Experiment(meg_root)
    e_meg.set(subject='R0000', epoch='target', epoch_rejection='', raw='raw')
    with pytest.raises(ConfigurationError):
        e_meg.load_epochs(reference='avg')
    e_meg.load_epochs(reference='')


@requires_mne_sample_data
def test_interpolate_bads(samples_experiment):
    "load_epochs interpolate_bads False / 'keep' / True semantics"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)
    bad = 'MEG 0111'
    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='', raw='raw')
    e.make_bad_channels(bad)

    epo_false = e.load_epochs(ndvar=False, interpolate_bads=False)['epochs']
    epo_keep = e.load_epochs(ndvar=False, interpolate_bads='keep')['epochs']
    epo_true = e.load_epochs(ndvar=False, interpolate_bads=True)['epochs']

    # the bad channel stays marked for False/'keep' and is reset for True
    assert epo_false.info['bads'] == [bad]
    assert epo_keep.info['bads'] == [bad]
    assert epo_true.info['bads'] == []

    # 'keep' interpolates the data (changed vs False); True yields the same data as 'keep',
    # differing only by the bad-channel marker (so it can share the cached artifact)
    i = epo_false.ch_names.index(bad)
    data_false = epo_false.get_data()[:, i]
    data_keep = epo_keep.get_data()[:, i]
    data_true = epo_true.get_data()[:, i]
    assert not np.array_equal(data_false, data_keep)
    assert_array_equal(data_true, data_keep)

    # the interpolated channel is included in NDVar output only for True
    assert bad not in e.load_epochs(interpolate_bads=False)['mag'].sensor.names
    assert bad not in e.load_epochs(interpolate_bads='keep')['mag'].sensor.names
    assert bad in e.load_epochs(interpolate_bads=True)['mag'].sensor.names


@requires_mne_sample_data
def test_interpolate_bads_after_ica(samples_experiment):
    "A channel bad at ICA-fit time is preserved (not dropped) for downstream interpolation"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1, pick='')  # keep EEG channels

    class Experiment(SampleExperiment):
        raw = {
            **SampleExperiment.raw,
            'ica': RawICA('tsss', 'sample', method='fastica', n_components=0.95, fit_kwargs={'reject': None}),
        }

    e = Experiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='', raw='ica')
    bad = 'EEG 003'
    e.make_bad_channels(bad)  # bad before fit -> excluded from the ICA decomposition
    with catch_warnings():
        filterwarnings('ignore', "FastICA did not converge", UserWarning)
        e.make_ica()

    # the channel is excluded from the ICA, so it is absent from ica.info['bads']
    assert bad not in e.load_ica().ch_names

    # the post-ICA raw still contains the bad channel (kept marked, not dropped)
    raw = e.load_raw()
    assert bad in raw.ch_names
    assert bad in raw.info['bads']

    # interpolation works just as without ICA: included for True, excluded otherwise
    assert bad in e.load_epochs(interpolate_bads=True)['eeg'].sensor.names
    assert bad not in e.load_epochs(interpolate_bads='keep')['eeg'].sensor.names
    assert bad not in e.load_epochs(interpolate_bads=False)['eeg'].sensor.names


def test_variable_length_epochs(samples_experiment):
    "load_epochs for variable-length (variable-tmax) epochs returns per-epoch NDVars"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    class Experiment(SampleExperiment):
        epochs = {
            **SampleExperiment.epochs,
            # tmax varies per epoch (0.2 or 0.3 s) -> variable-length epochs
            'varlen': PrimaryEpoch('sample', "event == 'target'", tmin=-0.1, tmax='0.2 + 0.1*(index % 2)', decim=5),
            # all selected events form a single ContinuousEpoch segment
            'cont-one': ContinuousEpoch('sample', "event == 'target'", pad_start=0.1, pad_end=0.1, split=1000),
            # every selected event forms an equal-length segment
            'cont-equal': ContinuousEpoch('sample', "event == 'target'", pad_start=0.1, pad_end=0.1, split=0),
        }
        # covariance from variable-length epochs
        noise_covariance = {
            **SampleExperiment.noise_covariance,
            'varlen': EpochCovariance('varlen', 'empirical'),
            'varlen-mean': EpochCovariance('varlen', 'empirical', keep_sample_mean=False),
        }

    e = Experiment(root)
    e.set(subject='R0000', epoch='varlen', epoch_rejection='', raw='raw')

    # covariance from variable-length epochs
    e.set(cov='varlen')
    cov = e._load_derivative('cov')
    assert isinstance(cov, mne.Covariance)
    assert cov.nfree > 0
    e.set(cov='varlen-mean')
    with pytest.raises(NotImplementedError, match='keep_sample_mean'):
        e._load_derivative('cov')
    e.set(cov='empirical')

    ds = e.load_epochs()
    n = ds.n_cases
    assert n > 0
    # each epoch becomes its own NDVar because the epochs have different lengths
    assert isinstance(ds['mag'], Datalist)
    assert len(ds['mag']) == n
    n_times = {y.time.nsamples for y in ds['mag']}
    assert len(n_times) == 2  # two distinct epoch lengths
    assert 'epochs' not in ds

    # ndvar=False keeps the raw MNE epochs as a Datalist, one per trial
    ds_mne = e.load_epochs(ndvar=False)
    assert isinstance(ds_mne['epochs'], Datalist)
    assert len(ds_mne['epochs']) == n

    # keep_mne keeps both the MNE epochs and the NDVars
    ds_both = e.load_epochs(keep_mne=True)
    assert isinstance(ds_both['epochs'], Datalist)
    assert isinstance(ds_both['mag'], Datalist)

    # ContinuousEpoch keeps the segmented representation even when there is
    # only one segment.
    e.set(epoch='cont-one')
    ds_cont = e.load_epochs(keep_mne=True)
    assert ds_cont.n_cases == 1
    assert isinstance(ds_cont['epochs'], Datalist)
    assert isinstance(ds_cont['mag'], Datalist)
    assert ds_cont['epochs'][0].times[0] == pytest.approx(-0.1, abs=0.002)
    assert ds_cont['mag'][0].time.tmin == pytest.approx(ds_cont['epochs'][0].times[0])

    # Equal-length ContinuousEpoch segments likewise remain separate because
    # they occupy different positions on the epoch-wide clock.
    e.set(epoch='cont-equal')
    ds_cont = e.load_epochs(keep_mne=True)
    assert ds_cont.n_cases > 1
    assert isinstance(ds_cont['epochs'], Datalist)
    assert isinstance(ds_cont['mag'], Datalist)
    assert len({y.time.nsamples for y in ds_cont['mag']}) == 1
    assert len({y.time.tmin for y in ds_cont['mag']}) == ds_cont.n_cases


@requires_mne_sample_data
def test_channel_model_rejection(samples_experiment):
    "Automatic epoch rejection via ChannelModel (the 'epoch_rejection' state)"
    import pickle

    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment
    from eelbrain._info import INTERPOLATE_CHANNELS, INTERPOLATE_WINDOWS

    root = samples_experiment(n_subjects=1, pick='')  # keep EEG channels

    class Experiment(SampleExperiment):
        epoch_rejection = {'auto': ChannelModelRejection(model='ridge', fit_threshold=None, score_threshold=2e-5, max_interpolate=2)}

    e = Experiment(root)
    e.set(subject='R0000', epoch='target', raw='raw')
    n_total = e.load_epochs(epoch_rejection='', interpolate_bads=False).n_cases

    # build + cache the automatically generated rejection file
    e.set(epoch_rejection='auto')
    ctx = e._resolve_derivative('epoch-rejection-channel-model')
    rej_ds = ctx.load()
    cache_path = ctx.node.path(ctx)
    assert exists(str(cache_path))
    assert 'cache' in cache_path.parts and 'epoch-rejection-channel-model' in cache_path.parts
    assert rej_ds.n_cases == n_total
    assert INTERPOLATE_WINDOWS not in rej_ds  # epochs shorter than the default ``continuous`` (5 s) use whole-epoch detection
    n_rejected = int((~rej_ds['accept']).sum())
    n_interp = sum(1 for x in rej_ds[INTERPOLATE_CHANNELS] if x)
    assert n_rejected > 0  # some epochs rejected (> max_interpolate bad channels)
    assert n_interp > 0    # some epochs have channels marked for interpolation
    assert max(len(x) for x in rej_ds[INTERPOLATE_CHANNELS]) <= 2  # never exceeds max_interpolate
    assert set(rej_ds['rej_tag'][~rej_ds['accept'].x]) == {'channel-model'}

    # end-to-end: reject=True drops the rejected epochs
    ds = e.load_epochs(reject=True, interpolate_bads=False)
    assert ds.n_cases == n_total - n_rejected
    # second resolve is a cache hit (no rebuild)
    assert e._resolve_derivative('epoch-rejection-channel-model').is_valid()

    # the separable job reproduces build(): a picklable job carrying its data
    spec = e._job_spec('epoch-rejection-channel-model')
    assert spec.is_done
    job = pickle.loads(pickle.dumps(spec.make_job()))
    assert job.key == spec.key
    assert_dataobj_equal(job(), rej_ds)

    # MEG-only data: ChannelModelRejection has no EEG to model -> raises
    meg_root = samples_experiment(n_subjects=1)
    e_meg = Experiment(meg_root)
    e_meg.set(subject='R0000', epoch='target', raw='raw', epoch_rejection='auto')
    with pytest.raises(ConfigurationError):
        e_meg._resolve_derivative('epoch-rejection-channel-model').load()


@requires_mne_sample_data
def test_channel_model_rejection_continuous(samples_experiment):
    "ChannelModelRejection: equal-length epochs longer than ``continuous`` use windowed detection"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment
    from eelbrain._info import INTERPOLATE_CHANNELS, INTERPOLATE_WINDOWS

    root = samples_experiment(n_subjects=1, pick='')  # keep EEG channels

    # ``continuous`` below the (equal) epoch duration -> time-resolved detection
    class Experiment(SampleExperiment):
        epoch_rejection = {'auto': ChannelModelRejection(model='ridge', fit_threshold=None, score_threshold=1e-5, max_interpolate=2, continuous=0.1)}

    e = Experiment(root)
    e.set(subject='R0000', epoch='target', raw='raw', epoch_rejection='auto')
    rej_ds = e._resolve_derivative('epoch-rejection-channel-model').load()
    assert INTERPOLATE_WINDOWS in rej_ds
    assert INTERPOLATE_CHANNELS not in rej_ds
    assert rej_ds['accept'].x.all()  # windowed detection never rejects wholesale


@requires_mne_sample_data
def test_channel_model_rejection_variable_length(samples_experiment):
    "ChannelModelRejection on long, variable-length epochs -> time-windowed interpolation"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment
    from eelbrain._info import INTERPOLATE_WINDOWS, INTERPOLATE_WINDOWS_MAX
    from eelbrain._meeg import BadChannelWindow

    root = samples_experiment(n_subjects=1, pick='')  # keep EEG channels

    class Experiment(SampleExperiment):
        epochs = {
            **SampleExperiment.epochs,
            'varlen': PrimaryEpoch('sample', "event == 'target'", tmin=-0.1, tmax='0.2 + 0.1*(index % 2)'),
        }
        epoch_rejection = {'auto': ChannelModelRejection(model='ridge', fit_threshold=None, score_threshold=1e-5, max_interpolate=2)}

    e = Experiment(root)
    e.set(subject='R0000', epoch='varlen', raw='raw', epoch_rejection='auto')

    # the rejection file stores per-epoch BadChannelWindow lists
    ctx = e._resolve_derivative('epoch-rejection-channel-model')
    rej_ds = ctx.load()
    assert INTERPOLATE_WINDOWS in rej_ds
    windows = rej_ds[INTERPOLATE_WINDOWS]
    assert all(isinstance(w, BadChannelWindow) for epoch_windows in windows for w in epoch_windows)
    # nothing is rejected wholesale for long epochs
    assert rej_ds['accept'].x.all()
    n_windows = sum(len(epoch_windows) for epoch_windows in windows)
    assert n_windows > 0  # score_threshold low enough to flag something

    # end-to-end: interpolation runs and only touches samples inside the windows
    max_interpolate = rej_ds.info[INTERPOLATE_WINDOWS_MAX]
    ds0 = e.load_epochs(interpolate_bads=True, baseline=False, epoch_rejection='')
    ds1 = e.load_epochs(interpolate_bads=True, baseline=False, epoch_rejection='auto')
    assert isinstance(ds1['eeg'], Datalist)
    assert len(ds1['eeg']) == len(windows)
    changed = zeroed_any = False
    for i, (y0, y1, epoch_windows) in enumerate(zip(ds0['eeg'], ds1['eeg'], windows)):
        bad_by_channel = {}
        for w in epoch_windows:
            bad_by_channel.setdefault(w.channel, []).append((w.tmin, w.tmax))
        # intervals where more than max_interpolate channels are bad are zeroed
        # across all channels (too few good channels for reliable interpolation)
        n_bad = np.zeros(y0.time.nsamples, int)
        for spans in bad_by_channel.values():
            in_channel = np.zeros(y0.time.nsamples, bool)
            for tmin, tmax in spans:
                in_channel |= (y0.time.times >= tmin) & (y0.time.times < tmax)
            n_bad += in_channel
        zeroed = n_bad > max_interpolate
        if zeroed.any():
            zeroed_any = True
            assert_array_equal(y1.x[:, zeroed], 0.)
        for ci, ch in enumerate(y0.sensor.names):
            spans = bad_by_channel.get(ch, [])
            inside = np.zeros(y0.time.nsamples, bool)
            for tmin, tmax in spans:
                inside |= (y0.time.times >= tmin) & (y0.time.times < tmax)
            # samples outside any bad window (and outside zeroed intervals) are unchanged
            unchanged = ~inside & ~zeroed
            assert_array_equal(y0.x[ci, unchanged], y1.x[ci, unchanged])
            # flagged samples are modified, whether interpolated or zeroed
            if inside.any() and not np.array_equal(y0.x[ci, inside], y1.x[ci, inside]):
                changed = True
    assert changed  # flagged windows were actually modified
    assert zeroed_any  # some interval had more than max_interpolate bad channels


@requires_mne_sample_data
def test_evoked_backed_test_vars_are_post_aggregation_only(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    class Experiment(SampleExperiment):
        tests = {
            **SampleExperiment.tests,
            'anova-ok': ANOVA('modality * modality_num * subject', model='modality', vars={'modality_num': LabelVar('modality', {'auditory': 0, 'visual': 1})}),
            'anova-bad': ANOVA('modality_num * subject', vars={'modality_num': LabelVar('modality', {'auditory': 0, 'visual': 1})}),
        }

    root = samples_experiment()
    e = Experiment(root, epoch_rejection='')

    options = {
        'data': DataSpec.coerce('meg.mean'),
        'test': 'anova-ok',
        'baseline': False,
        'src_baseline': None,
        'smooth': None,
        'samplingrate': None,
    }
    ds = e._resolve_derivative('evoked-test-data', options=options).load()
    assert 'modality_num' in ds

    with pytest.raises(ConfigurationError, match='For evoked tests'):
        e._resolve_derivative('evoked-test-data', options={**options, 'test': 'anova-bad'}).load()


@requires_mne_sample_data
def test_raw_bad_channel_derivatives_follow_pipe_graph(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)

    class Experiment(SampleExperiment):
        raw = {
            'ica': RawICA('raw', ('sample1', 'sample2'), 'fastica', max_iter=1),
            'apply-ica': RawApplyICA('raw', 'ica'),
            **SampleExperiment.raw,
        }

    e = Experiment(root)

    e.set(subject='R0000', raw='raw', task='sample1')
    e.make_bad_channels('MEG 0111', redo=True)
    e.set(task='sample2')
    e.make_bad_channels('MEG 0121', redo=True)

    assert e.load_bad_channels(raw='raw', task='sample1') == ['MEG 0111']
    assert e.load_bad_channels(raw='ica', task='sample1') == ['MEG 0111', 'MEG 0121']
    assert e.load_bad_channels(raw='ica', task='sample2') == ['MEG 0111', 'MEG 0121']
    assert e.load_bad_channels(raw='apply-ica', task='sample1') == ['MEG 0111', 'MEG 0121']


@requires_mne_sample_data
def test_raw_reader_warnings_are_summarized(monkeypatch, samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)
    e = SampleExperiment(root)

    original = mne.io.read_raw_fif

    def read_raw_fif(*args, **kwargs):
        warnings.warn("Synthetic raw reader warning 1", RuntimeWarning)
        warnings.warn("Synthetic raw reader warning 2", RuntimeWarning)
        return original(*args, **kwargs)

    monkeypatch.setattr(mne.io, 'read_raw_fif', read_raw_fif)

    with catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        e.load_raw(raw='raw')
        e.load_raw(raw='raw')
    assert not any('issued during raw-input@raw' in str(w.message) for w in record)

    details_path = e.root / LOG_DIR / 'raw-input@raw-warnings.toml'
    assert details_path.exists()
    text = details_path.read_text()
    assert 'Synthetic raw reader warning 1' in text
    assert 'Synthetic raw reader warning 2' in text
    data = tomllib.loads(text)
    assert len(data['warning']) == 2
    # each entry records where the warning was attributed to, the key-field state and the full call stack
    entry = data['warning'][0]
    assert entry['location'].endswith(f'{__file__}:{read_raw_fif.__code__.co_firstlineno + 1}')
    assert json.loads(entry['state'])['subject'] == 'R0000'
    assert any('read_raw_fif' in line for line in entry['stack'])
    assert any('load_raw' in line for line in entry['stack'])

    log_path = Path(next(handler.baseFilename for handler in e._log.handlers if isinstance(handler, logging.FileHandler)))
    log_text = log_path.read_text()
    assert str(details_path) in log_text
    assert log_text.count('issued during raw-input@raw') == 1
    assert 'Synthetic raw reader warning 1' in log_text

    e.load_raw(raw='raw')
    assert details_path.read_text() == text
    assert log_path.read_text().count('issued during raw-input@raw') == 1


@requires_mne_sample_data
def test_evoked_cache_reuse(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)
    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target1', epoch_rejection='')

    _ = e.load_evoked(ndvar=False)
    handle = e._resolve_derivative('evoked')
    evoked_path = handle.artifact_path
    manifest_path = handle.manifest_path
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert 'view' not in manifest['dependencies']['epochs']
    mtimes_1 = (evoked_path.stat().st_mtime_ns, manifest_path.stat().st_mtime_ns)

    _ = e.load_evoked(ndvar=False)
    mtimes_2 = (evoked_path.stat().st_mtime_ns, manifest_path.stat().st_mtime_ns)

    assert mtimes_1 == mtimes_2


@requires_mne_sample_data
def test_evoked_cached_load_bypasses_epochs(monkeypatch, samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)
    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target1', epoch_rejection='')

    target = e.load_evoked(ndvar=False)
    epochs_node = e._derivatives._get_node('epochs')

    def fail(*args, **kwargs):
        raise AssertionError("Evoked dataset load should not rebuild epochs on an evoked cache hit")

    monkeypatch.setattr(epochs_node, 'load', fail)
    monkeypatch.setattr(epochs_node, 'build', fail)

    calls = 0
    original_read_evokeds = mne.read_evokeds

    def read_evokeds(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_read_evokeds(*args, **kwargs)

    monkeypatch.setattr(mne, 'read_evokeds', read_evokeds)

    ds = e.load_evoked(ndvar=False)
    assert_dataobj_equal(ds, target, decimal=19)
    assert calls == 1


@requires_mne_sample_data
def test_evoked_cached_load_applies_cat_without_rebuilding_epochs(monkeypatch, samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)
    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target1', epoch_rejection='')

    target = e.load_evoked(ndvar=False, cat='auditory', model='modality')
    epochs_node = e._derivatives._get_node('epochs')

    def fail(*args, **kwargs):
        raise AssertionError("Evoked dataset load should not rebuild epochs on an evoked cache hit")

    monkeypatch.setattr(epochs_node, 'load', fail)
    monkeypatch.setattr(epochs_node, 'build', fail)

    calls = 0
    original_read_evokeds = mne.read_evokeds

    def read_evokeds(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_read_evokeds(*args, **kwargs)

    monkeypatch.setattr(mne, 'read_evokeds', read_evokeds)

    ds = e.load_evoked(ndvar=False, cat='auditory', model='modality')
    assert ds.n_cases == 1
    assert_dataobj_equal(ds, target, decimal=19)
    assert calls == 1


@requires_mne_sample_data
def test_evoked_cache_ignores_irrelevant_selected_events_changes(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)
    e = SampleExperiment(root)

    e.set(subject='R0000', epoch='target1', epoch_rejection='')
    assert not e._resolve_derivative('evoked', options={'model': 'modality'}).is_valid()
    e.load_evoked(ndvar=False, model='modality')
    assert e._resolve_derivative('evoked', options={'model': 'modality'}).is_valid()

    assert not e._resolve_derivative('evoked', options={'model': 'side'}).is_valid()
    e.load_evoked(ndvar=False, model='side')
    assert e._resolve_derivative('evoked', options={'model': 'side'}).is_valid()

    class SampleExperimentModified(SampleExperiment):

        variables = {
            **SampleExperiment.variables,
            'side': LabelVar('value', {(1, 3): 'left_', (2, 4): 'right_'}),
        }

    e = SampleExperimentModified(root)
    e.set(subject='R0000', epoch='target1', epoch_rejection='')
    assert e._resolve_derivative('evoked', options={'model': 'modality'}).is_valid()

    assert not e._resolve_derivative('evoked', options={'model': 'side'}).is_valid()


@requires_mne_sample_data
def test_evoked_cache_stales_on_model_change(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='')
    _ = e.load_evoked(ndvar=False, model='modality')

    class ChangedExperiment(SampleExperiment):
        variables = {
            **SampleExperiment.variables,
            'modality': LabelVar('value', {(1, 2): 'auditory_changed', (3, 4): 'visual'}),
        }

    e_changed = ChangedExperiment(root)
    e_changed.set(subject='R0000', epoch='target', epoch_rejection='')
    handle = e_changed._resolve_derivative('evoked', options={'model': 'modality'})

    assert not handle.is_valid()
    ds = e_changed.load_evoked(ndvar=False, model='modality')
    assert set(ds['modality'].cells) == {'auditory_changed', 'visual'}

    # reassigning the same events to the same cells changes the averages, so it has to
    # invalidate the artifact as well
    class ReassignedExperiment(SampleExperiment):
        variables = {
            **SampleExperiment.variables,
            'modality': LabelVar('value', {(1, 3): 'auditory_changed', (2, 4): 'visual'}),
        }

    e_reassigned = ReassignedExperiment(root)
    e_reassigned.set(subject='R0000', epoch='target', epoch_rejection='')
    assert not e_reassigned._resolve_derivative('evoked', options={'model': 'modality'}).is_valid()
    ds_reassigned = e_reassigned.load_evoked(ndvar=False, model='modality')
    assert set(ds_reassigned['modality'].cells) == set(ds['modality'].cells)  # the cells are unchanged; only their contents differ


@requires_mne_sample_data
def test_epochs_dependency_distinguishes_model_sensitivity(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    class CachedEpochsExperiment(SampleExperiment):
        cache_epochs = True

    e = CachedEpochsExperiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='')
    evoked_handle = e._resolve_derivative('evoked', options={'model': 'modality'})
    epochs_dep = next(dep for dep in evoked_handle.node.dependencies(evoked_handle) if dep.name == 'epochs')
    epochs_handle = e._resolve_derivative('epochs', options=epochs_dep.options)

    # Current model labels should not affect the epochs dependency because
    # epoch extraction only needs event timing and rejection-related metadata.
    epochs_dependency = epochs_handle.describe_dependency()

    # Build evoked once. Unlike epochs, evoked depends on the labels of the
    # current model because it stores one averaged response per model cell.
    assert not evoked_handle.is_valid()
    ds = e.load_evoked(ndvar=False, model='modality')
    assert set(ds['modality'].cells) == {'auditory', 'visual'}
    assert evoked_handle.is_valid()

    class ChangedExperiment(CachedEpochsExperiment):
        variables = {
            **SampleExperiment.variables,
            'modality': LabelVar('value', {(1, 2): 'auditory_changed', (3, 4): 'visual'}),
        }

    e_changed = ChangedExperiment(root)
    e_changed.set(subject='R0000', epoch='target', epoch_rejection='')
    evoked_handle_changed = e_changed._resolve_derivative('evoked', options={'model': 'modality'})
    epochs_handle_changed = e_changed._resolve_derivative('epochs', options=epochs_dep.options)

    assert epochs_handle_changed.describe_dependency() == epochs_dependency
    # The evoked artifact aggregates by model cells, so the same change should
    # invalidate evoked and rebuild it with the current labels.
    assert not evoked_handle_changed.is_valid()
    ds_changed = e_changed.load_evoked(ndvar=False, model='modality')
    assert set(ds_changed['modality'].cells) == {'auditory_changed', 'visual'}
    assert evoked_handle_changed.is_valid()


@requires_mne_sample_data
def test_recording_epochs_cache_uses_fif(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    class CachedEpochsExperiment(SampleExperiment):
        cache_epochs = True

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)
    e = CachedEpochsExperiment(root)
    e.set(subject='R0000', epoch='target1', epoch_rejection='')

    options = {
        'baseline': False,
        'reject': True,
        'samplingrate': None,
        'decim': None,
        'pad': 0,
        'tmin': None,
        'tmax': None,
        'tstop': None,
        'interpolate_bads': False,
        'ndvar': False,
        'data': 'sensor',
    }
    epochs_handle = e._resolve_derivative('epochs', options=options)
    assert not epochs_handle.is_valid()
    dep = next(dep for dep in epochs_handle.node.dependencies(epochs_handle) if dep.name == 'recording-epochs')
    handle = e._derivatives.resolve(dep.name, state={**e.state, **dep.state}, options=dep.options)
    epochs = handle.load()

    assert isinstance(epochs, mne.BaseEpochs)
    assert handle.artifact_path.is_dir()
    assert list(handle.artifact_path.glob('*-epo.fif'))
    manifest = json.loads(handle.manifest_path.read_text())
    assert manifest['artifact_metadata']['kind'] == 'single'
    assert manifest['artifact_metadata']['file'] == 'epochs-0000-epo.fif'
    assert set(manifest['dependencies']) == {'raw', 'selected-events'}

    mtimes_1 = tuple(path.stat().st_mtime_ns for path in sorted(handle.artifact_path.iterdir()))
    epochs_cached = handle.load()
    mtimes_2 = tuple(path.stat().st_mtime_ns for path in sorted(handle.artifact_path.iterdir()))

    assert isinstance(epochs_cached, mne.BaseEpochs)
    assert mtimes_1 == mtimes_2


@requires_mne_sample_data
def test_recording_epochs_factor_valued_trigger(samples_experiment):
    "RecordingEpochsDerivative builds correct epochs when 'value' is a Factor"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment
    from eelbrain._data_obj import Factor

    root = samples_experiment(n_subjects=1)

    class BaseExperiment(SampleExperiment):
        epochs = {
            **SampleExperiment.epochs,
            'varlen': PrimaryEpoch(
                'sample', "event == 'target'",
                tmin=-0.1, tmax='0.2 + 0.1*(index % 2)',
            ),
        }

    class FactorValueExperiment(BaseExperiment):
        def label_events(self, ds):
            ds = super().label_events(ds)
            # a user's label_events (or a `variables` entry) can legally
            # overwrite 'value' with string labels instead of numbers
            ds['value'] = Factor(
                ds['value'],
                labels={int(v): str(int(v)) for v in set(ds['value'].x)},
            )
            return ds

    e_factor = FactorValueExperiment(root)
    e_baseline = BaseExperiment(root)

    # fixed-length epochs (RecordingEpochsDerivative's non-variable_tmax branch)
    e_factor.set(subject='R0000', epoch='target', raw='raw', epoch_rejection='')
    e_baseline.set(subject='R0000', epoch='target', raw='raw', epoch_rejection='')
    ds_factor = e_factor.load_epochs()
    ds_baseline = e_baseline.load_epochs()
    assert ds_factor.n_cases == ds_baseline.n_cases
    assert_array_equal(ds_factor['mag'].x, ds_baseline['mag'].x)

    epochs_factor = e_factor._resolve_derivative('recording-epochs').load()
    events = epochs_factor.events
    assert events.dtype == np.int32
    assert (events[:, 2] >= 0).all()
    # event_id preserves the original Factor labels, for code that works
    # with the raw mne.Epochs independently of the enclosing Dataset
    assert set(epochs_factor.event_id) == set(ds_factor['value'])
    for label, code in epochs_factor.event_id.items():
        assert (events[ds_factor['value'] == label, 2] == code).all()

    # variable-length epochs (the variable_tmax branch)
    e_factor.set(epoch='varlen')
    e_baseline.set(epoch='varlen')
    ds_factor = e_factor.load_epochs()
    ds_baseline = e_baseline.load_epochs()
    assert ds_factor.n_cases == ds_baseline.n_cases
    assert isinstance(ds_factor['mag'], Datalist)
    for y_factor, y_baseline in zip(ds_factor['mag'], ds_baseline['mag']):
        assert_array_equal(y_factor.x, y_baseline.x)

    events_list = e_factor._resolve_derivative('recording-epochs').load()
    assert all(epochs.events.dtype == np.int32 for epochs in events_list)
    # each single-trial mne.Epochs keeps only the entry for its own label
    for epochs, label in zip(events_list, ds_factor['value']):
        assert epochs.event_id == {label: epochs.events[0, 2]}


@requires_mne_sample_data
def test_epochs_with_cached_recording_use_current_selected_events(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment_sessions import SampleExperiment

    class CachedEpochsExperiment(SampleExperiment):
        cache_epochs = True

    root = samples_experiment(n_subjects=2, n_tasks=2, n_segments=1)
    e = CachedEpochsExperiment(root)
    e.set(subject='R0000', epoch='target1', epoch_rejection='')

    options = {
        'baseline': False,
        'reject': True,
        'samplingrate': None,
        'decim': None,
        'pad': 0,
        'tmin': None,
        'tmax': None,
        'tstop': None,
        'interpolate_bads': False,
        'ndvar': False,
        'data': 'sensor',
    }
    handle = e._resolve_derivative('epochs', options=options)
    dep = next(dep for dep in handle.node.dependencies(handle) if dep.name == 'recording-epochs')
    recording_handle = e._derivatives.resolve(dep.name, state={**e.state, **dep.state}, options=dep.options)

    # Compute epochs once to create the recording-level FIF artifact.
    ds = handle.load()
    assert isinstance(ds['epochs'], mne.BaseEpochs)
    assert 'marker' not in ds
    mtimes_1 = tuple(path.stat().st_mtime_ns for path in sorted(recording_handle.artifact_path.iterdir()))

    # Change selected-events in a way that affects the returned event shell but
    # not the epochs artifact stored on disk.
    class ChangedExperiment(CachedEpochsExperiment):
        variables = {
            **SampleExperiment.variables,
            'marker': LabelVar('value', {(1, 2): 'early', (3, 4): 'late'}),
        }

    # Loading epochs should reuse the cached FIF artifact while applying the
    # current selected-events shell to the returned Dataset.
    e_changed = ChangedExperiment(root)
    e_changed.set(subject='R0000', epoch='target1', epoch_rejection='')
    handle_changed = e_changed._resolve_derivative('epochs', options=options)
    dep_changed = next(dep for dep in handle_changed.node.dependencies(handle_changed) if dep.name == 'recording-epochs')
    recording_handle_changed = e_changed._derivatives.resolve(dep_changed.name, state={**e_changed.state, **dep_changed.state}, options=dep_changed.options)
    assert recording_handle_changed.artifact_path == recording_handle.artifact_path
    ds_cached = handle_changed.load()
    mtimes_2 = tuple(path.stat().st_mtime_ns for path in sorted(recording_handle.artifact_path.iterdir()))

    assert isinstance(ds_cached['epochs'], mne.BaseEpochs)
    assert 'marker' in ds_cached
    assert mtimes_1 == mtimes_2


@requires_mne_sample_data
def test_selected_events_manifest_uses_real_dependencies(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='')
    handle = e._resolve_derivative('epoch-events', options={
        'reject': True,
    })
    dependencies = handle.dependency_fingerprints()
    assert 'dependencies' not in handle.current_fingerprint()
    assert set(dependencies) == {'selected-events'}
    rec_events_deps = dependencies['selected-events']['dependencies']
    assert set(rec_events_deps) == {'labeled-events'}
    assert set(rec_events_deps['labeled-events']['dependencies']) == {'events-input', 'events'}

    # Secondary epochs with no additional selection should still inherit the
    # primary epoch's event selection when extracting epochs.
    target_events = e.load_selected_events(epoch='target')
    cov_events = e.load_selected_events(epoch='cov')
    assert cov_events.n_cases == target_events.n_cases
    cov_epochs = e.load_epochs(epoch='cov', ndvar=False)
    assert cov_epochs.n_cases == cov_events.n_cases


@requires_mne_sample_data
def test_labeled_events_sidecar_copies_raw_info_from_raw(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='')
    raw = e.load_raw()

    # labeled-events always depends on both events-input and events (trigger-based)
    labeled_handle = e._resolve_derivative('labeled-events')
    dependencies = labeled_handle.dependency_fingerprints()
    labeled_events = labeled_handle.load()

    assert set(dependencies) == {'events-input', 'events'}
    # Raw timing info is copied from trigger events (which read the raw file),
    # so that the epoch boundary check in _prepare_selected_events works correctly.
    assert labeled_events.info['raw.samplingrate'] == raw.info['sfreq']
    assert labeled_events.info['raw.first_samp'] == raw.first_samp
    assert labeled_events.info['raw.last_samp'] == raw.last_samp


@requires_mne_sample_data
def test_events_input(samples_experiment):
    """Test reading events from events.tsv sidecar file"""
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    # Add a numeric-looking column with n/a values to the events.tsv sidecar
    path = Path(root) / 'sub-R0000' / 'meg' / 'sub-R0000_task-sample_events.tsv'
    lines = path.read_text().splitlines()
    lines[0] += '\tcondition'
    for i in range(1, len(lines)):
        lines[i] += '\t' + ('n/a' if i % 3 == 0 else str(i % 2 + 1))
    path.write_text('\n'.join(lines) + '\n')

    # By default, a column with only numbers and n/a is read as Var
    e = SampleExperiment(root)
    ds = e.load_events(subject='R0000')
    assert isinstance(ds['condition'], Var)

    class FactorExperiment(SampleExperiment):
        event_factors = 'condition'

    # event_factors also needs to invalidate the cached labeled-events
    e = FactorExperiment(root)
    ds = e.load_events(subject='R0000')
    assert isinstance(ds['condition'], Factor)
    assert set(ds['condition'].cells) == {'n/a', '1', '2'}

    # Column names are validated
    class ReservedExperiment(SampleExperiment):
        event_factors = ('condition', 'sample')

    with pytest.raises(ConfigurationError, match="reserved"):
        ReservedExperiment(root)

    # A 'value' column with non-numeric entries is read as Factor; LabelVar keys match
    # its labels whether they are written as int or as str (#254)
    lines = path.read_text().splitlines()
    i_value = lines[0].split('\t').index('value')
    for i in range(5, len(lines), 5):
        fields = lines[i].split('\t')
        fields[i_value] = 'unknown'
        lines[i] = '\t'.join(fields)
    path.write_text('\n'.join(lines) + '\n')

    class StringValueExperiment(SampleExperiment):
        variables = {
            **SampleExperiment.variables,
            'side_str': LabelVar('value', {('1', '3'): 'left', ('2', '4'): 'right'}),
        }

    e = StringValueExperiment(root)
    ds = e.load_events(subject='R0000')
    assert isinstance(ds['value'], Factor)
    assert 'unknown' in ds['value'].cells
    assert set(ds['side'].cells) == {'left', 'right', ''}
    assert list(ds['side_str']) == list(ds['side'])
    assert set(ds['side'][ds['value'] == 'unknown'].cells) == {''}


@requires_mne_sample_data
def test_raw_cache_identity_ignores_view_options(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    e = SampleExperiment(root)
    e.set(subject='R0000')
    node_name = raw_node_name('1-40')

    handle_default = e._resolve_derivative(node_name, options={'noise': False, 'preload': False})
    handle_view = e._resolve_derivative(node_name, options={'noise': False, 'preload': True})
    handle_noise = e._resolve_derivative(node_name, options={'noise': True, 'preload': False})

    # View options (preload) must not affect cache identity; artifact options (noise) must.
    assert handle_default.key() == handle_view.key()
    assert handle_default.key() != handle_noise.key()


@requires_mne_sample_data
def test_raw_info_view_matches_source_and_processed_raws(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    e = SampleExperiment(root)
    e.set(subject='R0000')
    e.make_bad_channels('MEG 0111', redo=True)

    source_info = e._resolve_derivative(raw_node_name('raw'), options={'noise': False, 'preload': False}).load(view='info')
    source_raw = e.load_raw(raw='raw')
    assert source_info['sfreq'] == source_raw.info['sfreq']
    assert source_info['bads'] == source_raw.info['bads'] == ['MEG 0111']

    processed_info = e._resolve_derivative(raw_node_name('1-40'), options={'noise': False, 'preload': False}).load(view='info')
    processed_raw = e.load_raw(raw='1-40')
    assert processed_info['bads'] == processed_raw.info['bads'] == ['MEG 0111']
    assert processed_info['highpass'] == pytest.approx(processed_raw.info['highpass'])
    assert processed_info['lowpass'] == pytest.approx(processed_raw.info['lowpass'])


@requires_mne_sample_data
def test_raw_filter_elliptic_info_view_matches_artifact(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    class Experiment(SampleExperiment):
        raw = {
            **SampleExperiment.raw,
            'ellip': RawFilterElliptic('raw', None, None, 40, 45, 1, 20),
        }

    e = Experiment(root)
    e.set(subject='R0000')

    info = e._resolve_derivative(raw_node_name('ellip'), options={'noise': False, 'preload': False}).load(view='info')
    raw = e.load_raw(raw='ellip')

    assert info['sfreq'] == raw.info['sfreq']
    assert info['highpass'] == pytest.approx(raw.info['highpass'])
    assert info['lowpass'] == pytest.approx(raw.info['lowpass'])


@requires_mne_sample_data
def test_selected_events_vardef_is_local(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1)

    e = SampleExperiment(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='')
    options = {
        'reject': True,
    }
    compact = Variables({'grouped': LabelVar('value', {(1, 2): 'target'}, task='sample')})
    changed = Variables({'grouped': LabelVar('value', {1: 'target', 2: 'nontarget'}, task='sample')})

    handle = e._resolve_derivative('epoch-events', options=options)
    _ = handle.load()

    assert 'vardef' not in handle.current_fingerprint()
    with pytest.raises(TypeError, match="undeclared option"):
        e._resolve_derivative('epoch-events', options={**options, 'vardef': compact})

    ds_compact = e.load_selected_events(vardef=compact)
    ds_changed = e.load_selected_events(vardef=changed)
    assert set(ds_compact['grouped'].cells) == {'', 'target'}
    assert 'nontarget' in ds_changed['grouped'].cells


@requires_mne_sample_data
def test_sample_neuromag(samples_experiment):
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(n_subjects=1, pick='')

    class Experiment(SampleExperiment):
        defaults = {'raw': '1-40', 'epoch_rejection': 'manual'}

    e = Experiment(root)
    e.set(raw='1-40', epoch='target', epoch_rejection='')

    # Check original events
    ds = e.load_events()
    assert ds.n_cases == 80
    ds = e.load_selected_events()
    assert ds.n_cases == 73

    # Check auto-rejection
    e.set(epoch_rejection='manual')
    e.make_epoch_rejection(auto={'mag': 2e-12, 'grad': 5e-11, 'eeg': 1.5e-4})
    ds = e.load_selected_events(reject='keep')
    assert ds['accept'].sum() == 69


@requires_mne_sample_data
def test_epoch_run(samples_experiment):
    """Test run aggregation for PrimaryEpoch and ContinuousEpoch, including
    that ignore_runs excludes an ignored run from that aggregation."""
    set_log_level('warning', 'mne')

    root = samples_experiment(n_subjects=2, n_segments=2, n_runs=2)

    class MultiRunExperiment(Pipeline):
        stim_channel = 'STI 014'
        merge_triggers = -1
        variables = {
            'event': LabelVar('value', {(1, 2, 3, 4): 'target', 5: 'smiley', 32: 'button'}),
        }
        # combine-all epoch: run=None → load events from all runs
        # explicit-run epochs: run='1'/'2' → load events only from that run
        epochs = {
            'target': PrimaryEpoch('sample', "event == 'target'", tmax=0.3, decim=5),
            'target-copy': SecondaryEpoch('target'),
            'target-r1': PrimaryEpoch('sample', "event == 'target'", tmax=0.3, decim=5, run='1'),
            'target-r2': PrimaryEpoch('sample', "event == 'target'", tmax=0.3, decim=5, run='2'),
            'cont': ContinuousEpoch('sample', "event == 'target'", pad_start=0.1, pad_end=0.1, split=0.5),
            'cont-r1': ContinuousEpoch('sample', "event == 'target'", pad_start=0.1, pad_end=0.1, split=0.5, run='1'),
            'cont-r2': ContinuousEpoch('sample', "event == 'target'", pad_start=0.1, pad_end=0.1, split=0.5, run='2'),
        }

    e = MultiRunExperiment(root)

    # With explicit-run epoch, run state should be forced to the epoch's run
    e.set(epoch='target-r1')
    assert e.get('run') == '1', "explicit-run epoch should set run='1' in state"

    # Combine-all: events from both runs combined; explicit-run loads only that run
    e.set(epoch='target', epoch_rejection='')
    ds_all = e.load_selected_events()
    assert ds_all.n_cases > 0

    e.set(epoch='target-r1', epoch_rejection='')
    ds_r1 = e.load_selected_events()
    assert ds_r1.n_cases > 0

    e.set(epoch='target-r2', epoch_rejection='')
    ds_r2 = e.load_selected_events()
    assert ds_r2.n_cases > 0

    # Combined events = run-1 + run-2
    assert ds_all.n_cases == ds_r1.n_cases + ds_r2.n_cases, f"combine-all ({ds_all.n_cases}) != run-1 ({ds_r1.n_cases}) + run-2 ({ds_r2.n_cases})"

    # Epochs can be loaded from combine-all epoch
    e.set(epoch='target')
    ds_epochs = e.load_epochs()
    assert 'mag' in ds_epochs
    assert ds_epochs.n_cases == ds_all.n_cases

    # A secondary epoch based on a combine-all primary should load epochs from
    # every run, not just the current run.
    e.set(epoch='target-copy', epoch_rejection='')
    ds_secondary = e.load_selected_events()
    assert ds_secondary.n_cases == ds_all.n_cases
    ds_secondary_epochs = e.load_epochs()
    assert ds_secondary_epochs.n_cases == ds_secondary.n_cases

    # Continuous epochs are prepared independently in each recording, then
    # combined as segments carrying their run identity.
    e.set(epoch='cont-r1', epoch_rejection='')
    assert e.get('run') == '1'
    cont_r1 = e.load_selected_events()
    e.set(epoch='cont-r2')
    assert e.get('run') == '2'
    cont_r2 = e.load_selected_events()
    e.set(epoch='cont')
    cont_all = e.load_selected_events()
    assert cont_all.n_cases == cont_r1.n_cases + cont_r2.n_cases
    assert cont_all['run'].cells == ('1', '2')
    for entity in BIDS_ENTITY_KEYS:
        if entity in cont_all and len(set(cont_all[entity])) > 1:
            assert entity not in cont_all.info
        else:
            assert entity in cont_all.info
    for run in cont_all['run'].cells:
        run_ds = cont_all.sub(cont_all['run'] == run)
        assert run_ds[0, 'epoch_time'] == pytest.approx(0.0)
        assert run_ds[0, 'events'][0, 'epoch_time'] == pytest.approx(0.0)

    cont_epochs = e.load_epochs()
    assert isinstance(cont_epochs['mag'], Datalist)
    assert cont_epochs.n_cases == cont_all.n_cases
    assert all(events[0, 'epoch_time'] == pytest.approx(y.time.tmin + 0.1, abs=0.002) for events, y in cont_epochs.zip('events', 'mag'))

    # ignore_runs excludes the ignored run from the combine-all aggregation; with a
    # single run left, run is unambiguous and stays in ds.info instead of a column
    class IgnoreRunExperiment(MultiRunExperiment):
        ignore_entities = {'ignore_runs': ('2',)}
        # epochs pinned to the ignored run are rejected at initialization
        epochs = {name: epoch for name, epoch in MultiRunExperiment.epochs.items() if not name.endswith('-r2')}

    e_ignore = IgnoreRunExperiment(root)
    e_ignore.set(epoch='target')
    primary_ignoring_2 = e_ignore.load_epochs()
    assert 'run' not in primary_ignoring_2
    assert primary_ignoring_2.info['run'] == '1'
    assert primary_ignoring_2.n_cases == ds_r1.n_cases

    e_ignore.set(epoch='cont')
    cont_ignoring_2 = e_ignore.load_epochs()
    assert 'run' not in cont_ignoring_2
    assert cont_ignoring_2.info['run'] == '1'
    assert cont_ignoring_2.n_cases == cont_r1.n_cases


@requires_mne_sample_data
def test_sample_eeg(samples_experiment):
    set_log_level('warning', 'mne')

    root = samples_experiment(2, 1, 1, pick='eeg')

    class Experiment(Pipeline):

        raw = {
            'av-ref': RawReReference('raw'),
        }

    e = Experiment(root)

    # average reference
    raw = e.load_raw(raw='av-ref')
    assert raw.info['custom_ref_applied'] == True


@requires_mne_sample_data
def test_load_trf(samples_trf_experiment):
    "load_trf, caching, and the separable TRFJob"
    import pickle
    from eelbrain import BoostingResult

    e = samples_trf_experiment()

    # compute
    res = e.load_trf('imp', 0, 0.1)
    assert isinstance(res, BoostingResult)

    # cache hit
    options = e._trf_options('imp', 0., 0.1, 'boosting', None, None, False, {})
    assert e._resolve_derivative('trf', options=options).is_valid()

    # path
    path = Path(e.load_trf('imp', 0, 0.1, path_only=True))
    assert path.exists()

    # impulses are discrete: filtered with filter_x=True, not with filter_x='continuous'
    x = e.load_trf_job('imp', 0, 0.1).xs[0]
    assert_array_equal(e.load_trf_job('imp', 0, 0.1, filter_x='continuous').xs[0].x, x.x)
    x_filtered = e.load_trf_job('imp', 0, 0.1, filter_x=True, raw='1-40').xs[0]
    assert_array_equal(x_filtered.x, filter_data(x, 1, 40, pad='constant').x)

    # data-carrying, picklable job reproduces the result
    job = e.load_trf_job('imp', 0, 0.1)
    job = pickle.loads(pickle.dumps(job))
    res2 = job()
    assert isinstance(res2, BoostingResult)

    # external execution re-incorporated into the cache
    spec = e._trf_job_spec('imp', 0, 0.1)
    assert Path(spec.path) == path
    assert spec.is_done
    path.unlink()
    spec.ctx.manifest_path.unlink(missing_ok=True)
    assert not spec.is_done
    job = pickle.loads(pickle.dumps(spec.make_job()))  # "off-host"
    spec.save_result(job, job())
    assert spec.is_done
    assert path.exists()

    # a single TRF is fit for one model; a comparison belongs to load_model_test
    with pytest.raises(TypeError, match='not a comparison'):
        e.load_trf('imp > 0', 0, 0.1)
    with pytest.raises(TypeError, match='not a comparison'):
        e.load_trfs('R0000', 'imp > 0', 0, 0.1)


@requires_mne_sample_data
def test_load_trf_event_predictor(samples_trf_experiment):
    "A cached TRF depends on the impulses an EventPredictor generates, not on its definition or on unrelated event variables"
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment, SampleTRF

    e = samples_trf_experiment()
    state = {key: e.get(key) for key in ('subject', 'epoch', 'epoch_rejection', 'raw', 'inv')}

    def experiment(predictor: EventPredictor, **variables_):
        class Experiment(SampleTRF):
            predictors = {**SampleTRF.predictors, 'imp': predictor}
            variables = {**SampleExperiment.variables, **variables_}

        e_new = Experiment(e.root)
        e_new.set(**state)
        return e_new

    def is_valid(predictor: EventPredictor, **variables_):
        e_new = experiment(predictor, **variables_)
        options = e_new._trf_options('imp', 0., 0.1, 'boosting', None, None, False, {})
        return e_new._resolve_derivative('trf', options=options).is_valid()

    e.load_trf('imp', 0, 0.1)
    assert is_valid(EventPredictor())
    assert 'events' in e._resolve_derivative('trf', options=e._trf_options('imp', 0., 0.1, 'boosting', None, None, False, {}))._manifest().dependencies
    # different impulses
    assert not is_valid(EventPredictor(latency=0.05))
    assert not is_valid(EventPredictor(value="modality == 'auditory'"))
    assert not is_valid(EventPredictor(value=2.))
    # a different definition generating the same impulses
    assert is_valid(EventPredictor(value="modality != ''", latency="value * 0"))
    assert is_valid(EventPredictor(), unrelated=EvalVar("side == 'left'"))
    # filter_pad only matters with filter_x
    assert is_valid(EventPredictor(filter_pad='edge'))

    # an event variable that the predictor uses
    predictor = EventPredictor(value='amplitude')
    experiment(predictor, amplitude=EvalVar("modality == 'auditory'")).load_trf('imp', 0, 0.1)
    assert is_valid(predictor, amplitude=EvalVar("modality == 'auditory'"))
    assert is_valid(predictor, amplitude=LabelVar('modality', {'auditory': 1, 'visual': 0}))  # same values
    assert not is_valid(predictor, amplitude=EvalVar("side == 'left'"))


@requires_mne_sample_data
@hide_plots
def test_show_partitions(samples_trf_experiment):
    "show_partitions derives the cases that enter the fit from the events"
    e = samples_trf_experiment()
    y = e.load_trf_job('imp', 0, 0.1).y
    # partitions of an estimator
    p = e.show_partitions('boosting')
    splits = p.splits
    assert (splits.split, splits.n_partitions, splits.n_test) == ('time', 5, 1)
    assert len(splits.segments) == len(y)
    assert (splits.segments[0, 1] - splits.segments[0, 0]) * splits.tstep == pytest.approx(y.time.tstep * y.time.nsamples, abs=splits.tstep)
    p.close()
    # cross-validation parameters, with the defaults of the Boosting estimator
    p = e.show_partitions(partitions=4)
    splits = p.splits
    assert (splits.split, splits.n_partitions, splits.n_test) == ('time', 4, 1)
    assert len(splits.segments) == len(y)
    p.close()
    p = e.show_partitions(partitions=3, split='within-case', test=0)
    splits = p.splits
    assert (splits.split, splits.n_partitions, splits.n_test) == ('within-case', 3, 0)
    p.close()
    with pytest.raises(TypeError, match="estimator='boosting' with partitions, test"):
        e.show_partitions('boosting', partitions=3, test=0)
    # variable-length cases
    y = e.load_trf_job('imp', 0, 0.1, epoch='cont').y
    p = e.show_partitions('boosting', epoch='cont', w=6, h=3, legend=False)
    assert tuple(p.figure.get_size_inches()) == (6, 3)
    splits = p.splits
    durations = (splits.segments[:, 1] - splits.segments[:, 0]) * splits.tstep
    assert durations == pytest.approx([yi.time.tstep * yi.time.nsamples for yi in y], abs=splits.tstep)
    p.close()
    # walk-forward: windows at the end of every case
    p = e.show_partitions(partitions=4, split='within-case', scheme='walk-forward', test=0)
    splits = p.splits
    assert (splits.split, splits.scheme, len(splits.splits)) == ('within-case', 'walk-forward', 3)
    assert len(splits.split_segments) == 4 * len(y)
    p.close()


@requires_mne_sample_data
def test_trf_ncrf_dependencies(samples_trf_experiment):
    "NCRF reads sensor-space epochs, whose output depends on the EEG 'reference' state; like source localization, it pins reference=''"
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    class Experiment(SampleTRF):
        estimators = {**SampleTRF.estimators, 'ncrf': NCRF()}

    e = Experiment(samples_trf_experiment().root)
    e.set(subject='R0000', epoch='target', epoch_rejection='', raw='1-40', inv='')
    options = e._trf_options('env', 0., 0.1, 'ncrf', None, None, False)
    ctx = e._resolve_derivative('trf', options=options)
    # every edge satisfies key coverage (used to raise RuntimeError for the 'epochs' edge)
    deps = {dep.label or dep.name: dep for dep, _ in ctx._dependency_handles()}
    assert {'fwd', 'cov'} <= set(deps)
    assert deps['response'].name == 'epochs'
    assert deps['response'].state == {'reference': ''}
    assert 'annot' in deps  # the parc state masks the source space
    assert 'reference' not in ctx.node._get_key_fields(ctx)
    assert 'parc' in ctx.node._get_key_fields(ctx)
    # NCRF does not use the inv state, so the request is the same, and the pipeline state is unchanged
    assert 'inv' not in ctx.node._get_key_fields(ctx)
    e.set(inv='free-6-MNE')
    assert e._trf_options('env', 0., 0.1, 'ncrf', None, None, False) == options
    assert e._resolve_derivative('trf', options=options).key() == ctx.key()
    group_ctx = e._derivatives.resolve('trf-group-dataset', state={**e.state, 'group': 'all'}, options=options)
    assert 'inv' not in group_ctx.node._get_key_fields(group_ctx)
    assert e.get('inv') == 'free-6-MNE-0'
    e.set(inv='')
    # boosting on sensor data is keyed on the reference
    boosting_ctx = e._resolve_derivative('trf', options=e._trf_options('env', 0., 0.1, 'boosting', None, None, False))
    assert 'reference' in boosting_ctx.node._get_key_fields(boosting_ctx)
    # explicit sensor data selects sensor space regardless of the inv state
    mag_ctx = e._resolve_derivative('trf', options=e._trf_options('env', 0., 0.1, 'boosting', 'mag', None, False))
    e.set(inv='free-6-MNE')
    assert e._resolve_derivative('trf', options=e._trf_options('env', 0., 0.1, 'boosting', 'mag', None, False)).key() == mag_ctx.key()
    assert e._trf_options('env', 0., 0.1, 'boosting', None, None, False)['data'] == 'source'
    e.set(inv='')
    # source data without an inverse solution can not be computed
    with pytest.raises(ValueError, match='require an inverse solution'):
        e.load_trf('env', 0., 0.1, data='source')
    # the dataset nodes key the estimator's extra input fields (dependency_tree validates every edge)
    e._derivatives.resolve('trf-group-dataset', state={**e.state, 'group': 'all'}, options=options).dependency_tree()
    # NCRF results are in source space: morphed to the common brain, and smoothing is available
    group_ctx = e._derivatives.resolve('trf-group-dataset', state={**e.state, 'group': 'all'}, options={**options, 'smooth': 0.005})
    assert 'common_brain' in group_ctx.node._get_key_fields(group_ctx)
    assert 'reference' not in group_ctx.node._get_key_fields(group_ctx)
    # the group keys on the mri mapping, not on the current subject's mrisubject (NCRF's extra input field, pinned per edge)
    assert 'mri' in group_ctx.node._get_key_fields(group_ctx)
    assert 'mrisubject' not in group_ctx.node._get_key_fields(group_ctx)
    assert 'mrisubject' in ctx.node._get_key_fields(ctx)
    options = e._trf_options('env > 0', 0., 0.1, 'ncrf', None, None, False, comparison=True)
    e._derivatives.resolve('trf-model-test', state={**e.state, 'group': 'all'}, options={**options, 'metric': 'explained_variance'}).dependency_tree()


@requires_mne_sample_data
@pytest.mark.slow
def test_trf_ncrf_job(samples_experiment):
    "NCRF job: sensor data with the forward operator as fixed-orientation (sensor, source) NDVar"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    class Experiment(SampleTRF):
        estimators = {**SampleTRF.estimators, 'ncrf': NCRF(n_iter=2, n_iterc=2, n_iterf=5, solver_args={'store': ('objective',)})}

    root = samples_experiment(n_subjects=1, mris=True)
    e = Experiment(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', src='ico-2', parc='ac', inv='')
    job = e.load_trf_job('imp', 0, 0.1, estimator='ncrf')
    assert job.fwd.has_dim('sensor')
    assert job.fwd.has_dim('source')
    assert job.fwd.source.subject == e.get('mrisubject')
    assert job.fwd.source.parc.name == 'ac'
    assert not job.fwd.source.parc.startswith('unknown').any()
    assert set(job.y.sensor.names) >= set(job.fwd.sensor.names)
    # the fit selects mu through cross-validation with the estimator's partitions
    pytest.importorskip('ncrf')
    fit = job()
    assert fit.cv_info() is not None
    assert fit.solver.mu > 0
    assert fit.solver.store == ('objective',)  # from solver_args


@requires_mne_sample_data
def test_load_trf_term_lags(samples_trf_experiment):
    "Per-term lag windows through model-string slice syntax"
    from eelbrain import BoostingResult
    from eelbrain._experiment.trf.model import TRFModelError

    e = samples_trf_experiment()

    # per-term override alongside the model-wide window (terms are fit in sorted order)
    res = e.load_trf('imp + env[0.02:0.08]', 0, 0.1)
    assert isinstance(res, BoostingResult)
    assert res.tstart == (0.02, 0)
    assert res.tstop == (0.08, 0.1)
    assert [h.name for h in res.h] == ['env', 'imp']  # a unique predictor is named without its lag window

    # the same predictor with two lag windows shares one predictor-file dependency
    res = e.load_trf('env[:0.05] + env[0.05:]', 0, 0.1)
    assert res.tstart == (0.05, 0)
    assert res.tstop == (0.1, 0.05)
    assert [h.name for h in res.h] == ['env[0.05:0.1]', 'env[0:0.05]']  # lag windows disambiguate a split predictor
    options = e._trf_options('env[:0.05] + env[0.05:]', 0., 0.1, 'boosting', None, None, False, {})
    ctx = e._resolve_derivative('trf', options=options)
    assert ctx.is_valid()
    dependencies = ctx._manifest().dependencies
    assert 'auditory~env' in dependencies
    assert not any('[' in key for key in dependencies)

    # a window shared by all terms is normalized to the model-wide bounds (scalar lags)
    res = e.load_trf('env[0.02:0.08]', 0, 0.1)
    assert res.tstart == 0.02
    assert res.tstop == 0.08
    ctx = e._resolve_derivative('trf', options=e._trf_options('env[0.02:0.08]', 0., 0.1, 'boosting', None, None, False, {}))
    assert ctx.options['x'].name == 'env'
    assert ctx.options['tstart'] == 0.02
    assert ctx.options['tstop'] == 0.08
    # ...so equivalent spellings share one cached artifact
    assert e.load_trf('env[0.02:0.08]', 0, 0.5, path_only=True) == e.load_trf('env[0.02:0.08]', 0, 0.1, path_only=True)
    assert e.load_trf('env', 0.02, 0.08, path_only=True) == e.load_trf('env[0.02:0.08]', 0, 0.1, path_only=True)
    assert e.load_trf('imp[0:0.1] + env[0:0.1]', 0, 0.5, path_only=True) == e.load_trf('imp + env', 0, 0.1, path_only=True)
    # distinct windows: every term explicit, model-wide bounds normalized out of the cache key
    ctx = e._resolve_derivative('trf', options=e._trf_options('imp[0:] + env[0.02:]', 0., 0.1, 'boosting', None, None, False, {}))
    assert ctx.options['x'].name == 'env[0.02:0.1] + imp[0:0.1]'
    assert ctx.options['tstart'] is None
    assert ctx.options['tstop'] is None
    assert e.load_trf('imp[0:0.1] + env[0.02:0.1]', 0, 0.5, path_only=True) == e.load_trf('imp[0:] + env[0.02:]', 0, 0.1, path_only=True)
    with pytest.raises(TRFModelError):  # resolved window of env is empty
        e.load_trf('imp + env[0.2:]', 0, 0.1)

    # comparison omitting a lag window resolves to the complement
    comparison = e._eval_trf_x('imp + env @ env[:0.05]')
    assert comparison.x1.name == 'imp + env'
    assert comparison.x0.name == 'imp + env[0.05:]'
    with pytest.raises(TRFModelError):  # omitted window beyond the model-wide window
        e.load_model_test('imp + env @ env[0.2:]', 0, 0.1)


@requires_mne_sample_data
def test_predictor_subset_fingerprint(samples_trf_experiment):
    "Editing an unused predictor-file column does not invalidate a cached TRF; editing a used one does"
    import os
    from eelbrain import BoostingResult, Dataset, Var, save

    e = samples_trf_experiment()
    samplingrate = 1 / e.load_epochs(reject=False)['mag'].time.tstep

    pdir = e.root / 'derivatives' / 'predictors'
    ref_dir = e.root / 'derivatives' / 'eelbrain' / 'cache' / 'predictor'
    mtime = [1_700_000_000]

    def write(stim, value, unused):
        # a NUTS Dataset predictor with a bool mask and an extra column ('unused') the term ignores
        ds = Dataset({'time': Var([0., .1, .2, .3, .4]), 'value': Var(value), 'mask': Var(np.array([True, True, True, True, False])), 'unused': Var(unused)})
        path = pdir / f'{stim}~word.pickle'
        save.pickle(ds, path)
        mtime[0] += 1  # ensure the quick (mtime) fingerprint changes between writes
        os.utime(path, (mtime[0], mtime[0]))

    def read_reference(stim):
        return json.loads((ref_dir / f'{stim}~word-value-mask.json').read_text())

    ones = [1., 1., 1., 1., 1.]
    for stim in ('auditory', 'visual'):
        write(stim, ones, [0., 0., 0., 0., 0.])

    # bare key = intercept: unit impulse at each time stamp
    x = e.load_predictor('auditory~word', 0.1)
    assert x.sum() == 5.

    res = e.load_trf('word-value-mask', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(res, BoostingResult)
    options = e._trf_options('word-value-mask', 0., 0.1, 'boosting', None, samplingrate, False, {})
    ctx = e._resolve_derivative('trf', options=options)
    assert ctx.is_valid()

    # dependent manifests store only the small version identity, never the data
    for code in ('auditory~word-value-mask', 'visual~word-value-mask'):
        fingerprint = ctx._manifest().dependencies[code]['fingerprint']
        assert 'data' not in fingerprint
        assert set(fingerprint['version']) == {'uid', 'serial'}
    version_0 = read_reference('auditory')['version']
    assert version_0['serial'] == 0

    # editing only the unused column (new mtime, same relevant data) keeps the TRF valid
    write('auditory', ones, [9., 9., 9., 9., 9.])
    assert e._resolve_derivative('trf', options=options).is_valid()
    reference = read_reference('auditory')
    assert reference['version'] == version_0  # same data → same version
    assert reference['source']['mtime'] == mtime[0]  # refreshed for the fast path

    # editing a used column (value) invalidates the TRF and bumps the serial
    write('auditory', [2., 2., 2., 2., 2.], [9., 9., 9., 9., 9.])
    assert not e._resolve_derivative('trf', options=options).is_valid()
    assert read_reference('auditory')['version'] == {'uid': version_0['uid'], 'serial': 1}

    # a deleted reference is recreated with a new uid → dependents rebuild, never stale-accept
    e.load_trf('word-value-mask', 0, 0.1, samplingrate=samplingrate)
    assert e._resolve_derivative('trf', options=options).is_valid()
    reference = read_reference('auditory')
    (ref_dir / reference['data_file']).unlink()
    (ref_dir / 'auditory~word-value-mask.json').unlink()
    write('auditory', [2., 2., 2., 2., 2.], [9., 9., 9., 9., 9.])  # touch to force a quick-fingerprint mismatch
    assert not e._resolve_derivative('trf', options=options).is_valid()
    version_new = read_reference('auditory')['version']
    assert version_new['serial'] == 0
    assert version_new['uid'] != version_0['uid']


@requires_mne_sample_data
def test_load_trf_source(samples_experiment):
    "load_trf in source space"
    from eelbrain import BoostingResult
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment(n_subjects=1, mris=True)
    e = SampleTRF(root)
    e.set(subject='R0000', epoch='target', epoch_rejection='', raw='1-40', src='ico-2', parc='ac')
    res = e.load_trf('imp', 0, 0.1)
    assert isinstance(res, BoostingResult)
    assert e._resolve_derivative('trf', options=e._trf_options('imp', 0., 0.1, 'boosting', None, None, False, {})).is_valid()


@requires_mne_sample_data
def test_load_trf_filepredictor(samples_trf_experiment):
    "load_trf with a UTSPredictor: per-stimulus predictor dependency edges"
    from eelbrain import BoostingResult, NDVar, save

    # the fixture provides a predictor file per stimulus (one for each 'modality' cell)
    e = samples_trf_experiment()
    tstep = e.load_epochs(reject=False)['mag'].time.tstep
    samplingrate = 1 / tstep
    pdir = e.root / 'derivatives' / 'predictors'
    predictor_ndvars = {stim: load.unpickle(pdir / f'{stim}~env.pickle') for stim in ('auditory', 'visual')}

    # load_predictor shapes one stimulus' file into an NDVar at the requested tstep
    x = e.load_predictor('auditory~env', tstep)
    assert isinstance(x, NDVar)
    assert x.time.tstep == tstep
    assert x.name == 'auditory~env'
    # the predictor is cropped after filtering, as for a TRF
    x_filtered = e.load_predictor('auditory~env', tstep, filter_x=True)
    assert not np.array_equal(x_filtered.x, x.x)
    assert_array_equal(e.load_predictor('auditory~env', tstep, 30, filter_x=True).x, x_filtered.x[:30])

    # compute
    res = e.load_trf('env', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(res, BoostingResult)

    # the per-stimulus predictor file edges are recorded in the manifest
    options = e._trf_options('env', 0., 0.1, 'boosting', None, samplingrate, False, {})
    ctx = e._resolve_derivative('trf', options=options)
    assert ctx.is_valid()
    assert {'auditory~env', 'visual~env'} <= set(ctx._manifest().dependencies)

    # the manifest stores only the small version identity, never the data
    for code in ('auditory~env', 'visual~env'):
        fingerprint = ctx._manifest().dependencies[code]['fingerprint']
        assert 'data' not in fingerprint
        assert set(fingerprint['version']) == {'uid', 'serial'}

    # re-saving identical data (new mtime) keeps the TRF valid: the deep
    # comparison against the reference copy absorbs the file-stat drift
    import os
    save.pickle(predictor_ndvars['auditory'], pdir / 'auditory~env.pickle')
    os.utime(pdir / 'auditory~env.pickle', (1_700_000_000, 1_700_000_000))
    assert e._resolve_derivative('trf', options=options).is_valid()

    # editing a predictor file invalidates the cached TRF
    edited = predictor_ndvars['auditory'] + 1
    edited.name = 'env'
    save.pickle(edited, pdir / 'auditory~env.pickle')
    assert not e._resolve_derivative('trf', options=options).is_valid()


def _subject_predictor_path(root, subject, desc, task='sample', run='', per_event=False):
    entities = f'sub-{subject}'
    if not per_event:
        entities += f'_task-{task}'
        if run:
            entities += f'_run-{run}'
    path = Path(root) / 'derivatives' / 'subject-predictors' / f'sub-{subject}' / f'{entities}_desc-{desc}.pickle'
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@requires_mne_sample_data
def test_load_trf_subject_predictor(samples_experiment):
    "load_trf with a SubjectUTSPredictor (sequence mode): one recording-long file per recording"
    from eelbrain import BoostingResult, NDVar, UTS, save
    from eelbrain._experiment.trf.model import TRFModelError
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment()
    e = SampleTRF(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', inv='')

    subjects = ('R0000', 'R0001')
    rng = np.random.RandomState(0)
    e.set(subject='R0000')
    ds = e.load_epochs(reject=False)
    tstep = ds['mag'].time.tstep
    samplingrate = 1 / tstep
    # the file must span the whole recording, since each trial is cut out at its
    # own recording time (sequence mode); size it from the trial sample range
    sfreq = ds.info['raw.samplingrate']
    span = (ds['sample'].max() - ds['sample'].min()) / sfreq + 2.
    n_samples = int(span / tstep)
    uts = UTS(-0.5, tstep, n_samples)

    # a different recording-long predictor per subject (no session/acquisition
    # in this dataset, so no ses-/acq- entities in the path)
    predictor_ndvars = {s: NDVar(rng.normal(size=n_samples), uts, name='envseq') for s in subjects}
    for subject, ndvar in predictor_ndvars.items():
        save.pickle(ndvar, _subject_predictor_path(root, subject, 'envseq'))

    # load_predictor returns each subject's own file (it bypasses the assembly path)
    for subject in subjects:
        x = e.load_predictor('envseq', tstep, subject=subject)
        assert isinstance(x, NDVar)
        assert x.name == 'envseq'
        assert_array_equal(x.x, predictor_ndvars[subject].x)

    # a term with a stimulus is rejected in sequence mode
    with pytest.raises(TRFModelError):
        e.load_predictor('auditory~envseq', tstep, subject='R0000')

    # filter_x='continuous' filters based on the predictor configuration (the predictor file carries no sampling metadata)
    x_unfiltered = e.load_trf_job('envseq', 0, 0.1, samplingrate=samplingrate, subject='R0000').xs[0]
    job = e.load_trf_job('envseq', 0, 0.1, samplingrate=samplingrate, filter_x='continuous', subject='R0000')
    assert not np.array_equal(job.xs[0].x, x_unfiltered.x)

    # compute per subject; the (stimulus-free) predictor edge is in the manifest
    options = e._trf_options('envseq', 0., 0.1, 'boosting', None, samplingrate, False, {})
    for subject in subjects:
        e.set(subject=subject)
        res = e.load_trf('envseq', 0, 0.1, samplingrate=samplingrate)
        assert isinstance(res, BoostingResult)
        ctx = e._resolve_derivative('trf', options=options)
        assert ctx.is_valid()
        assert 'envseq@task-sample' in set(ctx._manifest().dependencies)

    # editing R0000's file invalidates only R0000's TRF; R0001 stays valid
    save.pickle(NDVar(rng.normal(size=n_samples), uts, name='envseq'), _subject_predictor_path(root, 'R0000', 'envseq'))
    e.set(subject='R0000')
    assert not e._resolve_derivative('trf', options=options).is_valid()
    e.set(subject='R0001')
    assert e._resolve_derivative('trf', options=options).is_valid()


@requires_mne_sample_data
def test_load_trf_continuous_predictor(samples_experiment):
    "Continuous (ContinuousEpoch) predictors: per-event UTSPredictor and per-event SubjectUTSPredictor"
    from eelbrain import BoostingResult, NDVar, UTS, save
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment(n_subjects=1)
    e = SampleTRF(root)
    e.set(subject='R0000', epoch='cont', epoch_rejection='', raw='1-40', inv='')

    # ContinuousEpoch: one case per continuous segment, response is a Datalist
    ds = e.load_epochs(reject=False, decim=5, keep_mne=True)
    assert ds.info['nested_events'] == 'events'
    assert ds.n_cases > 1
    assert isinstance(ds['epochs'], Datalist)
    assert isinstance(ds['mag'], Datalist)
    assert ds[0, 'epoch_time'] == pytest.approx(0.0)
    assert ds[1, 'epoch_time'] > 0
    epoch_tmin = ds['epochs'][0].times[0]
    for epoch_time, events, epochs_i, y_i in ds.zip('epoch_time', 'events', 'epochs', 'mag'):
        assert events[0, 'epoch_time'] == pytest.approx(epoch_time)
        assert epochs_i.times[0] == pytest.approx(epoch_time + epoch_tmin)
        assert y_i.time.tmin == pytest.approx(epochs_i.times[0])
    tstep = ds['mag'][0].time.tstep
    samplingrate = 1 / tstep
    stimuli = ('auditory', 'visual')  # the 'modality' stim_var cells

    rng = np.random.RandomState(0)
    # keep the per-event predictor shorter than the epoch's pad_end (0.1 s), so
    # the last event's predictor fits inside its segment
    stim_uts = UTS(0, tstep, 10)

    # flat per-stimulus files for a UTSPredictor, placed at each event's time
    pdir = Path(root) / 'derivatives' / 'predictors'
    pdir.mkdir(parents=True, exist_ok=True)
    for stim in stimuli:
        save.pickle(NDVar(rng.normal(size=stim_uts.nsamples), stim_uts, name='env'), pdir / f'{stim}~env.pickle')

    res = e.load_trf('env', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(res, BoostingResult)
    job = e.load_trf_job('env', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(job.y, Datalist)
    assert isinstance(job.xs[0], Datalist)
    assert all(x_i.time == y_i.time for x_i, y_i in zip(job.xs[0], job.y))
    # one predictor-file edge per stimulus, enumerated from the nested events
    options = e._trf_options('env', 0., 0.1, 'boosting', None, samplingrate, False, {})
    deps = set(e._resolve_derivative('trf', options=options)._manifest().dependencies)
    assert {'auditory~env', 'visual~env'} <= deps

    # per-event SubjectUTSPredictor: one subject-specific file per stimulus
    for stim in stimuli:
        save.pickle(NDVar(rng.normal(size=stim_uts.nsamples), stim_uts, name='envp'), _subject_predictor_path(root, 'R0000', f'{stim}~envp', per_event=True))
    res = e.load_trf('envp', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(res, BoostingResult)
    job = e.load_trf_job('envp', 0, 0.1, samplingrate=samplingrate)
    assert all(x_i.time == y_i.time for x_i, y_i in zip(job.xs[0], job.y))
    options = e._trf_options('envp', 0., 0.1, 'boosting', None, samplingrate, False, {})
    deps = set(e._resolve_derivative('trf', options=options)._manifest().dependencies)
    assert {'auditory~envp', 'visual~envp'} <= deps

    # sequence-mode SubjectUTSPredictor on the same ContinuousEpoch: one
    # recording-long file, cut into per-segment chunks by recording time
    sfreq = ds.info['raw.samplingrate']
    span = (ds['sample'].max() - ds['sample'].min()) / sfreq + 6.
    n_samples = int(span / tstep)
    save.pickle(NDVar(rng.normal(size=n_samples), UTS(-0.5, tstep, n_samples), name='envseq'), _subject_predictor_path(root, 'R0000', 'envseq'))
    res = e.load_trf('envseq', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(res, BoostingResult)
    job = e.load_trf_job('envseq', 0, 0.1, samplingrate=samplingrate, filter_x='continuous')
    assert all(x_i.time == y_i.time for x_i, y_i in zip(job.xs[0], job.y))

    # EventPredictor: the cached TRF depends on the impulses generated from the nested events
    def imp_is_valid(predictor: EventPredictor):
        class Experiment(SampleTRF):
            predictors = {**SampleTRF.predictors, 'imp': predictor}

        e_new = Experiment(root)
        e_new.set(subject='R0000', epoch='cont', epoch_rejection='', raw='1-40', inv='')
        options = e_new._trf_options('imp', 0., 0.1, 'boosting', None, samplingrate, False, {})
        return e_new._resolve_derivative('trf', options=options).is_valid()

    e.load_trf('imp', 0, 0.1, samplingrate=samplingrate)
    assert imp_is_valid(EventPredictor())
    assert imp_is_valid(EventPredictor(sel="modality != ''"))  # all events
    assert not imp_is_valid(EventPredictor(latency=0.05))
    assert not imp_is_valid(EventPredictor(sel="modality == 'auditory'"))


@requires_mne_sample_data
def test_load_trf_continuous_predictor_multiple_runs(samples_experiment):
    "Pooled ContinuousEpoch TRFs load each run's SubjectUTSPredictor files"
    from eelbrain import BoostingResult, NDVar, UTS, save
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment(n_subjects=2, n_segments=2, n_runs=2)
    e = SampleTRF(root)
    e.set(subject='R0000', epoch='cont', epoch_rejection='', raw='1-40', inv='')

    ds = e.load_epochs(reject=False, decim=5)
    assert ds['run'].cells == ('1', '2')
    assert isinstance(ds['mag'], Datalist)
    tstep = ds['mag'][0].time.tstep
    samplingrate = 1 / tstep
    rng = np.random.RandomState(1)

    # Sequence predictors use a separate recording-long file for each run.
    tmax = max(y.time.tmax for y in ds['mag']) + 1
    sequence_uts = UTS(-0.5, tstep, int(np.ceil((tmax + 0.5) / tstep)))
    sequences = {}
    for run in ds['run'].cells:
        sequence = NDVar(rng.normal(size=sequence_uts.nsamples), sequence_uts, name='envseq')
        sequences[run] = sequence
        save.pickle(sequence, _subject_predictor_path(root, 'R0000', 'envseq', run=run))

    sequence_job = e.load_trf_job('envseq', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(sequence_job.y, Datalist)
    assert isinstance(sequence_job.xs[0], Datalist)
    for run, x_i, y_i in zip(ds['run'], sequence_job.xs[0], sequence_job.y):
        sequence = sequences[run]
        i_start = sequence.time._array_index(y_i.time.tmin)
        assert_array_equal(x_i.x, sequence.x[i_start:i_start + y_i.time.nsamples])
        assert x_i.time == y_i.time

    sequence_result = e.load_trf('envseq', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(sequence_result, BoostingResult)
    sequence_options = e._trf_options('envseq', 0., 0.1, 'boosting', None, samplingrate, False, {})
    sequence_ctx = e._resolve_derivative('trf', options=sequence_options)
    sequence_deps = set(sequence_ctx._manifest().dependencies)
    assert {'envseq@task-sample_run-1', 'envseq@task-sample_run-2'} <= sequence_deps

    # Per-event predictors are subject/stimulus-specific and shared across runs.
    stimuli = ('auditory', 'visual')
    stimulus_uts = UTS(0, tstep, 10)
    per_event = {}
    for stim in stimuli:
        predictor = NDVar(rng.normal(size=stimulus_uts.nsamples), stimulus_uts, name='envp')
        per_event[stim] = predictor
        save.pickle(predictor, _subject_predictor_path(root, 'R0000', f'{stim}~envp', per_event=True))

    per_event_job = e.load_trf_job('envp', 0, 0.1, samplingrate=samplingrate)
    for events, x_i, y_i in zip(ds['events'], per_event_job.xs[0], per_event_job.y):
        stim = events[0, 'modality']
        predictor = per_event[stim]
        i_start = x_i.time._array_index(events[0, 'epoch_time'])
        assert_array_equal(x_i.x[i_start:i_start + predictor.time.nsamples], predictor.x)
        assert x_i.time == y_i.time

    per_event_result = e.load_trf('envp', 0, 0.1, samplingrate=samplingrate)
    assert isinstance(per_event_result, BoostingResult)
    per_event_options = e._trf_options('envp', 0., 0.1, 'boosting', None, samplingrate, False, {})
    per_event_deps = set(e._resolve_derivative('trf', options=per_event_options)._manifest().dependencies)
    assert {'auditory~envp', 'visual~envp'} <= per_event_deps

    # Fixed-length pooled epochs likewise compute sequence offsets separately
    # within each run rather than from one global sample origin.
    e.set(epoch='target')
    target_ds = e.load_epochs(reject=False)
    target_job = e.load_trf_job('envseq', 0, 0.1, samplingrate=samplingrate)
    sample_0 = {run: target_ds[target_ds['run'] == run, 'sample'][0] for run in target_ds['run'].cells}
    sfreq = target_ds.info['raw.samplingrate']
    for i, (run, sample_i) in enumerate(target_ds.zip('run', 'sample')):
        sequence = sequences[run]
        offset = (sample_i - sample_0[run]) / sfreq
        offset = tstep * round(offset / tstep)
        i_start = sequence.time._array_index(offset + target_job.y.time.tmin)
        assert_array_equal(target_job.xs[0].x[i], sequence.x[i_start:i_start + target_job.y.time.nsamples])

    # Any constituent recording changing invalidates the pooled ContinuousEpoch fit.
    e.set(epoch='cont')
    save.pickle(NDVar(rng.normal(size=sequence_uts.nsamples), sequence_uts, name='envseq'), _subject_predictor_path(root, 'R0000', 'envseq', run='1'))
    assert not e._resolve_derivative('trf', options=sequence_options).is_valid()


@requires_mne_sample_data
def test_load_trfs(samples_experiment):
    "load_trfs: per-subject and group assembly in sensor space"
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment()
    e = SampleTRF(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', inv='')

    # single subject -> 1-case Dataset with metrics and kernel
    ds = e.load_trfs('R0000', 'imp', 0, 0.1)
    assert isinstance(ds, Dataset)
    assert ds.n_cases == 1
    assert ds[0, 'subject'] == 'R0000'
    assert ds[0, 'epoch'] == 'target'
    assert ds[0, 'task'] == 'sample'
    assert ds.info['xs'] == ['imp']
    for key in ('r', 'z', 'residual', 'ev', 'imp'):
        assert isinstance(ds[key], NDVar)
    assert 'det' not in ds

    # group -> one case per subject
    ds_all = e.load_trfs('all', 'imp', 0, 0.1)
    assert ds_all.n_cases == 3
    assert sorted(ds_all['subject'].cells) == ['R0000', 'R0001', 'R0002']
    assert ds_all['task'].cells == ('sample',)

    # the shell describes those columns without loading data
    shell = _trf_group_shell(e, 'imp', 0, 0.1)
    assert list(shell) == ['epoch', 'task', 'subject']
    assert all(list(shell[key]) == list(ds_all[key]) for key in shell)

    # scale='original' rescales the kernel
    ds_scaled = e.load_trfs('R0000', 'imp', 0, 0.1, scale='original')
    assert (ds_scaled[0, 'imp'].x != ds[0, 'imp'].x).any()

    # trfs=False loads only the metrics
    ds_metrics = e.load_trfs('R0000', 'imp', 0, 0.1, trfs=False)
    assert ds_metrics.info['xs'] == []
    assert 'imp' not in ds_metrics
    assert isinstance(ds_metrics['r'], NDVar)


@requires_mne_sample_data
def test_trf_subject_variable(samples_experiment):
    """A subject-level variable reaches TRF group data, and the model test tracks its values

    A TRF dataset carries no event columns, so a variable is applied there only when the
    combined data provides its inputs. ``LabelVar('subject', ...)`` qualifies (a
    behavioral score, say), while one derived from single-trial columns does not.
    """
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment, SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment()

    def experiment(scores):
        class Experiment(SampleTRF):
            predictors = {**SampleTRF.predictors, 'modality_imp': EventPredictor("modality == 'auditory'")}
            models = {'base': 'imp', 'full': 'imp + modality_imp'}
            variables = {
                **SampleExperiment.variables,
                'score': LabelVar('subject', scores),
                'score_bin': LabelVar('score', {1.: 'low', 2.: 'high', 3.: 'high'}),  # derived, hence also across-subject
                'score_task': LabelVar('subject', scores, task='sample'),  # the epoch's task
                'score_other_task': LabelVar('subject', scores, task='other'),
            }
            tests = {
                **SampleExperiment.tests,
                'high=low': TTestIndependent('score_bin', 'high', 'low'),
            }
        return Experiment(root)

    e = experiment({'R0000': 1., 'R0001': 2., 'R0002': 3.})
    e.set(epoch='target', epoch_rejection='', raw='1-40', inv='')

    ds = e.load_trfs('all', 'imp', 0, 0.1)
    assert 'score' in ds
    assert list(ds['score']) == [1., 2., 3.]
    # the task column allows applying task-restricted variables
    assert list(ds['score_task']) == [1., 2., 3.]
    assert 'score_other_task' not in ds
    # a variable whose source columns are absent is skipped rather than raising
    assert 'modality' not in ds
    # ... and it is absent from single-subject data, since its definition spans subjects
    assert 'score' not in e.load_selected_events('R0000')

    def test_variables(pipeline, test):
        "The values the test reads, as recorded in the event-shell dependency"
        options = {**pipeline._trf_options('full > base', 0, 0.1, 'boosting', None, None, False, comparison=True), 'test': test}
        handle = pipeline._resolve_derivative('trf-model-test', options=options)
        return handle.dependency_fingerprints()['events']['fingerprint']

    # the shell the model test fingerprints resolves the score without loading data
    assert test_variables(e, 'high=low') == {'score_bin': ['low', 'high', 'high']}
    # the values, not the definition: adding a subject outside the group changes nothing
    e_extra = experiment({'R0000': 1., 'R0001': 2., 'R0002': 3., 'R9999': 9.})
    e_extra.set(epoch='target', epoch_rejection='', raw='1-40', inv='')
    assert test_variables(e_extra, 'high=low') == test_variables(e, 'high=low')

    # a test reading an event variable can not be resolved against a TRF dataset
    with pytest.raises(ValueError, match="'modality'"):
        test_variables(e, 'a>v')

    # a subject-keyed variable is deferred, so another subject's entry leaves this
    # subject's events untouched
    def events_identity(pipeline):
        pipeline.set(subject='R0000')
        handle = pipeline._resolve_derivative('labeled-events')
        return handle.artifact_path, handle.current_fingerprint()

    assert events_identity(e_extra) == events_identity(e)


def _model_test_trf(root: str):
    "SampleTRF with a model comparison ('full > base') and a named one-sample test"
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    class ModelTestTRF(SampleTRF):
        predictors = {**SampleTRF.predictors, 'modality_imp': EventPredictor("modality == 'auditory'")}
        models = {
            'base': 'imp',
            'full': 'imp + modality_imp',
        }
        tests = {**SampleTRF.tests, 'trf-one-sample': TTestOneSample()}
        parcs = {**SampleTRF.parcs, 'temporal': SubParc('aparc', ('bankssts', 'inferiortemporal', 'middletemporal', 'superiortemporal', 'supramarginal', 'transversetemporal'))}

    set_log_level('warning', 'mne')
    return ModelTestTRF(root)


def _add_fsaverage_sym(mri_sdir: Path):
    "Add the files for xhemi morphing: fsaverage_sym surfaces from the MNE sample data, sphere.reg for the sample fsaverage, and an aparc annotation for fsaverage_sym (the sample data's can not be read)"
    # fetch_fsaverage would download the MNE fsaverage dataset; skip instead when it is not already present
    subjects_dir = mne.get_config('SUBJECTS_DIR') or Path(mne.get_config('MNE_DATA', Path.home() / 'mne_data')) / 'MNE-fsaverage-data'
    fsaverage = Path(subjects_dir) / 'fsaverage'
    if not (fsaverage / 'surf' / 'lh.sphere.reg').exists():
        pytest.skip("MNE fsaverage dataset unavailable")
    sample_sdir = Path(mne.datasets.sample.data_path(download=False)) / 'subjects'
    (mri_sdir / 'fsaverage_sym' / 'surf').mkdir(parents=True)
    (mri_sdir / 'fsaverage_sym' / 'label').mkdir()
    for hemi in ('lh', 'rh'):
        for name in ('white', 'inflated', 'curv', 'sphere', 'sphere.reg', 'sphere.left_right'):
            shutil.copy(sample_sdir / 'fsaverage_sym' / 'surf' / f'{hemi}.{name}', mri_sdir / 'fsaverage_sym' / 'surf' / f'{hemi}.{name}')
        shutil.copy(fsaverage / 'surf' / f'{hemi}.sphere.reg', mri_sdir / 'fsaverage' / 'surf' / f'{hemi}.sphere.reg')
    labels = mne.read_labels_from_annot('fsaverage', 'aparc', subjects_dir=mri_sdir, verbose=False)
    labels = mne.morph_labels(labels, 'fsaverage_sym', 'fsaverage', mri_sdir, verbose=False)
    mne.write_labels_to_annot(labels, 'fsaverage_sym', 'aparc', subjects_dir=mri_sdir, verbose=False)


@requires_mne_sample_data
def test_load_model_test(samples_experiment):
    """load_model_test: model data assembly, result caching, and named tests"""
    root = samples_experiment()
    e = _model_test_trf(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', inv='')

    # Default non-null comparison: paired model values, reduced only for the test
    ds, res = e.load_model_test('full > base', 0, 0.1, metric='ev.mean', pmin=None, samples=0, return_data=True)
    assert ds.n_cases == 6
    assert ds['model'].cells == ('test', 'baseline')
    assert isinstance(ds['ev'], NDVar)
    assert 'det' not in ds
    assert hasattr(res, 'p')

    cache_dir = Path(root) / 'derivatives' / 'eelbrain' / 'cache' / 'trf-model-test'
    artifacts = list(cache_dir.rglob('*.pickle'))
    assert len(artifacts) == 1
    artifact = artifacts[0]
    mtime = artifact.stat().st_mtime_ns
    manifest = json.loads(Path(f'{artifact}.manifest.json').read_text())
    assert set(manifest['dependencies']) == {'x1', 'x0'}

    # Expanded spelling and return_data view resolve to the same artifact
    res_cached = e.load_model_test('imp + modality_imp > imp', 0, 0.1, metric='ev.mean', pmin=None, samples=0)
    assert hasattr(res_cached, 'p')
    assert artifact.stat().st_mtime_ns == mtime
    assert list(cache_dir.rglob('*.pickle')) == artifacts

    # Statistical options have distinct cache identities
    e.load_model_test('full > base', 0, 0.1, metric='ev', pmin=None, samples=1)
    e.load_model_test('full > base', 0, 0.1, metric='ev', pmin=0.05, samples=0)
    assert len(list(cache_dir.rglob('*.pickle'))) == 3

    # ... but a reduced metric is tested parametrically, so they do not apply
    with pytest.raises(ValueError, match="metric='ev.mean'"):
        e.load_model_test('full > base', 0, 0.1, metric='ev.mean')
    with pytest.raises(ValueError, match='samples=10'):
        e.load_model_test('full > base', 0, 0.1, metric='ev.mean', pmin=None, samples=10)

    # A named test operates on one difference value per subject
    ds_diff, named_res = e.load_model_test('full > base', 0, 0.1, metric='ev.mean', test='trf-one-sample', pmin=None, samples=0, return_data=True)
    assert ds_diff.n_cases == 3
    assert 'model' not in ds_diff
    assert hasattr(named_res, 'p')

    # Comparison against zero has only one model dependency
    ds_zero, zero_res = e.load_model_test('base > 0', 0, 0.1, pmin=None, samples=0, return_data=True)
    assert ds_zero.n_cases == 3
    assert 'model' not in ds_zero
    assert hasattr(zero_res, 'p')
    manifests = [json.loads(path.read_text()) for path in cache_dir.rglob('*.manifest.json')]
    assert any(set(manifest['dependencies']) == {'x1'} for manifest in manifests)

    with pytest.raises(TypeError, match='need a model comparison'):
        e.load_model_test('base', 0, 0.1)
    with pytest.raises(ValueError, match="metric='det'"):
        e.load_model_test('base > 0', 0, 0.1, metric='det')
    with pytest.raises(ValueError, match="expected 'sum', 'mean', or 'max'"):
        e.load_model_test('base > 0', 0, 0.1, metric='ev.median')
    with pytest.raises(ValueError, match='available metrics'):
        e.load_model_test('base > 0', 0, 0.1, metric='r1.mean', pmin=None, samples=0)
    # xhemi applies to source space only
    with pytest.raises(ValueError, match='xhemi_mask=False only applies'):
        e.load_model_test('full > base', 0, 0.1, xhemi_mask=False)
    with pytest.raises(ValueError, match='requires source-space data'):
        e.load_model_test('full > base', 0, 0.1, xhemi=True)


@requires_mne_sample_data
def test_show_model_test(samples_experiment):
    """show_model_test: result table for univariate tests, plus topomaps for sensor-space tests"""
    root = samples_experiment()
    e = _model_test_trf(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', inv='')

    # univariate: table only
    doc = e.show_model_test('full > base', heading='Modality', tstart=0, tstop=0.1, metric='ev.mean', pmin=None, samples=0)
    assert isinstance(doc, fmtxt.Section)
    text = str(doc)
    assert 'full > base' in text
    assert 'Model test' in text
    assert '<svg' not in fmtxt.html(doc)

    # sensor space: labeled comparisons, one topomap per test
    doc = e.show_model_test({'Modality': 'full > base', 'Baseline': 'base > 0'}, tstart=0, tstop=0.1, pmin=None, samples=10)
    assert isinstance(doc, fmtxt.FMText)
    text = str(doc)
    assert 'Modality' in text
    assert 'Baseline' in text
    assert 'full > base' not in text
    assert fmtxt.html(doc).count('<svg') == 3  # 2 topomaps + colorbar
    # the proportion of explained variance is displayed in %
    res = e.load_model_test('full > base', 0, 0.1, pmin=None, samples=10)
    assert res.difference.info['unit'] == 'proportion'
    scale = plot._base.AxisScale(res.difference)
    assert scale.label == 'ev [%]'
    assert scale.scale == 100
    # ... including tests that were cached before the metric carried its unit
    artifacts = {}
    for path in (Path(root) / 'derivatives' / 'eelbrain' / 'cache' / 'trf-model-test').rglob('*.pickle'):
        cached_res = load.unpickle(path)
        if isinstance(cached_res, testnd.NDTest):
            for attr in ('difference', 'c1_mean', 'c0_mean'):  # a related-measures test stores the condition means, not the difference
                if (ndvar := getattr(cached_res, attr, None)) is not None:
                    ndvar.info.clear()
            save.pickle(cached_res, path)
            artifacts[path] = path.stat().st_mtime_ns
    assert len(artifacts) == 2
    for comparison in ('full > base', 'base > 0'):
        res = e.load_model_test(comparison, 0, 0.1, pmin=None, samples=10)
        assert res.difference.info['unit'] == 'proportion'
    assert {path: path.stat().st_mtime_ns for path in artifacts} == artifacts  # loaded from the cache, not rebuilt

    # mass-univariate test without p-values
    with pytest.raises(ValueError, match='needs p-values'):
        e.show_model_test('full > base', tstart=0, tstop=0.1, pmin=None, samples=0)
    with pytest.raises(TypeError, match='does not support return_data'):
        e.show_model_test('full > base', tstart=0, tstop=0.1, return_data=True)


@requires_mne_sample_data
@pytest.mark.slow
def test_load_model_test_xhemi(samples_experiment):
    "load_model_test with xhemi: hemispheres projected onto fsaverage_sym and masked by the test of predictive power"
    root = samples_experiment(mris=True)
    _add_fsaverage_sym(Path(root) / 'derivatives' / 'freesurfer')
    e = _model_test_trf(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', src='ico-2', parc='temporal', inv='free-6-MNE')

    with pytest.raises(ValueError, match='full source map'):
        e.load_model_test('full > base', 0, 0.1, metric='ev.mean', pmin=None, samples=0, xhemi=True)
    with pytest.raises(ValueError, match='full source map'):
        e.load_model_test('full > base', 0, 0.1, data='source.mean', xhemi=True)

    # Default: related-measures test between hemispheres, on the left hemisphere of fsaverage_sym
    ds, res = e.load_model_test('full > base', 0, 0.1, pmin=None, samples=4, xhemi=True, return_data=True)
    assert isinstance(res, testnd.TTestRelated)
    assert ds.n_cases == 6
    assert ds['hemi'].cells == ('lh', 'rh')
    assert sorted(ds['subject'].cells) == ['R0000', 'R0001', 'R0002']
    assert res.p.source.subject == 'fsaverage_sym'
    assert res.p.source.rh_n == 0
    assert res.p.source.lh_n > 0
    # The data is masked by the significance of the non-lateralized test
    base_res = e.load_model_test('full > base', 0, 0.1, pmin=None, samples=4)
    assert base_res.p.source.subject == 'fsaverage'
    mask_lh, mask_rh = xhemi(base_res.p <= 0.05, parc='temporal')
    expected_mask = (mask_lh > 0.5) | (mask_rh > 0.5)
    assert expected_mask.x.any()
    assert_array_equal(ds['ev'].x.any(0), expected_mask.x)
    cache_dir = Path(root) / 'derivatives' / 'eelbrain' / 'cache' / 'trf-model-test'
    manifests = [json.loads(path.read_text()) for path in cache_dir.rglob('*.manifest.json')]
    assert any({'x1', 'x0', 'base', 'xhemi-annot', 'xhemi-src'} == set(manifest['dependencies']) for manifest in manifests)

    # Without the mask, the whole hemisphere is tested
    ds_unmasked, res_unmasked = e.load_model_test('full > base', 0, 0.1, pmin=None, samples=4, xhemi=True, xhemi_mask=False, return_data=True)
    assert res_unmasked.p.source == res.p.source
    assert_array_equal(ds['ev'].x, ds_unmasked['ev'].x * expected_mask.x)  # the masked data is the unmasked data times the mask
    assert len(list(cache_dir.rglob('*.pickle'))) == 3

    # A named test applies to the lh - rh difference; its (two-tailed) non-lateralized test is not significant, so the mask is empty
    with pytest.raises(ValueError, match='no source is significant'):
        e.load_model_test('full > base', 0, 0.1, test='trf-one-sample', pmin=None, samples=4, xhemi=True)
    ds_diff, res_diff = e.load_model_test('full > base', 0, 0.1, test='trf-one-sample', pmin=None, samples=4, xhemi=True, xhemi_mask=False, return_data=True)
    assert isinstance(res_diff, testnd.TTestOneSample)
    assert ds_diff.n_cases == 3
    assert 'hemi' not in ds_diff
    assert res_diff.p.source.subject == 'fsaverage_sym'

    # Report section: tables for both tests, brain plots for both tests (brain rendering is stubbed out)
    with patch('eelbrain.report.source_brain_table') as source_brain_table:
        source_brain_table.return_value.image.return_value = 'BRAIN-PLOT'
        doc = e.show_model_test('full > base', heading='Modality', tstart=0, tstop=0.1, pmin=None, samples=4, xhemi=True, xhemi_mask=False, sig=False)
    text = str(doc)
    assert 'Test of predictive power' in text
    assert 'Test of lateralization' in text
    assert text.count('BRAIN-PLOT') == 2
    assert source_brain_table.call_count == 2
    args, _ = source_brain_table.call_args_list[1]
    assert list(args[0]) == ['full > base']
    assert_dataobj_equal(args[0]['full > base'].p, res_unmasked.p)
    # With sig=True, each row of brain plots needs a significant test
    with patch('eelbrain.report.source_brain_table') as source_brain_table:
        source_brain_table.return_value.image.return_value = 'BRAIN-PLOT'
        doc = e.show_model_test('full > base', heading='Modality', tstart=0, tstop=0.1, pmin=None, samples=4, xhemi=True)
    assert 'Test of lateralization' in str(doc)
    assert source_brain_table.call_count == (base_res.p.min() <= 0.05) + (res.p.min() <= 0.05)
    # A comparison without significant predictive power gets no lateralization test
    with patch('eelbrain.report.source_brain_table') as source_brain_table:
        doc = e.show_model_test('full > base', heading='Modality', tstart=0, tstop=0.1, test='trf-one-sample', pmin=None, samples=4, xhemi=True)
    text = str(doc)
    assert 'Test of predictive power' in text
    assert 'Test of lateralization' not in text
    assert source_brain_table.call_count == 0


@requires_mne_sample_data
def test_load_trfs_collection(samples_experiment):
    "load_trfs over an EpochCollection: one case per member epoch"
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment, SampleTRF

    class SampleTRFCollection(SampleTRF):
        epochs = {**SampleExperiment.epochs, 'avc': EpochCollection(('auditory', 'visual'))}

    set_log_level('warning', 'mne')
    root = samples_experiment(n_subjects=1)
    e = SampleTRFCollection(root)
    e.set(subject='R0000', epoch='avc', epoch_rejection='', raw='1-40', inv='')

    ds = e.load_trfs('R0000', 'imp', 0, 0.1)
    assert ds.n_cases == 2
    assert sorted(ds['epoch'].cells) == ['auditory', 'visual']
    assert ds.info['xs'] == ['imp']
    assert all(s == 'R0000' for s in ds['subject'])
    # the task of each member epoch
    assert ds['task'].cells == ('sample',)

    # the shell describes the member epochs without loading data
    ds_all = e.load_trfs('all', 'imp', 0, 0.1)
    shell = _trf_group_shell(e, 'imp', 0, 0.1)
    assert list(shell) == ['epoch', 'task', 'subject']
    assert all(list(shell[key]) == list(ds_all[key]) for key in shell)


@requires_mne_sample_data
@pytest.mark.slow
def test_load_trfs_source(samples_experiment):
    "load_trfs in source space: group morph to the common brain plus smoothing"
    from eelbrain._experiment.tests.sample_experiment import SampleTRF

    set_log_level('warning', 'mne')
    root = samples_experiment(mris=True)
    e = SampleTRF(root)
    e.set(epoch='target', epoch_rejection='', raw='1-40', src='ico-2', parc='ac', inv='free-6-MNE')

    ds = e.load_trfs('all', 'imp', 0, 0.1, smooth=0.005)
    assert ds.n_cases == 3
    assert sorted(ds['subject'].cells) == ['R0000', 'R0001', 'R0002']
    # all subjects morphed onto the common brain, so kernels share one source space
    assert ds[0, 'imp'].source.subject == 'fsaverage'
    assert ds[1, 'imp'].source.subject == 'fsaverage'
    assert ds[0, 'imp'].source == ds[1, 'imp'].source


def test_trans_file(samples_experiment):
    "The forward solution depends on the content of the trans-file for the MRI subject"
    set_log_level('warning', 'mne')
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment

    root = samples_experiment(mris=True)

    class Experiment(SampleExperiment):
        mri_subjects = {'swapped': {'R0000': 'R0001', 'R0001': 'R0000'}}

    # the trans-file is specific to the MRI subject
    e = Experiment(root)
    e.set(subject='R0000', mri='swapped', src='ico-2')
    trans_ctx = e._resolve_derivative('trans-input')
    trans_path = trans_ctx.node.path(trans_ctx)
    assert trans_path.name == 'sub-R0001_trans.fif'
    assert not trans_ctx.exists()
    trans = mne.read_trans(trans_path.with_name('sub-R0000_trans.fif'))
    trans['trans'][0, 3] += 0.001
    mne.write_trans(trans_path, trans)
    fwd = e.load_fwd()
    assert_allclose(fwd['mri_head_t']['trans'], np.linalg.inv(trans['trans']), atol=1e-6)
    fwd_ctx = e._resolve_derivative('fwd')

    def touch_trans_file():
        mtime = trans_path.stat().st_mtime_ns + 1_000_000_000
        utime(trans_path, ns=(mtime, mtime))

    # a trans-file that is saved again without changes leaves the forward solution valid
    touch_trans_file()
    assert fwd_ctx.is_valid()
    manifest = json.loads(fwd_ctx.manifest_path.read_text())
    entry = manifest['dependencies']['trans-input']
    assert entry['fingerprint'] == {'from': 4, 'to': 5, 'trans': mne.read_trans(trans_path)['trans'].tolist()}
    # a manifest from 0.43 development, when the fingerprint was the file fingerprint, is updated as long as the file is unchanged
    manifest['dependencies']['trans-input'] = {'name': 'trans-input', 'fingerprint': entry['quick_fingerprint'], 'dependencies': {}}
    fwd_ctx.manifest_path.write_text(json.dumps(manifest))
    assert fwd_ctx.is_valid()
    assert json.loads(fwd_ctx.manifest_path.read_text())['dependencies']['trans-input'] == entry
    touch_trans_file()
    assert fwd_ctx.is_valid()
    # a different coregistration invalidates the forward solution
    trans['trans'][0, 3] += 0.001
    mne.write_trans(trans_path, trans, overwrite=True)
    assert not fwd_ctx.is_valid()


def test_mri_subjects(samples_experiment):
    "Subject → MRI-subject mappings (Pipeline.mri_subjects and the mri state)"
    from eelbrain._exceptions import ConfigurationError
    from eelbrain._experiment.data import DataSpec
    from eelbrain._experiment.tests.sample_experiment import SampleExperiment
    from eelbrain import keydefaultdict

    root = samples_experiment(mris=True)

    class Experiment(SampleExperiment):
        mri_subjects = {  # the identity mapping '' is always available
            'fsaverage': keydefaultdict(lambda s: 'fsaverage'),
            'scaled': keydefaultdict(lambda s: f'{s}-scaled'),
            'prefixed': {'R0000': 'sub-R0000', 'R0001': 'sub-R0001', 'R0002': 'sub-R0002'},
        }

    e = Experiment(root)
    assert e.get_field_values('mri') == ['', 'fsaverage', 'prefixed', 'scaled']
    assert e.get('mri') == ''
    # the sub- prefix is added unless the entry is a template (see mri_templates) or already has it
    assert e.get('mrisubject', subject='R0001') == 'sub-R0001'
    assert e.get_field_values('mrisubject') == ['fsaverage', 'sub-R0000', 'sub-R0001', 'sub-R0002']
    assert e.get('mrisubject', mri='fsaverage') == 'fsaverage'
    assert e.get_field_values('mrisubject') == ['fsaverage']
    assert e.get_field_values('mrisubject', exclude='fsaverage') == []
    assert e.get('mrisubject', mri='scaled') == 'sub-R0001-scaled'
    assert e.get_field_values('mrisubject') == ['fsaverage', 'sub-R0000-scaled', 'sub-R0001-scaled', 'sub-R0002-scaled']
    assert e.get('mrisubject', mri='prefixed') == 'sub-R0001'
    assert e.get_field_values('mrisubject') == ['fsaverage', 'sub-R0000', 'sub-R0001', 'sub-R0002']
    # show_subjects() can select a mapping
    ds = e.show_subjects(mri='scaled', mrisubject=True, asds=True)
    assert list(ds['mrisubject']) == ['sub-R0000-scaled', 'sub-R0001-scaled', 'sub-R0002-scaled']
    assert e.get('mri') == 'scaled'

    # the trans-file is stored with the subject's recordings, but named after the MRI subject it coregisters them with
    from eelbrain._experiment.pathing import trans_file_path
    trans_paths = {}
    with e._temporary_state:
        for mri in ('', 'prefixed', 'scaled', 'fsaverage'):
            e.set(mri=mri, subject='R0001')
            ctx = e._resolve_derivative('trans-input')
            assert ctx.node.key_fields == ('subject', 'session', 'mrisubject')
            trans_paths[mri] = ctx.node.path(ctx).relative_to(root).as_posix()
    assert trans_paths[''] == 'derivatives/mne/sub-R0001/meg/sub-R0001_trans.fif'
    assert trans_paths['prefixed'] == trans_paths['']
    assert trans_paths['scaled'] == 'derivatives/mne/sub-R0001/meg/sub-R0001-scaled_trans.fif'
    assert trans_paths['fsaverage'] == 'derivatives/mne/sub-R0001/meg/fsaverage_trans.fif'
    assert trans_file_path({'subject': 'R0001', 'session': '1', 'mrisubject': 'fsaverage'}, datatype='meg').as_posix() == 'derivatives/mne/sub-R0001/ses-1/meg/fsaverage_ses-1_trans.fif'
    with pytest.raises(ValueError, match="mrisubject"):
        trans_file_path({'subject': 'R0001', 'session': '', 'mrisubject': ''}, datatype='meg')

    # a group-level artifact is keyed on the mapping, not on the MRI subject of the subject that happens to be current
    e.set(raw='1-40', epoch='target', inv='free-3-dSPM')
    options = {'data': DataSpec('source'), 'samples': 0, 'test': 'left=right', 'tstart': None, 'tstop': None, 'pmin': None, 'disconnect_labels': True, 'baseline': True, 'src_baseline': None, 'smooth': None, 'samplingrate': None}
    paths = {}
    for mri in ('', 'fsaverage'):
        for subject in e.iter(mri=mri):
            ctx = e._resolve_derivative('test-result', options=options)
            assert 'mrisubject' not in ctx.key()
            paths[mri, subject] = ctx.artifact_path
    assert len({path for (mri, _), path in paths.items() if mri == ''}) == 1
    assert len({path for (mri, _), path in paths.items() if mri == 'fsaverage'}) == 1
    assert paths['', 'R0000'] != paths['fsaverage', 'R0000']
    # a subject-level artifact is keyed on the MRI subject, not on the mapping that selects it
    options = {**options, 'test': 'twostage', 'samples': 8, 'disconnect_labels': False}
    level_1_paths = {}
    for mri in ('', 'prefixed'):
        e.set(mri=mri, subject='R0000')
        ctx = e._resolve_derivative('two-stage-level-2', options=options)
        for dep, level_1 in ctx._dependency_handles():  # the group pins each subject's MRI on the edge
            assert 'mri' not in level_1.key()
            assert level_1.key()['mrisubject'] == f'sub-{dep.label}'
            level_1_paths[mri, dep.label] = level_1.artifact_path
    assert level_1_paths['', 'R0001'] == level_1_paths['prefixed', 'R0001']
    # the mappings hold FreeSurfer directory names, so the group→subject edge only needs the mri state
    from eelbrain._experiment.source.nodes import _subject_state
    assert _subject_state({'mri': 'fsaverage'}, 'R0001', e._mri_subjects) == {'subject': 'R0001', 'mrisubject': 'fsaverage'}
    assert _subject_state({'mri': 'scaled'}, 'R0001', e._mri_subjects) == {'subject': 'R0001', 'mrisubject': 'sub-R0001-scaled'}

    # templates other than fsaverage are stored without the sub- prefix
    class Templates(SampleExperiment):
        mri_templates = ('template',)  # fsaverage and fsaverage_sym are always templates
        mri_subjects = {'template': keydefaultdict(lambda s: 'template'), 'other': keydefaultdict(lambda s: 'other'), 'fsaverage': keydefaultdict(lambda s: 'fsaverage'), 'fsaverage_sym': keydefaultdict(lambda s: 'fsaverage_sym')}

    e = Templates(root)
    assert e.get('mrisubject', mri='template') == 'template'
    assert e.get('mrisubject', mri='fsaverage') == 'fsaverage'
    assert e.get('mrisubject', mri='fsaverage_sym') == 'fsaverage_sym'
    assert e.get('mrisubject', mri='other') == 'sub-other'
    assert e.get('mrisubject', mri='') == 'sub-R0000'

    # a plain dict only needs entries for the subjects whose MRI is needed (here, the identity mapping is overridden)
    class Incomplete(SampleExperiment):
        mri_subjects = {'': {'R0000': 'R0000'}}

    e = Incomplete(root)
    assert e.get('mrisubject', subject='R0000') == 'sub-R0000'
    assert e.get('mrisubject', subject='R0001') == ''  # a subject the mapping omits has no MRI subject
    assert list(e.iter()) == ['R0000', 'R0001', 'R0002']  # but can be iterated over, e.g. for sensor-space analyses
    assert e.get_field_values('mrisubject') == ['fsaverage', 'sub-R0000']  # and contributes no MRI subject
    e.load_evoked(subject='R0001', epoch='target', raw='1-40')
    with pytest.raises(ConfigurationError, match="R0001"):  # anything that needs the MRI raises
        e.load_src()
    with pytest.raises(ConfigurationError, match="R0001"):  # also when only the dependency tree is displayed
        e.load_src(show_dependencies=True)
    with pytest.raises(ConfigurationError, match="R0001"):
        e.plot_brain()
    ds = e.show_subjects(mri=True, mrisubject=True, asds=True)
    assert list(ds['mrisubject']) == ['sub-R0000', '', '']
    assert list(ds['mri'][1:]) == ['*not mapped', '*not mapped']

    class NotAMapping(SampleExperiment):
        mri_subjects = {'': 'fsaverage'}

    with pytest.raises(TypeError, match="mri_subjects"):
        NotAMapping(root)

    class NotAName(SampleExperiment):
        mri_subjects = {'': keydefaultdict(lambda s: None)}

    with pytest.raises(TypeError, match=r"mri_subjects\[''\]\['R0000'\]=None"):
        NotAName(root)

    # only a missing entry resolves to an empty mrisubject; other errors from a mapping are raised
    def lookup(subject):
        raise ConfigurationError("the subject table has no MRI column")

    class Failing(SampleExperiment):
        mri_subjects = {'': keydefaultdict(lookup)}

    with pytest.raises(ConfigurationError, match="no MRI column"):
        Failing(root)

    # a KeyError from inside a keydefaultdict factory is not a missing entry either
    class FailingLookup(SampleExperiment):
        mri_subjects = {'': keydefaultdict(lambda s: {'R0000': 'R0000'}[f'{s}-typo'])}

    with pytest.raises(KeyError, match="R0000-typo"):
        FailingLookup(root)
