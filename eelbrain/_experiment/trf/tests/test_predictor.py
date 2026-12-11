from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from eelbrain import Dataset, Factor, NDVar, UTS, Var
from eelbrain._experiment.trf.model import Model, TRFModelError, parse_term
from eelbrain._experiment.trf.nodes import Recording, TRFDerivative, find_bids_recordings
from eelbrain._experiment.trf.predictor import EventPredictor, NUTSPredictor, SubjectUTSPredictor, UTSPredictor


def test_predictor_sampling():
    assert UTSPredictor().sampling == 'continuous'
    uts_predictor = UTSPredictor(sampling='discrete')
    assert uts_predictor.sampling == 'discrete'
    sequence_predictor = SubjectUTSPredictor(sampling='discrete')
    assert sequence_predictor._sampling(parse_term('envseq')) == 'discrete'
    contents = NDVar(np.zeros(2), UTS(0, 0.1, 2))
    with pytest.raises(TRFModelError):
        sequence_predictor._prepare_sequence(contents, 0.1, parse_term('envseq-value-step'))

    predictor = NUTSPredictor()
    assert predictor._sampling(parse_term('word-value')) == 'discrete'
    assert predictor._sampling(parse_term('word-value-step')) == 'continuous'
    assert UTSPredictor()._sampling(parse_term('env')) == 'continuous'
    assert EventPredictor()._sampling(parse_term('imp')) == 'discrete'

    # filter_x='continuous' only filters time-continuous predictors
    assert predictor._is_filtered(parse_term('word-value-step'), 'continuous')
    assert not predictor._is_filtered(parse_term('word-value'), 'continuous')
    assert predictor._is_filtered(parse_term('word-value'), True)
    assert not predictor._is_filtered(parse_term('word-value-step'), False)
    with pytest.raises(ValueError):
        predictor._is_filtered(parse_term('word-value'), 'discrete')


def test_predictor_filter_pad():
    "filter_pad only enters the TRF fingerprint with filter_x; 'edge' is omitted to match TRFs from before the parameter existed"
    predictors = {'env': UTSPredictor(), 'envseq': SubjectUTSPredictor(filter_pad='edge'), 'word': NUTSPredictor(filter_pad='reflect')}
    for predictor in predictors.values():
        assert 'filter_pad' not in predictor._cache_form_()
    assert repr(predictors['envseq']) == "SubjectUTSPredictor(filter_pad='edge')"
    with pytest.raises(ValueError, match='filter_pad'):
        UTSPredictor(filter_pad='zeros')

    node = TRFDerivative('', {'boosting': None}, predictors, 'stimulus', {})
    options = {'estimator': 'boosting', 'x': Model.coerce('env + envseq + word'), 'filter_x': False}
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None}
    # filter_x=True: all predictors are filtered
    options['filter_x'] = True
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None, 'filter_pad': {'env': 'constant', 'word': 'reflect'}}
    # filter_x='continuous': only for predictors that are filtered (impulses are not, steps are)
    options['filter_x'] = 'continuous'
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None, 'filter_pad': {'env': 'constant'}}
    options['x'] = Model.coerce('envseq + word-value-step')
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None, 'filter_pad': {'word': 'reflect'}}
    options['x'] = Model.coerce('envseq')
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None}
    # an EventPredictor is only filtered with filter_x=True
    predictors['imp'] = EventPredictor()
    options['x'] = Model.coerce('imp + word')
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None}
    options['filter_x'] = True
    assert node.fingerprint(SimpleNamespace(options=options)) == {'estimator': None, 'filter_pad': {'imp': 'constant', 'word': 'reflect'}}


def test_filter_x_normalization():
    "filter_x='continuous' becomes a boolean when it filters all or none of the predictors, so that identical models share a cache key"
    predictors = {'env': UTSPredictor(), 'pulse': UTSPredictor(sampling='discrete'), 'word': NUTSPredictor(), 'imp': EventPredictor()}
    node = TRFDerivative('', {}, predictors, 'stimulus', {})
    for x, filter_x, normalized in [
        ('env', 'continuous', True),
        ('env + word-value-step', 'continuous', True),
        ('pulse + word + word-value + imp', 'continuous', False),
        ('env + word', 'continuous', 'continuous'),
        ('env + imp', 'continuous', 'continuous'),
        ('word-value + word-value-step', 'continuous', 'continuous'),
        ('pulse + imp', True, True),
        ('env', False, False),
    ]:
        ctx = SimpleNamespace(options={'x': Model.coerce(x), 'tstart': 0., 'tstop': 0.5, 'filter_x': filter_x})
        node.validate_options(ctx)
        assert ctx.options['filter_x'] is normalized, x


def test_subject_uts_predictor_identity():
    "SubjectUTSPredictor file identity depends on sequence versus per-event mode"
    from pathlib import Path

    # per_event=False: bare code, no stimulus allowed
    p = SubjectUTSPredictor()
    assert p.per_event is False
    assert p._key_fields == ('subject', 'session', 'task', 'acquisition', 'run')
    assert p._cache_form_() == {'type': 'SubjectUTSPredictor', 'resample': None, 'sampling': 'continuous', 'per_event': False}
    term = parse_term('envseq')
    state = {'subject': 'R0001', 'session': '', 'task': 'sample', 'acquisition': '', 'run': ''}
    assert p._path(term, state, Path('/root')) == Path('/root/derivatives/subject-predictors/sub-R0001/sub-R0001_task-sample_desc-envseq.pickle')
    assert p._reference_stem(term, state) == 'sub-R0001_task-sample_desc-envseq'

    # session + acquisition + run add entities in canonical BIDS order
    state2 = {'subject': 'R0001', 'session': '02', 'task': 'story', 'acquisition': 'hi', 'run': '3'}
    assert p._reference_stem(term, state2) == 'sub-R0001_ses-02_task-story_acq-hi_run-3_desc-envseq'

    # per_event=True: the stimulus becomes part of the file identity
    pe = SubjectUTSPredictor(per_event=True)
    assert pe.per_event is True
    assert pe._key_fields == ('subject', 'session', 'acquisition')
    stim_term = parse_term('auditory~envp')
    assert pe._path(stim_term, state, Path('/root')).name == 'sub-R0001_desc-auditory~envp.pickle'
    assert pe._reference_stem(stim_term, state) == 'sub-R0001_desc-auditory~envp'
    assert pe._reference_stem(stim_term, state2) == 'sub-R0001_ses-02_acq-hi_desc-auditory~envp'
    # distinct stimuli map to distinct reference copies
    assert pe._reference_stem(parse_term('visual~envp'), state) != pe._reference_stem(stim_term, state)


def test_case_recordings():
    "BIDS entities varying by case are columns; invariant entities are in info"
    ds = Dataset(
        {'run': Factor(['1', '2'])},
        info=dict(subject='R0001', session='', task='sample', acquisition=''),
    )
    recordings = find_bids_recordings(ds)
    assert recordings[0] == Recording('R0001', '', 'sample', '', '1')
    assert recordings[1] == Recording('R0001', '', 'sample', '', '2')
    del ds.info['task']
    with pytest.raises(KeyError):
        find_bids_recordings(ds)


def _continuous_events(stim_var='stimulus'):
    "Two events in a later segment: 'a' at epoch_time=2, 'b' at epoch_time=2.5"
    ds = Dataset()
    ds['epoch_time'] = Var([2.0, 2.5])
    ds[stim_var] = Factor(['a', 'b'])
    return ds


def test_uts_predictor_generate_continuous():
    "UTSPredictor._generate_continuous places per-stimulus predictors at their epoch_time"
    uts = UTS(2, 0.1, 10)  # 1 s output on the ContinuousEpoch-wide clock
    tstep = uts.tstep
    # per-stimulus predictors: 3-sample ramps starting at their own t=0
    cache = {
        'a': NDVar(np.array([1., 2., 3.]), UTS(0, tstep, 3), name='x'),
        'b': NDVar(np.array([4., 5., 6.]), UTS(0, tstep, 3), name='x'),
    }
    term = parse_term('env')
    x = UTSPredictor()._generate_continuous(uts, _continuous_events(), 'stimulus', term, cache)
    assert x.time == uts
    expected = np.zeros(10)
    expected[0:3] = [1, 2, 3]  # 'a' at epoch_time=2
    expected[5:8] = [4, 5, 6]  # 'b' at epoch_time=2.5 -> sample 5
    assert_array_equal(x.x, expected)


def test_uts_predictor_generate_continuous_out_of_bounds():
    "A stimulus predictor running past the segment raises"
    uts = UTS(2, 0.1, 4)
    cache = {'a': NDVar(np.zeros(3), UTS(0, 0.1, 3), name='x'), 'b': NDVar(np.zeros(3), UTS(0, 0.1, 3), name='x')}
    with pytest.raises(ValueError):
        UTSPredictor()._generate_continuous(uts, _continuous_events(), 'stimulus', term=parse_term('env'), cache=cache)


def test_event_predictor_generate_continuous():
    "EventPredictor._generate_continuous puts a unit impulse at each event's epoch_time"
    uts = UTS(2, 0.1, 10)
    x = EventPredictor()._generate_continuous(uts, _continuous_events(), parse_term('imp'))
    assert x.time == uts
    expected = np.zeros(10)
    expected[0] = 1.
    expected[5] = 1.
    assert_array_equal(x.x, expected)


def test_event_predictor_impulses():
    "EventPredictor._impulses (the TRF cache fingerprint) only depends on the generated impulses"
    events = Dataset({'epoch_time': Var([2.0, 2.5]), 'stimulus': Factor(['a', 'b']), 'one': Var([1, 1]), 'x': Var([1., 3.])})

    def assert_impulses_equal(a: dict, b: dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_array_equal(a[key], b[key])

    # trial-based
    impulses = EventPredictor()._impulses(events)
    assert impulses == {'latency': 0., 'value': 1.}  # constants are scalars
    assert EventPredictor('one', "x * 0")._impulses(events) == impulses
    assert_impulses_equal(EventPredictor('x', 0.1)._impulses(events), {'latency': 0.1, 'value': [1., 3.]})
    # continuous
    impulses = EventPredictor()._impulses(events, 'epoch_time')
    assert_impulses_equal(impulses, {'time': [2.0, 2.5], 'latency': 0., 'value': 1.})
    assert_impulses_equal(EventPredictor(sel="x > 0")._impulses(events, 'epoch_time'), impulses)
    assert_impulses_equal(EventPredictor('x', sel="stimulus == 'b'")._impulses(events, 'epoch_time'), {'time': [2.5], 'latency': 0., 'value': 3.})
    # non-finite impulses
    events_nan = Dataset({'x': Var([1., np.nan])})
    with pytest.raises(ValueError, match='value is not finite'):
        EventPredictor('x')._impulses(events_nan)
    assert EventPredictor('x', sel="x > 0")._impulses(events_nan) == {'latency': 0., 'value': 1.}
    # the generated predictor follows the impulses
    x = EventPredictor('x', 0.1, "stimulus == 'b'")._generate_continuous(UTS(2, 0.1, 10), events, parse_term('imp'))
    expected = np.zeros(10)
    expected[6] = 3.
    assert_array_equal(x.x, expected)


def test_nuts_predictor_generate_continuous():
    "NUTSPredictor._generate_continuous shifts each stimulus' event table by epoch_time"
    uts = UTS(2, 0.1, 10)
    # per-stimulus NUTS data: one impulse each, at time 0 within the stimulus
    cache = {
        'a': Dataset({'time': Var([0.0]), 'value': Var([2.0])}),
        'b': Dataset({'time': Var([0.0]), 'value': Var([3.0])}),
    }
    term = parse_term('word-value')
    x = NUTSPredictor()._generate_continuous(uts, _continuous_events(), 'stimulus', term, cache)
    assert x.time == uts
    expected = np.zeros(10)
    expected[0] = 2.0   # 'a' impulse shifted to epoch_time=2
    expected[5] = 3.0   # 'b' impulse shifted to epoch_time=2.5
    assert_array_equal(x.x, expected)
