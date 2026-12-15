# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""Raw preprocessing configurations.

:class:`RawPipe` is the configuration base class for the raw pipeline; its
subclasses implement a specific preprocessing step by overriding
:meth:`RawPipe._make` and expose user-configurable parameters. Users add these
objects to :class:`~pipeline.Pipeline`. The graph nodes that build and load the
concrete artifacts from these configurations live in
:mod:`._experiment.preprocessing.nodes`.
"""
from __future__ import annotations
import fnmatch
import logging
import math
import numbers
from pathlib import Path
from typing import Any
import warnings
from collections.abc import Mapping, Sequence

import mne
from mne_bids import BIDSPath
import numpy
from scipy import signal

from ..._data_obj import NDVar, Sensor, normalize_sensor_names
from ..._exceptions import ConfigurationError, DataError
from ..._io.fiff import KIT_NEIGHBORS
from ..._io.txt import read_adjacency
from ..._ndvar import filter_data
from ..._text import enumeration, n_of
from ..derivative_cache import Request
from ..configuration import Configuration, ConfigurationDict, sequence_arg, typed_arg
from ..exceptions import ICAMissingError
from ..pathing import ica_file_path

MNE_VERBOSITY = 'WARNING'
LOG = logging.getLogger(__name__)
# MNE 1.13 renamed the built-in head-model montages (and MNE 1.14 removes the old names)
LEGACY_MONTAGE_NAMES = {f'standard_{suffix}': f'colin27_{suffix}' for suffix in ('1005', '1020', 'alphabetic', 'postfixed', 'prefixed', 'primed')}


class RawPipe(Configuration):
    """Base class for raw-pipeline configurations."""
    CACHE_ATTRS = ()

    def _can_resolve(self, pipes: Mapping[str, RawPipe]) -> bool:
        """Determine whether this pipe's dependencies are available in ``pipes``."""
        raise NotImplementedError

    def _get_adjacency(self, data: str) -> str | list[tuple[str, str]] | None:
        raise NotImplementedError

    def _get_sysname(
            self,
            info: mne.Info,
            subject: str,
            data: str,
    ) -> str | None:
        raise NotImplementedError

    def _collect_bads(
            self,
            ctx: Request,
            *,
            noise: bool = False,
    ) -> list[str]:
        """Assemble bad channels list from sources"""
        raise NotImplementedError


def raw_node_name(raw: str) -> str:
    return f'raw@{raw}'


def raw_bad_channels_input_name(raw: str) -> str:
    return f'raw-input-bads@{raw}'


def raw_input_name(raw: str) -> str:
    return f'raw-input@{raw}'


def ica_input_name(raw: str) -> str:
    return f'ica-input@{raw}'


class RawSource(RawPipe):
    """Raw data source

    Parameters
    ----------
    sysname
        Used to determine sensor positions (not needed for KIT files, or when a
        montage is specified).
    rename_channels
        The names the ``montage`` uses for channels in the data, as a
        ``{data_name: montage_name}`` dictionary. The montage is renamed
        accordingly before it is applied, so that channel names in the data
        (as defined by the BIDS dataset) are never modified. If ``adjacency``
        is a builtin adjacency name, its channels are renamed in the same way.
        Useful when the data uses a naming convention different from a
        standard montage.
    montage
        Montage that is applied to raw data to set sensor positions (see
        :meth:`mne.io.Raw.set_montage`), as a standard montage name (see
        :func:`mne.channels.make_standard_montage`) or
        :class:`mne.channels.DigMontage` instance.
    adjacency
        Adjacency between sensors. Can be specified as:

        - ``'auto'`` to use :func:`mne.channels.find_ch_adjacency`
        - Pre-defined adjacency (one of :func:`mne.channels.get_builtin_ch_adjacencies`)
        - Path to load adjacency from a file
        - ``"none"`` for no connections
        - ``"grid"`` for grid connections
        - list of connections (e.g., ``[('OZ', 'O1'), ('OZ', 'O2'), ...]``)
        - :class:`numpy.ndarray` of int, shape (n_edges, 2), to specify
          connections in terms of indices. Each row should specify one
          connection [i, j] with i < j. If the array's dtype is uint32,
          property checks are disabled to improve efficiency.

        If unspecified, it is inferred from ``sysname`` if possible.
        When using ``rename_channels``, only a builtin adjacency name is
        translated to data channel names; an adjacency specified as a file or
        as an explicit list of connections must already use the channel names
        in the data (edges with unknown channel names are silently dropped).
    ...
    """
    CACHE_ATTRS = ('sysname', 'rename_channels', 'montage', 'adjacency', 'kwargs')

    def __init__(
            self,
            sysname: str = None,
            rename_channels: dict = None,
            montage: str | mne.channels.DigMontage = None,
            adjacency: str | list[tuple[str, str]] | Path = None,
            **kwargs,
    ):
        RawPipe.__init__(self)
        if isinstance(montage, str) and montage in LEGACY_MONTAGE_NAMES:
            raise ConfigurationError(f"RawSource: {montage=} was renamed to {LEGACY_MONTAGE_NAMES[montage]!r} in MNE 1.13; update the configuration to the new name (cached data remains valid)")
        if isinstance(adjacency, str):
            if adjacency not in ('auto', 'grid', 'none') and adjacency not in mne.channels.get_builtin_ch_adjacencies():
                adjacency = Path(adjacency)
        if isinstance(adjacency, Path):
            adjacency = read_adjacency(adjacency)
        self.sysname = sysname
        self.rename_channels = typed_arg(rename_channels, dict, allow_none=True)
        if self.rename_channels:
            if montage is None:
                raise ConfigurationError(f"RawSource: {rename_channels=} without montage; rename_channels specifies the names the montage uses and requires a montage.")
            if isinstance(montage, str):
                montage = mne.channels.make_standard_montage(montage)
            else:
                montage = montage.copy()
            missing = [name for name in self.rename_channels.values() if name not in montage.ch_names]
            if missing:
                raise ConfigurationError(f"RawSource: rename_channels values missing from the montage: {enumeration(missing)}. Values need to be names the montage uses.")
            mapping = {montage_name: data_name for data_name, montage_name in self.rename_channels.items()}
            # Unused montage channels whose name collides with a target data name are renamed out of the way
            for data_name in list(mapping.values()):
                if data_name in montage.ch_names and data_name not in mapping:
                    mapping[data_name] = f'unused-{data_name}'
            montage.rename_channels(mapping)
            # Builtin adjacencies use montage names; resolve to an edge list with data names
            if isinstance(adjacency, str) and adjacency in mne.channels.get_builtin_ch_adjacencies():
                c_matrix, adj_ch_names = mne.channels.read_ch_adjacency(adjacency)
                adj_ch_names = [mapping.get(name, name) for name in adj_ch_names]
                coo = c_matrix.tocoo()
                adjacency = sorted({(adj_ch_names[min(i, j)], adj_ch_names[max(i, j)]) for i, j in zip(coo.row, coo.col) if i != j})
        self.montage = montage
        self.adjacency = adjacency
        self.kwargs = kwargs

    def _can_resolve(self, pipes: dict[str, RawPipe]) -> bool:
        return True

    def _normalize_channel_names(self, raw: mne.io.BaseRaw, bad_chs: list[str]) -> list[str]:
        """Validate and normalize channel names against the raw file's data channels."""
        picks = mne.pick_types(raw.info, meg=True, eeg=True, ref_meg=False, exclude=())
        return normalize_sensor_names(bad_chs, [raw.ch_names[i] for i in picks])

    def _cache_form_(self) -> dict:
        out = RawPipe._cache_form_(self)
        if isinstance(self.montage, mne.channels.DigMontage):
            out['montage'] = Sensor.from_montage(self.montage)
        return out

    def _get_adjacency(self, data: str) -> str | list[tuple[str, str]] | None:
        if data == 'eog':
            return None
        else:
            return self.adjacency

    def _get_sysname(
            self,
            info: mne.Info,
            subject: str,
            data: str,
    ) -> str | None:
        if data == 'eog':
            return None
        elif isinstance(self.sysname, str):
            return self.sysname
        elif isinstance(self.sysname, dict):
            for k, v in self.sysname.items():
                if fnmatch.fnmatch(subject, k):
                    return v
        kit_system_id = info.get('kit_system_id')
        return KIT_NEIGHBORS.get(kit_system_id)


class CachedRawPipe(RawPipe):
    _bad_chs_affect_cache: bool = False
    CACHE_ATTRS = ('source',)

    def __init__(self, source: str, cache: bool = True):
        RawPipe.__init__(self)
        self.source = source
        self.cache = cache

    def _can_resolve(self, pipes: Mapping[str, RawPipe]) -> bool:
        return self.source in pipes

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
    ) -> mne.io.BaseRaw:
        raise NotImplementedError

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        return info

    def _collect_bads(
            self,
            ctx: Request,
            *,
            noise: bool = False,
    ) -> list[str]:
        return ctx.load(raw_node_name(self.source), options={'noise': noise}, view='bads')


class RawNotchFilter(CachedRawPipe):
    """Apply a notch filter to continuous raw data.

    Parameters
    ----------
    source
        Name of the raw pipe to use as input.
    freqs
        Frequencies to remove, in Hz. For example, ``60`` or
        ``(60, 120, 180)``.
    cache
        Cache the resulting raw file.
    notch_width_ratio
        Width of each stop band relative to its frequency (e.g., the default
        ``1 / 100`` removes a 0.6 Hz wide band around 60 Hz).
        Ignored when ``notch_widths`` is specified.
    notch_widths
        Width of the stop bands in Hz. One width for all frequencies, or one
        width for each frequency.
    n_jobs
        Number of parallel jobs passed to :meth:`mne.io.Raw.notch_filter`.
    ...
        :meth:`mne.io.Raw.notch_filter` parameters.

    Notes
    -----
    Unlike :class:`RawFilter`, this filter is not applied to predictors when
    using ``filter_x`` in TRF analyses.
    """

    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('freqs', 'notch_widths', 'kwargs')

    def __init__(
            self,
            source: str,
            freqs: float | Sequence[float],
            cache: bool = True,
            *,
            notch_width_ratio: float = 1 / 100,
            notch_widths: float | Sequence[float] | None = None,
            n_jobs: str | int | None = 1,
            **kwargs,
    ):
        CachedRawPipe.__init__(self, source, cache)
        # normalize so that equivalent definitions share one cache fingerprint
        freqs_ = sequence_arg('RawNotchFilter.freqs', freqs, float, allow_none=False)
        if not freqs_ or not all(math.isfinite(f) and f > 0 for f in freqs_):
            raise ConfigurationError(f"RawNotchFilter: {freqs=}; needs at least one frequency, and all frequencies need to be finite and positive")
        if notch_widths is None:
            if not isinstance(notch_width_ratio, numbers.Real) or not math.isfinite(notch_width_ratio) or notch_width_ratio <= 0:
                raise ConfigurationError(f"RawNotchFilter: {notch_width_ratio=}; needs to be a finite, positive number")
            notch_widths = [freq * notch_width_ratio for freq in freqs_]
        notch_widths_ = sequence_arg('RawNotchFilter.notch_widths', notch_widths, float)
        if len(notch_widths_) not in (1, len(freqs_)) or not all(math.isfinite(width) and width >= 0 for width in notch_widths_):
            raise ConfigurationError(f"RawNotchFilter: {notch_widths=}; needs one width, or one width for each of the {len(freqs_)} frequencies, and all widths need to be finite and non-negative")
        elif len(notch_widths_) == 1:
            notch_widths_ = notch_widths_ * len(freqs_)
        self.freqs = freqs_
        self.notch_widths = notch_widths_
        self.kwargs = kwargs
        self.n_jobs = n_jobs

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
    ) -> mne.io.BaseRaw:
        logger = log or LOG
        logger.info(
            "Raw %s: notch filtering %s Hz for %s...",
            raw_name,
            self.freqs,
            path.fpath if not noise else path.find_empty_room().fpath,
        )
        raw.notch_filter(
            freqs=self.freqs,
            notch_widths=numpy.array(self.notch_widths),
            n_jobs=self.n_jobs,
            verbose=MNE_VERBOSITY,
            **self.kwargs,
        )
        return raw


class RawFilter(CachedRawPipe):
    """Filter raw pipe

    Parameters
    ----------
    source
        Name of the raw pipe to use for input data.
    l_freq
        Low cut-off frequency in Hz.
    h_freq
        High cut-off frequency in Hz.
    cache
        Cache the resulting raw files (default ``True``).
    n_jobs
        Parameter for :meth:`mne.io.Raw.filter`; Values other than 1 are slower
        in most cases due to added overhead except for very large files.
    ...
        :meth:`mne.io.Raw.filter` parameters.

    See Also
    --------
    Pipeline.raw
    """
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('l_freq', 'h_freq', 'kwargs')  # not n_jobs: it does not affect the result

    def __init__(
            self,
            source: str,
            l_freq: float = None,
            h_freq: float = None,
            cache: bool = True,
            n_jobs: str | int | None = 1,
            **kwargs,
    ):
        CachedRawPipe.__init__(self, source, cache)
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.kwargs = kwargs
        self.n_jobs = n_jobs

    def _filter_ndvar(self, ndvar: NDVar, **kwargs) -> NDVar:
        "Filter like the raw data; a low-pass at or above the NDVar's Nyquist frequency is skipped (resampling to that rate already low-passed the data)"
        nyquist = 0.5 / ndvar.time.tstep
        if self.l_freq is not None and self.l_freq >= nyquist:
            raise ValueError(f"RawFilter {self.l_freq=} Hz: can not high-pass data sampled at {2 * nyquist:g} Hz")
        h_freq = None if self.h_freq is not None and self.h_freq >= nyquist else self.h_freq
        if self.l_freq is None and h_freq is None:
            return ndvar
        return filter_data(ndvar, self.l_freq, h_freq, **self.kwargs, **kwargs)

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
    ) -> mne.io.BaseRaw:
        logger = log or LOG
        logger.info("Raw %s: filtering for %s...", raw_name, path.fpath if not noise else path.find_empty_room().fpath)
        raw.filter(self.l_freq, self.h_freq, **self.kwargs, n_jobs=self.n_jobs, verbose=MNE_VERBOSITY)
        return raw

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        if self.l_freq and self.l_freq > (info['highpass'] or 0):
            with info._unlock():
                info['highpass'] = float(self.l_freq)
        if self.h_freq and self.h_freq < (info['lowpass'] or info['sfreq']):
            with info._unlock():
                info['lowpass'] = float(self.h_freq)
        return info


class RawFilterElliptic(CachedRawPipe):
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('low_stop', 'low_pass', 'high_pass', 'high_stop', 'gpass', 'gstop')

    def __init__(self, source, low_stop, low_pass, high_pass, high_stop, gpass, gstop):
        CachedRawPipe.__init__(self, source)
        self.low_stop = low_stop
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.high_stop = high_stop
        self.gpass = gpass
        self.gstop = gstop

    def _sos(self, sfreq):
        nyq = sfreq / 2.
        low_stop = self.low_stop
        low_pass = self.low_pass
        high_pass = self.high_pass
        high_stop = self.high_stop
        gpass = self.gpass
        gstop = self.gstop
        if high_stop is None:
            assert low_stop is not None
            assert high_pass is None
        else:
            high_stop /= nyq
            high_pass /= nyq

        if low_stop is None:
            assert low_pass is None
        else:
            low_pass /= nyq
            low_stop /= nyq

        if low_stop is None:
            btype = 'lowpass'
            wp, ws = high_pass, high_stop
        elif high_stop is None:
            btype = 'highpass'
            wp, ws = low_pass, low_stop
        else:
            btype = 'bandpass'
            wp, ws = (low_pass, high_pass), (low_stop, high_stop)
        order, wn = signal.ellipord(wp, ws, gpass, gstop)
        return signal.ellip(order, gpass, gstop, wn, btype, output='sos')

    def _filter_ndvar(self, ndvar):
        axis = ndvar.get_axis('time')
        sos = self._sos(1. / ndvar.time.tstep)
        x = signal.sosfilt(sos, ndvar.x, axis)
        return NDVar(x, ndvar.dims, ndvar.info.copy(), ndvar.name)

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
    ) -> mne.io.BaseRaw:
        logger = log or LOG
        logger.info("Raw %s: filtering for %s...", raw_name, path.fpath if not noise else path.find_empty_room().fpath)
        picks = mne.pick_types(raw.info, meg=True, eeg=True, ref_meg=True)
        sos = self._sos(raw.info['sfreq'])
        for i in picks:
            raw._data[i] = signal.sosfilt(sos, raw._data[i])
        low, high = self.low_pass, self.high_pass
        with raw.info._unlock():
            if high and raw.info['lowpass'] > high:
                raw.info['lowpass'] = float(high)
            if low and raw.info['highpass'] < low:
                raw.info['highpass'] = float(low)
        return raw

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        low, high = self.low_pass, self.high_pass
        if high and high < (info['lowpass'] or info['sfreq']):
            with info._unlock():
                info['lowpass'] = float(high)
        if low and low > (info['highpass'] or 0):
            with info._unlock():
                info['highpass'] = float(low)
        return info


class RawICA(CachedRawPipe):
    """ICA raw pipe

    Parameters
    ----------
    source
        Name of the raw pipe to use for input data.
    task
        Task(s) to use for estimating ICA components. Can be omitted (``None``)
        when the experiment has exactly one task, when the ICA step occurs
        after a :class:`RawMaxwell` step (in which case all tasks are used, see
        Notes), or with ``per_task=True`` (which requires ``task=None``).
    method
        Method for ICA decomposition (default: ``'extended-infomax'``; see
        :class:`mne.preprocessing.ICA`).
    random_state
        Set the random state for ICA decomposition to make results reproducible
        (default 0, see :class:`mne.preprocessing.ICA`).
    fit_kwargs
        A dictionary with keyword arguments that should be passed to
        :meth:`mne.preprocessing.ICA.fit`. This includes
        ``reject={'mag': 5e-12, 'grad': 5000e-13, 'eeg': 300e-6}`` unless
        a different value for ``reject`` is specified here.
    cache
        Cache the resulting raw files (default ``False``).
    per_task
        Estimate a separate ICA decomposition for each task (default ``False``:
        one decomposition per subject, estimated from the data specified in
        ``task``). Requires ``task=None``; see Notes.
    ...
        Additional parameters for :class:`mne.preprocessing.ICA`.

    See Also
    --------
    Pipeline.raw
    RawApplyICA

    Notes
    -----
    This preprocessing step estimates one set of ICA components per subject,
    using the data specified in the ``task`` parameter. If the experiment has
    exactly one task, ``task`` can be omitted. The selected
    components are then removed from all data tasks during this preprocessing
    step, regardless of whether they were used to estimate the components or
    not.

    When the ICA step occurs after a :class:`RawMaxwell` step, ``task`` can be
    omitted even with multiple tasks: all tasks and runs available for each
    subject/session/acquisition are concatenated for the fit. This is safe because Maxwell
    filtering maps every recording to a common head position. Run concatenation
    applies to any ICA step after a :class:`RawMaxwell` step (also with an
    explicit ``task``); without a preceding :class:`RawMaxwell` step a single
    run is used.

    Use :meth:`Pipeline.make_ica_selection` for each subject to
    select ICA components that should be removed. The arguments to that function
    determine what data is used to visualize the component time courses.

    This step merges bad channels from all tasks.

    With ``per_task=True``, each task gets its own ICA decomposition, estimated
    from that task's data only and applied to that task only (e.g., when tasks
    were recorded at different head positions without Maxwell filtering). The
    ICA file is then keyed by task, and :meth:`Pipeline.make_ica` and
    :meth:`Pipeline.make_ica_selection` operate on the current
    :ref:`state-task`. Run concatenation follows the same rule as above.

    Examples
    --------
    Some ICA examples::

        class Experiment(Pipeline):

            raw = {
                '1-40': RawFilter('raw', 1, 40),
                # Extended infomax with PCA preprocessing
                'ica': RawICA('1-40', n_components=0.99),
                # Fast ICA
                'fastica': RawICA('1-40', 'task', 'fastica', n_components=0.9),
                # Change thresholds for data rejection using fit_kwargs
                'ica-rej': RawICA('1-40', 'task', 'fastica', fit_kwargs=dict(
                    reject={'mag': 5e-12, 'grad': 5000e-13, 'eeg': 500e-6},
                )),
            }

    """
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('task', 'kwargs', 'fit_kwargs')
    CACHE_DEFAULTS = {'per_task': False}

    run: str | Sequence[str] = None
    # Whether to concatenate all runs per subject/session/acquisition for the ICA fit.
    # Resolved during pipeline assembly (True when the step is after RawMaxwell).
    _concatenate_runs: bool = False

    def __init__(
            self,
            source: str,
            task: str | Sequence[str] | None = None,
            method: str = 'extended-infomax',
            random_state: int = 0,
            fit_kwargs: dict[str, Any] = None,
            cache: bool = False,
            per_task: bool = False,
            **kwargs,
    ):
        CachedRawPipe.__init__(self, source, cache)
        self.task = sequence_arg('task', task, allow_none=True)
        if per_task and self.task is not None:
            raise ConfigurationError(f"RawICA: {per_task=} requires task=None (got {task=}); each task is decomposed separately")
        self.per_task = per_task
        self.method = method
        self.random_state = random_state
        self.kwargs = {'method': method, 'random_state': random_state, **kwargs}
        self.fit_kwargs = dict(fit_kwargs) if fit_kwargs else {}

    def ica_key_fields(self) -> tuple[str, ...]:
        """State fields that identify one ICA decomposition (also the entities in the ICA file name)"""
        fields = ['subject', 'session']
        if self.per_task:
            fields.append('task')
        fields.append('acquisition')
        if not self._concatenate_runs:
            fields.append('run')
        return tuple(fields)

    def fit_tasks(self, ctx: Request) -> tuple[str, ...]:
        """Tasks whose data the ICA for ``ctx`` is estimated from

        Parameters
        ----------
        ctx
            Request whose state identifies the ICA (with ``per_task``, its task).
        """
        if self.per_task:
            return (ctx.state['task'],)
        return self.task

    def path(self, ctx: Request) -> Path:
        return ctx.root / ica_file_path(ctx.state, self.name, self.ica_key_fields(), datatype=ctx.datatype)

    def _load_ica(
            self,
            ctx: Request,
    ) -> mne.preprocessing.ICA:
        ica_path = self.path(ctx)
        if not ica_path.exists():
            raise ICAMissingError(f"ICA file {ica_path.name} does not exist for raw={self.name!r}. Run e.make_ica() to create it.")
        return mne.preprocessing.read_ica(ica_path)

    @staticmethod
    def _check_ica_channels(
            ica: mne.preprocessing.ICA,
            info: mne.Info,
            strict: bool = True,
    ) -> set[str]:
        """Data channels that are missing from the ICA (i.e., were bad when it was fitted)

        Parameters
        ----------
        ica
            The ICA decomposition.
        info
            Measurement info of the data the ICA is compared with.
        strict
            Raise :class:`RuntimeError` if the ICA contains channels that the data
            lacks (the ICA can not be applied to such data). Without ``strict``, the
            channels missing from the ICA are returned regardless.
        """
        # Compare channel presence, not bad-status (exclude=[]): a currently-bad channel that
        # is still in the data is not "missing" from the ICA.
        picks = mne.pick_types(info, meg=True, eeg=True, ref_meg=False, exclude=[])
        raw_set = {info.ch_names[i] for i in picks}
        ica_set = set(ica.ch_names)
        if strict and ica_set - raw_set:
            raise RuntimeError(f"ICA contains channels not present in data: {enumeration(sorted(ica_set - raw_set))}")
        return raw_set - ica_set

    def _ica_kwargs(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Resolved arguments for :class:`mne.preprocessing.ICA` and :meth:`mne.preprocessing.ICA.fit`

        Returns
        -------
        kwargs
            Constructor arguments, with ``max_iter`` defaulted and
            ``'extended-infomax'`` expanded to ``method='infomax'`` plus
            ``fit_params``.
        fit_kwargs
            Fitting arguments, with the default artifact-rejection thresholds.
        """
        # Copy: self.kwargs is in CACHE_ATTRS and thus fingerprinted, so resolving in
        # place would invalidate every existing ICA manifest.
        kwargs = self.kwargs.copy()
        kwargs.setdefault('max_iter', 256)
        if kwargs['method'] == 'extended-infomax':
            kwargs['method'] = 'infomax'
            kwargs['fit_params'] = {'extended': True}
        fit_kwargs = {'reject': {'mag': 5e-12, 'grad': 5000e-13, 'eeg': 300e-6}, **self.fit_kwargs}
        return kwargs, fit_kwargs

    def _apply_ica(
            self,
            raw: mne.io.BaseRaw,
            ica: mne.preprocessing.ICA,
            bad_channels: list[str],
            raw_name: str,
            log: logging.Logger | None = None,
    ) -> mne.io.BaseRaw:
        logger = log or LOG
        logger.debug("Raw %s: applying ICA...", raw_name)
        raw.info['bads'] = [ch for ch in bad_channels if ch in raw.ch_names]
        missing = self._check_ica_channels(ica, raw.info)
        if missing:
            # Channels excluded from the ICA fit (e.g. bad at fit time) are not in
            # ica.ch_names. Keep them in the data marked as bad — ica.apply leaves them
            # untouched and they remain available for downstream interpolation — rather than
            # dropping them outright.
            raw.info['bads'] = sorted(set(raw.info['bads']).union(missing))
        ica.apply(raw)
        return raw

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        return None

    def _collect_bads(
            self,
            ctx: Request,
            *,
            noise: bool = False,
    ) -> list[str]:
        bads = set()
        bads.update(ctx.load(ica_input_name(self.name), view='bads'))
        # Task that has not been used for ICA fit
        if noise:
            bads.update(ctx.load(raw_node_name(self.source), options={'noise': True}, view='bads'))
        elif ctx.state['task'] not in self.fit_tasks(ctx):
            bads.update(ctx.load(raw_node_name(self.source), view='bads'))
        return sorted(bads)


class RawApplyICA(CachedRawPipe):
    """Apply ICA estimated in a :class:`RawICA` pipe

    Parameters
    ----------
    source
        Name of the raw pipe to use for input data.
    ica
        Name of the :class:`RawICA` pipe from which to load the ICA components.
    cache
        Cache the resulting raw files (default ``False``).

    See Also
    --------
    Pipeline.raw

    Notes
    -----
    This pipe inherits bad channels from the ICA.

    Examples
    --------
    Estimate ICA components with 1-40 Hz band-pass filter and apply the ICA
    to data that is high pass filtered at 0.1 Hz::

        class Experiment(Pipeline):

            raw = {
                '1-40': RawFilter('raw', 1, 40),
                'ica': RawICA('1-40', 'task', 'extended-infomax', n_components=0.99),
                '0.1-40': RawFilter('raw', 0.1, 40),
                '0.1-40-ica': RawApplyICA('0.1-40', 'ica'),
            }

    """
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('ica_source',)

    def __init__(
            self,
            source: str,
            ica: str,
            cache: bool = False,
    ):
        CachedRawPipe.__init__(self, source, cache)
        self.ica_source = ica

    def _can_resolve(self, pipes: Mapping[str, RawPipe]) -> bool:
        return CachedRawPipe._can_resolve(self, pipes) and self.ica_source in pipes

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        return None

    def _collect_bads(
            self,
            ctx: Request,
            *,
            noise: bool = False,
    ) -> list[str]:
        bads = set()
        bads.update(ctx.load(raw_node_name(self.source), options={'noise': noise}, view='bads'))
        bads.update(ctx.load(raw_node_name(self.ica_source), view='bads'))
        return sorted(bads)


# Minimum fraction of a recording during which at least 3 HPI coils are active for it to count as continuous HPI. Coils that were only switched on briefly (e.g., for the initial head position measurement) would leave most of the recording without position samples, and maxwell_filter would hold the last fitted position for the remainder.
CHPI_MIN_ACTIVE_FRACTION = 0.1


def find_chpi(
        raw: mne.io.BaseRaw,
        log: logging.Logger | None = None,
) -> str | None:
    """Determine how a recording tracked head position continuously

    Parameters
    ----------
    raw
        Recording (the data need not be loaded).
    log
        Logger for reporting recordings whose HPI coils were only active
        briefly (default: module logger).

    Returns
    -------
    method
        ``'freqs'`` for HPI coils driven at known frequencies (Neuromag, see
        :func:`mne.chpi.compute_chpi_amplitudes`); ``'ctf'`` for CTF head
        localization channels (see :func:`mne.chpi.extract_chpi_locs_ctf`);
        ``'kit'`` for KIT recordings with cHPI in the stim channel (see
        :func:`mne.chpi.extract_chpi_locs_kit`); ``None`` for recordings without
        continuous head position information.
    """
    hpi_freqs, _, _ = mne.chpi.get_chpi_info(raw.info, on_missing='ignore')
    if len(hpi_freqs):
        # Neuromag files define the coil frequencies whether or not the coils were switched on; the stim channel status bits record which coils were active, and a position fit needs at least 3
        try:
            n_active = mne.chpi.get_active_chpi(raw, on_missing='ignore')
        except NotImplementedError:  # not a Neuromag system: trust the header
            return 'freqs'
        active_fraction = (n_active >= 3).mean()
        if active_fraction >= CHPI_MIN_ACTIVE_FRACTION:
            return 'freqs'
        if active_fraction:
            (log or LOG).info("cHPI: at least 3 HPI coils were active during only %.0f%% of %s (< %.0f%%); treating the recording as not having continuous HPI", 100 * active_fraction, raw.filenames[0] or 'the recording', 100 * CHPI_MIN_ACTIVE_FRACTION)
        return None
    if len(mne.pick_channels_regexp(raw.ch_names, 'HLC00[123][123].*')) == 9:  # CTF head localization channels (also preserved in FIFF exports), the same pattern extract_chpi_locs_ctf uses
        return 'ctf'
    if raw.info['kit_system_id'] is not None and raw.info['hpi_results'] and 'MISC 064' in raw.ch_names:
        return 'kit'
    return None


class _MNELogFilter(logging.Filter):
    """Forward selected MNE log messages to the pipeline log

    Currently only used for Maxwell filtering, with a purpose-built mechanism for tracking the time interval being processed.
    """
    MESSAGES = ('Automatic origin fit', 'Using origin', 'Bad MEG channels being reconstructed', 'No bad MEG channels', 'Static bad channels', 'Static flat channels')

    def __init__(self, logger: logging.Logger, raw_name: str):
        super().__init__()
        self.logger = logger
        self.raw_name = raw_name
        self.messages = []
        self.interval = None
        self.excluded = []
        self.flat = None

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        message = record.getMessage().strip()
        if message.startswith('Scanning for bad channels'):
            # Bad channel detection only scans good stretches of at least `duration`; frequent BAD_ annotations can leave none
            if message.startswith('Scanning for bad channels in 0 '):
                self.logger.warning("Raw %s: %s (no stretch without BAD_ annotations is long enough for bad channel detection)", self.raw_name, message)
            else:
                self.logger.info("Raw %s: %s", self.raw_name, message)
        elif message.startswith(self.MESSAGES):
            # Messages about the origin and bad channels are relevant for diagnosing an ill-conditioned basis, so keep them for the error message; the detector and the filter proper repeat some of them
            if message not in self.messages:
                self.messages.append(message)
                self.logger.info("Raw %s: %s", self.raw_name, message)
        elif message.startswith('Interval'):  # "Interval   3:   10.000 -   14.999"
            self.interval = ' '.join(message.split())
            self.excluded = []
        elif message.startswith('Bad:'):  # "Bad:       MEG 046 12.3"
            # An exception here would propagate out of MNE's logging call, so keep the text as is if the format is unexpected
            excluded = message[4:].strip()
            name, _, z = excluded.rpartition(' ')
            if name:
                excluded = f"{name} (z={z})"
            self.excluded.append(excluded)
        elif message.startswith('Flat ('):  # "Flat ( 2): MEG 046 MEG 086"
            self.flat = ' '.join(message.split()).replace('( ', '(')
        return False


class RawMaxwell(CachedRawPipe):
    """Maxwell filter raw pipe.

    Parameters
    ----------
    source
        Name of the raw pipe to use for input data.
    bad_condition
        How to deal with ill-conditioned SSS matrices; by default, an error is
        raised, which might prevent the process to complete for some subjects.
        An ill-conditioned basis usually points to a problem with the recording
        (an inaccurate head digitization or device-to-head transform, which
        misplace the automatically fitted origin, or too many bad channels).
        Set to ``'warning'`` to proceed anyway.
    cache
        Cache the resulting raw files (default ``True``).
    h_freq
        Low-pass cutoff (in Hz) applied to a copy of the data before automatic
        bad channel detection with
        :func:`mne.preprocessing.find_bad_channels_maxwell` (default 40).
        Bad channels are detected before cHPI signals are removed, so this
        filter is what keeps cHPI signals and line noise out of the detection.
    head_pos
        Compensate for head movement using continuous HPI (default ``False``).
        Head positions are estimated with :func:`mne.chpi.compute_head_pos`
        using MNE's default fitting parameters (``gof_limit=0.98``,
        ``dist_limit=0.005``, ``t_step_min=0.01``, ``t_window='auto'``),
        cached, and can be retrieved with :meth:`Pipeline.load_head_position`.
        This has no effect for recordings without continuous HPI or for empty
        room data. With ``st_only=True``, the head positions only enter the temporal
        projection basis (see :func:`mne.preprocessing.maxwell_filter`) and
        the output is not compensated; a warning is issued.
    flat_duration
        Segments in which an MEG channel is flat (constant, e.g. due to
        amplifier saturation) for at least this duration (in s) are marked with
        a ``BAD_flat`` annotation (see :func:`mne.preprocessing.annotate_amplitude`)
        and skipped by bad channel detection and Maxwell filtering (default
        0.03). Channels that are flat for at least 5% of the recording are
        marked as bad instead. Set to ``None`` to disable.
    filter_chpi
        Remove cHPI signals and line noise with :func:`mne.chpi.filter_chpi`
        before Maxwell filtering (default: same as ``head_pos``). This only
        applies to recordings with active HPI coils driven at known frequencies
        (Neuromag); the line noise is then also removed from the corresponding
        empty room data, so that the noise covariance matches the data. Maxwell
        filtering does not remove cHPI signals, so ``filter_chpi=True`` is
        useful even without movement compensation (e.g., with ``st_only=True``)
        unless the data are low-pass filtered below the coil frequencies later.
    rotation_velocity_limit
        Mark segments in which the head rotates faster than this limit (in °/s)
        with a ``BAD_mov_rotat_vel`` annotation (see
        :func:`mne.preprocessing.annotate_movement`; requires ``head_pos=True``).
    translation_velocity_limit
        Mark segments in which the head moves faster than this limit (in m/s)
        with a ``BAD_mov_trans_vel`` annotation (requires ``head_pos=True``).
    mean_distance_limit
        Mark segments in which any HPI coil is further than this limit (in m)
        from its position at the compensation target (the canonical head
        position, or the recording's initial head position) with a
        ``BAD_mov_dist`` annotation (requires ``head_pos=True`` and the HPI coil
        locations in the file header).
    st_only
        Only apply the temporal projection (tSSS) and skip the SSS
        reconstruction (default ``False``; requires ``st_duration``, see
        :func:`mne.preprocessing.maxwell_filter`). With ``st_only=True``,
        the data keep their original head position instead of being moved to the
        canonical head position.
    origin_fallback
        For recordings whose head shape digitization is insufficient for fitting
        the SSS origin (``origin='auto'``), use the origin of the device
        coordinate frame instead (default ``False``, which raises an error for
        those recordings). The digitization may have been lost in data
        conversion, which is better fixed in the data; use this option only
        when the digitization is not available. Can not be combined with a
        specified ``origin``.
    ...
        Supported :func:`mne.preprocessing.maxwell_filter` parameters are
        ``origin``, ``int_order``, ``ext_order``, ``regularize``,
        ``ignore_ref``, ``mag_scale``, ``skip_by_annotation``,
        ``extended_proj``, ``st_duration``, ``st_correlation``,
        ``st_fixed``, and ``st_overlap``. The ``limit``, ``duration``, and
        ``min_count`` parameters configure
        :func:`mne.preprocessing.find_bad_channels_maxwell`.

    See Also
    --------
    Pipeline.raw
    Pipeline.show_head_position_overview

    Notes
    -----
    Empty room recordings are prepared with :func:`mne.preprocessing.maxwell_filter_prepare_emptyroom` before filtering: the device-to-head transform, digitization and bad channels of the task recording are injected, so that the empty room is filtered in the same coordinate frame, with the same origin and destination, and retains the same SSS components as the task recording (the ``'in'`` regularization selects components from the sensor geometry alone). The noise covariance therefore spans the same subspace as the data. Bad channels are the union of the task recording's and the empty room's own.
    Flat channels are automatically marked as bad by :func:`mne.preprocessing.find_bad_channels_maxwell`.
    Segments in which channels are temporarily flat are annotated and skipped (see ``flat_duration``),
    and the ``BAD_flat`` annotations are stored with the filtered data.
    :meth:`Pipeline.show_head_position_overview` marks recordings with continuous HPI with ``†``; those are the recordings that benefit from ``head_pos=True``.
    When a subject has several recordings at different head positions, the SSS reconstruction moves them all to a common position (the duration-weighted average) so that they share one forward solution. With ``st_only=True``, only the temporal projection is applied and the data keep their original head position; source estimates then require all recordings of a subject to share one head position.
    """

    _bad_chs_affect_cache = True
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('bad_condition', 'h_freq', 'flat_duration', 'head_pos', 'filter_chpi', 'rotation_velocity_limit', 'translation_velocity_limit', 'mean_distance_limit', 'kwargs')
    CACHE_DEFAULTS = {
        'h_freq': 40.,
        'flat_duration': 0.03,
        'head_pos': False,
        'filter_chpi': False,
        'rotation_velocity_limit': None,
        'translation_velocity_limit': None,
        'mean_distance_limit': None,
    }
    _shared_kwargs = frozenset((
        'origin', 'int_order', 'ext_order', 'regularize', 'ignore_ref',
        'mag_scale', 'skip_by_annotation', 'extended_proj',
    ))
    _detector_only_kwargs = frozenset(('limit', 'duration', 'min_count'))
    _maxwell_filter_only_kwargs = frozenset((
        'st_duration', 'st_correlation', 'st_fixed', 'st_only', 'st_overlap',
    ))
    _valid_kwargs = _shared_kwargs | _detector_only_kwargs | _maxwell_filter_only_kwargs
    # Limits for the difference between consecutive samples in flat segments. The values are borrowed from find_bad_channels_maxwell, which however applies them to the SD over 30 ms windows, so the two criteria are not equivalent
    _flat_limits = {'mag': 0.01e-15, 'grad': 0.01e-13}
    # Channels that are flat for at least this percentage of the recording are marked as bad instead of annotated
    _flat_bad_percent = 5

    def __init__(
        self,
        source: str,
        bad_condition: str = 'error',
        cache: bool = True,
        h_freq: float | None = 40.,
        flat_duration: float | None = 0.03,
        head_pos: bool = False,
        filter_chpi: bool | None = None,
        rotation_velocity_limit: float | None = None,
        translation_velocity_limit: float | None = None,
        mean_distance_limit: float | None = None,
        st_only: bool = False,
        origin_fallback: bool = False,
        **kwargs,
    ):
        CachedRawPipe.__init__(self, source, cache)
        invalid_kwargs = sorted(set(kwargs).difference(self._valid_kwargs))
        if invalid_kwargs:
            raise TypeError(f"Invalid RawMaxwell keyword argument{'' if len(invalid_kwargs) == 1 else 's'}: {enumeration(invalid_kwargs)}")
        if st_only:
            kwargs['st_only'] = True  # fingerprinted as part of kwargs, as before it became an explicit parameter
        self.kwargs = kwargs
        self.st_only = st_only
        self.bad_condition = bad_condition
        if head_pos:
            if st_only:
                warnings.warn("RawMaxwell(head_pos=True, st_only=True): head movement compensation is applied in the SSS reconstruction, which st_only=True skips; the head positions only enter the temporal projection basis and the output is not compensated", stacklevel=2)
        elif any(limit is not None for limit in (rotation_velocity_limit, translation_velocity_limit, mean_distance_limit)):
            raise ConfigurationError("RawMaxwell: rotation_velocity_limit, translation_velocity_limit and mean_distance_limit require head_pos=True")
        filter_chpi = head_pos if filter_chpi is None else filter_chpi
        if h_freq is None and (head_pos or filter_chpi):
            raise ConfigurationError("RawMaxwell(h_freq=None): bad channels are detected before the cHPI signals are removed, so the low-pass filter is required with head_pos=True or filter_chpi=True")
        self.h_freq = h_freq
        self.flat_duration = flat_duration
        self.head_pos = head_pos
        self.filter_chpi = filter_chpi
        self.rotation_velocity_limit = rotation_velocity_limit
        self.translation_velocity_limit = translation_velocity_limit
        self.mean_distance_limit = mean_distance_limit
        # 'auto' is the only string origin MNE accepts
        if origin_fallback and not isinstance(kwargs.get('origin', 'auto'), str):
            raise ConfigurationError("RawMaxwell: origin_fallback=True has no effect when origin is specified")
        self.origin_fallback = origin_fallback

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
            calibration: Path | None = None,
            cross_talk: Path | None = None,
            destination: mne.transforms.Transform | None = None,
            head_pos: numpy.ndarray | None = None,
            reference: mne.io.BaseRaw | None = None,
    ) -> mne.io.BaseRaw:
        logger = log or LOG
        fpath = path.find_empty_room().fpath if noise else path.fpath
        logger.info("Raw %s: computing Maxwell filter for %s", raw_name, fpath)
        if noise:
            # Empty room recordings have no head position. Injecting the task recording's dev_head_t, digitization and bad channels lets maxwell_filter use the same coordinate frame, origin and destination, and keeps the same SSS components (the 'in' regularization selects them from the sensor geometry alone), so that the noise covariance spans the same subspace as the data. The empty room keeps its own annotations.
            raw = mne.preprocessing.maxwell_filter_prepare_emptyroom(raw, raw=reference, bads='union', annotations='keep', verbose=MNE_VERBOSITY)
        # A single sample is the static dev_head_t, which is what maxwell_filter assumes anyways; passing it would only add the CHPI position channels
        if head_pos is not None and len(head_pos) <= 1:
            logger.warning("Raw %s: head_pos=True, but this recording has no usable continuous HPI (single head position sample); applying Maxwell filter without movement compensation", raw_name)
            head_pos = None
        # maxwell_filter does not remove the cHPI coil signals from the data; filter_chpi only works for coils driven at known frequencies (Neuromag), and is only worthwhile when the coils were active. filter_chpi also removes line noise, so the empty room (whose header may lack the cHPI frequencies) gets the same line noise treatment as the task recording
        filter_chpi = self.filter_chpi and find_chpi(reference or raw, log=logger) == 'freqs'
        if filter_chpi and raw.info['line_freq'] is None:
            raise DataError(f"{fpath}: Power line frequency missing from the header; set PowerLineFrequency in the BIDS MEG sidecar")

        shared_kwargs = {key: value for key, value in self.kwargs.items() if key in self._shared_kwargs}
        shared_kwargs.update(calibration=calibration, cross_talk=cross_talk, bad_condition=self.bad_condition, coord_frame='head', head_pos=head_pos)
        device_origin = False
        if isinstance(shared_kwargs.get('origin', 'auto'), str):  # 'auto' is the only string origin MNE accepts
            # origin='auto' uses the head shape; try this fit to determine appropriate error message or fallback
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')  # MNE repeats the warnings when it fits the origin itself
                    mne.bem.fit_sphere_to_headshape(raw.info, units='m', verbose=False)
            except (RuntimeError, ValueError) as fit_error:
                if not self.origin_fallback or raw.info['dev_head_t'] is None:
                    raise DataError(f"{fpath}: the head shape digitization is insufficient for fitting the SSS origin ({fit_error}). Check whether the digitization was lost in data conversion; alternatively, set the origin explicitly, or use RawMaxwell(origin_fallback=True) to use the origin of the device coordinate frame instead (which requires a device-to-head transform).") from fit_error
                logger.warning("Raw %s: the head shape digitization is insufficient for fitting the SSS origin (%s); using the origin of the device coordinate frame instead", raw_name, fit_error)
                shared_kwargs['origin'] = raw.info['dev_head_t']['trans'][:3, 3].copy()  # also MNE's default origin in the 'meg' coordinate frame
                device_origin = True
        # Preprocess by annotating saturated channels
        if self.flat_duration is not None:
            annotations, flat_bads = mne.preprocessing.annotate_amplitude(raw, flat=self._flat_limits, bad_percent=self._flat_bad_percent, min_duration=self.flat_duration, picks='meg', verbose=False)
            if flat_bads:
                logger.info("Raw %s: marking channels that are flat for at least %s%% of the recording as bad: %s", raw_name, self._flat_bad_percent, ', '.join(flat_bads))
                raw.info['bads'] = sorted(raw.info['bads'] + flat_bads)
            if len(annotations):
                logger.info("Raw %s: annotating %s as BAD_flat (%.1f s)", raw_name, n_of(len(annotations), 'segment'), annotations.duration.sum())
                raw.set_annotations(raw.annotations + annotations)
            skip_by_annotation = shared_kwargs.get('skip_by_annotation', ('edge', 'bad_acq_skip'))
            if isinstance(skip_by_annotation, str):
                skip_by_annotation = (skip_by_annotation,)
            shared_kwargs['skip_by_annotation'] = (*skip_by_annotation, 'bad_flat')
        # The conditioning of the SSS basis depends on the origin and on which channels are available; MNE reports both, so forward those messages to the pipeline log
        mne_log = _MNELogFilter(logger, raw_name)
        logging.getLogger('mne').addFilter(mne_log)
        phase = 'detection'
        try:
            # find bad channels
            detector_kwargs = {key: value for key, value in self.kwargs.items() if key in self._detector_only_kwargs}
            noisy_chs, flat_chs = mne.preprocessing.find_bad_channels_maxwell(raw, h_freq=self.h_freq, verbose='DEBUG', **shared_kwargs, **detector_kwargs)
            raw.info['bads'] = sorted(raw.info['bads'] + noisy_chs + flat_chs)
            phase = 'filter'
            if filter_chpi:
                logger.info("Raw %s: removing %s", raw_name, 'line noise' if noise else 'cHPI signals and line noise')
                mne.chpi.filter_chpi(raw, allow_line_only=noise, verbose=MNE_VERBOSITY)
            # Maxwell filter
            kwargs = {key: value for key, value in self.kwargs.items() if key in self._maxwell_filter_only_kwargs}
            kwargs.update(shared_kwargs)
            st_duration = kwargs.get('st_duration')
            if st_duration is not None and kwargs.get('st_overlap', True):
                # MNE's overlapping tSSS uses a Hann window of round(st_duration * sfreq) samples with 50% overlap, which only satisfies the constant-overlap-add constraint for an even sample count; nudge st_duration up by one sample when it would be odd
                n_samples = int(round(st_duration * raw.info['sfreq']))
                if n_samples % 2:
                    kwargs = {**kwargs, 'st_duration': (n_samples + 1) / raw.info['sfreq']}
            raw_sss = mne.preprocessing.maxwell_filter(raw, destination=destination, verbose='INFO', **kwargs)
        except RuntimeError as error:
            if 'badly conditioned' not in str(error):
                raise
            # Diagnostic information for badly conditioned basis
            if mne_log.flat:
                flat_context = f"; {mne_log.flat}"
            else:
                flat_context = ''
            if phase == 'filter':
                context = "The error occurred in the Maxwell filter, after bad channel detection."
            elif mne_log.excluded:
                # The detection excludes the noisiest channel from the interval and repeats until none exceeds the limit; an artifact affecting many channels at once (e.g., clipping) shrinks the basis until it is ill-conditioned
                context = f"The error occurred during bad channel detection in {mne_log.interval}, after excluding {n_of(len(mne_log.excluded), 'noisy channel')} from this interval ({', '.join(mne_log.excluded)}){flat_context}."
            elif mne_log.interval:
                context = f"The error occurred during bad channel detection in {mne_log.interval}, with the initial sensor geometry{flat_context}."
            else:
                context = f"The error occurred during bad channel detection, while preparing the SSS basis for the whole recording with the initial sensor geometry, before any interval was processed{flat_context}."
            # A sensor with a wrong location close to the origin dominates the internal basis; MNE does not check sensor positions, so list the MEG sensors inside the head sphere
            try:
                radius, origin = mne.bem.fit_sphere_to_headshape(raw.info, units='m', verbose=False)[:2]
            except (RuntimeError, ValueError) as fit_error:
                # No or too few digitization points; MNE only needs them itself for origin='auto', so the filter can get this far without them
                misplaced = []
                sensor_check = f" MEG sensor positions could not be checked against the head sphere: {fit_error}"
            else:
                if not isinstance(shared_kwargs.get('origin', 'auto'), str):
                    origin = numpy.asarray(shared_kwargs['origin'], float)
                picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude='bads')
                sensor_locs = mne.transforms.apply_trans(raw.info['dev_head_t'], numpy.array([raw.info['chs'][i]['loc'][:3] for i in picks]))
                misplaced = [raw.ch_names[i] for i, distance in zip(picks, numpy.linalg.norm(sensor_locs - origin, axis=1)) if distance < radius]
                sensor_check = ''
            if device_origin:
                generic_hint = "an SSS origin far from the center of the head, or too many bad channels. The head shape digitization is insufficient for fitting the origin, so the origin of the device coordinate frame was used instead. Set the origin explicitly to the center of the head (in m, in the head frame) or add the head shape digitization; alternatively, lower int_order, or use RawMaxwell(bad_condition='warning') to proceed anyway."
            else:
                generic_hint = "an inaccurate head digitization or device-to-head transform, which misplace the automatically fitted origin, or too many bad channels. Check the recording's digitization and head position; alternatively, set the origin explicitly, lower int_order, or use RawMaxwell(bad_condition='warning') to proceed anyway."
            if misplaced:
                hint = f"{n_of(len(misplaced), 'MEG sensor')} located inside the head sphere (radius {radius * 1000:.0f} mm), indicating wrong channel positions: {', '.join(misplaced)}. Mark these channels as bad or fix their positions."
            elif phase == 'detection' and mne_log.excluded:
                if self.flat_duration is None:
                    flat_hint = "Set flat_duration to annotate and skip segments in which channels are flat"
                else:
                    flat_hint = "Segments in which channels are flat are annotated and skipped automatically (see flat_duration)"
                hint = f"Excluding many channels from one interval indicates an artifact affecting many channels in that segment (e.g., clipping) rather than a problem with the sensor geometry. {flat_hint}; mark other artifacts with BAD_ annotations and list them in skip_by_annotation. Otherwise, this usually indicates {generic_hint}{sensor_check}"
            else:
                hint = f"This usually indicates {generic_hint}{sensor_check}"
            raise DataError(f"{fpath}: the SSS basis is ill-conditioned ({'; '.join([str(error), *mne_log.messages])}). {context} {hint}") from error
        finally:
            logging.getLogger('mne').removeFilter(mne_log)
        if head_pos is not None:
            # drop 'chpi' channels appended by maxwell_filter
            drop_picks = mne.pick_types(raw_sss.info, meg=False, chpi=True)
            raw_sss.drop_channels([raw_sss.ch_names[i] for i in drop_picks])
            # mark segments with excessive movement
            if any(limit is not None for limit in (self.rotation_velocity_limit, self.translation_velocity_limit, self.mean_distance_limit)):
                logger.info("Raw %s: annotating movement", raw_name)
                # after maxwell_filter, raw_sss.info['dev_head_t'] is the compensation target (the destination, or the initial head position), so distances are measured from the position the data were compensated to (with st_only, from the initial head position)
                annotations, _ = mne.preprocessing.annotate_movement(raw_sss, head_pos, rotation_velocity_limit=self.rotation_velocity_limit, translation_velocity_limit=self.translation_velocity_limit, mean_distance_limit=self.mean_distance_limit, use_dev_head_trans='info')
                raw_sss.set_annotations(raw_sss.annotations + annotations)
        if device_origin:
            raw_sss.info['temp'] = {'origin': 'device'}  # not saved with the data; RawDerivative.artifact_metadata records it
        return raw_sss

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        return None


class RawOversampledTemporalProjection(CachedRawPipe):
    """Oversampled temporal projection: see :func:`mne.preprocessing.oversampled_temporal_projection`"""
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + ('duration',)

    def __init__(
            self,
            source: str,
            duration: float = 10.0,
            cache: bool = True,
    ):
        CachedRawPipe.__init__(self, source, cache)
        self.duration = duration

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
    ) -> mne.io.BaseRaw:
        logger = log or LOG
        logger.info("Raw %s: computing oversampled temporal projection for %s", raw_name, path.fpath if not noise else path.find_empty_room().fpath)
        return mne.preprocessing.oversampled_temporal_projection(raw, self.duration)


class Reference(Configuration):
    """Re-reference EEG data after epoching and channel interpolation

    Used as a value in :attr:`Pipeline.references` and selected through the
    ``reference`` state. Also the base class for :class:`RawReReference`, which
    applies the same operation to continuous raw data.

    Parameters
    ----------
    reference
        New reference: ``'average'`` (default) or one or several electrode
        names.
    add
        Reconstruct reference channels with given names and set them to 0.
    drop
        Drop these channels after applying the reference.

    See Also
    --------
    Pipeline.references
    """
    CACHE_ATTRS = ('reference', 'add', 'drop')

    def __init__(
            self,
            reference: str | Sequence[str] = 'average',
            add: str | Sequence[str] = None,
            drop: str | Sequence[str] = None,
    ):
        if isinstance(reference, str):
            self.reference = reference
        else:
            self.reference = sequence_arg('reference', reference, allow_none=False, sequence_type=list)
        self.add = sequence_arg('add', add, sequence_type=list)
        self.drop = sequence_arg('drop', drop, sequence_type=list)

    def _apply_reference(
            self,
            inst: mne.io.BaseRaw | mne.BaseEpochs,
            montage: str | mne.channels.DigMontage | None = None,
    ) -> mne.io.BaseRaw | mne.BaseEpochs:
        """Apply the reference to a :class:`~mne.io.BaseRaw` or :class:`~mne.Epochs`."""
        if self.add:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'The locations of multiple reference channels are ignored', module='mne')
                inst = mne.add_reference_channels(inst, self.add, copy=False)
            if montage:
                inst.set_montage(montage)
        inst.set_eeg_reference(self.reference)
        if self.drop:
            inst = inst.drop_channels(self.drop)
        return inst

    def _prepare_source_data(
            self,
            inst: mne.io.BaseRaw | mne.BaseEpochs | mne.Evoked,
            montage: str | mne.channels.DigMontage | None = None,
    ) -> None:
        """Prepare an EEG instance for source localization in-place.

        Reconstructs implicit reference channels (:attr:`add`) as zeros and adds
        an average-reference *projection*. Unlike :meth:`_apply_reference`, this
        never applies a direct reference, because MNE requires the average
        reference as a projection (``custom_ref_applied`` must be ``False``) for
        inverse modeling. A no-op for data without EEG channels and for data
        that already carries an average-reference projection.
        """
        if self.reference != 'average' or self.drop:
            raise NotImplementedError(f"{self} for source localization; only an average reference (optionally with add=...) is supported.")
        if self.add:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'The locations of multiple reference channels are ignored', module='mne')
                mne.add_reference_channels(inst, self.add, copy=False)
            if montage:
                inst.set_montage(montage)
            # add_reference_channels marks a custom reference; adding the
            # average-reference projection resets that flag, which is required
            # for inverse modeling (custom_ref_applied must be False).
            inst.set_eeg_reference('average', projection=True)
        elif not inst.info['custom_ref_applied'] and mne.pick_types(inst.info, meg=False, eeg=True, ref_meg=False, exclude=[]).size:
            # Ensure an average-reference projection is present (required by MNE
            # for inverse modeling). set_eeg_reference(projection=True) is
            # idempotent: it adds the projection if missing and otherwise leaves
            # the data untouched (warning suppressed). Skipped when a custom
            # reference is applied, so custom-referenced data still raises in MNE.
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'An average reference projection was already added', module='mne')
                inst.set_eeg_reference('average', projection=True)


class RawReReference(Reference, CachedRawPipe):
    """Re-reference EEG data as preprocessing step

    For most workflows, it is recommended to re-reference after epoching
    using :ref:`state-reference`.

    Parameters
    ----------
    source
        Name of the raw pipe to use for input data.
    reference
        New reference: ``'average'`` (default) or one or several electrode
        names.
    add
        Reconstruct reference channels with given names and set them to 0.
    drop
        Drop these channels after applying the reference.
    cache
        Cache the resulting raw files (default ``False``).

    See Also
    --------
    Pipeline.raw
    """
    CACHE_ATTRS = CachedRawPipe.CACHE_ATTRS + Reference.CACHE_ATTRS

    def __init__(
            self,
            source: str,
            reference: str | Sequence[str] = 'average',
            add: str | Sequence[str] = None,
            drop: str | Sequence[str] = None,
            cache: bool = False,
    ):
        CachedRawPipe.__init__(self, source, cache)
        Reference.__init__(self, reference, add, drop)

    def _make(
            self,
            raw: mne.io.BaseRaw,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
            source_pipe: RawSource | None = None,
    ) -> mne.io.BaseRaw:
        return self._apply_reference(raw, montage=source_pipe.montage if source_pipe else None)

    def _make_info(
            self,
            info: mne.Info,
            *,
            path: BIDSPath,
            noise: bool = False,
            raw_name: str = None,
            log: logging.Logger | None = None,
    ) -> mne.Info | None:
        return None


class RawPipeGraph(Mapping[str, RawPipe]):
    """Resolved raw-pipeline graph with convenience lineage lookups."""

    def __init__(
            self,
            pipes: dict[str, RawPipe],
            source_names: dict[str, str | None],
            root_source_names: dict[str, str],
            ica_names: dict[str, str | None],
            lineages: dict[str, tuple[str, ...]],
    ):
        self._pipes = ConfigurationDict('raw pipe', pipes)
        self._source_names = source_names
        self._root_source_names = root_source_names
        self._ica_names = ica_names
        self._lineages = lineages

    def __getitem__(self, item: str) -> RawPipe:
        return self._pipes[item]

    def __iter__(self):
        return iter(self._pipes)

    def __len__(self) -> int:
        return len(self._pipes)

    def source_name(self, raw_name: str) -> str | None:
        """Return the immediate upstream raw name for ``raw_name``."""
        return self._source_names[raw_name]

    def source_pipe(self, raw_name: str) -> RawPipe | None:
        """Return the immediate upstream raw pipe for ``raw_name``."""
        source_name = self.source_name(raw_name)
        if source_name is None:
            return None
        return self[source_name]

    def root_source_name(self, raw_name: str) -> str:
        """Return the source raw name at the root of ``raw_name``."""
        return self._root_source_names[raw_name]

    def root_source_pipe(self, raw_name: str) -> RawSource:
        """Return the source raw pipe at the root of ``raw_name``."""
        pipe = self[self.root_source_name(raw_name)]
        assert isinstance(pipe, RawSource)
        return pipe

    def ica_name(self, raw_name: str) -> str:
        """Return the ICA raw name associated with ``raw_name``."""
        ica_name = self._ica_names[raw_name]
        if ica_name is None:
            raise ValueError(f"{raw_name=} does not involve ICA")
        return ica_name

    def ica_pipe(self, raw_name: str) -> RawICA:
        """Return the ICA raw pipe associated with ``raw_name``."""
        ica_name = self.ica_name(raw_name)
        pipe = self[ica_name]
        assert isinstance(pipe, RawICA)
        return pipe

    def lineage_names(self, raw_name: str) -> tuple[str, ...]:
        """Return the raw-step names from source to ``raw_name``."""
        return self._lineages[raw_name]

    def lineage_pipes(self, raw_name: str) -> tuple[RawPipe, ...]:
        """Return the raw-step pipes from source to ``raw_name``."""
        return tuple(self[name] for name in self.lineage_names(raw_name))


def assemble_raw_pipes(
        raw: dict[str, RawPipe],
        tasks: tuple[str],
) -> RawPipeGraph:
    """Resolve raw-pipe dependencies and bind pipe names."""
    pending = dict(raw)
    resolved = {}
    source_names = {}
    root_source_names = {}
    ica_names = {}
    lineages = {}
    for name, pipe in pending.items():
        pipe._store_name(name)
    while pending:
        n_pending = len(pending)
        for key in list(pending):
            if pending[key]._can_resolve(resolved):
                pipe = pending.pop(key)
                if isinstance(pipe, RawICA):
                    after_maxwell = any(isinstance(resolved[name], RawMaxwell) for name in lineages[pipe.source])
                    pipe._concatenate_runs = after_maxwell
                    if pipe.task is None:
                        if len(tasks) == 1 or after_maxwell or pipe.per_task:
                            pipe.task = tasks
                        else:
                            raise ConfigurationError(f"RawICA {key!r} has task=None but the experiment has {len(tasks)} tasks. Specify task explicitly, or place the ICA step after a RawMaxwell step to use all tasks. Available tasks: {', '.join(tasks)}.")
                    missing = set(pipe.task).difference(tasks)
                    if missing:
                        raise ConfigurationError(f"RawICA {key!r} lists one or more non-exising tasks: {', '.join(missing)}. Available tasks: {', '.join(tasks)}.")
                if isinstance(pipe, RawSource):
                    source_names[key] = None
                    root_source_names[key] = key
                    ica_names[key] = None
                    lineages[key] = (key,)
                else:
                    source_names[key] = pipe.source
                    root_source_names[key] = root_source_names[pipe.source]
                    if isinstance(pipe, RawICA):
                        ica_names[key] = key
                    elif isinstance(pipe, RawApplyICA):
                        ica_names[key] = pipe.ica_source
                    else:
                        ica_names[key] = ica_names[pipe.source]
                    lineages[key] = (*lineages[pipe.source], key)
                resolved[key] = pipe
        if len(pending) == n_pending:
            raise ConfigurationError(f"Unable to resolve source for raw {enumeration(pending)}, circular dependency?")
    return RawPipeGraph(raw, source_names, root_source_names, ica_names, lineages)
