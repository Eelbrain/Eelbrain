"""GUI for selecting topographical components"""
# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>

# Document:  represents data
# ChangeAction:  modifies Document
# Model:  creates ChangeActions and applies them to the History
# Frame:
#  - visualizes Document
#  - listens to Document changes
#  - issues commands to Model
from collections import defaultdict
from functools import partial
from itertools import repeat
from math import ceil
from operator import itemgetter
import re
from collections.abc import Sequence

import mne
import matplotlib.figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
from scipy import linalg
import wx
import wx.html
from wx.lib.scrolledpanel import ScrolledPanel

from .. import load, plot, fmtxt
from .._colorspaces import UNAMBIGUOUS_COLORS
from .._data_obj import Dataset, Factor, NDVar, Categorial, Scalar, combine
from .._io.fiff import _picks, sensor_dim
from .._meeg.ica_bad_channels import CH_TYPE_DEFAULT, CONSISTENCY_DEFAULT, FLAT_DEFAULT, GAP_RATIO_DEFAULT, MIN_COMPONENTS_DEFAULT, SMOOTHNESS_DEFAULT, ChannelGapResult, find_channel_gaps, map_smoothness, neighbor_matrix
from .._meeg.ica_cardiac import MIN_INTERVAL_DEFAULT, PEAK_THRESHOLD_DEFAULT, TSTART_DEFAULT, TSTOP_DEFAULT, peak_locked_sources
from .._ndvar import concatenate, neighbor_correlation
from .._types import PathArg
from .._utils.numpy_utils import INT_TYPES
from .._utils.parse import FLOAT_PATTERN, POS_FLOAT_PATTERN, POS_INT_PATTERN
from .._utils.system import IS_OSX
from ..plot._base import AxisData, DataLayer, PlotType
from ..plot._topo import AxTopomap
from ._ch_types import CH_TYPE_PICK_KWARGS, CH_TYPE_COLORS, CH_TYPE_DEFAULT_VLIM_SI, ch_type_scale
from .bad_channel_summary import Additions, BadChannelSummaryFrame, bad_channel_evidence
from .frame import EelbrainDialog
from .frame import NavigableFrame
from .history import Action, FileDocument, FileModel, FileFrame, FileFrameChild
from .mpl_canvas import FigureCanvasPanel
from .text import HTML2Frame as HTMLFrame
from .utils import REValidator
from . import ID


COLOR = {True: (.5, 1, .5), False: (1, .3, .3)}
LINE_COLOR = {True: 'k', False: (1, 0, 0)}
_EVENT_COLORS = list(UNAMBIGUOUS_COLORS.values())
TOPO_ARGS = {
    'interpolation': 'linear',  # interpolation that does not assume continuity
    'clip': 'even',
}
# The source time-course axes uses row units (one row has height 1); at ``source_scale = 1``, this many source-data units span one row
SOURCE_UNITS_PER_ROW = 10
# Default peak amplitude thresholds for FindNoisyEpochsDialog, in SI units.
# Peak amplitudes from mne_epochs.get_data() are in SI: T for mag, T/m for grad, V for eeg.
_THRESHOLD_DEFAULT_SI = {
    'mag':  1000e-15,   # 1000 fT
    'grad': 1000e-15,   # 10 fT/cm
    'eeg':  100e-6,     # 100 µV
}
# Find Bad Channels: a component loads on a single channel if the largest channel weight
# exceeds the second largest by this factor
_CHANNEL_RATIO_DEFAULT = 3.
# Maximum number of defective channels listed with a topomap
_GAP_MAX_ROWS = 20
# Cardiac candidates: default minimum proportion of a component's variance that is time-locked
# to the heartbeat [%]; minimum peak-locking score (~1 for a component unrelated to the
# heartbeat), which only matters with few heartbeats; maximum number of components listed
_CARDIAC_MIN_VARIANCE_DEFAULT = 10.
_CARDIAC_MIN_SCORE = 3.
_CARDIAC_MAX_ROWS = 20
# CardiacReferenceDialog settings: (key, label, unit, default, pattern, description)
_CARDIAC_REFERENCE_SETTINGS = (
    ('tstart', "Window start", "s", TSTART_DEFAULT, FLOAT_PATTERN, "Start of the window around each heartbeat"),
    ('tstop', "Window end", "s", TSTOP_DEFAULT, FLOAT_PATTERN, "End of the window around each heartbeat. ICA often splits the heartbeat into a sharp component and slower components that lag the peak by a few hundred milliseconds."),
    ('min_interval', "Min. interval", "s", MIN_INTERVAL_DEFAULT, POS_FLOAT_PATTERN, "Minimum interval between heartbeats"),
    ('threshold', "Peak threshold", "SD", PEAK_THRESHOLD_DEFAULT, POS_FLOAT_PATTERN, "Minimum prominence of a peak in the reference component to count as a heartbeat, in standard deviations of the reference component"),
    ('min_variance', "Min. variance", "%", _CARDIAC_MIN_VARIANCE_DEFAULT, POS_FLOAT_PATTERN, "Minimum proportion of a component's variance that is time-locked to the heartbeat for the component to be listed. ICA components are rarely perfectly independent, so many components contain a small trace of the heartbeat."),
)
# Marker for accepted (green) and rejected (red) components in reports
_HASH_CHAR = {True: fmtxt.FMTextElement('#', 'font', {'color': 'green'}), False: fmtxt.FMTextElement('#', 'font', {'color': 'red'})}
# ComponentMapDialog: size of each component map, and initial dialog size, in pixels
_COMPONENT_MAP_SIZE = 90
_COMPONENT_DIALOG_SIZE = (700, 600)
_HELP_DIALOG_SIZE = (520, 620)
# InfoFrame link scheme for adding channels to the bad channels
_BAD_CHANNELS_URL = 'bad-channels:'  # link in the Find Bad Channels report that opens the summary window
# FindBadChannelsDialog settings: {setting: (label, description)}. Used both for the hover
# help of the individual controls and for the help dialog, in the order listed here.
_FIND_BAD_CHANNELS_HELP = {
    'ch_type': ("Sensor type", "Each sensor type is analyzed separately, using its own component maps and sensor adjacency. Gradiometers are disabled by default: gradiometer maps are spatial derivatives and are not spatially smooth, and each planar gradiometer is adjacent to its co-located partner, which measures an orthogonal gradient. Both properties make this analysis unreliable for gradiometers."),
    'smoothness': ("Smoothness", "Minimum spatial smoothness for a component to be used, measured as the correlation between the component map and its own neighbor average. Realistic field patterns are spatially smooth, whereas components that reflect channel noise are not. Raise this value to use fewer, cleaner components."),
    'show': ("Show", "Display all component maps for the sensor type, ranked by smoothness, to find an appropriate smoothness threshold."),
    'gap_ratio': ("Gap ratio", "Maximum ratio between a channel's weight and the average weight of its neighbors for the channel to count as a gap. The ratio is measured in the polarity of the neighborhood, so it is ~1 for a normal channel, ~0 for a channel that records nothing, and negative for a channel whose polarity is reversed relative to all its neighbors; the latter two are both detected. This is also the sensitivity limit: a channel whose gain is merely attenuated, to more than about a fifth of normal, is not detected."),
    'min_components': ("Min. components", "Minimum number of components in which a channel needs to be a gap. A single gap is not diagnostic."),
    'min_consistency': ("Min. consistency", "Minimum fraction of the components in which a channel could be evaluated in which it needs to be a gap. A channel can only be evaluated in components in which its neighbors carry a strong field of uniform polarity; a defective channel is a gap in almost all of them."),
    'channel_ratio': ("Single channel ratio", "For finding components that load on a single channel: the minimum ratio between the largest and the second largest channel weight in the component map. Such components usually reflect a noisy channel rather than a field pattern."),
}

# For unit-tests
TEST_MODE = False


class ChangeAction(Action):
    """Action objects are kept in the history and can do and undo themselves

    Parameters
    ----------
    desc : str
        Description of the action
        list of (i, name, old, new) tuples
    """

    def __init__(
            self,
            desc: str,
            index: int | slice | np.ndarray | None = None,
            old_accept: bool | np.ndarray | None = None,
            new_accept: bool | np.ndarray | None = None,
            old_path: str | None = None,
            new_path: str | None = None,
    ) -> None:
        self.desc = desc
        self.index = index
        self.old_path = old_path
        self.old_accept = old_accept
        self.new_path = new_path
        self.new_accept = new_accept

    def do(self, doc):
        if self.index is not None:
            doc.set_case(self.index, self.new_accept)
        if self.new_path is not None:
            doc.set_path(self.new_path)

    def undo(self, doc):
        if self.index is not None:
            doc.set_case(self.index, self.old_accept)
        if self.new_path is not None and self.old_path is not None:
            doc.set_path(self.old_path)


class Document(FileDocument):
    """Represents data for the current state of the Document

    (Data can be accessed, but should only be modified through the Model)

    Parameters
    ----------
    path
        Path to the ICA file.
    data
        Dataset containing 'epochs' (mne Epochs), 'index' (Var describing
        epochs) and variables describing cases in epochs, used to plot
        condition averages. When a :class:`mne.io.Raw` object is passed, the
        data is treated as continuous (split into 1 s windows for display) and
        ``events`` can be shown on the timeline.
    events
        Optional :class:`Dataset` with events to show on the timeline (only
        used with continuous data). Must contain a ``'time'`` column (seconds
        from recording start); an optional ``'duration'`` column draws filled
        bands, and any :class:`Factor` can be selected to color-code events.
    """

    def __init__(
            self,
            path: PathArg,
            data: Dataset | mne.BaseEpochs,
            sysname: str,
            adjacency: str | Sequence = None,
            drop_epochs_std: float = None,  # drop epochs with high signal (e.g. 10)
            decim: int = None,
            events: Dataset = None,
    ):
        FileDocument.__init__(self, path)
        self._ndvar_args = dict(sysname=sysname, adjacency=adjacency)
        self.saved = True
        self._explained_variance = {}
        # Set by a host application that can add bad channels (the pipeline GUI); called as
        # ``bad_channels_callback(names, recompute)``. While it is None, the GUI does not
        # offer to add bad channels, because it has no way to write them.
        self.bad_channels_callback = None

        self.continuous = isinstance(data, mne.io.BaseRaw)
        if self.continuous:
            mne_events = mne.make_fixed_length_events(data)
            self._window_samples = data.info['sfreq']  # raw samples per 1 s display window
            if decim is None:
                decim = int(round(data.info['sfreq'] / 100))
            ds = Dataset({'epochs': mne.Epochs(data, mne_events, 1, 0, 1, baseline=None, proj=False, decim=decim, preload=True)})
        elif isinstance(data, mne.BaseEpochs):
            ds = Dataset({'epochs': data})
        elif isinstance(data, Dataset):
            ds = data
        else:
            raise TypeError(f'{data=}')
        # events only apply to the continuous representation
        self.events = events if self.continuous else None

        # Exclude extreme epochs
        epochs_ndvar = self.as_ndvar(ds['epochs'])
        if drop_epochs_std:
            variance = epochs_ndvar.var('sensor').max('time')
            index = np.arange(len(variance))
            while True:
                sub_variance = variance[index]
                sub_variance -= sub_variance.mean()
                sub_variance /= sub_variance.std()
                print(f"Max variance: {sub_variance.max()} STD...")
                if sub_variance.max() > drop_epochs_std:
                    mask = sub_variance <= drop_epochs_std
                    print(f"Excluding {np.sum(~mask)} epochs > {drop_epochs_std} STD: {index[~mask]}...")
                    index = index[mask]
                else:
                    break
            ds = ds[index]
            epochs_ndvar = epochs_ndvar[index]

        # Read ICA
        self.ica = ica = mne.preprocessing.read_ica(path)
        self.accept = np.ones(self.ica.n_components_, bool)
        self.accept[ica.exclude] = False
        self.epochs = epochs = ds['epochs']
        # The ICA file stores the electrode positions from when it was estimated; use the current ones
        montage = epochs.get_montage()
        if montage is not None:
            ica.info.set_montage(montage, on_missing='ignore')
        self.epochs_ndvar = epochs_ndvar
        self.ds = ds
        # Build per-channel-type component maps from the ICA mixing matrix
        mixing_data = np.dot(ica.mixing_matrix_.T, ica.pca_components_[:ica.n_components_])
        ic_dim = Scalar('component', np.arange(len(mixing_data)))
        comp_info = {'meas': 'component', 'cmap': 'xpolar'}
        sysname = self._ndvar_args['sysname']
        adjacency = self._ndvar_args['adjacency']
        topo_picks = mne.pick_types(ica.info, meg=True, eeg=True, ref_meg=False, exclude='bads')
        ch_types_present = set(ica.info.get_channel_types(topo_picks, unique=True))
        components_by_type = []
        for ch_type, pick_kwargs in CH_TYPE_PICK_KWARGS.items():
            if ch_type == 'grad':
                if not ch_types_present & {'grad', 'planar1', 'planar2'}:
                    continue
            elif ch_type not in ch_types_present:
                continue
            type_picks = mne.pick_types(ica.info, ref_meg=False, exclude='bads', **pick_kwargs)
            if len(type_picks) == 0:
                continue
            sensor = sensor_dim(ica.info, type_picks, sysname, adjacency)
            components_by_type.append((ch_type, NDVar(
                mixing_data[:, type_picks], (ic_dim, sensor), 'components', comp_info,
            )))
        if not components_by_type:
            raise RuntimeError("No topographic channel types found in ICA")
        self.components_by_type = components_by_type
        # primary type: used for analysis helpers (noisy epoch ranking, bad channels, etc.)
        self.components = components_by_type[0][1]
        # primary picks: must stay consistent with epochs_ndvar.sensor for global_mean
        picks = _picks(ica.info, None, 'bads')

        # sources
        data = ica.get_sources(epochs).get_data(copy=False)
        self.sources = NDVar(data, ('case', ic_dim, self.epochs_ndvar.time), 'sources', {'meas': 'component', 'cmap': 'xpolar'})
        # zero-point for plotting sources; scaling around it keeps each source time course aligned with its topography
        self.source_mean = self.sources.mean(('case', 'time')).x

        # find unique epoch labels
        if 'index' in ds:
            labels = map(str, ds['index'])
            if 'epoch' in ds:
                labels = map(' '.join, zip(ds['epoch'], labels))
        else:
            labels = map(str, range(len(epochs)))
        self.epoch_labels = tuple(labels)

        # properties which are not modified by ICA
        # global mean and component maps in data units (pre-whitening reverted)
        if ica.noise_cov is None:  # revert standardization
            global_mean = ica.pca_mean_ * ica.pre_whitener_[:, 0]
            mixing_raw = mixing_data * ica.pre_whitener_[:, 0]
        else:
            pre_whitener_inv = linalg.pinv(ica.pre_whitener_)
            global_mean = np.dot(pre_whitener_inv, ica.pca_mean_)
            mixing_raw = np.dot(mixing_data, pre_whitener_inv.T)
        self.global_mean = NDVar(global_mean[picks], (self.epochs_ndvar.sensor,))
        # channel data ≈ mixing.T @ sources + global_mean (up to the residual PCA components); all
        # channels the ICA was estimated from, not only the primary type shown in epochs_ndvar
        self.mixing = NDVar(mixing_raw, (ic_dim, Categorial('channel', ica.ch_names)), 'mixing')
        # channels that are screened for being bad: every topographic type, in the ICA's channel order
        self.screened_channels = [ica.ch_names[i] for i in topo_picks]
        self.screened_channel_types = ica.info.get_channel_types(topo_picks)
        # pre-ICA signal range, normalized so it displays at a fixed scale.
        primary_ch_type = components_by_type[0][0]
        self.pre_ica_range_scale = 2 * CH_TYPE_DEFAULT_VLIM_SI[primary_ch_type]
        self.pre_ica_min = self.epochs_ndvar.min('sensor') / self.pre_ica_range_scale
        self.pre_ica_max = self.epochs_ndvar.max('sensor') / self.pre_ica_range_scale

        # publisher
        self.callbacks.register_key('case_change')

    def as_ndvar(self, epochs):
        if isinstance(epochs, mne.BaseEpochs):
            return load.mne.epochs_ndvar(epochs, **self._ndvar_args)
        elif isinstance(epochs, mne.Evoked):
            return load.mne.evoked_ndvar(epochs, **self._ndvar_args)
        raise TypeError(f"{epochs=}")

    def apply(self, inst):
        if isinstance(inst, list):
            return [self.ica.apply(i.copy()) for i in inst]
        else:
            return self.ica.apply(inst.copy())

    def source_segments(self) -> list[np.ndarray]:
        """ICA sources as ``(n_components, n_times)`` arrays, one per contiguous data segment

        For continuous data, the 1 s display windows are joined back together, with a
        separate segment for each run of consecutive windows (windows with extreme values
        can be dropped when the document is created).
        """
        x = self.sources.x  # (case, component, time)
        if not self.continuous:
            return list(x)
        # consecutive windows share their last sample with the first sample of the next window
        n_keep = int(round(1 / self.sources.time.tstep))
        steps = np.diff(self.epochs.events[:, 0])  # in raw samples
        breaks = np.flatnonzero(steps > 1.5 * self._window_samples) + 1
        return [x[run, :, :n_keep].transpose(1, 0, 2).reshape(x.shape[1], -1) for run in np.split(np.arange(len(x)), breaks)]

    def set_case(self, index, state):
        self.accept[index] = state
        self.ica.exclude = list(np.flatnonzero(np.invert(self.accept)))
        self.callbacks.callback('case_change', index)

    def save(self):
        self.ica.save(self.path, overwrite=True)

    def explained_variance(self, component: int, format: bool = False):
        if component not in self._explained_variance:
            self._explained_variance[component] = self.ica.get_explained_variance_ratio(self.epochs, components=component)
        desc_dict = self._explained_variance[component]
        if format:
            if len(desc_dict) == 1:
                return ''.join(f'{v:.1%}' for v in desc_dict.values())
            else:
                return ', '.join([f'{k}: {v:.1%}' for k, v in desc_dict.items()])
        return desc_dict

    def flat_channels(self, thresholds: dict[str, float] = None) -> list[tuple[str, str]]:
        """Channels whose standard deviation is below a channel type specific threshold

        Parameters
        ----------
        thresholds
            ``{ch_type: max_std}`` in SI units (default :data:`FLAT_DEFAULT`); channel types
            that are missing are not screened.

        Returns
        -------
        flat
            ``(ch_name, ch_type)`` per flat channel, in channel order. Every topographic
            channel type the ICA was estimated from is screened (see
            :attr:`screened_channels`), not only the type shown in :attr:`epochs_ndvar`.

        Notes
        -----
        A flat EEG channel can be the reference, which is not defective; marking it as bad is
        left to the user (as in :meth:`Pipeline.make_bad_channels_auto`).
        """
        if thresholds is None:
            thresholds = FLAT_DEFAULT
        std = self.epochs.get_data(picks=self.screened_channels).std(axis=(0, 2))
        return [(name, ch_type) for name, ch_type, ch_std in zip(self.screened_channels, self.screened_channel_types, std) if ch_type in thresholds and ch_std < thresholds[ch_type]]

    def channel_variance_fraction(self, component: int, ch_name: str) -> float:
        """Share of the variance of a channel that is due to one component

        Parameters
        ----------
        component
            Index of the component.
        ch_name
            Name of the channel (any channel the ICA was estimated from).
        """
        i_ch = self.ica.ch_names.index(ch_name)
        contribution = self.mixing.x[component, i_ch] * self.sources.x[:, component, :]
        return contribution.var() / self.epochs.get_data(picks=[ch_name]).var()

    def channel_gaps(
            self,
            smoothness: dict[str, float] = None,
            gap_ratio: float = GAP_RATIO_DEFAULT,
            min_components: int = MIN_COMPONENTS_DEFAULT,
            min_consistency: float = CONSISTENCY_DEFAULT,
    ) -> tuple[list[tuple[NDVar, ChannelGapResult]], list[tuple[str, str]]]:
        """Channels that are missing from component maps (see :func:`find_channel_gaps`)

        Parameters
        ----------
        smoothness
            ``{ch_type: threshold}`` for the channel types to analyze; channel types that are
            missing are skipped. If unspecified, the default types and thresholds are used.
        gap_ratio
            Maximum relative weight for a channel to count as a gap.
        min_components
            Minimum number of components in which a channel needs to be a gap.
        min_consistency
            Minimum fraction of the testable components in which a channel needs to be a gap.

        Returns
        -------
        gap_results
            ``(components, result)`` for each channel type that was analyzed.
        skipped
            ``(ch_type, reason)`` for each channel type that was not analyzed.
        """
        if smoothness is None:
            smoothness = {ch_type: SMOOTHNESS_DEFAULT[ch_type] for ch_type, _ in self.components_by_type if CH_TYPE_DEFAULT.get(ch_type)}
        source_variance = self.sources.x.var(axis=(0, 2))
        gap_results = []
        skipped = []
        for ch_type, components in self.components_by_type:
            if ch_type not in smoothness:
                reason = "not selected; gradiometer maps are spatial derivatives and are not spatially smooth" if ch_type == 'grad' else "not selected"
                skipped.append((ch_type, reason))
                continue
            try:
                result = find_channel_gaps(components, source_variance, smoothness[ch_type], gap_ratio, min_components, min_consistency, ch_type)
            except RuntimeError as error:  # sensor adjacency undefined
                skipped.append((ch_type, str(error)))
            else:
                gap_results.append((components, result))
        return gap_results, skipped

    def single_channel_components(
            self,
            channel_ratio: float = _CHANNEL_RATIO_DEFAULT,
            flat: Sequence[tuple[str, str]] = None,
    ) -> list[tuple[int, str, float]]:
        """Components whose map loads predominantly on a single channel (likely channel-specific noise)

        Parameters
        ----------
        channel_ratio
            Minimum ratio between the largest and the second largest channel weight in a
            component map.
        flat
            Flat channels, as returned by :meth:`flat_channels` (computed if unspecified).

        Returns
        -------
        candidates
            ``(component, ch_name, variance_fraction)`` for each qualifying component, sorted
            by ``variance_fraction``, the share of the channel's variance that is due to the
            component (see :meth:`channel_variance_fraction`), descending. The weights are
            compared within each channel type (see :attr:`components_by_type`), so a
            component can be listed once per type. Flat channels are skipped, because the
            share of their variance is undefined.
        """
        if flat is None:
            flat = self.flat_channels()
        flat = {ch_name for ch_name, _ in flat}
        candidates = []
        for ch_type, components in self.components_by_type:
            names = components.sensor.names
            if len(names) < 2:
                continue
            for i, component_map in enumerate(components):
                abs_comp = abs(component_map.x)
                argsort = np.argsort(abs_comp)
                if abs_comp[argsort[-1]] > abs_comp[argsort[-2]] * channel_ratio:
                    ch_name = names[argsort[-1]]
                    if ch_name in flat:
                        continue
                    candidates.append((i, ch_name, self.channel_variance_fraction(i, ch_name)))
        return sorted(candidates, key=itemgetter(-1), reverse=True)


class Model(FileModel):
    """Manages a document with its history"""

    def __init__(self, doc: Document):
        FileModel.__init__(self, doc)

    def set_case(self, index, state, desc="Manual Change"):
        old_accept = self.doc.accept[index]
        action = ChangeAction(desc, index, old_accept, state)
        self.history.do(action)

    def toggle(self, case):
        old_accept = self.doc.accept[case]
        action = ChangeAction("Manual toggle", case, old_accept, not old_accept)
        self.history.do(action)

    def clear(self):
        action = ChangeAction("Clear", slice(None), self.doc.accept.copy(), True)
        self.history.do(action)


class ContextMenu(wx.Menu):
    "Helper class for Menu to store component ID"

    def __init__(self, i_comp: int = None, i_epoch: int = None):
        wx.Menu.__init__(self)
        self.i_comp = i_comp
        self.i_epoch = i_epoch


class SharedToolsMenu:  # Frame mixin
    # set by FileFrame:
    doc = None
    config = None
    # MakeToolsMenu() might be called before __init__
    butterfly_baseline = ID.BASELINE_NONE
    last_model = ""
    _bad_channel_results = None  # set by ShowBadChannels, for the summary window

    def AddToolbarButtons(self, tb):
        button = wx.Button(tb, label="PSD")
        button.Bind(wx.EVT_BUTTON, self.OnPlotPSD)
        tb.AddControl(button)

    def MakeToolsMenu(self, menu):
        app = wx.GetApp()

        # Artifact detection helpers
        item = menu.Append(wx.ID_ANY, "Find Bad Channels", "Find channels that are missing from component maps, and components that are likely due to bad channels")
        app.Bind(wx.EVT_MENU, self.OnFindBadChannels, item)
        item = menu.Append(wx.ID_ANY, "Find Noisy Epochs", "Find epochs with strong signal")
        app.Bind(wx.EVT_MENU, self.OnFindNoisyEpochs, item)
        item = menu.Append(wx.ID_ANY, "Find Rare Events", "Find components with major loading on a small number of epochs")
        app.Bind(wx.EVT_MENU, self.OnFindRareEvents, item)
        menu.AppendSeparator()

        # plotting
        item = menu.Append(wx.ID_ANY, "Butterfly Plot Grand Average", "Plot the grand average of all epochs")
        app.Bind(wx.EVT_MENU, self.OnPlotGrandAverage, item)
        item = menu.Append(wx.ID_ANY, "Butterfly Plot by Category", "Separate butterfly plots for different model cells")
        app.Bind(wx.EVT_MENU, self.OnPlotButterfly, item)
        # Baseline submenu
        blmenu = wx.Menu()
        blmenu.AppendRadioItem(ID.BASELINE_CUSTOM, "Baseline Period")
        blmenu.AppendRadioItem(ID.BASELINE_GLOABL_MEAN, "Global Mean")
        blmenu.AppendRadioItem(ID.BASELINE_NONE, "No Baseline Correction")
        blmenu.Check(self.butterfly_baseline, True)
        blmenu.Bind(wx.EVT_MENU, self.OnSetButterflyBaseline, id=ID.BASELINE_CUSTOM)
        blmenu.Bind(wx.EVT_MENU, self.OnSetButterflyBaseline, id=ID.BASELINE_GLOABL_MEAN)
        blmenu.Bind(wx.EVT_MENU, self.OnSetButterflyBaseline, id=ID.BASELINE_NONE)
        menu.AppendSubMenu(blmenu, "Baseline")

    def OnFindNoisyEpochs(self, event):
        type_scales = {ct: ch_type_scale(ct) for ct, _ in self.doc.components_by_type}
        dlg = FindNoisyEpochsDialog(self, type_scales, _THRESHOLD_DEFAULT_SI)
        rcode = dlg.ShowModal()
        dlg.Destroy()
        if rcode != wx.ID_OK:
            return
        type_thresholds = dlg.get_thresholds()  # [(ch_type, threshold_si, display_str), ...]
        if not type_thresholds:
            wx.MessageBox("No channel types are enabled.", "No Thresholds", style=wx.ICON_WARNING)
            return
        apply_rejection = dlg.apply_rejection.GetValue()
        sort_by_component = dlg.sort_by_component.GetValue()
        max_ch_ratio = dlg.max_ch_ratio.GetValue()
        if max_ch_ratio:
            max_ch_ratio = float(max_ch_ratio)
        else:
            max_ch_ratio = 0
        dlg.StoreConfig()

        # compute peak amplitude per type per epoch (SI units from mne_epochs.get_data())
        mne_epochs = self.doc.apply(self.doc.epochs) if apply_rejection else self.doc.epochs
        type_peaks = {}
        for ch_type, threshold_si, _ in type_thresholds:
            picks = mne.pick_types(mne_epochs.info, ref_meg=False, exclude='bads',
                                   **CH_TYPE_PICK_KWARGS[ch_type])
            type_peaks[ch_type] = np.abs(mne_epochs.get_data(picks=picks)).max(axis=(1, 2))

        # collect output: epoch is noisy if any enabled type exceeds its threshold
        res = []  # (epoch_i, peak_si, triggering_ch_type)
        for i in range(len(mne_epochs)):
            for ch_type, threshold_si, _ in type_thresholds:
                if type_peaks[ch_type][i] >= threshold_si:
                    res.append((i, type_peaks[ch_type][i], ch_type))
                    break

        if not res:
            threshold_descs = ", ".join(d for _, _, d in type_thresholds)
            wx.MessageBox(f"No epochs with signals exceeding {threshold_descs} were found.", "No Noisy Epochs Found", style=wx.ICON_INFORMATION)
            return

        if sort_by_component:
            res_by_component = defaultdict(list)
            # Find contribution of each component (using primary channel type)
            component_magnitude = self.doc.components.abs().sum('sensor')
            if apply_rejection:
                component_magnitude.x *= self.doc.accept
            magnitude = self.doc.sources.abs().sum('time') * component_magnitude
            for i, peak_si, ch_type in res:
                magnitude_i = magnitude[i]
                c_max = magnitude_i.argmax()
                ratio = magnitude_i[c_max] / magnitude_i.sum()
                res_by_component[c_max].append((i, peak_si, ratio))
            # Sort epochs by ratio
            for res_list in res_by_component.values():
                res_list.sort(key=itemgetter(2), reverse=True)
            # Sort components by max ratio
            max_ratio = {component: values[0][2] for component, values in res_by_component.items()}
            sorted_components = sorted(max_ratio, key=lambda c: max_ratio[c], reverse=True)
            res_by_component = {c: res_by_component[c] for c in sorted_components}
        else:
            res_by_component = None

        # format output
        threshold_descs = ", ".join(d for _, _, d in type_thresholds)
        doc = fmtxt.Section("Noisy epochs")
        doc.add_paragraph(f"Epochs with signal exceeding {threshold_descs}")
        if sort_by_component:
            doc.add_paragraph("Sorted by dominant component")
        doc.append(fmtxt.linebreak)
        if sort_by_component:
            for component, values in res_by_component.items():
                # test whether this is a single noisy channel (primary type)
                channel_values = np.sort(np.abs(self.doc.components[component].x))
                max_channel_ratio = channel_values[-1] / channel_values[-2]
                if max_ch_ratio and max_channel_ratio > max_ch_ratio:
                    continue
                image = _component_maps_image(self.doc.components_by_type, component)
                # Component properties
                sec = doc
                heading = fmtxt.FMTextElement(f"#{component}", 'h2')
                table = fmtxt.Table('lll', rules=False)
                table.cells(image, heading, f'{max_channel_ratio:.1f}')
                sec.add_paragraph(table)
                # add links to epochs grouped by component-loading ratio
                by_ratio = defaultdict(list)
                for i, peak_si, ratio in values:
                    by_ratio[f'{ratio:.0%}'].append(i)
                for ratio, epochs in by_ratio.items():
                    sec.append(f'{ratio}: ')
                    for i in epochs:
                        sec.append([fmtxt.Link(self.doc.epoch_labels[i], f'component:{component} epoch:{i}'), ', '])
                    sec.append(fmtxt.linebreak)
        else:
            for i, peak_si, ch_type in res:
                display_unit, scale = ch_type_scale(ch_type)
                doc.append(fmtxt.Link(self.doc.epoch_labels[i], f'epoch:{i}'))
                doc.append(f": {peak_si * scale:g} {display_unit}")
                doc.append(fmtxt.linebreak)
        InfoFrame(self, "Noisy Epochs", doc, 300)

    def OnFindRareEvents(self, event):
        dlg = FindRareEventsDialog(self)
        rcode = dlg.ShowModal()
        dlg.Destroy()
        if rcode != wx.ID_OK:
            return
        threshold = float(dlg.threshold.GetValue())
        dlg.StoreConfig()

        # compute and rank
        y = self.doc.sources.max('time') - self.doc.sources.min('time')
        z = (y - y.mean('case')) / y.std('case')
        z_max = z.max('case').x
        components_ranked = np.argsort(z_max)[::-1]

        # collect output
        res = []
        for c in components_ranked:
            if z_max[c] < threshold:
                break
            z_epochs = z.x[:, c]
            idx = np.flatnonzero(z_epochs >= threshold)
            rank = np.argsort(z_epochs[idx])[::-1]
            res.append((c, z_max[c], idx[rank]))

        if len(res) == 0:
            wx.MessageBox("No rare events were found.", "No Rare Events Found", style=wx.ICON_INFORMATION)
            return

        # format output
        doc = fmtxt.Section("Rare Events")
        doc.add_paragraph(f"Components that disproportionally affect a small number of epochs (z-scored peak-to-peak > {threshold:g}). Epochs are ranked by peak-to-peak.")
        doc.append(fmtxt.linebreak)
        for c, ft, epochs in res:
            doc.append(_HASH_CHAR[self.doc.accept[c]])
            doc.append(f" {c} ({ft:.1f}):  ")
            doc.append(fmtxt.delim_list(fmtxt.Link(self.doc.epoch_labels[e], f'component:{c} epoch:{e}') for e in epochs))
            doc.append(fmtxt.linebreak)
        InfoFrame(self, "Rare Events", doc, 500)

    def OnUseAsCardiacReference(self, event):
        reference = event.EventObject.i_comp
        dlg = CardiacReferenceDialog(self, reference)
        rcode = dlg.ShowModal()
        if rcode != wx.ID_OK:
            dlg.Destroy()
            return
        parameters = dlg.get_parameters()
        dlg.StoreConfig()
        dlg.Destroy()
        self.ShowCardiacCandidates(reference, **parameters)

    def ShowCardiacCandidates(
            self,
            reference: int,
            tstart: float = TSTART_DEFAULT,
            tstop: float = TSTOP_DEFAULT,
            min_interval: float = MIN_INTERVAL_DEFAULT,
            threshold: float = PEAK_THRESHOLD_DEFAULT,
            min_variance: float = _CARDIAC_MIN_VARIANCE_DEFAULT,
    ):
        """Find and display components that follow the heartbeat of a reference component (separate from :class:`CardiacReferenceDialog` for testing)

        Parameters
        ----------
        reference
            Component with a clearly recognizable heartbeat.
        tstart
            Start of the window around each heartbeat [s].
        tstop
            End of the window around each heartbeat [s].
        min_interval
            Minimum interval between heartbeats [s].
        threshold
            Minimum prominence of a peak in the reference component to count as a heartbeat
            [SD of the reference component].
        min_variance
            Minimum proportion of a component's variance that is time-locked to the
            heartbeat for the component to be listed [%].
        """
        try:
            result = peak_locked_sources(self.doc.source_segments(), reference, self.doc.sources.time.tstep, tstart, tstop, min_interval, threshold)
        except ValueError as error:
            wx.MessageBox(str(error), "Use as Cardiac Reference", style=wx.ICON_WARNING)
            return
        candidates = [c for c in np.argsort(result.explained)[::-1] if c != reference and result.explained[c] >= min_variance / 100 and result.score[c] >= _CARDIAC_MIN_SCORE]

        # format output
        doc = fmtxt.Section("Cardiac Candidates")
        doc.add_paragraph(f"Components with activity that is time-locked to the heartbeats in component #{reference}. Heartbeats are peaks in #{reference} that exceed {threshold:g} SD and are at least {min_interval:g} s apart. Components are ranked by the proportion of their variance that is time-locked to the heartbeat (the variance of the peak-locked average relative to the total variance across heartbeats). The score is the same variance relative to what is expected for a component that is unrelated to the heartbeat (~1 for an unrelated component); it grows with the number of heartbeats, so in a long recording even a small trace of the heartbeat reaches a high score. The plots show the peak-locked average (black) with the standard deviation of single heartbeats around it (gray): a component that is dominated by the heartbeat has an average that stands out from the band, whereas a component that merely contains a trace of it has an average buried in the band.")
        desc = f"{result.n_beats} heartbeats"
        if result.n_beats < result.n_peaks:
            desc += f" ({result.n_peaks} detected; the {tstart:g} - {tstop:g} s window extends past the data for the others)"
        if len(result.intervals):
            median = np.median(result.intervals)
            irregular = np.mean(np.abs(result.intervals - median) > 0.25 * median)
            desc += f"; median interval {median:.2f} s ({60 / median:.0f} bpm), {irregular:.0%} of intervals deviate from the median by more than 25%"
            if irregular > 0.1:
                desc += "; heartbeat detection may be unreliable, check the peak threshold and the minimum interval"
        doc.add_paragraph(desc + '.')

        def add_row(table: fmtxt.Table, component: int):
            topomaps = _component_maps_image(self.doc.components_by_type, component)
            # peak-locked average with the spread of single heartbeats
            evoked = result.evoked[component]
            sd = result.sd[component]
            figure = matplotlib.figure.Figure(figsize=(3, 1))
            canvas = FigureCanvasAgg(figure)
            axes = figure.add_axes((0.03, 0.25, 0.94, 0.72))
            axes.fill_between(result.time, evoked - sd, evoked + sd, color='0.8', lw=0)
            axes.plot(result.time, evoked, color='k', lw=1)
            axes.axvline(0, color='r', lw=0.5)
            axes.axhline(0, color='0.5', lw=0.5)
            axes.set_xlim(tstart, tstop)
            axes.set_xticks([tstart, 0, tstop])
            axes.set_yticks([])
            axes.tick_params(labelsize=7)
            for side in ('top', 'right', 'left'):
                axes.spines[side].set_visible(False)
            average = fmtxt.Image(f'#{component} peak-locked average', 'png')
            canvas.print_png(average)
            # description
            desc = fmtxt.FMText([_HASH_CHAR[self.doc.accept[component]], fmtxt.Link(f"{component}", f'component:{component}'), fmtxt.linebreak, f"{result.explained[component]:.0%} of variance", fmtxt.linebreak, f"score {result.score[component]:.0f}"])
            table.cells(topomaps, desc, average)

        section = doc.add_section("Reference")
        table = fmtxt.Table('lll', rules=False)
        section.add_paragraph(table)
        add_row(table, reference)

        section = doc.add_section("Candidates")
        criteria = f"at least {min_variance:g}% of the variance time-locked to the heartbeat and a score of at least {_CARDIAC_MIN_SCORE:g}"
        if not candidates:
            section.add_paragraph(f"No other component has {criteria}.")
        else:
            if len(candidates) > _CARDIAC_MAX_ROWS:
                section.add_paragraph(f"Showing the {_CARDIAC_MAX_ROWS} highest-ranking of {len(candidates)} components with {criteria}.")
            table = fmtxt.Table('lll', rules=False)
            section.add_paragraph(table)
            for component in candidates[:_CARDIAC_MAX_ROWS]:
                add_row(table, component)
        InfoFrame(self, f"Cardiac Candidates for #{reference}", doc, 600)

    def OnFindBadChannels(self, event):
        dlg = FindBadChannelsDialog(self, self.doc.components_by_type)
        rcode = dlg.ShowModal()
        if rcode != wx.ID_OK:
            dlg.Destroy()
            return
        smoothness = dlg.get_smoothness()
        parameters = dict(
            gap_ratio=float(dlg.gap_ratio.GetValue()),
            min_components=int(dlg.min_components.GetValue()),
            min_consistency=float(dlg.min_consistency.GetValue()),
            channel_ratio=float(dlg.channel_ratio.GetValue()),
        )
        dlg.StoreConfig()
        dlg.Destroy()
        self.ShowBadChannels(smoothness, **parameters)

    def ShowBadChannels(
            self,
            smoothness: dict[str, float] = None,
            gap_ratio: float = GAP_RATIO_DEFAULT,
            min_components: int = MIN_COMPONENTS_DEFAULT,
            min_consistency: float = CONSISTENCY_DEFAULT,
            channel_ratio: float = _CHANNEL_RATIO_DEFAULT,
    ):
        """Find and display bad channels (separate from :class:`FindBadChannelsDialog` for testing)

        Parameters
        ----------
        smoothness
            ``{ch_type: threshold}`` for the channel types to analyze; channel types that are
            missing are skipped. If unspecified, the default types and thresholds are used.
        gap_ratio
            Maximum relative weight for a channel to count as a gap (see
            :func:`find_channel_gaps`).
        min_components
            Minimum number of components in which a channel needs to be a gap.
        min_consistency
            Minimum fraction of the testable components in which a channel needs to be a gap.
        channel_ratio
            For the unrelated screen for components loading on a single channel: minimum ratio
            between the largest and the second largest channel weight in a component map.
        """
        import seaborn  # lazy: pulls in ipywidgets/IPython/statsmodels, ~10% of GUI import time

        nc_before = neighbor_correlation(concatenate(self.doc.epochs_ndvar))
        if self.doc.accept.all():
            nc_after = None
        else:
            epochs = self.doc.as_ndvar(self.doc.apply(self.doc.epochs))
            nc_after = neighbor_correlation(concatenate(epochs))

        # Find channels that are missing from component maps
        gap_results, skipped = self.doc.channel_gaps(smoothness, gap_ratio, min_components, min_consistency)

        # Flat channels
        flat = self.doc.flat_channels()

        # Find ICA components that load on a single channel
        candidates = self.doc.single_channel_components(channel_ratio, flat)

        # for the summary window, opened through the link in the report
        self._bad_channel_results = [((), *bad_channel_evidence(candidates, gap_results, flat))]

        # format output
        doc = fmtxt.Section("Bad Channels")
        if self.doc.bad_channels_callback is not None:
            doc.add_paragraph(fmtxt.Link("Select channels to mark as bad…", _BAD_CHANNELS_URL))

        # Neighbor correlation map
        section = doc.add_section("Neighbor correlation")
        section.add_paragraph("Correlation of each channel with the average of its neighbors. A channel that does not record brain signal stands out as a local minimum.")
        for nc, desc in [[nc_before, 'raw data'], [nc_after, 'cleaned']]:
            if nc is None:
                continue
            figure = matplotlib.figure.Figure(figsize=(4, 3))
            axes = figure.add_axes((0.1, 0.1, .7, 0.8))
            p = plot.Topomap(nc, axes=axes, vmax=1, interpolation='linear', axtitle=desc)
            p.plot_colorbar(right_of=axes, ticks=3)
            image = fmtxt.Image(f'Neighbor correlation {desc}', 'jpg')
            canvas = FigureCanvasAgg(figure)
            canvas.print_jpeg(image)
            section.append(image)

        # Flat channels
        section = doc.add_section("Flat channels")
        section.add_paragraph(f"Channels whose standard deviation is below {', '.join(f'{threshold:g} ({ch_type})' for ch_type, threshold in FLAT_DEFAULT.items())}. A flat EEG channel can be the reference, which is not defective.")
        if flat:
            section.add_paragraph(', '.join(f"{ch_name} ({ch_type})" for ch_name, ch_type in flat))
        else:
            section.add_paragraph("No flat channel.")

        # Channels missing from component maps
        self._AddChannelGapSection(doc, gap_results, skipped, gap_ratio, min_components, min_consistency)

        # Candidate components
        section = doc.add_section("Components loading on a single channel")
        section.add_paragraph([f"Components whose largest channel weight exceeds the second largest by a factor of {channel_ratio:g}, ranked by the share of the channel's variance that is due to the component (i.e., likely due to channel-specific noise). The histogram shows the distribution across epochs of the component's peak loading: a permanently defective channel loads on every epoch, whereas an intermittent artifact concentrates near zero with a few large outliers and may be better addressed through epoch rejection. ", fmtxt.symbol('Var', 'ch'), " is the share of the channel's variance that is due to the component, and ", fmtxt.symbol('R', 'n'), " is the channel's neighbor correlation."])
        table = fmtxt.Table('lll', rules=False)
        components_of = {name: components for _, components in self.doc.components_by_type for name in components.sensor.names}
        for component, ch_name, variance_fraction in candidates:
            # plot the component map of the channel's type
            figure = matplotlib.figure.Figure(figsize=(1, 1))
            canvas = FigureCanvasAgg(figure)
            axes = figure.add_subplot()
            plot.Topomap(components_of[ch_name][component], axes=axes, interpolation='linear')
            image = fmtxt.Image(f'#{component}', 'jpg')
            canvas.print_jpeg(image)

            # Text desc
            component_link = fmtxt.Link(f"#{component}", f'component:{component}')
            desc = [ch_name, fmtxt.linebreak, component_link, fmtxt.linebreak, fmtxt.eq('Var', 100 * variance_fraction, 'ch', fmt='%.0f%%')]
            if ch_name in nc_before.sensor.channel_idx:  # the neighbor correlation map covers the primary channel type
                desc += [fmtxt.linebreak, fmtxt.eq('R', nc_before[ch_name], 'n', fmt='%.2f')]
            desc = fmtxt.FMText(desc)

            # Loadings: the component's peak loading in each epoch
            max_loadings = self.doc.sources[:, component].extrema('time').abs().x
            binrange = [0, max_loadings.max()]
            figure = matplotlib.figure.Figure(figsize=(2, 1))
            canvas = FigureCanvasAgg(figure)
            axes = figure.add_subplot()
            seaborn.histplot(max_loadings, binrange=binrange, bins=40, ax=axes)
            histogram = fmtxt.Image(f'#{component}', 'jpg')
            canvas.print_jpeg(histogram)

            table.cells(image, desc, histogram)
        section.add_paragraph(table)

        InfoFrame(self, "Bad Channels", doc, 500)

    def _AddChannelGapSection(
            self,
            doc: fmtxt.Section,
            gap_results: Sequence[tuple[NDVar, ChannelGapResult]],
            skipped: Sequence[tuple[str, str]],
            gap_ratio: float,
            min_components: int,
            min_consistency: float,
    ):
        """Report channels whose weight is ~0 in multiple components with a uniform neighborhood

        Parameters
        ----------
        doc
            Report to add the section to.
        gap_results
            ``(components, result)`` for each channel type that was analyzed.
        skipped
            ``(ch_type, reason)`` for each channel type that was not analyzed.
        gap_ratio
            Gap ratio that was used, for describing the analysis.
        min_components
            Minimum number of components that was used, for describing the analysis.
        min_consistency
            Minimum consistency that was used, for describing the analysis.
        """
        section = doc.add_section("Channels missing from component maps")
        section.add_paragraph(f"A channel that does not record signal appears as a gap in component maps: its weight is ≤ ~0 (less than {gap_ratio:g} times the average of its neighbors) where its neighbors carry a strong field of uniform polarity. Channels listed here show such a gap in at least {min_components} components with a realistic field pattern, and in at least {min_consistency:.0%} of the components in which they could be evaluated.")
        section.add_paragraph("Channels that are already excluded as bad are not part of the decomposition and can not be evaluated here.")
        if skipped:
            section.add_paragraph(f"Not analyzed: {'; '.join(f'{ch_type} ({reason})' for ch_type, reason in skipped)}.")

        for components, result in gap_results:
            n_solid = result.solid.sum()
            sub_section = section.add_section(f"{result.ch_type}: {n_solid} of {len(result.solid)} components with a realistic field pattern")
            if not n_solid:
                sub_section.add_paragraph("No component qualifies; lower the smoothness threshold to analyze this channel type.")
                continue
            sensor = components.get_dim('sensor')
            marks = [channel.name for channel in result.channels]

            # Overview: fraction of testable components in which each channel is a gap
            figure = matplotlib.figure.Figure(figsize=(4, 3))
            axes = figure.add_axes((0.1, 0.1, .7, 0.8))
            consistency = NDVar(result.consistency, (sensor,), 'consistency')
            p = plot.Topomap(consistency, axes=axes, vmin=0, vmax=1, mark=marks, mcolor='yellow', **TOPO_ARGS)
            p.plot_colorbar(right_of=axes, ticks=3)
            image = fmtxt.Image(f'Gaps {result.ch_type}', 'jpg')
            canvas = FigureCanvasAgg(figure)
            canvas.print_jpeg(image)
            sub_section.append(image)

            n_never_testable = np.sum(result.n_testable == 0)
            if n_never_testable:
                sub_section.add_paragraph(f"{n_never_testable} channels could not be evaluated (no component with a salient neighborhood of uniform polarity).")
            if not result.channels:
                sub_section.add_paragraph("No channel is missing from the component maps.")
                continue
            if len(result.channels) > _GAP_MAX_ROWS:
                sub_section.add_paragraph(f"Showing the {_GAP_MAX_ROWS} strongest of {len(result.channels)} channels.")
            table = fmtxt.Table('ll', rules=False)
            sub_section.add_paragraph(table)
            for channel in result.channels[:_GAP_MAX_ROWS]:
                # Component with the clearest gap
                figure = matplotlib.figure.Figure(figsize=(1, 1))
                canvas = FigureCanvasAgg(figure)
                axes = figure.add_subplot()
                plot.Topomap(components[channel.gap_components[0]], axes=axes, mark=[channel.name], mcolor='yellow', **TOPO_ARGS)
                image = fmtxt.Image(channel.name, 'jpg')
                canvas.print_jpeg(image)
                # Text desc: which components show the gap, and which don't
                n_gaps = len(channel.gap_components)
                desc = [channel.name, f" (gap {channel.gap:.2f})", fmtxt.linebreak]
                desc += [f"{n_gaps} gap{'s' if n_gaps > 1 else ''}: ", _component_links(channel.gap_components), fmtxt.linebreak]
                if channel.no_gap_components:
                    desc += [f"{len(channel.no_gap_components)} no gap: ", _component_links(channel.no_gap_components)]
                table.cells(image, fmtxt.FMText(desc))

    def ShowBadChannelSummary(self) -> BadChannelSummaryFrame:
        """Open the window for selecting which of the channels found by :meth:`ShowBadChannels` to mark as bad

        The same window as Bad-Chs in the pipeline GUI, restricted to this recording. Shows
        the channels found by the last :meth:`ShowBadChannels`, or, before any report, the
        channels found with the default settings.
        """
        if self._bad_channel_results is None:
            gap_results, _ = self.doc.channel_gaps()
            flat = self.doc.flat_channels()
            self._bad_channel_results = [((), *bad_channel_evidence(self.doc.single_channel_components(flat=flat), gap_results, flat))]
        frame = BadChannelSummaryFrame(self, self._bad_channel_results, (), self.AddBadChannels)
        frame.Show()
        return frame

    def AddBadChannels(
            self,
            additions: Additions,
            recompute: bool,
    ) -> None:
        """Add channels to the bad channels of the host application

        Only available when the GUI was opened by an application that can write bad channels
        (i.e., when :attr:`Document.bad_channels_callback` is set). Since the ICA was computed
        with these channels included, it is invalidated by this and the GUI is closed.

        Parameters
        ----------
        additions
            ``[(combo, names), ...]`` as the summary window's apply callback supplies it; the
            combos are ignored, because the ICA GUI shows a single recording.
        recompute
            Queue the new ICA decomposition right away.
        """
        callback = self.doc.bad_channels_callback
        if callback is None:
            return
        callback([name for _, names in additions for name in names], recompute)
        # force close: the ICA is invalid, so saving component selection would be pointless
        frame = self if self.owns_file else self.Parent
        frame.Close(True)

    def OnPlotButterfly(self, event):
        self.PlotConditionAverages(self)

    def OnPlotGrandAverage(self, event):
        self.PlotEpochButterfly()

    def OnPlotPSD(self, event):
        self.PlotPSD()

    def OnSetButterflyBaseline(self, event):
        self.butterfly_baseline = event.GetId()

    def PlotConditionAverages(self, parent):
        "Prompt for model and plot condition averages"
        factors = [n for n, v in self.doc.ds.items() if
                   isinstance(v, Factor)]
        if len(factors) == 0:
            wx.MessageBox("The dataset that describes the epochs does not "
                          "contain any Factors that could be used to plot the "
                          "data by condition.", "No Factors in Dataset",
                          style=wx.ICON_ERROR)
            return
        elif len(factors) == 1:
            default = factors[0]
        else:
            default = self.last_model or factors[0]
        msg = f"Specify the model (available factors: {', '.join(factors)})"

        plot_model = None
        dlg = wx.TextEntryDialog(parent, msg, "Plot by Condition", default)
        while plot_model is None:
            if dlg.ShowModal() == wx.ID_OK:
                value = dlg.GetValue()
                use = [s.strip() for s in value.replace(':', '%').split('%')]
                invalid = [f for f in use if f not in factors]
                if invalid:
                    wx.MessageBox("The following are not valid factor names: %s"
                                  % (', '.join(invalid)), "Invalid Entry",
                                  wx.ICON_ERROR)
                else:
                    plot_model = '%'.join(use)
            else:
                dlg.Destroy()
                return
        dlg.Destroy()
        self.last_model = value

        ds = self.doc.ds.aggregate(plot_model, drop_bad=True)
        titles = [' '.join(ds[i, f] for f in use) + ' (n=%i)' % ds[i, 'n'] for
                  i in range(ds.n_cases)]
        self._PlotButterfly(ds['epochs'], titles)

    def PlotEpochButterfly(self, i_epoch: int = None):
        if i_epoch is None:
            self._PlotButterfly(self.doc.epochs.average(), "Epochs Average")
        else:
            name = f"Epoch {self.doc.epoch_labels[i_epoch]}"
            self._PlotButterfly(self.doc.epochs[i_epoch], name)

    def _PlotButterfly(self, epoch, title):
        n_types = len(self.doc.components_by_type)
        if n_types > 1:
            self._PlotButterflyMultiType(epoch, title)
            return
        original = self.doc.as_ndvar(epoch)
        clean = self.doc.as_ndvar(self.doc.apply(epoch))
        if self.butterfly_baseline == ID.BASELINE_CUSTOM:
            if original.time.tmin >= 0:
                wx.MessageBox(f"The data displayed does not have a baseline period (tmin={original.time.tmin}). Change the baseline through the Tools menu.", "No Baseline Period", style=wx.ICON_ERROR)
                return
            original -= original.mean(time=(None, 0))
            clean -= clean.mean(time=(None, 0))
        elif self.butterfly_baseline == ID.BASELINE_GLOABL_MEAN:
            original -= self.doc.global_mean
            clean -= self.doc.global_mean

        if original.has_case:
            if isinstance(title, str):
                title = repeat(title, len(original))
            vmax = 1.1 * max(abs(original.min()), original.max())
            for data, title_ in zip(zip(original, clean), title):
                plot.TopoButterfly(data, vmax=vmax, title=title_, axtitle=("Original", "Cleaned"))
        else:
            plot.TopoButterfly([original, clean], title=title, axtitle=("Original", "Cleaned"))

    def _PlotButterflyMultiType(self, epoch, title):
        """Multi-channel-type butterfly: normalized overlay + per-type side-by-side topomaps."""
        # Extract per-type NDVars from original and cleaned epochs
        cleaned_epoch = self.doc.apply(epoch)
        orig_by_type = []
        clean_by_type = []
        for ch_type, _ in self.doc.components_by_type:
            ndvar_kw = {'data': ch_type, **self.doc._ndvar_args}
            if isinstance(epoch, mne.BaseEpochs):
                o = load.mne.epochs_ndvar(epoch, **ndvar_kw)
                c = load.mne.epochs_ndvar(cleaned_epoch, **ndvar_kw)
            else:
                o = load.mne.evoked_ndvar(epoch, **ndvar_kw)
                c = load.mne.evoked_ndvar(cleaned_epoch, **ndvar_kw)
            orig_by_type.append((ch_type, o))
            clean_by_type.append((ch_type, c))
        # Apply baseline correction
        if self.butterfly_baseline == ID.BASELINE_CUSTOM:
            if orig_by_type[0][1].time.tmin >= 0:
                wx.MessageBox(f"The data displayed does not have a baseline period (tmin={orig_by_type[0][1].time.tmin}). Change the baseline through the Tools menu.", "No Baseline Period", style=wx.ICON_ERROR)
                return
            orig_by_type = [(ct, o - o.mean(time=(None, 0))) for ct, o in orig_by_type]
            clean_by_type = [(ct, c - c.mean(time=(None, 0))) for ct, c in clean_by_type]
        # Build color dict: {sensor_name: type_color}
        color = {name: CH_TYPE_COLORS.get(ch_type, 'k') for ch_type, o in orig_by_type for name in o.sensor.names}

        has_case = orig_by_type[0][1].has_case
        if has_case:
            n_cases = orig_by_type[0][1].x.shape[0]
            if isinstance(title, str):
                title_iter = repeat(title, n_cases)
            else:
                title_iter = title
            for i, title_ in zip(range(n_cases), title_iter):
                y = [[o.sub(case=i) for _, o in orig_by_type], [c.sub(case=i) for _, c in clean_by_type]]
                plot.TopoButterfly(y, color=color, interpolation='linear', title=title_, axtitle=("Original", "Cleaned"))
        else:
            y = [[o for _, o in orig_by_type], [c for _, c in clean_by_type]]
            plot.TopoButterfly(y, color=color, interpolation='linear', title=title, axtitle=("Original", "Cleaned"))

    def PlotPSD(self):
        ds_original = Dataset({'psd': self.doc.as_ndvar(self.doc.epochs).fft().mean('sensor')})
        ds_original[:, 'data'] = 'Source'
        ds_clean = Dataset({'psd': self.doc.as_ndvar(self.doc.apply(self.doc.epochs)).fft().mean('sensor')})
        ds_clean[:, 'data'] = 'Cleaned'
        ds = combine((ds_original, ds_clean))
        colors = {'Source': 'red', 'Cleaned': 'blue'}
        plot.UTSStat('psd', 'data', data=ds, error=np.std, w=8, title="Spectrum (±1 STD)", colors=colors)


class Frame(NavigableFrame, SharedToolsMenu, FileFrame):
    """GUI for selecting ICA components

    * Click on component source time courses or topographies to select/deselect.
    * Right-click for a context-menu.

    *Keyboard shortcuts* in addition to the ones in the menu:

    =========== ============================================================
    Key         Effect
    =========== ============================================================
    arrows      scroll through components/epochs
    alt+arrows  scroll to beginning/end
    t           topomap plot of the component under the pointer
    a           array-plot of the source time course of the component
    f           plot the frequency spectrum for the component under the
                pointer
    b           butterfly plot of the original and cleaned data (of the
                epoch under the pointer, or of the grand average if the
                pointer is over other elements)
    B           Butterfly plot of condition averages
    =========== ============================================================
    """
    _doc_name = 'component selection'
    _title = 'Select Components'
    _wildcard = "ICA fiff file (*-ica.fif)|*.fif"

    def __init__(
            self,
            model: Model,
            parent: wx.Frame = None,
            pos: tuple[int, int] = None,
            size: tuple[int, int] = None,
    ):
        FileFrame.__init__(self, parent, pos, size, model)
        SharedToolsMenu.__init__(self)

        # prepare canvas
        self.canvas = FigureCanvasPanel(self)
        self.figure = self.canvas.figure
        self.figure.subplots_adjust(0, 0, 1, 1, 0, 0)
        self.figure.set_facecolor('white')

        # scrollbars: horizontal = epochs, vertical = components
        self.scrollbar_h = wx.ScrollBar(self, style=wx.SB_HORIZONTAL)
        self.scrollbar_h.Bind(wx.EVT_SCROLL, self.OnScrollH)
        self.scrollbar_v = wx.ScrollBar(self, style=wx.SB_VERTICAL)
        self.scrollbar_v.Bind(wx.EVT_SCROLL, self.OnScrollV)
        sizer = wx.FlexGridSizer(2, 2, 0, 0)
        sizer.AddGrowableCol(0)
        sizer.AddGrowableRow(0)
        sizer.Add(self.canvas, 0, wx.EXPAND)
        sizer.Add(self.scrollbar_v, 0, wx.EXPAND)
        sizer.Add(self.scrollbar_h, 0, wx.EXPAND)
        sizer.Add((0, 0))
        self.SetSizer(sizer)

        # attributes
        self.topo_frame = None
        self._event_artists = []  # handles for current event markers
        self.n_comp_actual = self.n_comp = self.config.ReadInt('layout_n_comp', 10)
        self.n_comp_in_ica = len(self.doc.components)
        self.i_first = 0
        self.n_epochs = self.config.ReadInt('layout_n_epochs', 20)
        self.i_first_epoch = 0
        self.pad_time = 0
        self.n_epochs_in_data = len(self.doc.sources)
        self.source_scale = self.config.ReadFloat('source_scale', 1)
        self.range_scale = self.config.ReadFloat('range_scale', 1)
        self._marked_component_i = None
        self._marked_component_h = None
        self._marked_epoch_i = None
        self._marked_epoch_h = None
        self.show_range = True

        # Toolbar
        tb = self.InitToolbar(can_open=False)
        tb.AddSeparator()
        self.AddNavigationButtons(tb, up_down=True)
        tb.AddSeparator()
        button = wx.Button(tb, wx.ID_ANY, "Topographies")
        button.Bind(wx.EVT_BUTTON, self.OnShowTopos)
        tb.AddControl(button)
        SharedToolsMenu.AddToolbarButtons(self, tb)

        # events color-by dropdown (continuous data only)
        self._events_colorby = None
        self._t_column = None
        if self.doc.continuous and self.doc.events is not None:
            events = self.doc.events
            self._t_column = 'onset' if 'onset' in events else 'time' if 'time' in events else None
            if self._t_column is None:
                raise ValueError("events Dataset has no time column; expected an 'onset' or 'time' column to place events on the timeline")
            factor_cols = [k for k, v in events.items() if isinstance(v, Factor)]
            if factor_cols:
                self._events_colorby = factor_cols[0]
                tb.AddSeparator()
                tb.AddControl(wx.StaticText(tb, label="Color events by:"))
                choice = wx.Choice(tb, choices=factor_cols)
                choice.SetSelection(0)
                choice.Bind(wx.EVT_CHOICE, self.OnColorByChoice)
                tb.AddControl(choice)

        tb.AddStretchableSpace()
        self.InitToolbarTail(tb)
        tb.Realize()

        # event bindings
        self.doc.callbacks.subscribe('case_change', self.CaseChanged)
        self.canvas.mpl_connect('key_release_event', self.OnCanvasKey)
        # re-Bind mouse click
        self.canvas.Unbind(wx.EVT_LEFT_DOWN)
        self.canvas.Bind(wx.EVT_LEFT_DOWN, self.OnLeftDown)
        self.canvas.Unbind(wx.EVT_RIGHT_DOWN)
        self.canvas.Bind(wx.EVT_RIGHT_DOWN, self.OnRightDown)

        self._plot()
        self.UpdateTitle()

    def _get_source_data(self):
        "Return ``(source_data, epoch-labels)`` tuple for current page"
        n_comp = self.n_comp
        n_comp_actual = self.n_comp_actual
        epoch_index = slice(self.i_first_epoch, self.i_first_epoch + self.n_epochs)
        data = self.doc.sources.sub(case=epoch_index, component=slice(self.i_first, self.i_first + n_comp))
        y = data.get_data(('component', 'case', 'time')).reshape((n_comp_actual, -1))
        # scale around the source mean (arithmetic always creates a new array), then offset by row
        mean = self.doc.source_mean[self.i_first: self.i_first + n_comp_actual, None]
        y = (y - mean) * (self.source_scale / SOURCE_UNITS_PER_ROW)
        start = n_comp - 1 + self.show_range
        stop = -1 + (n_comp - n_comp_actual) + self.show_range
        y += np.arange(start, stop, -1)[:, None]
        # pad epoch labels for x-axis
        epoch_labels = self.doc.epoch_labels[epoch_index]
        if len(epoch_labels) < self.n_epochs:
            epoch_labels += ('',) * (self.n_epochs - len(epoch_labels))
        return y, epoch_labels

    def _pad(self, y):
        "Pad time-axis when data contains fewer epochs than the x-axis"
        if self.pad_time:
            return np.pad(y, (0, self.pad_time), 'constant')
        else:
            return y

    def _get_raw_range(self):
        epoch_index = slice(self.i_first_epoch, self.i_first_epoch + self.n_epochs)
        y_min = self._pad(self.doc.pre_ica_min[epoch_index].x.ravel() * self.range_scale)
        y_max = self._pad(self.doc.pre_ica_max[epoch_index].x.ravel() * self.range_scale)
        return y_min, y_max

    def _get_clean_range(self):
        epoch_index = slice(self.i_first_epoch, self.i_first_epoch + self.n_epochs)
        epochs = self.doc.epochs[epoch_index]
        y_clean = self.doc.as_ndvar(self.doc.apply(epochs))
        y_min = y_clean.min('sensor').x.ravel()
        y_max = y_clean.max('sensor').x.ravel()
        scale = self.range_scale / self.doc.pre_ica_range_scale
        y_min *= scale
        y_max *= scale
        return self._pad(y_min), self._pad(y_max)

    def _plot(self):
        # partition figure
        self.figure.clf()
        figheight = self.figure.get_figheight()
        n_comp = self.n_comp
        # make sure there are no empty lines
        if self.i_first and self.n_comp_in_ica - self.i_first < n_comp:
            self.i_first = max(0, self.n_comp_in_ica - n_comp)
        # further layout-relevant properties
        n_comp_actual = min(self.n_comp_in_ica - self.i_first, n_comp)
        self.n_comp_actual = n_comp_actual
        elen = len(self.doc.sources.time)

        # layout
        n_rows = n_comp + self.show_range
        axheight = 1 / (n_rows + 0.5)  # 0.5 = bottom space for epoch labels

        # topomaps: n_types per row, each with height=axheight and square aspect
        ax_size_in = axheight * figheight
        axwidth = ax_size_in / self.figure.get_figwidth()
        n_types = len(self.doc.components_by_type)
        self.topo_plots = []   # list of lists: [row_i][type_j] → AxTopomap
        self.topo_labels = []
        for i in range(n_comp_actual):
            i_comp = self.i_first + i
            row_topos = []
            for j, (ch_type, comp_ndvar) in enumerate(self.doc.components_by_type):
                ax_left = (j + 0.5) * axwidth
                ax = self.figure.add_axes((ax_left, 1 - (i + 1) * axheight, axwidth, axheight))
                layers = AxisData([DataLayer(comp_ndvar[i_comp], PlotType.IMAGE)])
                p = AxTopomap(ax, layers, **TOPO_ARGS)
                ax.i = i
                ax.i_comp = i_comp
                row_topos.append(p)
            # component label to the left of the first topo
            text = row_topos[0].ax.text(0, 0.5, "# %i" % i_comp, va='center', ha='right', color='k')
            self.topo_plots.append(row_topos)
            self.topo_labels.append(text)

        # source time course data
        y, _ = self._get_source_data()

        # axes: time course starts after all topo columns + half-width label margin
        left = (n_types + 0.5) * axwidth
        bottom = 1 - n_rows * axheight
        xticks, xtick_labels = self._xticks_labels()
        ax = self.figure.add_axes((left, bottom, 1 - left, 1 - bottom), frameon=False, yticks=(), xticks=xticks, xticklabels=xtick_labels)
        ax.tick_params(bottom=False)
        ax.i = -1
        ax.i_comp = None
        if self.doc.continuous:
            ax.set_xlabel("Time (s)")

        # store canvas before plotting lines
        self.canvas.draw()

        # plot epochs
        self.lines = ax.plot(y.T, color=LINE_COLOR[True], clip_on=False)
        # line color
        reject_color = LINE_COLOR[False]
        for i in range(n_comp_actual):
            if not self.doc.accept[i + self.i_first]:
                self.lines[i].set_color(reject_color)
        # data pre/post range
        if self.show_range:
            pre_color = UNAMBIGUOUS_COLORS['orange']
            post_color = UNAMBIGUOUS_COLORS['bluish green']
            ax.text(-10, 0.1, 'Range: Raw', va='bottom', ha='right', color=pre_color)
            ax.text(-10, -0.1, 'Cleaned', va='top', ha='right', color=post_color)
            # raw
            ys_raw = self._get_raw_range()
            self.y_range_pre_lines = [ax.plot(yi, color=pre_color, clip_on=False)[0] for yi in ys_raw]
            # cleaned
            ys_clean = self._get_clean_range()
            self.y_range_post_lines = [ax.plot(yi, color=post_color, clip_on=False)[0] for yi in ys_clean]
        # axes limits: one row per component (and one for the range), independent of the scales
        self.ax_tc_ylim = (-0.5, n_rows - 0.5)
        ax.set_ylim(self.ax_tc_ylim)
        ax.set_xlim((0, y.shape[1]))
        # epoch / second demarcation
        if self.doc.continuous:
            demarc = dict(ls='-', c=(0.85, 0.85, 0.85), lw=0.5)
        else:
            demarc = dict(ls='--', c='k')
        for x in range(elen, elen * self.n_epochs, elen):
            ax.axvline(x, **demarc)

        self.ax_tc = ax
        self._draw_events()
        self.canvas.draw()
        self._update_scrollbars()

    def _plot_update_raw_range(self):
        y_min, y_max = self._get_raw_range()
        for line, data in zip(self.y_range_pre_lines, (y_min, y_max)):
            line.set_ydata(data)

    def _plot_update_clean_range(self):
        y_min, y_max = self._get_clean_range()
        for line, data in zip(self.y_range_post_lines, (y_min, y_max)):
            line.set_ydata(data)

    def _xticks_labels(self):
        "Return ``(xticks, labels)`` for the source time-course axes by mode"
        elen = len(self.doc.sources.time)
        if self.doc.continuous:
            # one tick per 1-s window boundary, labeled with absolute seconds
            step = max(1, int(ceil(self.n_epochs / 12)))  # cap visible ticks
            ks = range(0, self.n_epochs + 1, step)
            xticks = [k * elen for k in ks]
            labels = [str(self.i_first_epoch + k) for k in ks]
        else:
            labels = list(self.doc.epoch_labels[self.i_first_epoch:self.i_first_epoch + self.n_epochs])
            if len(labels) < self.n_epochs:
                labels += [''] * (self.n_epochs - len(labels))
            xticks = np.arange(elen / 2, elen * self.n_epochs, elen)
        return xticks, labels

    def _draw_events(self):
        "Draw event markers on the bottom amplitude row (continuous data only)"
        for h in self._event_artists:
            try:
                h.remove()
            except ValueError:
                pass
        self._event_artists = []
        events = self.doc.events
        if not self.doc.continuous or events is None:
            return

        elen = len(self.doc.sources.time)
        x_max = self.n_epochs * elen
        # confine markers to the bottom range row
        y0 = -0.5
        height = 1
        times = events[self._t_column].x
        has_duration = 'duration' in events
        colorby = self._events_colorby
        cell_color = {}
        if colorby and colorby in events and isinstance(events[colorby], Factor):
            factor = events[colorby]
            for k, cell in enumerate(factor.cells):
                cell_color[cell] = _EVENT_COLORS[k % len(_EVENT_COLORS)]

        # each 1-s window is elen samples wide, so time t maps to x = (t - i_first_epoch) * elen
        for i in range(events.n_cases):
            t = float(times[i])
            x = (t - self.i_first_epoch) * elen
            dur = float(events['duration'].x[i]) if has_duration else 0.0
            x_end = x + dur * elen
            if x_end < 0 or x > x_max:
                continue
            color = cell_color.get(events[colorby][i], (0.5, 0.5, 0.5)) if cell_color else (0.5, 0.5, 0.5)
            if dur > 0:
                h = Rectangle((x, y0), x_end - x, height, color=color, alpha=0.4, lw=0)
                self.ax_tc.add_patch(h)
            else:
                (h,) = self.ax_tc.plot([x, x], [y0, y0 + height], color=color, alpha=0.8, lw=0.8)
            self._event_artists.append(h)

    def _update_scrollbars(self):
        self.scrollbar_h.SetScrollbar(self.i_first_epoch, self.n_epochs, self.n_epochs_in_data, self.n_epochs)
        self.scrollbar_v.SetScrollbar(self.i_first, self.n_comp, self.n_comp_in_ica, self.n_comp)

    def _event_i_comp(self, event):
        if event.inaxes:
            if event.inaxes.i_comp is None:
                i_in_axes = ceil(event.ydata + 0.5)
                if i_in_axes == 1 and self.show_range:
                    return
                i_comp = int(self.i_first + self.n_comp + self.show_range - i_in_axes)
                if i_comp < self.n_comp_in_ica:
                    return i_comp
            else:
                return event.inaxes.i_comp

    def _event_i_epoch(self, event):
        if event.inaxes is not None and event.inaxes.i_comp is None:
            i_epoch = self.i_first_epoch + int(event.xdata // len(self.doc.sources.time))
            if 0 <= i_epoch < len(self.doc.epochs):
                return i_epoch

    def CanBackward(self):
        return bool(self.i_first_epoch > 0)

    def CanDown(self):
        return bool(self.i_first + self.n_comp < self.n_comp_in_ica)

    def CanForward(self):
        return bool(self.i_first_epoch + self.n_epochs < self.n_epochs_in_data)

    def CanUp(self):
        return bool(self.i_first > 0)

    def CaseChanged(self, index):
        "Update the states of the segments on the current page"
        if isinstance(index, int):
            index = [index]
        elif isinstance(index, slice):
            start = index.start or 0
            stop = index.stop or self.doc.n_epochs
            index = range(start, stop)
        elif index.dtype.kind == 'b':
            index = np.nonzero(index)[0]

        # filter to visible components
        i_last = self.i_first + self.n_comp_actual
        index = [i_comp for i_comp in index if self.i_first <= i_comp <= i_last]
        # update line colors
        if index:
            for i_comp in index:
                self.lines[i_comp - self.i_first].set_color(LINE_COLOR[self.doc.accept[i_comp]])
            self._plot_update_clean_range()
            self.canvas.draw()

    def FindTopComponent(self, i_epoch: int, only_accepted: bool = False):
        components = self.doc.components
        sources = self.doc.sources.sub(case=i_epoch)
        if only_accepted:
            components = components.sub(component=self.doc.accept)
            sources = sources.sub(component=self.doc.accept)
        comp_power = (components ** 2).sum('sensor')
        source_power = (sources ** 2).sum('time')
        epoch_comp_power = comp_power * source_power
        top_component = epoch_comp_power.argmax()
        self.GoToComponentEpoch(component=top_component)

    def FindTopEpoch(self, i_comp: int):
        source = self.doc.sources.sub(component=i_comp)
        y = source - source.mean()
        y **= 2
        ss = y.sum('time')  # ndvar has epoch as index
        self.GoToComponentEpoch(i_comp, ss.argmax())

    def GoToComponentEpoch(self, component: int = None, epoch: int = None):
        if component is not None:
            self._marked_component_i = component
            self.SetFirstComponent(component // self.n_comp * self.n_comp)
        if epoch is not None:
            self._marked_epoch_i = epoch
            self.SetFirstEpoch(epoch // self.n_epochs * self.n_epochs)
        self.Raise()

    def MakeToolsMenu(self, menu):
        app = wx.GetApp()
        item = menu.Append(wx.ID_ANY, "Component Topographies", "Open component topography view")
        app.Bind(wx.EVT_MENU, self.OnShowTopos, item)
        menu.AppendSeparator()
        SharedToolsMenu.MakeToolsMenu(self, menu)

    def OnBackward(self, event):
        "Turn the page backward"
        self.SetFirstEpoch(self.i_first_epoch - self.n_epochs)

    def OnColorByChoice(self, event):
        factor_cols = [k for k, v in self.doc.events.items() if isinstance(v, Factor)]
        self._events_colorby = factor_cols[event.GetEventObject().GetSelection()]
        self._draw_events()
        self.canvas.draw()

    def OnScrollH(self, event):
        pos = min(self.scrollbar_h.GetThumbPosition(), max(0, self.n_epochs_in_data - 1))
        if pos != self.i_first_epoch:
            self.SetFirstEpoch(pos)

    def OnScrollV(self, event):
        pos = self.scrollbar_v.GetThumbPosition()
        if pos != self.i_first:
            self.SetFirstComponent(pos)

    def OnCanvasKey(self, event):
        if event.key is None:
            return
        elif event.key == 'alt+down':
            self.SetFirstComponent(self.n_comp_in_ica - self.n_comp)
        elif event.key == 'down':
            if self.CanDown():
                self.OnDown(None)
        elif event.key == 'alt+up':
            self.SetFirstComponent(0)
        elif event.key == 'up':
            if self.CanUp():
                self.OnUp(None)
        elif event.key == 'alt+right':
            self.SetFirstEpoch(((self.n_epochs_in_data - 1) // self.n_epochs) * self.n_epochs)
        elif event.key == 'right':
            if self.CanForward():
                self.OnForward(None)
        elif event.key == 'alt+left':
            self.SetFirstEpoch(0)
        elif event.key == 'left':
            if self.CanBackward():
                self.OnBackward(None)
        elif event.key == 'B':
            self.PlotConditionAverages(self)
        elif event.key == 'b':
            self.PlotEpochButterfly(self._event_i_epoch(event))
        elif not event.inaxes:
            return
        # component-specific plots
        i_comp = self._event_i_comp(event)
        if i_comp is None:  # source time course axes
            return
        elif event.key in 'tT':
            self.PlotCompTopomap(i_comp)
        elif event.key == 'a':
            self.PlotCompSourceArray(i_comp)
        elif event.key == 'f':
            self.PlotCompFFT(i_comp)

    def OnClose(self, event):
        if super().OnClose(event):
            self.doc.callbacks.remove('case_change', self.CaseChanged)
            self.config.WriteInt('layout_n_comp', self.n_comp)
            self.config.WriteInt('layout_n_epochs', self.n_epochs)
            self.config.WriteFloat('source_scale', self.source_scale)
            self.config.WriteFloat('range_scale', self.range_scale)
            self.config.Flush()

    def OnDown(self, event):
        "Turn the page forward in components"
        self.SetFirstComponent(self.i_first + self.n_comp)

    def OnFindTopAcceptedComponent(self, event):
        self.FindTopComponent(event.EventObject.i_epoch, only_accepted=True)

    def OnFindTopComponent(self, event):
        self.FindTopComponent(event.EventObject.i_epoch)

    def OnFindTopEpoch(self, event):
        self.FindTopEpoch(event.EventObject.i_comp)

    def OnForward(self, event):
        "Turn the page forward"
        self.SetFirstEpoch(self.i_first_epoch + self.n_epochs)

    def OnLeftDown(self, event):
        "Called by mouse clicks"
        mpl_event = self.canvas._to_matplotlib_event(event)
        i_comp = self._event_i_comp(mpl_event)
        if i_comp is None:
            return
        self.model.toggle(i_comp)

    def OnPlotCompFFT(self, event):
        self.PlotCompFFT(event.EventObject.i_comp)

    def OnPlotCompSourceArray(self, event):
        self.PlotCompSourceArray(event.EventObject.i_comp)

    def OnPlotCompTopomap(self, event):
        self.PlotCompTopomap(event.EventObject.i_comp)

    def OnPlotEpoch(self, event):
        self.PlotEpochButterfly(event.EventObject.i_epoch)

    def OnRankEpochs(self, event):
        i_comp = event.EventObject.i_comp
        source = self.doc.sources.sub(component=i_comp)
        y = source - source.mean()
        y /= y.std()
        y **= 2
        ss = y.sum('time').x  # ndvar has epoch as index

        # sort
        sort = np.argsort(ss)[::-1]

        # doc
        lst = fmtxt.List(f"Epochs SS loading in descending order for component {i_comp}")
        for i in sort:
            link = fmtxt.Link(self.doc.epoch_labels[i], f'component:{i_comp} epoch:{i}')
            lst.add_item(link + f': {ss[i]:.1f}')
        doc = fmtxt.Section(f"#{i_comp} Ranked Epochs", lst)
        InfoFrame(self, f"Component {i_comp} Epoch SS", doc, 200)

    def OnRightDown(self, event):
        mpl_event = self.canvas._to_matplotlib_event(event)
        i_comp = self._event_i_comp(mpl_event)
        i_epoch = self._event_i_epoch(mpl_event)
        if i_comp is None and i_epoch is None:
            return
        menu = self._context_menu(i_comp, i_epoch)
        self.PopupMenu(menu, event.Position)
        menu.Destroy()

    def OnSetVLim(self, event):
        dlg = YScaleDialog(self, self.n_comp, self.n_epochs, self.source_scale, self.range_scale, self.doc.continuous)
        if dlg.ShowModal() == wx.ID_OK:
            n_comp, n_epochs, self.source_scale, self.range_scale = dlg.GetValues()
            if n_comp == self.n_comp and n_epochs == self.n_epochs:
                self.SetFirstEpoch(self.i_first_epoch)  # redraw with the new scales
            else:
                self.n_comp = n_comp
                self.n_epochs = n_epochs
                self._plot()
        dlg.Destroy()

    def OnShowTopos(self, event):
        self.ShowTopos()

    def OnUp(self, event):
        "Turn the page backward in components"
        self.SetFirstComponent(self.i_first - self.n_comp)

    def OnUpdateUIOpen(self, event: wx.UpdateUIEvent) -> None:
        event.Enable(False)

    def PlotCompFFT(self, i_comp):
        plot.UTSStat(self.doc.sources.sub(component=i_comp).fft(), error=np.std, w=8, title=f"# {i_comp} Spectrum (±1 STD)", legend=False)

    def PlotCompSourceArray(self, i_comp):
        x = self.doc.sources.sub(component=i_comp)
        dim = Categorial('epoch', self.doc.epoch_labels)
        x = NDVar(x.x, (dim,) + x.dims[1:], x.info, x.name)
        plot.Array(x, w=10, h=10,
                   title='# %i' % i_comp, axtitle=False, interpolation='none')

    def PlotCompTopomap(self, i_comp):
        plot.Topomap(self.doc.components[i_comp], sensorlabels='name', axw=9, title=f'# {i_comp}')

    def SetFirstComponent(self, i_first):
        if i_first < 0:
            i_first = 0
        elif i_first >= self.n_comp_in_ica:
            i_first = self.n_comp_in_ica - 1
        n_rows = self.n_comp + self.show_range

        # marked component
        if self._marked_component_h is not None:
            self._marked_component_h.remove()
            self._marked_component_h = None
        if self._marked_component_i is not None:
            i_from_top = self._marked_component_i - i_first
            i_from_bottom = n_rows - 1 - i_from_top
            if 0 <= i_from_bottom < n_rows:
                bottom = i_from_bottom - 0.5
                self._marked_component_h = self.ax_tc.axhspan(bottom, bottom + 1, edgecolor='yellow', facecolor='yellow')

        n_comp_actual = min(self.n_comp_in_ica - i_first, self.n_comp)
        for i in range(n_comp_actual):
            i_comp = i_first + i
            for j, (ch_type, comp_ndvar) in enumerate(self.doc.components_by_type):
                p = self.topo_plots[i][j]
                p.set_data([comp_ndvar[i_comp]], True)
                p.ax.i_comp = i_comp
            self.topo_labels[i].set_text("# %i" % i_comp)
            self.lines[i].set_color(LINE_COLOR[self.doc.accept[i_comp]])

        if n_comp_actual < self.n_comp:
            for i in range(n_comp_actual, len(self.topo_plots)):
                for j, (ch_type, comp_ndvar) in enumerate(self.doc.components_by_type):
                    p = self.topo_plots[i][j]
                    empty_data = comp_ndvar[0].copy()
                    empty_data.x.fill(0)
                    p.set_data([empty_data])
                    p.ax.i_comp = -1
                self.topo_labels[i].set_text("")
                self.lines[i].set_color('white')

        self.i_first = i_first
        self.n_comp_actual = n_comp_actual
        self.SetFirstEpoch(self.i_first_epoch)

    def SetFirstEpoch(self, i_first_epoch):
        # a partial page at the start would scroll past the beginning of the data
        i_first_epoch = max(0, i_first_epoch)
        self.i_first_epoch = i_first_epoch

        # marked epoch
        if self._marked_epoch_h is not None:
            self._marked_epoch_h.remove()
            self._marked_epoch_h = None
        if self._marked_epoch_i is not None:
            i = self._marked_epoch_i - i_first_epoch
            if 0 <= i < self.n_epochs:
                elen = len(self.doc.sources.time)
                bottom = -0.5
                height = self.n_comp + self.show_range
                self._marked_epoch_h = Rectangle((i * elen, bottom), elen, height, edgecolor='yellow', facecolor='yellow')
                self.ax_tc.add_patch(self._marked_epoch_h)

        # update data
        y, _ = self._get_source_data()
        if i_first_epoch + self.n_epochs > self.n_epochs_in_data:
            elen = len(self.doc.sources.time)
            n_missing = self.i_first_epoch + self.n_epochs - self.n_epochs_in_data
            pad_time = elen * n_missing
        else:
            pad_time = 0
        self.pad_time = pad_time

        if self.n_comp_actual < self.n_comp:
            pad_comp = self.n_comp - self.n_comp_actual
        else:
            pad_comp = 0

        if pad_time or pad_comp:
            y = np.pad(y, ((0, pad_comp), (0, pad_time)), 'constant')

        for line, data in zip(self.lines, y):
            line.set_ydata(data)

        if self.show_range:
            self._plot_update_raw_range()
            self._plot_update_clean_range()

        xticks, tick_labels = self._xticks_labels()
        self.ax_tc.set_xticks(xticks)
        self.ax_tc.set_xticklabels(tick_labels)
        self.ax_tc.set_ylim(self.ax_tc_ylim)
        self._draw_events()
        self._update_scrollbars()
        self.canvas.draw()

    def ShowTopos(self):
        if self.topo_frame:
            self.topo_frame.Raise()
        else:
            self.topo_frame = TopoFrame(self)

    def _context_menu(self, i_comp: int = None, i_epoch: int = None):
        menu = ContextMenu(i_comp, i_epoch)
        if i_comp is not None:
            item = menu.Append(wx.ID_ANY, "Top Epoch")
            self.Bind(wx.EVT_MENU, self.OnFindTopEpoch, item)
            item = menu.Append(wx.ID_ANY, "Rank Epochs")
            self.Bind(wx.EVT_MENU, self.OnRankEpochs, item)
            item = menu.Append(wx.ID_ANY, "Plot Topomap")
            self.Bind(wx.EVT_MENU, self.OnPlotCompTopomap, item)
            item = menu.Append(wx.ID_ANY, "Plot Source Array")
            self.Bind(wx.EVT_MENU, self.OnPlotCompSourceArray, item)
            item = menu.Append(wx.ID_ANY, "Plot Source FFT")
            self.Bind(wx.EVT_MENU, self.OnPlotCompFFT, item)
            item = menu.Append(wx.ID_ANY, "Use as Cardiac Reference", "Find components with activity time-locked to the heartbeats in this component")
            self.Bind(wx.EVT_MENU, self.OnUseAsCardiacReference, item)
        if i_comp is not None and i_epoch is not None:
            menu.AppendSeparator()
        if i_epoch is not None:
            item = menu.Append(wx.ID_ANY, "Top Component")
            self.Bind(wx.EVT_MENU, self.OnFindTopComponent, item)
            item = menu.Append(wx.ID_ANY, "Top Accepted Component")
            self.Bind(wx.EVT_MENU, self.OnFindTopAcceptedComponent, item)
            item = menu.Append(wx.ID_ANY, "Plot Epoch")
            self.Bind(wx.EVT_MENU, self.OnPlotEpoch, item)
        return menu


class TopoFrame(SharedToolsMenu, FileFrameChild):
    """Component topography view for selecting ICA components.

    * Click on component topographies to select/deselect them.
    * Right-click for a context-menu.

    *Keyboard shortcuts* in addition to the ones in the menu:

    =========== ============================================================
    Key         Effect
    =========== ============================================================
    t           topomap plot of the component under the pointer
    a           array-plot of the source time course of the component
    s           go to the component under the cursor in the source viewer
    f           plot the frequency spectrum for the component under the
                pointer
    b           butterfly plot of grand average (original and cleaned)
    B           butterfly plot of condition averages
    =========== ============================================================
    """
    _doc_name = 'component selection'
    _title = 'Component Topographies'
    _wildcard = "ICA fiff file (*-ica.fif)|*.fif"

    def __init__(self, parent: Frame):
        FileFrameChild.__init__(self, parent, None, None, parent.model)
        SharedToolsMenu.__init__(self)
        self.parent = parent

        # setup layout
        self.ax_size = 200
        figsize = (10, 10)
        self.SetMinSize((400, 400))

        # setup scrolled panel
        panel = ScrolledPanel(self)
        self.panel = panel

        # setup figure canvas
        self.canvas = FigureCanvasPanel(panel, figsize=figsize)
        self.canvas.figure.subplots_adjust(0, 0, 1, 1, 0, 0)
        panel.SetupScrolling(False, scrollToTop=False, scrollIntoView=False)

        # sizer
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self.canvas, 0)
        panel.SetSizer(sizer)
        self.canvas_sizer = sizer

        # Toolbar
        tb = self.InitToolbar(can_open=False)
        tb.AddSeparator()
        SharedToolsMenu.AddToolbarButtons(self, tb)
        tb.AddStretchableSpace()
        self.InitToolbarTail(tb)
        tb.Realize()

        self.CreateStatusBar()

        # Bind Events ---
        self.doc.callbacks.subscribe('case_change', self.CaseChanged)
        self.panel.Bind(wx.EVT_SIZE, self.OnPanelResize)
        self.canvas.mpl_connect('axes_enter_event', self.OnPointerEntersAxes)
        self.canvas.mpl_connect('axes_leave_event', self.OnPointerEntersAxes)
        self.canvas.mpl_connect('button_press_event', self.OnCanvasClick)
        self.canvas.mpl_connect('key_release_event', self.OnCanvasKey)
        # re-Bind right click
        self.canvas.Unbind(wx.EVT_RIGHT_DOWN)
        self.canvas.Unbind(wx.EVT_RIGHT_UP)
        self.canvas.Bind(wx.EVT_RIGHT_DOWN, self.OnRightDown)

        # Finalize
        self.plot()
        self.UpdateTitle()
        self.canvas.SetFocus()
        self.Show()

    def plot(self):
        n = self.doc.ica.n_components_
        n_types = len(self.doc.components_by_type)
        fig = self.canvas.figure
        fig.clf()

        panel_w = self.panel.GetSize()[0]
        n_h = max(2, panel_w // (self.ax_size * n_types))
        n_v = int(ceil(n / n_h))

        # adjust canvas size: each component cell is n_types topos wide
        size = (self.ax_size * n_types * n_h, self.ax_size * n_v)
        self.canvas_sizer.SetItemMinSize(self.canvas, size)

        # plot: n_types axes per component, laid out on a n_v × (n_h*n_types) grid
        total_cols = n_h * n_types
        axes_per_comp = []
        for i, accept in enumerate(self.doc.accept):
            row = i // n_h
            col = i % n_h
            comp_axes = []
            for j, (ch_type, comp_ndvar) in enumerate(self.doc.components_by_type):
                x0 = (col * n_types + j) / total_cols
                y0 = (n_v - 1 - row) / n_v
                ax = fig.add_axes((x0, y0, 1 / total_cols, 1 / n_v))
                layers = AxisData([DataLayer(comp_ndvar[i], PlotType.IMAGE)])
                AxTopomap(ax, layers, **TOPO_ARGS)
                p = Rectangle((0, 0), 1, 1, color=COLOR[accept], zorder=-1)
                ax.add_patch(p)
                ax.i = i
                ax.background = p
                if j == 0:
                    ax.text(0.5, 1, "# %i" % i, ha='center', va='top')
                comp_axes.append(ax)
            axes_per_comp.append(comp_axes)

        self.axes = axes_per_comp
        self.n_h = n_h
        self.canvas.figure._eelbrain_blitter.backgrounds(fig.axes)  # the axes are redrawn individually
        self.Layout()

    def CaseChanged(self, index):
        "Update the state of the segments on the current page"
        if isinstance(index, INT_TYPES):
            index = [index]
        elif isinstance(index, slice):
            start = index.start or 0
            stop = index.stop or len(self.doc.components)
            index = range(start, stop)
        elif index.dtype.kind == 'b':
            index = np.nonzero(index)[0]

        # update topo backgrounds
        axes = []
        for idx in index:
            for ax in self.axes[idx]:
                ax.background.set_color(COLOR[self.doc.accept[idx]])
                axes.append(ax)

        if IS_OSX:
            self.canvas.figure._eelbrain_blitter.redraw(axes)
        else:
            self.canvas.draw()  # FIXME: optimize on non-macOS systems

    def GoToComponentEpoch(self, component: int = None, epoch: int = None):
        self.parent.GoToComponentEpoch(component, epoch)

    def MakeToolsMenu(self, menu):
        SharedToolsMenu.MakeToolsMenu(self, menu)

    def OnCanvasClick(self, event):
        "Called by mouse clicks"
        if event.button == 1:
            if event.inaxes:
                self.model.toggle(event.inaxes.i)

    def OnCanvasKey(self, event):
        if not event.inaxes:
            return
        if event.key == 't':
            self.parent.PlotCompTopomap(event.inaxes.i)
        elif event.key == 'a':
            self.parent.PlotCompSourceArray(event.inaxes.i)
        elif event.key == 's':
            self.parent.GoToComponentEpoch(component=event.inaxes.i)
            self.parent.Raise()
        elif event.key == 'f':
            self.parent.PlotCompFFT(event.inaxes.i)
        elif event.key == 'b':
            self.parent.PlotEpochButterfly()
        elif event.key == 'B':
            self.parent.PlotConditionAverages(self)

    def OnClose(self, event):
        if super().OnClose(event):
            self.doc.callbacks.remove('case_change', self.CaseChanged)
            self.parent.topo_frame = None

    def OnFindTopEpoch(self, event):
        self.parent.FindTopEpoch(event.EventObject.i_comp)

    def OnPanelResize(self, event):
        w, h = event.GetSize()
        n_types = len(self.doc.components_by_type)
        n_h = w // (self.ax_size * n_types)
        if n_h >= 2 and n_h != self.n_h:
            self.plot()

    def OnPlotCompFFT(self, event):
        self.parent.PlotCompFFT(event.EventObject.i_comp)

    def OnPlotCompSourceArray(self, event):
        self.parent.PlotCompSourceArray(event.EventObject.i_comp)

    def OnPlotCompTopomap(self, event):
        self.parent.PlotCompTopomap(event.EventObject.i_comp)

    def OnPointerEntersAxes(self, event):
        try:
            sb = self.GetStatusBar()
        except RuntimeError:
            return  # can be called after the window closes (Windows)
        if event.inaxes:
            sb.SetStatusText(f"#{event.inaxes.i} of {len(self.doc.components)} ICA Components")
        else:
            sb.SetStatusText(f"{len(self.doc.components)} ICA Components")

    def OnRankEpochs(self, event):
        i_comp = event.EventObject.i_comp
        source = self.doc.sources.sub(component=i_comp)
        y = source - source.mean()
        y /= y.std()
        y **= 2
        ss = y.sum('time').x  # ndvar has epoch as index

        # sort
        sort = np.argsort(ss)[::-1]

        # doc
        lst = fmtxt.List(f"Epochs SS loading in descending order for component {i_comp}")
        for i in sort:
            link = fmtxt.Link(self.doc.epoch_labels[i], f'component:{i_comp} epoch:{i}')
            lst.add_item(link + f': {ss[i]:.1f}')
        doc = fmtxt.Section(f"#{i_comp} Ranked Epochs", lst)
        InfoFrame(self, f"Component {i_comp} Epoch SS", doc, 200)

    def OnRightDown(self, event):
        mpl_event = self.canvas._to_matplotlib_event(event)
        if not mpl_event.inaxes:
            return
        i_comp = mpl_event.inaxes.i
        menu = self._context_menu(i_comp)
        pos = self.panel.CalcScrolledPosition(event.Position)
        self.PopupMenu(menu, pos)
        menu.Destroy()

    def OnUpdateUIOpen(self, event):
        event.Enable(False)

    def _context_menu(self, i_comp: int):
        menu = ContextMenu(i_comp)
        item = menu.Append(wx.ID_ANY, "Top Epoch")
        self.Bind(wx.EVT_MENU, self.OnFindTopEpoch, item)
        item = menu.Append(wx.ID_ANY, "Rank Epochs")
        self.Bind(wx.EVT_MENU, self.OnRankEpochs, item)
        item = menu.Append(wx.ID_ANY, "Plot Topomap")
        self.Bind(wx.EVT_MENU, self.OnPlotCompTopomap, item)
        item = menu.Append(wx.ID_ANY, "Plot Source Array")
        self.Bind(wx.EVT_MENU, self.OnPlotCompSourceArray, item)
        item = menu.Append(wx.ID_ANY, "Plot Source FFT")
        self.Bind(wx.EVT_MENU, self.OnPlotCompFFT, item)
        item = menu.Append(wx.ID_ANY, "Use as Cardiac Reference", "Find components with activity time-locked to the heartbeats in this component")
        self.Bind(wx.EVT_MENU, self.OnUseAsCardiacReference, item)
        return menu


class YScaleDialog(EelbrainDialog):

    def __init__(
            self,
            parent,
            n_comp: int,
            n_epochs: int,
            source_scale: float,
            range_scale: float,
            continuous: bool,
            **kwargs,
    ):
        super().__init__(parent, wx.ID_ANY, "Display Layout and Scale", **kwargs)
        int_validator = REValidator(POS_INT_PATTERN, "Invalid entry: {value}. Please specify an integer > 0.", False)
        float_validator = REValidator(POS_FLOAT_PATTERN, "Invalid entry: {value}. Please specify a number > 0.", False)
        epoch_desc = "seconds" if continuous else "epochs"

        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="Page layout"), flag=wx.ALL, border=5)
        grid = wx.FlexGridSizer(rows=2, cols=2, vgap=3, hgap=5)
        grid.Add(wx.StaticText(self, label="Components:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.n_comp = ctrl = wx.TextCtrl(self, value=f'{n_comp}', validator=int_validator, style=wx.TE_RIGHT)
        ctrl.SetHelpText("Number of components (rows) per page")
        ctrl.SelectAll()
        ctrl.SetFocus()
        grid.Add(ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
        grid.Add(wx.StaticText(self, label=f"{epoch_desc.capitalize()}:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.n_epochs = ctrl = wx.TextCtrl(self, value=f'{n_epochs}', validator=int_validator, style=wx.TE_RIGHT)
        ctrl.SetHelpText(f"Number of {epoch_desc} per page")
        grid.Add(ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
        sizer.Add(grid, flag=wx.ALL, border=5)

        sizer.Add(wx.StaticText(self, label="Time-course display scale"), flag=wx.ALL, border=5)
        grid = wx.FlexGridSizer(rows=2, cols=2, vgap=3, hgap=5)
        grid.Add(wx.StaticText(self, label="Components:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.source_scale = ctrl = wx.TextCtrl(self, value=f'{source_scale:g}', validator=float_validator, style=wx.TE_RIGHT)
        ctrl.SetHelpText("Scale for the component source time courses")
        grid.Add(ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
        grid.Add(wx.StaticText(self, label="Data range:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.range_scale = ctrl = wx.TextCtrl(self, value=f'{range_scale:g}', validator=float_validator, style=wx.TE_RIGHT)
        ctrl.SetHelpText("Scale for the raw and cleaned data range at the bottom")
        grid.Add(ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
        sizer.Add(grid, flag=wx.ALL, border=5)

        # buttons
        button_sizer = wx.StdDialogButtonSizer()
        btn = wx.Button(self, wx.ID_OK)
        btn.SetDefault()
        button_sizer.AddButton(btn)
        btn = wx.Button(self, wx.ID_CANCEL)
        button_sizer.AddButton(btn)
        button_sizer.Realize()
        sizer.Add(button_sizer)

        self.SetSizer(sizer)
        sizer.Fit(self)

    def GetValues(self) -> tuple[int, int, float, float]:
        "Return ``(n_comp, n_epochs, source_scale, range_scale)``"
        return int(self.n_comp.GetValue()), int(self.n_epochs.GetValue()), float(self.source_scale.GetValue()), float(self.range_scale.GetValue())


class FindNoisyEpochsDialog(EelbrainDialog):

    def __init__(self, parent, type_scales: dict, default_thresholds_si: dict, **kwargs):
        super().__init__(parent, wx.ID_ANY, "Find Bad Epochs", **kwargs)
        config = parent.config
        apply_rejection = config.ReadBool("FindNoisyEpochsDialog/apply_rejection", True)
        sort_by_component = config.ReadBool("FindNoisyEpochsDialog/sort_by_component", True)
        max_ch_ratio = config.Read("FindNoisyEpochsDialog/max_ch_ratio", '')

        sizer = wx.BoxSizer(wx.VERTICAL)

        # One threshold row per channel type: [checkbox] [type] [value] [unit]
        self._default_thresholds_si = default_thresholds_si
        grid = wx.FlexGridSizer(rows=len(type_scales), cols=4, vgap=3, hgap=5)
        self.type_rows = []  # list of (ch_type, enabled_ctrl, threshold_ctrl, display_unit, scale)
        for ch_type, (display_unit, scale) in type_scales.items():
            threshold_si = config.ReadFloat(f"FindNoisyEpochsDialog/threshold_si_{ch_type}", default_thresholds_si.get(ch_type, 0))
            threshold = threshold_si * scale
            enabled = config.ReadBool(f"FindNoisyEpochsDialog/enabled_{ch_type}", True)
            enabled_ctrl = wx.CheckBox(self, label='')
            enabled_ctrl.SetValue(enabled)
            grid.Add(enabled_ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
            grid.Add(wx.StaticText(self, label=ch_type), flag=wx.ALIGN_CENTER_VERTICAL)
            validator = REValidator(POS_FLOAT_PATTERN, "Invalid entry: {value}. Please specify a number > 0.", False)
            threshold_ctrl = wx.TextCtrl(self, value=f'{threshold:g}', validator=validator, style=wx.TE_RIGHT)
            threshold_ctrl.SetHelpText(f"Find epochs where {ch_type} signal exceeds this value at any sensor")
            grid.Add(threshold_ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
            grid.Add(wx.StaticText(self, label=display_unit), flag=wx.ALIGN_CENTER_VERTICAL)
            self.type_rows.append((ch_type, enabled_ctrl, threshold_ctrl, display_unit, scale))
        sizer.Add(grid, flag=wx.ALL, border=5)

        # Apply rejection before finding noisy epochs
        self.apply_rejection = ctrl = wx.CheckBox(self, label="Apply ICA rejection")
        ctrl.SetValue(apply_rejection)
        sizer.Add(ctrl)

        # Sort noisy epochs by component
        self.sort_by_component = ctrl = wx.CheckBox(self, label="Sort by ICA component")
        ctrl.SetValue(sort_by_component)
        sizer.Add(ctrl)

        # Filter by ch 1/2 ratio
        h_sizer = wx.BoxSizer(wx.HORIZONTAL)
        h_sizer.Add(wx.StaticText(self, label="Max channel ratio filter: "))
        validator = REValidator(FLOAT_PATTERN, "Invalid entry: {value}. Please specify a number ≥ 0.", True)
        self.max_ch_ratio = ctrl = wx.TextCtrl(self, value=max_ch_ratio, validator=validator, style=wx.TE_RIGHT)
        ctrl.SetHelpText("Filter components that are due to bad channels through the first / second channel ratio")
        ctrl.SelectAll()
        h_sizer.Add(ctrl)
        sizer.Add(h_sizer)

        # default button
        btn = wx.Button(self, wx.ID_DEFAULT, "Default Settings")
        sizer.Add(btn, border=2)
        btn.Bind(wx.EVT_BUTTON, self.OnSetDefault)

        # buttons
        button_sizer = wx.StdDialogButtonSizer()
        btn = wx.Button(self, wx.ID_OK)
        btn.SetDefault()
        button_sizer.AddButton(btn)
        btn = wx.Button(self, wx.ID_CANCEL)
        button_sizer.AddButton(btn)
        button_sizer.Realize()
        sizer.Add(button_sizer)

        self.SetSizer(sizer)
        sizer.Fit(self)

    def get_thresholds(self):
        """Return ``[(ch_type, threshold_si, display_str), ...]`` for all enabled types."""
        result = []
        for ch_type, enabled_ctrl, threshold_ctrl, display_unit, scale in self.type_rows:
            if not enabled_ctrl.GetValue():
                continue
            threshold_display = float(threshold_ctrl.GetValue())
            threshold_si = threshold_display / scale
            result.append((ch_type, threshold_si, f'{threshold_display:g} {display_unit}'))
        return result

    def OnSetDefault(self, event):
        for ch_type, enabled_ctrl, threshold_ctrl, display_unit, scale in self.type_rows:
            default = self._default_thresholds_si.get(ch_type, 0) * scale
            threshold_ctrl.SetValue(f'{default:g}')
            enabled_ctrl.SetValue(True)

    def StoreConfig(self):
        config = self.Parent.config
        for ch_type, enabled_ctrl, threshold_ctrl, display_unit, scale in self.type_rows:
            config.WriteBool(f"FindNoisyEpochsDialog/enabled_{ch_type}", enabled_ctrl.GetValue())
            config.WriteFloat(f"FindNoisyEpochsDialog/threshold_si_{ch_type}", float(threshold_ctrl.GetValue()) / scale)
        config.WriteBool("FindNoisyEpochsDialog/apply_rejection", self.apply_rejection.GetValue())
        config.WriteBool("FindNoisyEpochsDialog/sort_by_component", self.sort_by_component.GetValue())
        config.Write("FindNoisyEpochsDialog/max_ch_ratio", self.max_ch_ratio.GetValue())
        config.Flush()


class FindBadChannelsDialog(EelbrainDialog):

    def __init__(self, parent, components_by_type: Sequence[tuple[str, NDVar]], **kwargs):
        super().__init__(parent, wx.ID_ANY, "Find Bad Channels", **kwargs)
        config = parent.config

        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="Find channels that are missing from component maps.\nSensor type and smoothness required to use component:"), flag=wx.ALL, border=5)

        # One row per channel type: [checkbox] [type] [smoothness] [show]
        grid = wx.FlexGridSizer(rows=len(components_by_type), cols=4, vgap=3, hgap=5)
        self.type_rows = []  # [(ch_type, enabled_ctrl, smoothness_ctrl), ...]
        for ch_type, components in components_by_type:
            enabled = config.ReadBool(f"FindBadChannels/enabled_{ch_type}", CH_TYPE_DEFAULT.get(ch_type, False))
            smoothness = config.ReadFloat(f"FindBadChannels/smoothness_{ch_type}", SMOOTHNESS_DEFAULT.get(ch_type, 0.9))
            enabled_ctrl = wx.CheckBox(self, label='')
            enabled_ctrl.SetValue(enabled)
            enabled_ctrl.SetToolTip(_FIND_BAD_CHANNELS_HELP['ch_type'][1])
            grid.Add(enabled_ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
            grid.Add(wx.StaticText(self, label=ch_type), flag=wx.ALIGN_CENTER_VERTICAL)
            validator = REValidator(POS_FLOAT_PATTERN, "Invalid entry: {value}. Please specify a number > 0.", False)
            smoothness_ctrl = wx.TextCtrl(self, value=f'{smoothness:g}', validator=validator, style=wx.TE_RIGHT)
            smoothness_ctrl.SetToolTip(_FIND_BAD_CHANNELS_HELP['smoothness'][1])
            grid.Add(smoothness_ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
            label, help_text = _FIND_BAD_CHANNELS_HELP['show']
            button = wx.Button(self, label=label, style=wx.BU_EXACTFIT)
            button.SetToolTip(help_text)
            button.Bind(wx.EVT_BUTTON, partial(self.OnShowComponents, ch_type, components))
            grid.Add(button, flag=wx.ALIGN_CENTER_VERTICAL)
            self.type_rows.append((ch_type, enabled_ctrl, smoothness_ctrl))
        sizer.Add(grid, flag=wx.ALL, border=5)

        # Parameters
        grid = wx.FlexGridSizer(rows=3, cols=2, vgap=3, hgap=5)
        self.gap_ratio = self._AddParameter(grid, 'gap_ratio', config.ReadFloat("FindBadChannels/gap_ratio", GAP_RATIO_DEFAULT))
        self.min_components = self._AddParameter(grid, 'min_components', config.ReadInt("FindBadChannels/min_components", MIN_COMPONENTS_DEFAULT), integer=True)
        self.min_consistency = self._AddParameter(grid, 'min_consistency', config.ReadFloat("FindBadChannels/min_consistency", CONSISTENCY_DEFAULT))
        sizer.Add(grid, flag=wx.ALL, border=5)

        # Second, unrelated algorithm
        sizer.Add(wx.StaticLine(self), flag=wx.EXPAND | wx.LEFT | wx.RIGHT, border=5)
        sizer.Add(wx.StaticText(self, label="Find components loading on a single channel:"), flag=wx.ALL, border=5)
        grid = wx.FlexGridSizer(rows=1, cols=2, vgap=3, hgap=5)
        self.channel_ratio = self._AddParameter(grid, 'channel_ratio', config.ReadFloat("FindBadChannels/channel_ratio", _CHANNEL_RATIO_DEFAULT))
        sizer.Add(grid, flag=wx.ALL, border=5)

        # default button
        btn = wx.Button(self, wx.ID_DEFAULT, "Default Settings")
        sizer.Add(btn, border=2)
        btn.Bind(wx.EVT_BUTTON, self.OnSetDefault)

        # buttons
        button_sizer = wx.StdDialogButtonSizer()
        btn = wx.Button(self, wx.ID_HELP)
        btn.Bind(wx.EVT_BUTTON, self.OnHelp)
        button_sizer.AddButton(btn)
        btn = wx.Button(self, wx.ID_OK)
        btn.SetDefault()
        button_sizer.AddButton(btn)
        btn = wx.Button(self, wx.ID_CANCEL)
        button_sizer.AddButton(btn)
        button_sizer.Realize()
        sizer.Add(button_sizer)

        self.SetSizer(sizer)
        sizer.Fit(self)

    def OnHelp(self, event):
        dlg = HelpDialog(self, "Find Bad Channels", _find_bad_channels_help())
        dlg.ShowModal()
        dlg.Destroy()

    def _AddParameter(self, grid: wx.FlexGridSizer, setting: str, value: float, integer: bool = False) -> wx.TextCtrl:
        label, help_text = _FIND_BAD_CHANNELS_HELP[setting]
        grid.Add(wx.StaticText(self, label=f'{label}: '), flag=wx.ALIGN_CENTER_VERTICAL)
        if integer:
            validator = REValidator(POS_INT_PATTERN, "Invalid entry: {value}. Please specify an integer > 0.", False)
        else:
            validator = REValidator(POS_FLOAT_PATTERN, "Invalid entry: {value}. Please specify a number > 0.", False)
        ctrl = wx.TextCtrl(self, value=f'{value:g}', validator=validator, style=wx.TE_RIGHT)
        ctrl.SetToolTip(help_text)
        grid.Add(ctrl, flag=wx.ALIGN_CENTER_VERTICAL)
        return ctrl

    def OnShowComponents(self, ch_type: str, components: NDVar, event):
        try:
            dlg = ComponentMapDialog(self, ch_type, components)
        except RuntimeError as error:  # sensor adjacency undefined
            wx.MessageBox(str(error), "Sensor Adjacency Undefined", style=wx.ICON_ERROR)
            return
        dlg.ShowModal()
        dlg.Destroy()

    def get_smoothness(self) -> dict[str, float]:
        """Return ``{ch_type: smoothness}`` for all enabled channel types."""
        return {ch_type: float(smoothness_ctrl.GetValue()) for ch_type, enabled_ctrl, smoothness_ctrl in self.type_rows if enabled_ctrl.GetValue()}

    def OnSetDefault(self, event):
        for ch_type, enabled_ctrl, smoothness_ctrl in self.type_rows:
            enabled_ctrl.SetValue(CH_TYPE_DEFAULT.get(ch_type, False))
            smoothness_ctrl.SetValue(f'{SMOOTHNESS_DEFAULT.get(ch_type, 0.9):g}')
        self.gap_ratio.SetValue(f'{GAP_RATIO_DEFAULT:g}')
        self.min_components.SetValue(f'{MIN_COMPONENTS_DEFAULT:g}')
        self.min_consistency.SetValue(f'{CONSISTENCY_DEFAULT:g}')
        self.channel_ratio.SetValue(f'{_CHANNEL_RATIO_DEFAULT:g}')

    def StoreConfig(self):
        config = self.Parent.config
        for ch_type, enabled_ctrl, smoothness_ctrl in self.type_rows:
            config.WriteBool(f"FindBadChannels/enabled_{ch_type}", enabled_ctrl.GetValue())
            config.WriteFloat(f"FindBadChannels/smoothness_{ch_type}", float(smoothness_ctrl.GetValue()))
        config.WriteFloat("FindBadChannels/gap_ratio", float(self.gap_ratio.GetValue()))
        config.WriteInt("FindBadChannels/min_components", int(self.min_components.GetValue()))
        config.WriteFloat("FindBadChannels/min_consistency", float(self.min_consistency.GetValue()))
        config.WriteFloat("FindBadChannels/channel_ratio", float(self.channel_ratio.GetValue()))
        config.Flush()


def _component_links(components: Sequence[int]) -> fmtxt.FMText:
    "Comma-separated links to components in the report"
    return fmtxt.delim_list(fmtxt.Link(f"#{component}", f'component:{component}') for component in components)


def _find_bad_channels_help() -> fmtxt.Section:
    "Help text for FindBadChannelsDialog (hover help is unreliable on some platforms)"
    doc = fmtxt.Section("Find Bad Channels")
    doc.add_paragraph("This tool looks for bad channels in three ways: flat channels, channels that are missing from the ICA component maps, and components that load on a single channel.")

    section = doc.add_section("Flat channels")
    section.add_paragraph("A channel whose standard deviation is below a sensor type specific threshold records nothing. A flat EEG channel can be the reference, which is not defective: whether to mark it as bad is left to the user.")

    section = doc.add_section("Channels missing from component maps")
    section.add_paragraph("A channel that does not record any signal appears as a gap in the component maps: its weight is ~0 where the surrounding channels carry a strong field. A weight of ~0 in a single component is not diagnostic, because the channel could be located on the null line of a polarity reversal. Two properties make it diagnostic: the weight is ≤ ~0 in multiple components that reflect realistic field patterns, and it is ≤ ~0 while the surrounding channels all have the same polarity.")
    section.add_paragraph("A channel that is already excluded as bad is not part of the ICA decomposition and can not be evaluated. An empty result does therefore not imply that all previously excluded channels were rightly excluded. Conversely, acting on a result means marking the channel as bad and re-computing the ICA decomposition.")

    section = doc.add_section("Components loading on a single channel")
    section.add_paragraph("A component whose map is dominated by a single channel usually reflects noise in that channel rather than a field pattern. Because the component's unmixing weights predict the channel from all other channels, rejecting it amounts to interpolating the channel, which adds no independent information for source estimation. The choice is therefore between keeping the channel with its noise and marking it as bad. The share of the channel's variance that is due to the component indicates how strong the noise is compared to the signal in the channel: stationary noise with a small share is accounted for by the noise covariance in source estimation, whereas a channel dominated by noise, or by intermittent noise, is better marked as bad.")

    section = doc.add_section("Settings")
    for label, description in _FIND_BAD_CHANNELS_HELP.values():
        section.add_paragraph([fmtxt.FMTextElement(label, r'\textbf'), f": {description}"])
    return doc


class HelpDialog(EelbrainDialog):
    "Modal window with formatted help text"

    def __init__(self, parent, title: str, doc: fmtxt.FMTextElement, **kwargs):
        style = wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER
        super().__init__(parent, wx.ID_ANY, title, style=style, **kwargs)
        sizer = wx.BoxSizer(wx.VERTICAL)
        html = wx.html.HtmlWindow(self, style=wx.VSCROLL)
        html.SetPage(fmtxt.make_html_doc(doc))
        sizer.Add(html, 1, wx.EXPAND | wx.ALL, 5)
        button_sizer = wx.StdDialogButtonSizer()
        btn = wx.Button(self, wx.ID_OK, "Close")
        btn.SetDefault()
        button_sizer.AddButton(btn)
        button_sizer.Realize()
        sizer.Add(button_sizer, flag=wx.ALL, border=5)
        self.SetSizer(sizer)
        self.SetSize(_HELP_DIALOG_SIZE)


def _component_maps_image(components_by_type: Sequence[tuple[str, NDVar]], component: int) -> fmtxt.Image:
    "Render the maps of one component for all channel types side by side, for a report"
    n_types = len(components_by_type)
    figure = matplotlib.figure.Figure(figsize=(n_types, 1))
    canvas = FigureCanvasAgg(figure)
    for j, (ch_type, comp_ndvar) in enumerate(components_by_type):
        plot.Topomap(comp_ndvar[component], axes=figure.add_subplot(1, n_types, j + 1), **TOPO_ARGS)
    image = fmtxt.Image(f'#{component}', 'jpg')
    canvas.print_jpeg(image)
    return image


def _topomap_bitmap(component: NDVar, size: int = _COMPONENT_MAP_SIZE, dpi: float = 100.) -> wx.Bitmap:
    "Render a component map for display in a dialog"
    figure = matplotlib.figure.Figure(figsize=(size / dpi, size / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    plot.Topomap(component, axes=axes, axtitle=False, **TOPO_ARGS)
    canvas.draw()
    width, height = canvas.get_width_height()
    return wx.Bitmap.FromBufferRGBA(width, height, canvas.buffer_rgba())


class ComponentMapDialog(EelbrainDialog):
    """All component maps for one channel type, ranked by spatial smoothness

    The maps reflow to fill the window width, so that resizing the dialog changes the
    number of maps per row.
    """

    def __init__(self, parent, ch_type: str, components: NDVar, **kwargs):
        matrix, degree = neighbor_matrix(components.get_dim('sensor'))
        smoothness = map_smoothness(components.get_data(('component', 'sensor')), matrix, np.where(degree > 0, degree, 1.))
        style = wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER
        super().__init__(parent, wx.ID_ANY, f"{ch_type} Components", style=style, **kwargs)

        sizer = wx.BoxSizer(wx.VERTICAL)
        label = wx.StaticText(self, label="Components ranked by spatial smoothness, i.e. the correlation between the component map and its neighbor average. Components at or above the smoothness threshold are used to find gaps.")
        label.Wrap(_COMPONENT_DIALOG_SIZE[0] - 20)
        sizer.Add(label, flag=wx.ALL, border=5)

        self.panel = panel = ScrolledPanel(self, style=wx.VSCROLL)
        self.wrap_sizer = wrap_sizer = wx.WrapSizer(wx.HORIZONTAL)
        for i in np.argsort(smoothness)[::-1]:
            item = wx.Panel(panel)
            item_sizer = wx.BoxSizer(wx.VERTICAL)
            bitmap = _topomap_bitmap(components[int(i)])
            item_sizer.Add(wx.StaticBitmap(item, bitmap=bitmap), flag=wx.ALIGN_CENTER)
            item_sizer.Add(wx.StaticText(item, label=f"#{i}   {smoothness[i]:.2f}"), flag=wx.ALIGN_CENTER)
            item.SetSizer(item_sizer)
            item_sizer.Fit(item)
            wrap_sizer.Add(item, flag=wx.ALL, border=4)
        panel.SetSizer(wrap_sizer)
        panel.SetupScrolling(scroll_x=False)
        panel.Bind(wx.EVT_SIZE, self.OnPanelSize)
        sizer.Add(panel, 1, wx.EXPAND | wx.ALL, 5)

        button_sizer = wx.StdDialogButtonSizer()
        btn = wx.Button(self, wx.ID_OK, "Close")
        btn.SetDefault()
        button_sizer.AddButton(btn)
        button_sizer.Realize()
        sizer.Add(button_sizer, flag=wx.ALL, border=5)

        self.SetSizer(sizer)
        self.SetSize(_COMPONENT_DIALOG_SIZE)

    def OnPanelSize(self, event):
        # A WrapSizer only re-wraps when it is explicitly given the new width; without this,
        # making the dialog narrower keeps the previous number of maps per row and adds a
        # horizontal scrollbar instead of re-wrapping.
        width = self.panel.GetClientSize().width
        self.wrap_sizer.SetDimension(0, 0, width, self.wrap_sizer.ComputeFittingClientSize(self.panel).height)
        self.panel.SetVirtualSize((width, self.wrap_sizer.GetMinSize().height))
        event.Skip()


class FindRareEventsDialog(EelbrainDialog):
    def __init__(self, parent, *args, **kwargs):
        super().__init__(parent, wx.ID_ANY, "Find Rare Events", *args, **kwargs)
        config = parent.config
        threshold = config.ReadFloat("FindRareEvents/threshold", 2.)

        sizer = wx.BoxSizer(wx.VERTICAL)

        # Threshold
        sizer.Add(wx.StaticText(self, label="Threshold for rare epochs\n(z-scored peak-to-peak value):"))
        validator = REValidator(POS_FLOAT_PATTERN, "Invalid entry: {value}. Please specify a number > 0.", False)
        ctrl = wx.TextCtrl(self, value=str(threshold), validator=validator)
        ctrl.SetHelpText("Epochs whose z-scored peak-to-peak value exceeds  this value are considered rare")
        ctrl.SelectAll()
        sizer.Add(ctrl)
        self.threshold = ctrl

        # default button
        btn = wx.Button(self, wx.ID_DEFAULT, "Default Settings")
        sizer.Add(btn, border=2)
        btn.Bind(wx.EVT_BUTTON, self.OnSetDefault)

        # buttons
        button_sizer = wx.StdDialogButtonSizer()
        # ok
        btn = wx.Button(self, wx.ID_OK)
        btn.SetDefault()
        button_sizer.AddButton(btn)
        # cancel
        btn = wx.Button(self, wx.ID_CANCEL)
        button_sizer.AddButton(btn)
        # finalize
        button_sizer.Realize()
        sizer.Add(button_sizer)

        self.SetSizer(sizer)
        sizer.Fit(self)

    def OnSetDefault(self, event):
        self.threshold.SetValue('2')

    def StoreConfig(self):
        config = self.Parent.config
        config.WriteFloat("FindRareEvents/threshold", float(self.threshold.GetValue()))
        config.Flush()


class CardiacReferenceDialog(EelbrainDialog):

    def __init__(self, parent, reference: int, **kwargs):
        super().__init__(parent, wx.ID_ANY, "Use as Cardiac Reference", **kwargs)
        config = parent.config

        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label=f"Find components with activity that is time-locked\nto the heartbeats in component #{reference}"), border=5, flag=wx.ALL)

        # One row per setting: [label] [value] [unit]
        grid = wx.FlexGridSizer(cols=3, vgap=3, hgap=5)
        self.ctrls = {}
        for key, label, unit, default, pattern, description in _CARDIAC_REFERENCE_SETTINGS:
            value = config.ReadFloat(f"CardiacReference/{key}", default)
            validator = REValidator(pattern, "Invalid entry: {value}. Please specify a number.", False)
            ctrl = wx.TextCtrl(self, value=f'{value:g}', validator=validator, style=wx.TE_RIGHT)
            ctrl.SetHelpText(description)
            ctrl.SetToolTip(description)
            grid.Add(wx.StaticText(self, label=label), flag=wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl)
            grid.Add(wx.StaticText(self, label=unit), flag=wx.ALIGN_CENTER_VERTICAL)
            self.ctrls[key] = ctrl
        sizer.Add(grid, border=5, flag=wx.ALL)

        # default button
        btn = wx.Button(self, wx.ID_DEFAULT, "Default Settings")
        sizer.Add(btn, border=2)
        btn.Bind(wx.EVT_BUTTON, self.OnSetDefault)

        # buttons
        button_sizer = wx.StdDialogButtonSizer()
        btn = wx.Button(self, wx.ID_OK)
        btn.SetDefault()
        btn.Bind(wx.EVT_BUTTON, self.OnOK)
        button_sizer.AddButton(btn)
        btn = wx.Button(self, wx.ID_CANCEL)
        button_sizer.AddButton(btn)
        button_sizer.Realize()
        sizer.Add(button_sizer)

        self.SetSizer(sizer)
        sizer.Fit(self)

    def get_parameters(self) -> dict[str, float]:
        "Settings as keyword arguments for :meth:`SharedToolsMenu.ShowCardiacCandidates`"
        return {key: float(ctrl.GetValue()) for key, ctrl in self.ctrls.items()}

    def OnOK(self, event):
        if not self.Validate():
            return
        parameters = self.get_parameters()
        if parameters['tstart'] >= parameters['tstop']:
            wx.MessageBox("The window end must be later than the window start.", "Invalid Window", wx.ICON_EXCLAMATION)
            return
        event.Skip()

    def OnSetDefault(self, event):
        for key, _, _, default, _, _ in _CARDIAC_REFERENCE_SETTINGS:
            self.ctrls[key].SetValue(f'{default:g}')

    def StoreConfig(self):
        config = self.Parent.config
        for key, value in self.get_parameters().items():
            config.WriteFloat(f"CardiacReference/{key}", value)
        config.Flush()


class InfoFrame(HTMLFrame):

    def __init__(
            self,
            parent: wx.Window | SharedToolsMenu,
            title: str,
            doc: fmtxt.FMTextElement,
            w: int,
            h: int = -1,
    ):
        pos, size = self.find_pos(w, h)
        style = wx.MINIMIZE_BOX | wx.MAXIMIZE_BOX | wx.RESIZE_BORDER | wx.CAPTION | wx.CLOSE_BOX | wx.FRAME_FLOAT_ON_PARENT | wx.FRAME_TOOL_WINDOW
        HTMLFrame.__init__(self, parent, title, doc, pos=pos, size=size, style=style)

    @staticmethod
    def find_pos(w: int, h: int):
        display_w, display_h = wx.DisplaySize()
        h_max = display_h - 44
        h = h_max if h <= 0 else min(h, h_max)
        pos = (display_w - w, int(round((display_h - h) / 2)))
        return pos, (w, h)

    def OpenURL(self, url):
        if url == _BAD_CHANNELS_URL:
            self.Parent.ShowBadChannelSummary()
            return
        component = epoch = None
        for part in url.split():
            m = re.match(r'^epoch:(\d+)$', part)
            if m:
                epoch = int(m.group(1))
                continue
            m = re.match(r'^component:(\d+)$', part)
            if m:
                component = int(m.group(1))
                continue
            raise ValueError(f"{url=}")
        self.Parent.GoToComponentEpoch(component, epoch)
