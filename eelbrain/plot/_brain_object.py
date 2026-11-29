# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""MNE-Python :class:`mne.viz.Brain` subclass to embed in Eelbrain"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from io import BytesIO
import os
from tempfile import mkdtemp
from time import time, sleep
from typing import Any, Literal

import matplotlib
from matplotlib.colors import ListedColormap, Colormap, to_rgb, to_rgba
from matplotlib.image import imsave
import mne
from mne.io.constants import FIFF
import numpy as np
import scipy.ndimage

from .._data_obj import NDVar, SourceSpace, UTS, asndvar
from .._exceptions import KeysMissing
from .._stats.testnd import NDTest
from .._text import ms
from .._types import ColorArg, PathArg
from ..fmtxt import Image
from ._base import CONFIG, TimeSlicer, AxisScale, do_autorun, find_fig_cmaps, find_fig_vlims, fix_vlim_for_cmap, use_inline_backend
from ._color_luts import p_lut
from ._colors import ColorBar, ColorList
from ._styles import colors_for_oneway


HEMI_ID_TO_STR = {FIFF.FIFFV_MNE_SURF_LEFT_HEMI: 'lh',
                  FIFF.FIFFV_MNE_SURF_RIGHT_HEMI: 'rh'}
OTHER_HEMI = {'lh': 'rh', 'rh': 'lh'}
# default size
BRAIN_H = 250
BRAIN_W = 300
# camera parallel scale (half of the view height in mm)
PARALLEL_SCALE = {'inflated': 95}
DEFAULT_PARALLEL_SCALE = 75


def get_source_dim(ndvar):
    if isinstance(ndvar, SourceSpace):
        return ndvar
    elif isinstance(ndvar, NDVar):
        for source in ndvar.dims:
            if isinstance(source, SourceSpace):
                return source
        raise ValueError("ndvar has no surface-based SourceSpace dimension")
    else:
        raise TypeError(f"{ndvar=}; needs to be NDVar or surface-based SourceSpace")


class BrainFigure(matplotlib.figure.Figure):
    "Display the current rendering of a Brain in a matplotlib figure (for interactive notebooks)"

    def __init__(self, brain: Brain):
        dpi = matplotlib.rcParams['figure.dpi']
        width, height = brain.plotter.window_size
        matplotlib.figure.Figure.__init__(self, (width / dpi, height / dpi), dpi)
        ax = self.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        self._brain = brain
        self._image = ax.imshow(brain.screenshot())
        self._image_stale = False
        # redraw whenever the brain re-renders (data, time, camera, ...)
        brain.plotter.add_on_render_callback(self._on_render)

    def _on_render(self, plotter):
        if self._image_stale:  # includes the render for the screenshot itself
            return
        self._image_stale = True
        self.canvas.draw_idle()

    def draw(self, renderer):
        # Retrieve the image only when the figure is drawn, because one update of the brain can render several times
        if self._image_stale:
            self._image.set_data(self._brain.screenshot())
            self._image_stale = False
        matplotlib.figure.Figure.draw(self, renderer)


class Brain(TimeSlicer, mne.viz.Brain):
    """:class:`mne.viz.Brain` subclass returned by :mod:`plot.brain` functions

    :class:`mne.viz.Brain` subclass adding Eelbrain GUI integration and
    methods to visualize data in :class:`NDVar` format. The brain is rendered
    off-screen with PyVista and displayed in an Eelbrain window; retrieve
    images with :meth:`.image`, :meth:`.screenshot` or :meth:`.save_image`.

    Parameters
    ----------
    subject
        Subject name.
    hemi
        'both': both hemispheres are shown in the same window;
        'split': hemispheres are displayed side-by-side in different viewing
        panes.
    surf
        Freesurfer surface mesh name (ie 'white', 'inflated', etc.).
    title
        Title for the window.
    cortex
        Specifies how the cortical surface is rendered. Options:

            1. The name of one of the preset cortex styles:
               ``'classic'`` (default), ``'high_contrast'``,
               ``'low_contrast'``, or ``'bone'``.
            2. A color-like argument to render the cortex as a single
               color, e.g. ``'red'`` or ``(0.1, 0.4, 1.)``.
            3. A list of two colors used to render binarized curvature
               values, e.g. ``['red', 'blue']`` or ``[(1, 0, 0), (0, 0, 1)]``.
            4. A dict with keys ``colormap``, ``vmin`` and ``vmax`` for
               rendering curvature values with a colormap, e.g.,
               ``{'colormap': 'Greys', 'vmin': -1, 'vmax': 2}``.
    alpha
        Alpha level to control opacity of the cortical surface
        (``0 <= alpha <= 1``).
    background, foreground
        color of the background and foreground of the display window
    subjects_dir
        If not None, this directory will be used as the subjects directory
        instead of the value set using the SUBJECTS_DIR environment
        variable.
    views
        views to use
    offset
        If True, aligs origin with medial wall. Useful for viewing inflated
        surface where hemispheres typically overlap (Default: True)
    show_toolbar
        Ignored (kept for backwards compatibility).
    offscreen
        Ignored (kept for backwards compatibility; rendering is always
        off-screen).
    interaction
        Can be "trackball" (default) or "terrain", i.e. a turntable-style
        camera.
    w, h
        Figure width and height.
    axw, axh
        Width and height of the individual viewing panes.
    name
        Window title (alternative to ``title`` for consistency with other
        Eelbrain figures).
    pos
        Position of the new window on the screen.
    show
        Show the brain in a window (default ``True``; the brain is rendered
        off-screen in any case, the window displays the rendered image).
    run
        Run the Eelbrain GUI app (default is True for interactive plotting and
        False in scripts).
    interactive
        Make the brain interactive when it is displayed in a notebook: in
        `marimo <https://marimo.io>`_, the displayed image is updated whenever
        the brain changes (e.g., when the time is set through a linked plot).
        The default is ``False`` and can be changed with :func:`configure`.

    Notes
    -----
    The documentation lists only the methods that Eelbrain adds to or overrides
    from the :class:`mne.viz.Brain` super-class. For complete functionality see
    the MNE-Python documentation.

    Initializing a :class:`Brain` object is expensive. When plotting multiple
    overlays on the same brain, it is more economical to initialize only one
    :class:`Brain` object and adding/removing the data layers in a loop.
    Pseudo-code for an example adding images to a table::

        table = fmtxt.Table('ll')
        b = brain(source_space, hemi=hemi, …)
        for data_layer in data_layers:
            table.cell(data_layer.name)
            b.add_ndvar(data_layer, ...)
            im = b.image()
            table.cell(im)
            b.remove_data()
            b.remove_labels()

    For another example see the implementation of :class:`~plot.brain.SequencePlotter`.
    """
    _display_time_in_frame_title = True

    def __init__(
            self,
            subject: str,
            hemi: Literal['lh', 'rh', 'both', 'split'],
            surf: str = 'inflated',
            title: str = None,
            cortex: str | tuple | dict = "classic",
            alpha: float = 1.0,
            background: ColorArg = "white",
            foreground: ColorArg = "black",
            subjects_dir: PathArg = None,
            views: str | Sequence[str] = 'lat',
            offset: bool = True,
            show_toolbar: bool = False,
            offscreen: bool = False,
            interaction: str = 'trackball',
            w: float = None,
            h: float = None,
            axw: float = None,
            axh: float = None,
            name: str = None,
            pos: tuple[int, int] = None,
            source_space: SourceSpace = None,
            show: bool = True,
            run: bool = None,
            interactive: bool = None,
    ):
        if interactive is None:
            interactive = CONFIG['interactive']
        self.__interactive = interactive
        self.__figure = None
        self.__data = []
        self.__n_layers = 0
        self.__annot = None
        self.__labels = {}  # {name: color}
        self.__label_names = {}  # {name: [mne label names]}
        self.__time_index = 0
        self.__source_space = source_space
        self.__subject = subject
        self.__surf = surf
        self.__closed = False
        self.__vertex_selection_color = None
        self.__has_vertex_selection = False
        self._smoothing_steps = None
        self.hemi = hemi
        self._frame = None

        if isinstance(views, str):
            views = [views]
        elif not isinstance(views, list):
            views = list(views)
        n_rows = len(views)

        if hemi == 'split':
            n_columns = 2
        elif hemi in ('lh', 'rh', 'both'):
            n_columns = 1
        else:
            raise ValueError(f"{hemi=}")

        # layout
        if w is None and axw is None:
            if h is None and axh is None:
                axw = BRAIN_W
                axh = BRAIN_H
            else:
                if axh is None:
                    axh = int(round(h / n_rows))
                axw = int(round(axh * (BRAIN_W / BRAIN_H)))
        elif h is None and axh is None:
            if axw is None:
                axw = int(round(w / n_columns))
            axh = int(round(axw * (BRAIN_H / BRAIN_W)))

        if w is None:
            w = axw * n_columns

        if h is None:
            h = axh * n_rows

        if title is None:
            if name is None:
                title = subject
            elif isinstance(name, str):
                title = name
            else:
                raise TypeError(f"{name=} (str required)")
        elif not isinstance(title, str):
            raise TypeError(f"{title=} (str required)")

        if foreground is None:
            foreground = 'black'
        if background is None:
            background = 'white'

        if subjects_dir is not None:
            subjects_dir = os.path.expanduser(subjects_dir)
        self.__subjects_dir = mne.utils.get_subjects_dir(subjects_dir, raise_error=True)
        self.__title = title

        with mne.viz.use_3d_backend('offscreen'):
            mne.viz.Brain.__init__(self, subject, hemi, surf, title, cortex, alpha, (w, h), background, foreground, subjects_dir=subjects_dir, views=views, offset=offset, interaction=interaction, show=False)
        TimeSlicer.__init__(self)
        self._png_repr_meta = {'height': h, 'width': w}

        if show and CONFIG['eelbrain'] and not use_inline_backend():
            from .._wxgui.app import get_app  # lazy import: wxPython is optional
            from ._wx_brain import BrainFrame

            get_app()
            self._frame = BrainFrame(None, self, title, w, h, surf, pos)
            if CONFIG['show']:
                self._frame.Show()
                if do_autorun(run):
                    from .._wxgui import run as run_gui  # lazy import for docs
                    run_gui()

    def __repr__(self):
        args = [self.__subject, self.hemi, self.__surf]
        if isinstance(self._time_dim, UTS):
            args.append(f"{len(self._time_dim)} time points {ms(self._time_dim.tmin)}-{ms(self._time_dim.tstop)} ms")
        return f"<plot.brain.Brain: {', '.join(args)}>"

    def _asfmtext(self, **_):
        return self.image()

    def _ipython_display_(self):
        """Called by Jupyter notebook to display a brain."""
        if use_inline_backend():
            import IPython.display
            IPython.display.display(self.image())
        else:
            print(repr(self))

    def _mime_(self) -> tuple[str, str | bytes]:
        "Display protocol of marimo"
        if not self.__interactive:
            return 'image/png', self._repr_png_()
        import marimo
        if self.__figure is None:
            self.__figure = BrainFigure(self)
        return marimo.mpl.interactive(self.__figure)._mime_()

    def _repr_png_(self) -> bytes:
        "PNG representation for notebooks that use neither IPython nor marimo"
        buf = BytesIO()
        imsave(buf, self.screenshot(), format='png')
        return buf.getvalue()

    def _check_source_space(self, source):
        "Make sure SourceSpace is compatible"
        source = get_source_dim(source)
        if source.subject != self.__subject:
            raise ValueError(f"Trying to plot NDVar with {source.subject=} on Brain with subject={self.__subject!r}")
        elif self.hemi == 'lh' and source.lh_n == 0:
            raise ValueError("Trying to add NDVar without lh data to plot of lh")
        elif self.hemi == 'rh' and source.rh_n == 0:
            raise ValueError("Trying to add NDVar without rh data to plot of rh")
        return source

    def add_label(self, label, color=None, alpha=1, scalar_thresh=None, borders=False, hemi=None, subdir=None, lighting=False, **kwargs):
        mne.viz.Brain.add_label(self, label, color, alpha, scalar_thresh, borders, hemi, subdir)
        if color is None:
            color = getattr(label, 'color', None) or "crimson"
        name = label if isinstance(label, str) else label.name
        self.__labels[name] = color
        self.__label_names[name] = [name]

    def add_mask(
            self,
            source: SourceSpace,
            color: ColorArg = (0, 0, 0, 0.5),
            smoothing_steps: int = None,
            alpha: float = None,
            subjects_dir: PathArg = None,
    ):
        """Add a mask shading areas that are not included in an NDVar

        Parameters
        ----------
        source
            SourceSpace.
        color
            Mask color, can include alpha (defauls is black with alpha=0.5:
            ``(0, 0, 0, 0.5)``).
        smoothing_steps
            Smooth transition at the mask's border. If smoothing, the mask is
            added as data layer, otherwise it is added as label.
        alpha
            Alpha for the mask (supercedes alpha in ``color``).
        subjects_dir
            Use this directory as the subjects directory.
        """
        source = self._check_source_space(source)
        if color is True:
            color = (0, 0, 0, 0.5)
        color = to_rgba(color, alpha)
        if smoothing_steps is not None:
            # generate LUT
            lut = np.repeat(np.reshape(color, (1, 4)), 256, 0)
            lut[:, 3] = np.linspace(color[-1], 0, 256)
            np.clip(lut, 0, 1, lut)
            lut *= 255
            lut = np.round(lut).astype(np.uint8)
            # generate mask Label
            mask_ndvar = source._mask_ndvar(subjects_dir)
            self.add_ndvar(mask_ndvar, lut, 0., 1., smoothing_steps, False, None)
        else:
            lh, rh = source._mask_label(subjects_dir)
            if self.hemi == 'lh':
                rh = None
            elif self.hemi == 'rh':
                lh = None

            if source.lh_n and lh:
                self.add_label(lh, color[:3], color[3])
            if source.rh_n and rh:
                self.add_label(rh, color[:3], color[3])

    def add_ndvar(
            self,
            ndvar: NDVar,
            cmap: Any = None,
            vmin: float = None,
            vmax: float = None,
            smoothing_steps: int = None,
            colorbar: bool = False,
            time_label: str | Callable = 'ms',
            lighting: bool = False,
            contours: bool | Sequence[float] = None,
            alpha: float = 1,
            remove_existing: bool = False,
    ):
        """Add data layer form an NDVar

        Parameters
        ----------
        ndvar
            NDVar with SourceSpace dimension and optional time dimension, i.e.
            dimensions ``([case,] source[, time])``. If it
            contains a :class:`Case` dimension, the average over cases is
            displayed. Values outside of the source-space, as well as masked
            values are set to 0, assuming a colormap in which 0 is transparent.
        cmap
            Colormap. Can be the name of a matplotlib colormap, a list of
            colors, or a custom lookup table (an n x 4 array with RBGA values
            between 0 and 255).
        vmin
            Lower endpoint for the colormap. Needs to be set explicitly if
            ``cmap`` is a LUT array.
        vmax
            Upper endpoint for the colormap. Needs to be set explicitly if
            ``cmap`` is a LUT array.
        smoothing_steps
            Number of smoothing steps if data is spatially undersampled
            (:meth:`mne.viz.Brain.add_data` argument).
        colorbar
            Add a colorbar to the figure (use ``.plot_colorbar()`` to plot a
            colorbar separately).
        time_label
            Label to show time point. Use ``'ms'`` or ``'s'`` to display time in
            milliseconds or in seconds, or supply a custom formatter for time
            values in seconds (default is ``'ms'``).
        lighting
            Ignored (kept for backwards compatibility; all layers are rendered
            with the same lighting).
        contours
            Currently not supported.
        alpha
            Alpha value for the data layer (0 = tranparent, 1 = opaque).
        remove_existing
            Remove data layers that have been added previously (default False).
        """
        if contours is not None:
            raise NotImplementedError("contours are not supported with the PyVista-based Brain")
        ndvar = asndvar(ndvar)
        # check input data and dimensions
        source = self._check_source_space(ndvar)
        # find ndvar time axis
        if ndvar.ndim == 1 + ndvar.has_case:
            if ndvar.has_case:
                ndvar = ndvar.mean('case')
            time_dim = times = time_label = None
            data_dims = (source.name,)
        elif ndvar.ndim != 2:
            if ndvar.has_case:
                raise ValueError(f"{ndvar=}: must be one- or two dimensional. If you meant to plot the average of cases, use ndvar.mean('case')")
            raise ValueError(f"{ndvar=}: must be one- or two dimensional")
        elif ndvar.has_dim('time'):
            time_dim = ndvar.time
            times = ndvar.time.times
            data_dims = (source.name, 'time')
            if time_label == 'ms':
                def time_label(x): return f'{x * 1000:.0f} ms'
            elif time_label == 's':
                time_label = '%.3f s'
            elif time_label is False:
                time_label = None
        else:
            data_dims = ndvar.get_dimnames((source.name, None))
            time_dim = ndvar.get_dim(data_dims[1])
            times = np.arange(len(time_dim))
            time_label = None

        # remove existing data before modifying attributes
        if remove_existing:
            self.remove_data()

        # make sure time axis is compatible with existing data
        if isinstance(time_dim, UTS):
            self._init_time_dim(time_dim)

        # find colormap parameters
        meas = ndvar.info.get('meas')
        if cmap is None or isinstance(cmap, (str, Colormap)):
            epochs = ((ndvar,),)
            cmaps = find_fig_cmaps(epochs, cmap, alpha=True)
            vlims = find_fig_vlims(epochs, vmax, vmin, cmaps, unmask=False)
            vmin, vmax = vlims[meas]
            cmap = cmaps[meas]
        if isinstance(cmap, str):
            cmap = matplotlib.colormaps[cmap]
        elif not isinstance(cmap, Colormap):
            cmap = ListedColormap(np.asarray(cmap) / 255., ndvar.name or 'LUT')

        if smoothing_steps is None and source.kind == 'ico':
            smoothing_steps = source.grade + 1
        self._smoothing_steps = smoothing_steps

        # determine which hemispheres we're adding data to
        hemis = [hemi for hemi in ('lh', 'rh') if self.hemi in (hemi, 'both', 'split') and getattr(source, f'{hemi}_n')]
        data_hemi = hemis[0] if len(hemis) == 1 else 'both'

        # add data
        key = f'eelbrain-{self.__n_layers}'
        self.__n_layers += 1
        fmid = (vmin + vmax) / 2
        if colorbar and self.hemi == 'split' and hemis == ['rh']:
            colorbar = (self.plotter.shape[0] - 1, 1)  # the default, bottom left, is a view of the left hemisphere
        with self._keep_view():
            for hemi in hemis:
                data = ndvar.sub(**{source.name: hemi}).get_data(data_dims, 0)
                vertices = source.lh_vertices if hemi == 'lh' else source.rh_vertices
                # MNE adds the time label and colorbar once, to the bottom left view
                self.add_data(data, fmin=vmin, fmid=fmid, fmax=vmax, center=None, transparent=False, colormap=cmap, alpha=alpha, vertices=vertices, smoothing_steps=smoothing_steps, time=times, time_label=time_label, colorbar=colorbar, hemi=hemi, remove_existing=False, key=key)
            # MNE shows all data layers at the first time point after adding data
            if self.__time_index:
                self.set_time_point(self.__time_index)

        self.__data.append({
            'hemi': data_hemi,
            'data': ndvar,
            'key': key,
            'cmap': cmap,
            'vmin': vmin,
            'vmax': vmax,
        })

    def add_ndvar_annotation(
            self,
            ndvar: NDVar,
            colors: dict = None,
            borders: bool | int = True,
            alpha: float = 1,
            lighting: bool = True,
    ):
        """Add annotation from labels in an NDVar

        Parameters
        ----------
        ndvar
            NDVar of :class:`int`, in which each unique integer indicates a
            label. By default,
            ``0`` is interpreted as unlabeled, but this can be overridden by
            providing a ``colors`` dictionary that contains an entry for ``0``.
        colors
            Dictionary mapping label IDs to colors.
        borders
            Show label borders (instead of solid labels). If int, specify the
            border width.
        alpha
            Opacity of the labels (``0 <= alpha <= 1``; default 1).
        lighting
            Ignored (kept for backwards compatibility).
        """
        source = self._check_source_space(ndvar)
        x = ndvar.get_data(source.name)
        if x.dtype.kind not in 'iu':
            raise TypeError(f"Need NDVar of integer type, not {x.dtype!r}")
        # determine colors
        label_values = np.unique(x)
        if colors is None or isinstance(colors, str):
            cells = np.setdiff1d(label_values, [0], assume_unique=True)
            colors = colors_for_oneway(cells, cmap=colors)
        elif isinstance(colors, dict):
            missing = np.setdiff1d(label_values, list(colors))
            if 0 not in colors:
                missing = np.setdiff1d(missing, [0], assume_unique=True)
            if len(missing):
                raise KeysMissing(missing, 'colors', colors)
        else:
            raise TypeError(f"colors={colors}")
        # generate labels
        sss = source.get_source_space()
        indexes = (slice(None, source.lh_n), slice(source.lh_n, None))
        labels = []
        for ss, vertices, index in zip(sss, source.vertices, indexes):
            hemi = HEMI_ID_TO_STR[ss['id']]
            if self.hemi == OTHER_HEMI[hemi]:
                continue
            x_hemi = x[index]
            for value in np.unique(x_hemi):
                if value not in colors:
                    continue
                label = mne.Label(vertices[x_hemi == value], hemi=hemi, color=to_rgba(colors[value]), subject=source.subject)
                labels.append(label.fill(sss, f'{value}-{hemi}'))

        if labels:
            self.add_annotation(labels, borders, alpha, hover=False)
        self.__annot = colors

    def add_ndvar_label(
            self,
            ndvar: NDVar,
            color: ColorArg = (1, 0, 0),
            borders: bool | int = False,
            name: str = None,
            alpha: float = None,
            lighting: bool = False,
    ):
        """Draw a boolean NDVar as label.

        Parameters
        ----------
        ndvar
            Boolean NDVar.
        color
            anything matplotlib accepts: string, RGB, hex, etc. (default
            "crimson")
        borders
            Show only label borders. If int, specify the number of steps
            (away from the true border) along the cortical mesh to include
            as part of the border definition.
        name
            Name for the label (for display in legend).
        alpha
            Alpha level to control opacity (``0 <= alpha <= 1``).
        lighting
            Ignored (kept for backwards compatibility).

        Notes
        -----
        To remove previously added labels, run Brain.remove_labels().
        """
        if color is None:
            color = (1, 0, 0)
        source = self._check_source_space(ndvar)
        x = ndvar.get_data(source.name)
        if x.dtype.kind != 'b':
            raise ValueError(f"Require NDVar of type bool, got {x.dtype!r}")
        if name is None:
            name = str(ndvar.name)
        color = to_rgba(color, alpha)
        lh_vertices = source.lh_vertices[x[:source.lh_n]]
        rh_vertices = source.rh_vertices[x[source.lh_n:]]
        lh, rh = source._label((lh_vertices, rh_vertices), name, color[:3])
        mne_names = []
        for hemi, label in (('lh', lh), ('rh', rh)):
            if not label or self.hemi == OTHER_HEMI[hemi]:
                continue
            existing = [l.name for l in self.labels[hemi]]
            while label.name in existing:
                label.name += '_'
            mne.viz.Brain.add_label(self, label, color[:3], color[3], borders=borders)
            mne_names.append(label.name)
        self.__labels[name] = color
        self.__label_names.setdefault(name, []).extend(mne_names)

    def add_ndvar_p_map(
            self,
            p_map: NDVar | NDTest,
            param_map: NDVar = None,
            p0: float = 0.05,
            p1: float = 0.01,
            p0alpha: float = 0.5,
            *args,
            **kwargs,
    ):
        """Add a map of p-values as data-layer

        Parameters
        ----------
        p_map
            Map of p values, or test result.
        param_map
            Statistical parameter covering the same data points as p_map. Only the
            sign is used, for incorporating the directionality of the effect into
            the plot.
        p0
            Highest p-value that is visible.
        p1
            P-value where the colormap changes from ramping alpha to ramping color.
        p0alpha
            Alpha at ``p0`` (``0 <= p0alpha <= 1``). Set to 0 for a smooth transition, or a larger value to
            clearly delineate significant regions (default 0.5).
        ...
            Other parameters for :meth:`.add_ndvar`.
        """
        from .._stats.testnd import NDTest, MultiEffectNDTest

        if isinstance(p_map, NDTest):
            if isinstance(p_map, MultiEffectNDTest):
                raise NotImplementedError(f"plot.brain.p_map for {p_map.__class__.__name__}")
            elif param_map is not None:
                raise TypeError(f"{param_map=} when p_map is NDTest result")
            res = p_map
            p_map = res.p
            param_map = res._statistic_map
        p_map, cmap, vmax = p_lut(p_map, param_map, p0, p1, p0alpha)
        self.add_ndvar(p_map, cmap, -vmax, vmax, *args, **kwargs)

    def close(self):
        "Close the figure"
        if self.__closed:
            return
        self.__closed = True
        if self._frame is not None:
            frame = self._frame
            self._frame = None
            frame.Close()
        mne.viz.Brain.close(self)

    @property
    def closed(self):
        return self.__closed

    def copy_screenshot(self):
        "Copy the currently shown image to the clipboard"
        from .._wxgui import wx

        tempdir = mkdtemp()
        tempfile = os.path.join(tempdir, "brain.png")
        self.save_image(tempfile, 'rgba')

        bitmap = wx.Bitmap(tempfile, wx.BITMAP_TYPE_PNG)
        bitmap_obj = wx.BitmapDataObject(bitmap)

        if not wx.TheClipboard.IsOpened():
            open_success = wx.TheClipboard.Open()
            if open_success:
                wx.TheClipboard.SetData(bitmap_obj)
                wx.TheClipboard.Close()
                wx.TheClipboard.Flush()

    def _get_cmap_params(self, layer=0, label=True):
        """Return parameters required to plot a colorbar"""
        data = self.__data[layer]
        return data['cmap'], data['vmin'], data['vmax']

    def _has_annot(self):
        return bool(self.__annot)

    def _has_data(self):
        return bool(self.__data)

    def _has_labels(self):
        return bool(self.__labels)

    def enable_vertex_selection(self, color: ColorArg = 'red'):
        """Find source space vertice by right-clicking on the brain

        After enabling this functionality, each right-click on the brain will
        mark the closest vertex and the vertex number will be printed in the
        terminal.

        Parameters
        ----------
        color
            Color for the vertex marker.

        Examples
        --------
        Load a source space and plot it to be able to select vertices::

            ss = SourceSpace.from_file('directory/mri_subjects', 'fsaverage', 'ico-4')
            brain = plot.brain.brain(ss)
            brain.enable_vertex_selection()

        """
        if self.__source_space is None:
            raise RuntimeError("Can't enable vertex selection for brain without source space")
        elif self._frame is None:
            raise RuntimeError("Vertex selection requires a brain window")
        self.__vertex_selection_color = color

    def _pick_vertex(self, x: float, y: float):
        "Select the vertex at display coordinates ``(x, y)`` (origin at the bottom left)"
        if self.__vertex_selection_color is None:
            return
        from vtkmodules.vtkRenderingCore import vtkCellPicker

        width, height = self.plotter.window_size
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        for i, renderer in enumerate(self.plotter.renderers):
            x0, y0, x1, y1 = renderer.GetViewport()
            if not (x0 * width <= x <= x1 * width and y0 * height <= y <= y1 * height):
                continue
            if not picker.Pick(x, y, 0, renderer):
                return
            vertex = picker.GetPointId()
            if self.hemi in ('lh', 'rh'):
                hemi = self.hemi
            elif self.hemi == 'split':
                hemi = 'rh' if self.plotter.renderers.index_to_loc(i)[1] else 'lh'
            else:  # both hemispheres in one view: find the surface the picked point is on
                dataset = picker.GetDataSet()
                rh_coords = self.geo['rh'].coords
                if dataset.GetNumberOfPoints() == len(rh_coords) and np.allclose(dataset.GetPoint(vertex), rh_coords[vertex], atol=1e-3):
                    hemi = 'rh'
                else:
                    hemi = 'lh'
            self._select_nearest_source(vertex, hemi, self.__vertex_selection_color)
            return

    def _select_nearest_source(self, vertex, hemi, color='red'):
        ss_vertices = self.__source_space.vertices[hemi == 'rh']
        if vertex not in ss_vertices:
            tris = self.geo[hemi].faces
            selected = np.any(tris == vertex, 1)
            for i in range(7):
                selected_v = np.unique(tris[selected])
                index = np.isin(ss_vertices, selected_v)
                if index.any():
                    vertex = ss_vertices[index][0]
                    break
                for v in selected_v:
                    selected |= np.any(tris == v, 1)
            else:
                print("No vertex found in 7 iterations")

        with self._keep_view():
            if self.__has_vertex_selection:
                self.remove_foci('selection')
            self.add_foci([vertex], True, hemi=hemi, scale_factor=0.5, color=color, name='selection')
        self.__has_vertex_selection = True
        tag = 'L' if hemi == 'lh' else 'R'
        print(f'{tag}{vertex}')

    def image(
            self,
            name: str = None,
            format: str = 'png',
            alt: str = None,
            mode: Literal['rgb', 'rgba'] = 'rgb',
    ):
        """Create an FMText Image from a screenshot

        Parameters
        ----------
        name
            Name for the file (without extension; default is ``data.name`` or
            'brain').
        format
            File format (default 'png').
        alt
            Alternate text, placeholder in case the image can not be found
            (HTML `alt` tag).
        mode
            ``'rgb'`` to render solid background, or ``'rgba'`` to
            include alpha channel for a transparent background (default).
        """
        if name is None:
            for data in self.__data:
                name = data['data'].name
                if name:
                    break
            else:
                name = 'brain'
        im = self.screenshot(mode)
        return Image.from_array(im, name, format, alt, **self._png_repr_meta)

    def _im_array(self):
        return self.screenshot('rgba')

    def plot_colorbar(
            self,
            label: str | bool = True,
            label_position: Literal['left', 'right', 'top', 'bottom'] = None,
            label_rotation: float = None,
            clipmin: float = None,
            clipmax: float = None,
            orientation: Literal['horizontal', 'vertical'] = 'horizontal',
            width: float = None,
            ticks: dict[float, str] | Sequence[float] = None,
            layer: int = None,
            *args,
            **kwargs,
    ):
        """Plot a colorbar corresponding to the displayed data

        Parameters
        ----------
        label
            Label for the x-axis (default is based on the data).
        label_position
            Position of the axis label. Valid values depend on orientation.
        label_rotation
            Angle of the label in degrees (For horizontal colorbars, the default is
            0; for vertical colorbars, the default is 0 for labels of 3 characters
            and shorter, and 90 for longer labels).
        clipmin
            Clip the color-bar below this value.
        clipmax
            Clip the color-bar above this value.
        orientation
            Orientation of the bar (default is horizontal).
        width
            Width of the color-bar in inches.
        ticks
            Customize tick-labels on the colormap; either a dictionary with
            tick-locations and labels, or a sequence of tick locations.
        layer
            If the brain contains multiple data layers, plot a colorbar for
            only one (int in the order ndvars were added; default is to plot
            colorbars for all layers).

        Returns
        -------
        colorbar : :class:`~eelbrain.plot.ColorBar` | list
            ColorBar plot object (list of colorbars if more than one data layer
            are present).
        """
        if not self.__data:
            raise RuntimeError("Brain has no data to plot colorbar for")

        if layer is None:
            layers = range(len(self.__data))
        else:
            layers = (layer,)

        out = []
        for layer in layers:
            data = self.__data[layer]
            ndvar = data['data']
            if ticks is None:
                ticks = ndvar.info.get('cmap ticks')
            scale = AxisScale(ndvar, label)
            colormap, vmin, vmax = self._get_cmap_params(layer, label)
            out.append(ColorBar(colormap, vmin, vmax, label, label_position, label_rotation, clipmin, clipmax, orientation, scale, (), width, ticks, *args, **kwargs))
            # reset parames
            label = True

        if len(out) == 1:
            return out[0]
        else:
            return out

    def _set_annot(self, annot, borders, alpha):
        "Store annot name to enable plot_legend()"
        self.add_annotation(annot, borders, alpha, hover=False)
        self.__annot = annot

    def play_movie(self, tstart=None, tstop=None, fps=10):
        """Play an animation by setting time"""
        max_wait = 1 / fps
        start = 0 if tstart is None else self._time_dim._array_index(tstart)
        stop = len(self._time_dim) if tstop is None else self._time_dim._array_index(tstop)
        for i in range(start, stop):
            t0 = time()
            self.set_time_point(i)
            dt = time() - t0
            if dt < max_wait:
                sleep(max_wait - dt)

    def plot_legend(self, *args, **kwargs):
        """Plot legend for parcellation

        Parameters
        ----------
        labels : dict
            Alternative (text) label for (brain) labels.
        h : Literal['auto'] | float
            Height of the figure in inches. If 'auto' (default), the height is
            automatically increased to fit all labels.

        Returns
        -------
        legend : :class:`~eelbrain.plot.ColorList`
            Figure with legend for the parcellation.

        See Also
        --------
        plot.brain.annot_legend : plot a legend without plotting the brain
        """
        from ._brain import annot_legend
        if self.__labels:
            return ColorList(self.__labels, self.__labels.keys(), *args, **kwargs)
        elif self.__annot is None:
            raise RuntimeError("Can only plot legend for brain displaying parcellation")
        elif isinstance(self.__annot, str):
            lh = self.__subjects_dir / self.__subject / 'label' / f'lh.{self.__annot}.annot'
            rh = self.__subjects_dir / self.__subject / 'label' / f'rh.{self.__annot}.annot'
            return annot_legend(lh, rh, *args, **kwargs)
        else:
            return ColorList(self.__annot, sorted(self.__annot), *args, **kwargs)

    def remove_data(self, hemi=None):
        """Remove data shown with ``Brain.add_ndvar``"""
        mne.viz.Brain.remove_data(self)
        del self.__data[:]
        self._time_dim = None
        self.__time_index = 0

    def remove_labels(
            self,
            labels: Sequence[str] = None,
            mask: bool = False,
    ):
        """Remove labels shown with ``Brain.add_ndvar_label``

        Parameters
        ----------
        labels
            Labels to remove (default is all labels except the mask).
        mask
            Also remove the mask (labels with names starting with ``mask-``).
        """
        if labels is None:
            labels = [l for l in self.__labels if mask or not l.startswith('mask-')]
        elif isinstance(labels, str):
            labels = [labels]
        else:
            labels = list(labels)
            if not all(isinstance(l, str) for l in labels):
                raise TypeError(f"{labels=}")
        mne_names = []
        for label in labels:
            mne_names.extend(self.__label_names.pop(label, [label]))
            self.__labels.pop(label, None)
        mne.viz.Brain.remove_labels(self, mne_names)

    def save_image(
            self,
            filename: PathArg,
            mode: Literal['rgb', 'rgba'] = 'rgb',
            antialiased: bool = False,
            fake_transparency: Any = None,
    ):
        """Save view from all panels to disk

        Parameters
        ----------
        filename
            Path to new image file.
        mode
            ``'rgb'`` to render solid background (default), or ``'rgba'`` to
            include alpha channel for a transparent background.
        antialiased
            Ignored (kept for backwards compatibility).
        fake_transparency
            Use this color as background color and make it transparent.
            Workaround if ``mode='rgba'`` is broken.

        See also
        --------
        .screenshot : grab current image as array
        """
        if fake_transparency is not None:
            bg_color = to_rgb(fake_transparency)
            for renderer in self.plotter.renderers:
                renderer.set_background(bg_color)
        else:
            bg_color = None
        im: np.ndarray = self.screenshot(mode)
        if bg_color is not None:
            seed = np.zeros(im.shape[:2], bool)
            seed[0, 0] = True
            seed[0, -1] = True
            seed[-1, 0] = True
            seed[-1, -1] = True
            mask = np.all(im[:, :, :3] == [[np.round(np.multiply(bg_color, 255))]], 2)
            transparent = scipy.ndimage.binary_propagation(seed, mask=mask)
            im[:, :, 3] = ~transparent * 255
        imsave(filename, im)

    def screenshot(
            self,
            mode: Literal['rgb', 'rgba'] = 'rgb',
            antialiased: bool = None,
            *,
            time_viewer: bool = False,
            scale: int = 1,
    ) -> np.ndarray:
        """Generate a screenshot of current view

        Parameters
        ----------
        mode
            ``'rgb'`` (default) or ``'rgba'`` for a transparent background.
        antialiased
            Ignored (kept for backwards compatibility).
        time_viewer
            Ignored (:class:`mne.viz.Brain` parameter; there is no time viewer).
        scale
            Scale factor for the image resolution (default 1).

        Returns
        -------
        screenshot
            Image pixel values (``uint8``), shape ``(height, width, n_channels)``.
        """
        return mne.viz.Brain.screenshot(self, mode, scale=scale)

    def set_time_point(self, time_idx: float):
        """Set the time point to display by index

        Parameters
        ----------
        time_idx
            Index of the time point (can be a float to interpolate).
        """
        mne.viz.Brain.set_time_point(self, time_idx)
        self.__time_index = time_idx

    @contextmanager
    def _keep_view(self):
        "Restore the cameras on exit (MNE resets the view when adding data or foci)"
        views = [renderer.camera_position for renderer in self.plotter.renderers]
        yield
        for renderer, view in zip(self.plotter.renderers, views):
            renderer.camera_position = view
        self.plotter.render()

    def _rotate(self, azimuth: float, elevation: float):
        "Rotate the camera of all views (degrees)"
        for renderer in self.plotter.renderers:
            camera = renderer.camera
            camera.Azimuth(azimuth)
            camera.Elevation(elevation)
            camera.OrthogonalizeViewUp()
        self.plotter.render()

    def _zoom(self, factor: float):
        "Zoom all views (``factor > 1`` zooms in)"
        for renderer in self.plotter.renderers:
            camera = renderer.camera
            if camera.parallel_projection:
                camera.parallel_scale = camera.parallel_scale / factor
            else:
                camera.zoom(factor)
        self.plotter.render()

    def set_smoothing_steps(self, n_steps: int):
        """Set the number of smoothing steps for the data layers

        Parameters
        ----------
        n_steps
            Number of smoothing steps.
        """
        self.set_data_smoothing(n_steps)
        self._smoothing_steps = n_steps

    def set_parallel_view(self, forward: float = None, up: float = None, scale: float = None):
        """Set view to parallel projection

        Parameters
        ----------
        forward
            Move the view forward (mm).
        up
            Move the view upward (mm).
        scale
            Camera parallel scale (half of the visible height in mm). Default is
            95 for the inflated surface, 75 otherwise. Smaller numbers
            correspond to zooming in.
        """
        if scale is True:
            scale = PARALLEL_SCALE.get(self.__surf, DEFAULT_PARALLEL_SCALE)
        for renderer in self.plotter.renderers:
            camera = renderer.camera
            if forward is not None or up is not None:
                focal_point = np.array([0., forward or 0., up or 0.])
                position = np.asarray(camera.position) - np.asarray(camera.focal_point) + focal_point
                camera.focal_point = focal_point
                camera.position = position
            if scale is not None:
                camera.parallel_scale = scale
            camera.enable_parallel_projection()
        self.plotter.render()

    def set_size(self, width, height):
        """Set image size in pixels"""
        if self._frame is not None:
            self._frame.SetImageSize(width, height)
        else:
            self.plotter.window_size = (width, height)
        self._png_repr_meta = {'height': height, 'width': width}

    def set_surf(self, surf):
        mne.viz.Brain.set_surf(self, surf)
        self.__surf = surf
        self.set_parallel_view(scale=True)
        if self._frame is not None:
            self._frame.SetSurface(surf)

    def set_title(self, title):
        "Set the window title"
        self.__title = str(title)
        if self._frame is not None:
            self._frame.SetTitle(self.__title)

    def set_vlim(self, v: float = None, vmax: float = None):
        """Change the colormap limits

        If the limit is symmetric, use ``set_vlim(vlim)``; if it is not, use
        ``set_vlim(vmin, vmax)``.

        Parameters
        ----------
        v
            If this is the only value specified it is interpreted as the upper
            end of the scale, and the lower end is determined based on
            the colormap to be ``-v`` or ``0``. If ``vmax`` is also specified,
            ``v`` specifies the lower end of the scale.
        vmax
            Upper end of the color scale.

        Notes
        -----
        Only affects the most recently added data layer.
        """
        if not self.__data:
            raise RuntimeError('No data added with Brain.add_ndvar()')
        data = self.__data[-1]
        if vmax is None:
            vmin, vmax = fix_vlim_for_cmap(None, abs(v), data['cmap'])
        else:
            vmin = v
        self.update_lut(fmin=vmin, fmid=(vmin + vmax) / 2, fmax=vmax)
        data['vmin'] = vmin
        data['vmax'] = vmax

    def get_vlim(self):
        "``(vmin, vmax)`` for the most recently added data layer"
        if not self.__data:
            raise RuntimeError('No data added with Brain.add_ndvar()')
        data = self.__data[-1]
        return data['vmin'], data['vmax']

    def _update_time(self, t, fixate):
        if self._time_dim is None or self.__closed:
            return
        index = self._time_dim._array_index(t)
        if index != self.__time_index:
            self.set_time_point(index)
