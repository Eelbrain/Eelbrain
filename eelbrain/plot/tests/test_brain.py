# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
import os
import sys

import numpy as np
import pytest

from eelbrain import datasets, plot, _info, NDVar
from eelbrain.plot._brain_object import BrainFigure
from eelbrain.testing import hide_plots, requires_mne_testing_data


pytestmark = pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true"
    and sys.platform == "darwin",
    reason="TODO: Segfaults on macOS GitHub Actions",
)


@hide_plots
@requires_mne_testing_data
@pytest.mark.brain
def test_plot_brain(tmp_path):
    """Test plot.brain plots"""
    stc = datasets.get_mne_stc(True, 'oct-4')

    # size
    b = plot.brain.brain(stc.source, hemi='rh', w=400, h=300, mask=False)
    scale = 1 if b._frame is None else b._frame.GetContentScaleFactor()  # HiDPI window
    assert b.screenshot().shape == (300 * scale, 400 * scale, 3)
    assert b.screenshot('rgba').shape == (300 * scale, 400 * scale, 4)
    b.set_size(200, 150)
    assert b.screenshot().shape == (150 * scale, 200 * scale, 3)
    # window
    if b._frame is not None:
        bitmap = b._frame.panel.GetBitmap()
        assert bitmap.GetSize().Get() == (200 * scale, 150 * scale)
        im = b.screenshot()
        b._rotate(20, 5)
        assert not np.array_equal(b.screenshot(), im)
        b._zoom(1.5)
        # selecting a vertex replaces the previous marker and keeps the view
        b.enable_vertex_selection()
        renderer = b.plotter.renderers[0]
        position = renderer.camera.position
        width, height = b.plotter.window_size
        b._pick_vertex(width / 2, height / 2)
        n_actors = len(renderer.actors)
        b._pick_vertex(width / 2 + 10, height / 2)
        assert len(renderer.actors) == n_actors
        assert np.allclose(renderer.camera.position, position)
        # surface
        b.set_surf('white')
        assert b._frame._surf_selector.GetStringSelection() == 'White'
    b.close()
    assert b.closed
    # both hemispheres
    b = plot.brain.brain(stc.source, w=600, h=300, mask=False)
    assert b.screenshot().shape == (300 * scale, 600 * scale, 3)
    b.set_size(400, 150)
    assert b.screenshot().shape == (150 * scale, 400 * scale, 3)
    b.close()

    # standard plot
    y = stc.sub(time=0.090)
    brain = plot.brain.brain(y, mask=False, hemi='lh')
    im_data = brain.screenshot()
    # labels (int)
    labels = y.astype(int)
    brain.add_ndvar_annotation(labels)
    brain.add_ndvar_annotation(labels, 'jet')
    assert not np.array_equal(brain.screenshot(), im_data)
    # labels (bool)
    brain.add_ndvar_label(y > 5, 'blue', name='roi')
    brain.add_ndvar_label(y > 8, 'green', borders=True, name='core')
    assert len(brain.labels['lh']) == 2
    brain.remove_labels('roi')
    assert [label.name for label in brain.labels['lh']] == ['core-lh']
    brain.remove_labels()
    assert brain.labels['lh'] == []
    # labels sharing a name
    brain.add_ndvar_label(y > 5, 'blue', name='roi')
    brain.add_ndvar_label(y > 8, 'green', name='roi')
    brain.remove_labels('roi')
    assert brain.labels['lh'] == []
    # image
    image = brain.image()
    assert image.name == 'brain'
    assert brain._repr_png_().startswith(b'\x89PNG')
    # remove data and add time course
    brain.remove_data()
    brain.add_ndvar(stc)
    assert f'{len(stc.time)} time points' in repr(brain)
    im_0 = brain.screenshot()
    brain.set_time(0.090)
    im_90 = brain.screenshot()
    assert not np.array_equal(im_90, im_0)
    # a second layer keeps the view and the time
    brain.show_view('caudal')
    position = brain.plotter.renderers[0].camera.position
    brain.add_ndvar(stc * 0)
    assert np.allclose(brain.plotter.renderers[0].camera.position, position)
    im_90 = brain.screenshot()
    brain.set_time(0.100)
    assert not np.array_equal(brain.screenshot(), im_90)
    brain.set_time(0.090)
    assert np.array_equal(brain.screenshot(), im_90)
    brain.set_time_point(0)
    brain.set_time(0.090)
    assert np.array_equal(brain.screenshot(), im_90)
    brain.set_vlim(5)
    assert brain.get_vlim() == (-5, 5)
    # movie
    brain.save_movie(tmp_path / 'brain.mov', tmin=0.050, tmax=0.100)
    assert (tmp_path / 'brain.mov').stat().st_size
    brain.close()

    # colorbar: static data, split hemispheres
    ims = []
    for colorbar in (False, True):
        brain = plot.brain.brain(y, hemi='split', colorbar=colorbar, mask=False)
        ims.append(brain.screenshot())
        brain.close()
    assert not np.array_equal(*ims)

    # plot shortcuts
    p = plot.brain.dspm(stc, mask=False)
    cb = p.plot_colorbar()
    cb.close()
    p.close()

    p = plot.brain.dspm(stc, hemi='lh', mask=False)
    cb = p.plot_colorbar()
    cb.close()
    p.close()

    p = plot.brain.cluster(stc, hemi='rh', views='parietal', mask=False)
    cb = p.plot_colorbar()
    cb.close()
    p.close()

    # butterfly plot with time-linked brain
    p, brain = plot.brain.butterfly(stc, interactive=True)
    figure = BrainFigure(brain)  # displays the brain in an interactive notebook
    im_0 = figure._image.get_array().copy()
    p.set_time(0.090)
    figure.draw_without_rendering()
    assert np.array_equal(figure._image.get_array(), brain.screenshot())
    assert not np.array_equal(figure._image.get_array(), im_0)
    p.close()
    brain.close()
    p, brain = plot.brain.butterfly(stc, t=0.090)
    assert p.get_time() == brain.get_time() == 0.090
    p.close()
    brain.close()

    image = plot.brain.bin_table(stc, tstart=0.05, tstop=0.07, tstep=0.01, surf='white', mask=False)
    print(repr(image))
    print(image)

    # plot p-map
    pmap = NDVar(np.random.uniform(0, 1, stc.shape), stc.dims, _info.for_p_map(stc.info))
    p = plot.brain.p_map(pmap, stc, mask=False)
    cb = p.plot_colorbar()
    cb.close()
    p.close()

    # mask
    stcm = stc.mask(stc < 11)
    p = plot.brain.brain(stcm, mask=False)
    p.close()


@hide_plots
@requires_mne_testing_data
@pytest.mark.brain
def test_sequence_plotter():
    stc = datasets.get_mne_stc(True)
    stc_mask = stc > 5

    # time dimension
    y = stc.sub(time=(0.000, 0.200)).bin(0.050)
    y_mask = stc_mask.sub(time=(0.000, 0.200)).bin(0.050, func='max')
    sp = plot.brain.SequencePlotter()
    sp.set_brain_args(surf='white', mask=False)  # the source space required for mask is not in the test dataset
    sp.add_ndvar(y, vmax=10)
    sp.add_ndvar(y_mask)
    sp.plot_table(view='lateral')
    # test internals
    assert sp._get_frame_labels(True) == ['0 - 50 ms', '50 - 100', '100 - 150', '150 - 200']

    # separate NDVars
    sp = plot.brain.SequencePlotter()
    sp.set_brain_args(mask=False)
    sp.add_ndvar(stc.mean(time=(0.150, 0.250)), label='normal')
    sp.add_ndvar(stc.mean(time=(0.150, 0.250)), cmap='jet', label='jet')
    sp.add_ndvar(stc_mask.max(time=(0.150, 0.250)), label='mask')
    sp.plot_table(view='lateral', orientation='vertical')
    # test internals
    assert sp._get_frame_labels(True) == ['normal', 'jet', 'mask']
