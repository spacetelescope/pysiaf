#!/usr/bin/env python
"""Test plotting methods of Aperture and Siaf class.

Authors
-------

    Johannes Sahlmann

"""

import os

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as pl
import numpy as np
import pytest

from ..utils import rotations
from ..constants import JWST_TEMPORARY_DATA_ROOT
from ..siaf import Siaf, plot_master_apertures, plot_main_apertures

# @pytest.mark.skip(reason="Need to figure out how to set backend")
def test_aperture_plotting():
    """Generate aperture plots and save to png.

    """
    save_plot = True
    plot_dir = os.path.join(JWST_TEMPORARY_DATA_ROOT)
    if not os.path.isdir(plot_dir):
        os.makedirs(plot_dir)

    instrument = 'NIRISS'
    siaf = Siaf(instrument)

    # plot all apertures in SIAF
    pl.figure(figsize=(4, 4), facecolor='w', edgecolor='k')
    for aperture_name, aperture in siaf.apertures.items():
        aperture.plot(color='b')
    pl.title('{} apertures'.format(instrument))
    if save_plot:
        fig_name = os.path.join(plot_dir, '{}_apertures.png'.format(instrument))
        pl.savefig(fig_name, transparent=True, bbox_inches='tight', pad_inches=0.05)

    assert os.path.isfile(fig_name)

    # plot 'master' apertures
    pl.figure(figsize=(8, 8), facecolor='w', edgecolor='k')
    plot_master_apertures(mark_ref=True, color='b')
    pl.title('JWST master apertures')
    if save_plot:
        fig_name = os.path.join(plot_dir, 'JWST_master_apertures.png')
        pl.savefig(fig_name, transparent=True, bbox_inches='tight', pad_inches=0.05)

    assert os.path.isfile(fig_name)

    # plot HST apertures
    siaf = Siaf('HST')
    aperture_names = ['FGS1', 'FGS2', 'FGS3', 'IUVIS1FIX', 'IUVIS2FIX', 'JWFC1FIX', 'JWFC2FIX']

    pl.figure(figsize=(4, 4), facecolor='w', edgecolor='k')
    for aperture_name in aperture_names:
        siaf[aperture_name].plot(color='r', fill_color='darksalmon', mark_ref=True)
    ax = pl.gca()
    ax.set_aspect('equal')
    ax.invert_yaxis()
    pl.title('Some HST apertures')
    if save_plot:
        fig_name = os.path.join(plot_dir, 'HST_apertures.png')
        pl.savefig(fig_name, transparent=True, bbox_inches='tight', pad_inches=0.05)

    assert os.path.isfile(fig_name)


def test_plot_main_apertures():
    save_plot = True
    plot_dir = os.path.join(JWST_TEMPORARY_DATA_ROOT)
    if not os.path.isdir(plot_dir):
        os.makedirs(plot_dir)

    missions = ['hst', 'jwst', 'roman']
    for mission in missions:
        pl.figure()
        plot_main_apertures(mission=mission)

        fig_name = os.path.join(plot_dir, f'main_apertures_{mission}.png')
        pl.savefig(fig_name, transparent=True, bbox_inches='tight', pad_inches=0.05)

        assert os.path.isfile(fig_name)

@pytest.mark.parametrize("ra", [0.0, 0.004, 359.996])
def test_sky_aperture_crossing_zero(ra):
    aperture = Siaf('NIRCam')['NRCA1_FULL']
    aperture.set_attitude_matrix(
        rotations.attitude(aperture.V2Ref, aperture.V3Ref, ra, 0.0, 0.0)
    )
    native_ra, native_dec = aperture.closed_polygon_points('sky', rederive=False)
    assert np.ptp(native_ra) > 359  # calibration corners fall on both sides of zero
    expected = ra + np.rad2deg(
        np.arctan2(np.sin(np.deg2rad(native_ra - ra)),
                   np.cos(np.deg2rad(native_ra - ra)))
    )
    fig, ax = pl.subplots()
    try:
        aperture.plot(frame='sky', ax=ax, label=True, mark_ref=True,
                      show_frame_origin='idl')
        np.testing.assert_allclose(ax.lines[0].get_xdata(), expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), native_dec)
        np.testing.assert_allclose(ax.patches[0].get_xy()[:, 0], expected,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(ax.texts[0].get_position()[0], expected[:-1].mean(),
                                   rtol=0, atol=1e-12)
        for marker in ax.lines[1:]:
            np.testing.assert_allclose(marker.get_xdata(), [ra], rtol=0, atol=1e-12)
    finally:
        pl.close(fig)

@pytest.mark.parametrize("chart", ["source", "limits"])
def test_sky_aperture_overlay_crossing_zero(chart):
    siaf = Siaf('NIRCam')
    central = siaf['NRCA1_FULL']
    attitude = rotations.attitude(central.V2Ref, central.V3Ref, 0, 0, 0)
    fig, ax = pl.subplots()
    try:
        if chart == "source":
            ax.scatter([0], [0])
        else:
            ax.set_xlim(0.1, -0.1)
        for name in ['NRCB1_FULL', 'NRCA1_FULL', 'NRCA2_FULL']:
            aperture = siaf[name]
            aperture.set_attitude_matrix(attitude)
            native_ra, native_dec = aperture.closed_polygon_points('sky', rederive=False)
            expected = np.rad2deg(np.arctan2(np.sin(np.deg2rad(native_ra)),
                                             np.cos(np.deg2rad(native_ra))))
            aperture.plot(frame='sky', ax=ax)
            np.testing.assert_allclose(ax.lines[-1].get_xdata(), expected, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(ax.lines[-1].get_ydata(), native_dec)
        assert np.ptp(ax.dataLim.intervalx) < 0.1
    finally:
        pl.close(fig)


def test_sky_origin_after_transformed_line():
    from matplotlib.transforms import Affine2D

    aperture = Siaf('NIRCam')['NRCA1_FULL']
    aperture.set_attitude_matrix(
        rotations.attitude(aperture.V2Ref, aperture.V3Ref, 200, 30, 40)
    )
    fig, ax = pl.subplots()
    try:
        transform = Affine2D().translate(-350, 0) + ax.transData
        ax.plot([549, 551], [29, 31], transform=transform)
        aperture.plot_frame_origin('sky', which='idl', ax=ax)
        np.testing.assert_allclose(ax.lines[-1].get_xydata(), [[200, 30]], rtol=0, atol=1e-12)
    finally:
        pl.close(fig)
