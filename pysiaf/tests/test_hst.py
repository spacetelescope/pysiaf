#!/usr/bin/env python
"""Tests for pysiaf HST functionality.

Authors
-------
    Johannes Sahlmann

"""

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as pl
import numpy as np
import pytest

from ..aperture import HstAperture
from ..iando import read
from ..siaf import Siaf


def test_hst_aperture_init():
    """Test the initialization of an HstAperture object."""
    hst_aperture = HstAperture()
    hst_aperture.a_v2_ref = -100.
    assert hst_aperture.a_v2_ref == hst_aperture.V2Ref


def test_hst_siaf():
    """Test reading HST SIAF."""
    hst_siaf = Siaf('HST')
    assert len(hst_siaf.apertures) > 1


def test_hst_amudotrep():
    """Test reading amu.rep file containing FGS TVS matrices."""
    amudotrep = read.read_hst_fgs_amudotrep()
    fgs_keys = [key for key in amudotrep if 'fgs' in key]
    assert len(fgs_keys) == 3


@pytest.mark.parametrize('aperture_name', ['LNPSA', 'LFMAC'])
def test_hst_circular_aperture_outline(aperture_name):
    """A circular (CIRC) aperture is a circle of diameter maj around its centre (#343, #336)."""
    aperture = Siaf('HST')[aperture_name]
    assert aperture.a_shape == 'CIRC'

    x, y = aperture.closed_polygon_points('tel')
    assert len(x) == 101
    assert x[0] == x[-1] and y[0] == y[-1]
    radius = np.hypot(x - aperture.v2_cent, y - aperture.v3_cent)
    np.testing.assert_allclose(radius, aperture.maj / 2.)
    # the points go all the way round
    np.testing.assert_allclose([np.ptp(x), np.ptp(y)], aperture.maj)

    x, y = aperture.corners('tel')
    assert len(x) == 4
    np.testing.assert_allclose([x.mean(), y.mean()], [aperture.v2_cent, aperture.v3_cent])


def test_hst_circular_aperture_plot():
    """Circular HST apertures can be plotted (#343, #336)."""
    siaf = Siaf('HST')
    pl.figure()
    for aperture_name in ['LNPSA', 'LFMAC']:
        siaf[aperture_name].plot(color='r', fill_color='darksalmon', mark_ref=True, label=True)
    siaf['LNPSA'].plot(frame='idl')
    siaf['LNPSA'].plot(frame='sci')
    pl.close('all')


def test_hst_rect_aperture_not_implemented():
    """A shape without an outline raises a clear error, not UnboundLocalError."""
    aperture = next(a for a in Siaf('HST').apertures.values() if a.a_shape == 'RECT')
    with pytest.raises(NotImplementedError):
        aperture.corners('tel')
    with pytest.raises(NotImplementedError):
        aperture.closed_polygon_points('tel')


@pytest.mark.parametrize('aperture_name', ['JWFC', 'IUVIS1'])
def test_hst_detector_frame(aperture_name):
    """Without detector attributes, the det frame of an HST aperture is its sci frame (#346)."""
    aperture = Siaf('HST')[aperture_name]
    assert aperture.DetSciYAngle is None and aperture.XDetRef is None

    x = np.array([1., 1000., 2048.])
    y = np.array([1., 500., 2048.])
    np.testing.assert_allclose(aperture.det_to_sci(x, y), (x, y))
    np.testing.assert_allclose(aperture.sci_to_det(x, y), (x, y))
    np.testing.assert_allclose(aperture.convert(1, 1, 'sci', 'det'), (1, 1))
    np.testing.assert_allclose(aperture.det_to_tel(x, y), aperture.sci_to_tel(x, y))
    np.testing.assert_allclose(aperture.det_to_idl(1000, 1000), aperture.sci_to_idl(1000, 1000))
    np.testing.assert_allclose(aperture.tel_to_det(200., 200.), aperture.tel_to_sci(200., 200.))
    x_model, y_model = aperture.detector_transform('det', 'sci')
    np.testing.assert_allclose([x_model(3., 4.), y_model(3., 4.)],
                               [aperture.XSciRef + 3., aperture.YSciRef + 4.])


def test_hst_detector_frame_attributes_are_used():
    """Detector attributes set on an HST aperture are used, also when only some are set."""
    aperture = Siaf('HST')['JWFC']
    aperture.DetSciParity = -1
    aperture.DetSciYAngle = 0.
    # without XDetRef and YDetRef, the detector reference point is the science one
    x_sci, y_sci = aperture.det_to_sci(aperture.XSciRef + 5., aperture.YSciRef + 7.)
    np.testing.assert_allclose([x_sci, y_sci], [aperture.XSciRef - 5., aperture.YSciRef + 7.])

    aperture.XDetRef = aperture.XSciRef + 10.
    aperture.YDetRef = aperture.YSciRef
    x_sci, y_sci = aperture.det_to_sci(aperture.XDetRef + 5., aperture.YDetRef + 7.)
    np.testing.assert_allclose([x_sci, y_sci], [aperture.XSciRef - 5., aperture.YSciRef + 7.])
    np.testing.assert_allclose(aperture.sci_to_det(x_sci, y_sci),
                               [aperture.XDetRef + 5., aperture.YDetRef + 7.])
