#!/usr/bin/env python
"""Tests for the pysiaf iando/ write.py and read.py functions.

Authors
-------

    Shannon Osborne

"""
import os

import pytest

from ..aperture import JwstAperture
from ..siaf import ApertureCollection
from ..iando import write
from ..iando.write import write_jwst_siaf

ON_GITHUB_ACTIONS = '/home/runner' in os.path.expanduser('~') or '/Users/runner' in os.path.expanduser('~')


@pytest.mark.skipif(ON_GITHUB_ACTIONS, reason="Don't want to write and remove dirs on GHA Server")
def test_write_jwst_siaf_xml(tmpdir):
    """Basic test to check that JWST SIAF XML file is written out"""

    aperture = JwstAperture()
    aperture.AperName = 'MIRIM_FULL_OSS'
    aperture.InstrName = 'MIRI'
    aperture.VIdlParity = 1
    aperture.DetSciYAngle = 0
    aperture.DetSciParity = 1
    aperture_dict = {
        'MIRIM_FULL_OSS': aperture
    }
    aperture_collection = ApertureCollection(aperture_dict)
    filename = os.path.join(tmpdir, 'test_miri.xml')

    write_jwst_siaf(aperture_collection, filename=filename,
                    file_format='xml', verbose=False)

    assert os.path.isfile(filename)

    # Remove temporary directory
    tmpdir.remove()


@pytest.mark.skipif(ON_GITHUB_ACTIONS, reason="Don't want to write and remove dirs on GHA Server")
def test_write_jwst_siaf_xlsx(tmpdir):
    """Basic test to check that JWST SIAF XLSX file is written out"""

    aperture = JwstAperture()
    aperture.AperName = 'MIRIM_FULL_OSS'
    aperture.InstrName = 'MIRI'
    aperture.VIdlParity = 1
    aperture.DetSciYAngle = 0
    aperture.DetSciParity = 1
    aperture_dict = {
        'MIRIM_FULL_OSS': aperture
    }
    aperture_collection = ApertureCollection(aperture_dict)
    filename = os.path.join(tmpdir, 'test_miri.xlsx')

    write_jwst_siaf(aperture_collection, filename=filename,
                    file_format='xlsx', verbose=False)

    assert os.path.isfile(filename)

    # Remove temporary directory
    tmpdir.remove()


def _raise_oserror():
    raise OSError(6, 'No such device or address')


@pytest.mark.skipif(ON_GITHUB_ACTIONS, reason="Don't want to write and remove dirs on GHA Server")
@pytest.mark.parametrize('file_format', ['xml', 'xlsx'])
def test_write_jwst_siaf_without_login_terminal(tmpdir, monkeypatch, file_format):
    """Writing works when os.getlogin() fails, e.g. in CI or containers"""

    monkeypatch.setattr(os, 'getlogin', _raise_oserror)

    aperture = JwstAperture()
    aperture.AperName = 'MIRIM_FULL_OSS'
    aperture.InstrName = 'MIRI'
    aperture.VIdlParity = 1
    aperture.DetSciYAngle = 0
    aperture.DetSciParity = 1
    aperture_collection = ApertureCollection({'MIRIM_FULL_OSS': aperture})
    filename = os.path.join(tmpdir, 'test_miri.{}'.format(file_format))

    write_jwst_siaf(aperture_collection, filename=filename,
                    file_format=file_format, verbose=False)

    assert os.path.isfile(filename)


def test_get_username_fallback(monkeypatch):
    """The user name falls back to a placeholder when it can't be found"""

    def _raise():
        raise OSError('no user name')

    monkeypatch.setattr(write.getpass, 'getuser', _raise)
    assert write._get_username() == 'unknown'
