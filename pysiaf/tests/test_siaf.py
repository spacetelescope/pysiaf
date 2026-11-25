#!/usr/bin/env python
"""Tests for the pysiaf siaf classes."""

import pytest

from pysiaf import Siaf


@pytest.mark.parametrize('instrument', ['nircam', 'hst', 'roman'])
def test_list_apertures(instrument, capsys):
    """A Siaf read from disk has a table of contents and list_apertures prints it."""
    siaf = Siaf(instrument)

    assert list(siaf.toc['AperName']) == list(siaf.apernames)

    siaf.list_apertures()

    assert 'AperName' in capsys.readouterr().out


def test_list_apertures_selection(capsys):
    """The instrument and shape arguments restrict the printed list."""
    siaf = Siaf('hst')
    expected = {name for name, aperture in siaf.apertures.items()
                if aperture.InstrName == 'COS' and aperture.AperShape == 'CIRC'}
    assert 0 < len(expected) < len(siaf)

    siaf.list_apertures(instrument='COS', shape='CIRC')

    # astropy may shorten a long table, so check the rows that were printed
    printed = set(capsys.readouterr().out.split()) & set(siaf.apernames)
    assert len(printed) > 0
    assert printed <= expected


def test_delete_aperture_single_name():
    """A single aperture name given as a string removes that aperture."""
    siaf = Siaf('nircam')
    n_apertures = len(siaf)
    assert 'NRCA1_FULL' in siaf.apernames

    siaf.delete_aperture('NRCA1_FULL')

    assert 'NRCA1_FULL' not in siaf.apernames
    assert len(siaf) == n_apertures - 1
    assert list(siaf.toc['AperName']) == list(siaf.apernames)


@pytest.mark.parametrize('container', [list, tuple])
def test_delete_aperture_several_names(container):
    """Several aperture names are removed in one call."""
    siaf = Siaf('nircam')
    n_apertures = len(siaf)
    names = container(['NRCA1_FULL', 'NRCA2_FULL'])

    siaf.delete_aperture(names)

    assert not set(names) & set(siaf.apernames)
    assert len(siaf) == n_apertures - 2
    assert list(siaf.toc['AperName']) == list(siaf.apernames)


def test_delete_aperture_unknown_name():
    """An unknown aperture name is reported with the full name."""
    siaf = Siaf('nircam')

    with pytest.raises(KeyError, match='NOT_AN_APERTURE'):
        siaf.delete_aperture('NOT_AN_APERTURE')
