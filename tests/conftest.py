""" Define global fixtures here """

from __future__ import (print_function, absolute_import)

import sys
import py
import os
if sys.version_info<(3,0,0):
    from ConfigParser import RawConfigParser
else:
    from configparser import RawConfigParser
import pytest

from line_classifier.misc.tools import generate_cosmology_from_config

@pytest.fixture(scope='session')
def datadir():
    """ Return a py.path.local object for the test data directory"""
    return py.path.local(os.path.dirname(__file__)).join('data')

@pytest.fixture(scope='session')
def config_fn(datadir):
    return datadir.join("universe.cfg").strpath

@pytest.fixture(scope='session')
def config(config_fn):
    config = RawConfigParser()
    config.read(config_fn)

    return config

@pytest.fixture(scope='session')
def cosmo(config):
    return generate_cosmology_from_config(config)

@pytest.fixture(scope='session')
def g_filter_file(datadir):
    return datadir.join("Sloan_r.txt").strpath

@pytest.fixture(scope='session')
def r_filter_file(datadir):
    return datadir.join("Sloan_r.txt").strpath

@pytest.fixture(scope='session')
def z_filter_file(datadir):
    return datadir.join("Sloan_z.txt").strpath

@pytest.fixture(scope='session')
def qe_file(datadir):
    return datadir.join("QE_mosaic.dat").strpath

