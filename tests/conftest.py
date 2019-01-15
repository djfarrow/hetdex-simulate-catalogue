""" Define global fixtures here """

from __future__ import (print_function, absolute_import)

import py
import os
from ConfigParser import RawConfigParser
import pytest

@pytest.fixture(scope='session')
def datadir():
    """ Return a py.path.local object for the test data directory"""
    return py.path.local(os.path.dirname(__file__)).join('data')

@pytest.fixture(scope='session')
def config(datadir):
    config_fn = datadir.join("universe.cfg").strpath
    config = RawConfigParser()
    config.read(config_fn)

    return config


