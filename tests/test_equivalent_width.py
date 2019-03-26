"""

Test the equivalent width module

"""
import pytest
from numpy import array
from astropy.table import Table

from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner

from simcat.luminosity_assigner import LuminosityAssigner
from simcat.continuum_gen import Filter, ContinuumGenerator
from simcat.equivalent_width import add_continuum_ew_and_els

@pytest.fixture
def g_filter(datadir):
    return Filter(datadir.join("Sloan_g.txt").strpath, 
                  datadir.join("QE_mosaic.dat").strpath, 4750.58) 
@pytest.fixture
def r_filter(datadir):
    return Filter(datadir.join("Sloan_r.txt").strpath, 
                  datadir.join("QE_mosaic.dat").strpath, 6292.0) 

@pytest.fixture
def z_filter(datadir):
    return Filter(datadir.join("Sloan_z.txt").strpath, 
                  datadir.join("QE_mosaic.dat").strpath, 9400.0) 



def test_add_continuum_ew_and_els(config, g_filter, r_filter, z_filter): 
    """ Just check it runs """

    # Keep blank to check nothing is needed to be passed
    table = Table()

    # generate the required inputs
    c_gen = ContinuumGenerator(0.1, 0.55, r_filter, z_filter, other_els=None, 
                               rel_strengths=None)
    c_gen.filter_dict["g"] = g_filter

    ew = EquivalentWidthAssigner.from_config(config, 'LAE_EW')
    lassigner = LuminosityAssigner.from_config(config, "LAE_LF", ew_assigner=ew)
    
    lines = add_continuum_ew_and_els(config, table, array([8e-17, 1e-16]), array([2.1, 3.4]), ew, c_gen)
