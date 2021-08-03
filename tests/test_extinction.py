"""Test simcat.extinction"""
from __future__ import (absolute_import, print_function)

import py
import os
import pytest
from numpy import loadtxt, trapz, log10, power, array
from simcat.continuum_gen import Filter
from simcat.extinction_wrapper import return_extinction_at_wl, extinction_at_position


@pytest.fixture
def datadir():
    """ Return a py.path.local object for the test data directory"""
    return py.path.local(os.path.dirname(__file__)).join('data')


@pytest.fixture
def g_filter(datadir):
    return Filter(datadir.join("sdss_jun2001_g_atm.dat").strpath, 
                  None, 4716.7, filter_in_a = True)

@pytest.fixture
def r_filter(datadir):
    return Filter(datadir.join("sdss_jun2001_r_atm.dat").strpath, 
                  None, 6165.1, filter_in_a = True)

@pytest.fixture
def i_filter(datadir):
    return Filter(datadir.join("sdss_jun2001_i_atm.dat").strpath, 
                  None, 7475.9, filter_in_a = True)

@pytest.fixture
def z_filter(datadir):
    return Filter(datadir.join("sdss_jun2001_z_atm.dat").strpath, 
                  None, 7475.9, filter_in_a = True)


#@pytest.fixture
#def r_filter(datadir):
#    return Filter(datadir.join("Sloan_r.txt").strpath, 
#                  datadir.join("QE_mosaic.dat").strpath,
#                  6165.1)
#
#@pytest.fixture
#def i_filter(datadir):
#    return Filter(datadir.join("Sloan_i.txt").strpath, 
#                  datadir.join("QE_mosaic.dat").strpath,
#                  7475.9)
                 
@pytest.fixture
def stellar_sed(datadir):
    """
    A stellar SED to integrate to
    test we get correct Ab/E(B-V) out
    of extinction code
    """
    fn = datadir.join("munari_2005_T07000G45M10V000K2SNWNVD01F.ASC").strpath
    lambda_, sed = loadtxt(fn, unpack=True)

    return lambda_, sed 


"""
Test that extinction integrated over
bandpass and SED predicts the delta_m/E(B-V)
values given in Schlafly & Finkbeiner (2011)
to within 2.5% - doesn't test overall
amplitude of Filter just shape!

For some reason 2.1 and 3.843 doesn't work to 
high accuracy but not actually used

"""
@pytest.mark.parametrize("EBV", [0.01, 0.05, 0.1]) 
@pytest.mark.parametrize("filter_, R, expected", [("g", 2.1, 3.843),
                                                  ("g", 3.1, 3.303),
                                                  ("g", 4.1, 3.054),
                                                  ("r", 2.1, 2.255),
                                                  ("r", 3.1, 2.285),
                                                  ("r", 4.1, 2.300),
                                                  ("i", 2.1, 1.583),
                                                  ("i", 3.1, 1.698),
                                                  ("i", 4.1, 1.751),
                                                  ("z", 2.1, 1.211),
                                                  ("z", 3.1, 1.263),
                                                  ("z", 4.1, 1.286)]) 
def test_return_extinction_at_wl(g_filter, r_filter, i_filter, z_filter, stellar_sed, 
                                 EBV, filter_, R, expected):

    lambda_, sed = stellar_sed 
    exts = return_extinction_at_wl(lambda_, EBV, R=R)     
 
    # test out speclite
    import speclite.filters
    filter_ = speclite.filters.load_filter("sdss2010-{:s}".format(filter_))
    filtered_fluxes = sed*filter_(lambda_)

    ## Apply filter to SED
    #if filter_ == "g":
    #    filtered_fluxes = sed*g_filter.return_total_trans(lambda_) 
    #elif filter_ == "r": 
    #    filtered_fluxes = sed*r_filter.return_total_trans(lambda_) 
    #elif filter_ == "i": 
    #    filtered_fluxes = sed*i_filter.return_total_trans(lambda_)
    #elif filter_ == "z": 
    #    filtered_fluxes = sed*z_filter.return_total_trans(lambda_) 
    #else:
    #    print("Unidentified filter_ choice!")
    #    assert False
 
    numerator = trapz(filtered_fluxes*exts, x=lambda_)
    denom = trapz(filtered_fluxes, x=lambda_)

    # Magnitude of extinction divided by E(B-V)
    delta_m = -2.5*log10(numerator/denom)
    delta_m_o_ebv = delta_m/EBV

    #print(delta_m_o_ebv)    
    
    assert delta_m_o_ebv == pytest.approx(expected, rel=0.025)

@pytest.mark.parametrize("ra", [0.0, 150.0, 350.0])
@pytest.mark.parametrize("dec", [0.0, 80.0, -80.0])
@pytest.mark.parametrize("lambda_", [3500.0, 4500.0, 5500.0])
def test_extinction_at_position(ra, dec, lambda_):
    """ Just check it runs """  

    extinction_at_position(ra, dec, array([lambda_]))


