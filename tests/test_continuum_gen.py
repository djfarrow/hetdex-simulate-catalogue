"""

Test the continuum gen module.

AUTHORS: Daniel Farrow 2017 (MPE)

"""

from __future__ import absolute_import

import pytest 
import py
import os
import time
import matplotlib.pyplot as plt
from numpy.random import uniform
from numpy import arange, log10, power, array, ones, zeros
from simcat.continuum_gen import generate_matrix_of_spectra, Filter, ContinuumGenerator, add_noise_to_emission_lines
from simcat.generate_snrs_from_flim_curve import read_flim_file
from simcat.madau import mktaueff_array, mktaueff

@pytest.fixture
def datadir():
    """ Return a py.path.local object for the test data directory"""
    return py.path.local(os.path.dirname(__file__)).join('data')

@pytest.fixture
def flux_limits(datadir):
    return read_flim_file( datadir.join("Line_flux_limit_5_sigma_baseline.dat").strpath)

@pytest.fixture
def g_filter_file(datadir):
    return datadir.join("Sloan_r.txt").strpath

@pytest.fixture
def r_filter_file(datadir):
    return datadir.join("Sloan_r.txt").strpath

@pytest.fixture
def z_filter_file(datadir):
    return datadir.join("Sloan_z.txt").strpath

@pytest.fixture
def qe_file(datadir):
    return datadir.join("QE_mosaic.dat").strpath

@pytest.fixture
def tophat_test_file(datadir):
    return datadir.join("tophat_test.txt").strpath

@pytest.fixture
def tophat_qe_test_file(datadir):
    return datadir.join("tophat_qe.txt").strpath



@pytest.mark.parametrize("lambda_rest, z, minus_99", [(4000.0, 0.0, False),
                                                      (1500.0, 2.5, False),
                                                      (3000.0, 2.2, True)])
def test_add_noise_to_emission_lines(lambda_rest, z, minus_99, flux_limits):
    """
    Test adding noise to the emission lines returns (a)
    different noise for different lines and (b) -99.0 when 
    out of spectral range
    """
    noises, error = add_noise_to_emission_lines(array([1e-18, 1e-18]), array([z, z]), array([lambda_rest, lambda_rest]), 
                                                flux_limits)

    out_of_range = noises[0] < -98

    assert out_of_range == minus_99

    # Ensure different noise added
    if not out_of_range:
        assert abs(noises[0] - noises[1]) > 1e-30



@pytest.mark.parametrize("f_el_nu", [1e-6, 1e-5, 1e-4])
# Gradient range set by 3-sigma largest and smallest expected r - z colours
@pytest.mark.parametrize("m", [(array([-9., -4., -1.])), (array([0., 1., 3., 5.]))]) 
def test_generate_matrix_of_spectra(m, f_el_nu, ax=None, label=None):
    """
    Test the generation of cubes of power laws

    Parameters
    ----------
    m : array
        array of m values for spectra
    f_vu_el : float 
        spectral flux density 
    """

    wls = arange(3500, 5500, 10)
    b = log10(f_el_nu) - m*log10(4500)    

    continua = generate_matrix_of_spectra(m, b, wls)
    print("========")
    print(continua)    
    print("========")

    for i, (tm, tb) in enumerate(zip(m, b)):
        expected = power(10, tb)*power(wls, tm)
        diff = continua[i, :] - expected
        passes = abs(diff) < 1e-6
        assert all(passes)
    
    if ax:
        ax.plot(wls, 1e6*continua[0,:], label=label)

def test_continuum_gen(g_filter_file, r_filter_file, z_filter_file, qe_file, plot=False, seed=None):
    """
    Test continuum gen code runs
    """

    elfluxes = [3e-17, 2e-17, 1e-17]    
    ews = [22.0, 18.0, 34.0]
    zs = [1.8, 2.4, 3.2]
    lambda_els = [3700.5, 4200.2, 5320.1]

    filter_g = Filter(g_filter_file, qe_file, 4750.58)
    filter_r = Filter(r_filter_file, qe_file, 6292.0) 
    filter_z = Filter(z_filter_file, qe_file, 9400.0)

    c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, other_els=[4959.0, 5006] , rel_strengths=[1.0, 2.0], seed_=seed)
    # Add g-filter
    c_gen.filter_dict["g"] = filter_g
 
    fnus, addl_elfluxes, spectra, lambda_ = c_gen.generate_fluxes(["r", "z", "g"], elfluxes, ews, 
                                                                  lambda_els, zs, return_spectra=True)


    print("Flux in ergs (10^-29 micro-Janskys):", fnus)

    if plot: 
        erg_to_micro_jansky = 1e29
        spectra *= erg_to_micro_jansky
        plt.plot(lambda_, spectra[0,:], 'k-', label="z={:2.1f}".format(zs[0]))
        plt.plot(lambda_, spectra[1,:], 'r--', label="z={:2.1f}".format(zs[1]))
        plt.plot(lambda_, spectra[2,:], 'g:', label="z={:2.1f}".format(zs[2]))
        plt.xlabel("Wavelength (Angstrom)")
        plt.ylabel("Spectra (micro Janskys)")
        plt.legend(loc="best")
        plt.show()


def test_emission_line_addition(g_filter_file, r_filter_file, z_filter_file, qe_file, 
                                tophat_test_file, tophat_qe_test_file):
    """
    Test adding emission lines changes the flux in the 
    bands in the expected way
    """

    # Load in filters
    filter_g = Filter(g_filter_file, qe_file, 4750.58) 
    filter_r = Filter(r_filter_file, qe_file, 6292.0) 
    filter_z = Filter(z_filter_file, qe_file, 9400.0)
    filter_tophat = Filter(tophat_test_file, tophat_qe_test_file, 4100.0)
    filter_tophat_qe = Filter(tophat_test_file, qe_file, 4100.0)

    # Wavelengths in, out and on the edge of the tophat filter
    lambda_els = [0.5*(filter_tophat.lmin + filter_tophat.lmax), 
                  filter_tophat.lmax + 100.0, 
                  filter_tophat.lmax]

    # Load up the generator with the desired bands
    c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z)
    bands = ["tophat", "tophat_qe"]
    c_gen.filter_dict["tophat"] = filter_tophat 
    c_gen.filter_dict["tophat_qe"] = filter_tophat_qe

    # Compute the fluxes
    elfluxes_in = [2.0, 2.0, 2.0]
    fluxes_out = c_gen.compute_el_fluxes_in_bands(lambda_els, elfluxes_in, bands)
    print(lambda_els)
    print(fluxes_out)
    fluxes_out_qe = fluxes_out["tophat_qe"]
    fluxes_out = fluxes_out["tophat"]


    # Flux inside tophat should equal flux in
    assert abs(fluxes_out[0] - elfluxes_in[0]) < 0.01

    # Flux outside tophat filter should be zero
    assert abs(fluxes_out[1] ) < 0.01

    # Flux on edge should be about half of flux in (inaccuracy from filter interp.)
    assert  abs(fluxes_out[2] - 0.5*elfluxes_in[2]) < 0.02
 
    # Ensure the QE addition does something
    assert ((fluxes_out_qe[0] > 0.0) and (fluxes_out_qe[0] < fluxes_out[0]))

@pytest.mark.parametrize("nsubs", [2, 3, 5])
@pytest.mark.parametrize("nobj", [5, 17, 100, 103])
def test_emission_line_addition_subs(nobj, nsubs, r_filter_file, z_filter_file, qe_file):
    """
    Test the splitting up int sub catalogues doesn't break anything
    """

    # Load in filters
    filter_r = Filter(r_filter_file, qe_file, 6292.0) 
    filter_z = Filter(z_filter_file, qe_file, 9400.0)
    bands = ["r"]

    # Wavelengths and fluxes
    lambda_els = uniform(filter_r.lmin, filter_r.lmax, size=nobj)
    elfluxes = arange(1, 1e6, 1e6/nobj)
    zs = zeros(nobj)
    ews = 30.0*ones(nobj)

    # Compute the fluxes with subs
    c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, seed_=42)
    fluxes_out_nsub, addl_el_fluxes = c_gen.generate_fluxes(["r"], elfluxes, ews,
                                                            lambda_els, zs, nsubs=nsubs)
    fluxes_out_nsub = fluxes_out_nsub["r"]

    fluxes_out, addl_el_fluxes = c_gen.generate_fluxes(["r"], elfluxes, ews, lambda_els, zs)
    fluxes_out = fluxes_out["r"]

    print(fluxes_out)
    print(fluxes_out_nsub)

    # Make sure not to lose sources
    assert len(fluxes_out_nsub) == nobj
    assert len(fluxes_out_nsub) == len(fluxes_out)




def test_madau(plot=False):
    """
    Test the rewrite of the Madau code didn't
    break anything
    """
    zs = arange(1.8, 3.5, 0.1)
    lambdas = arange(3500.0, 11000, 2)

    new_speed = time.clock()
    taueff_from_new =  mktaueff_array(lambdas, zs)
    new_speed = time.clock() - new_speed

    # Now test the cube against the old slow thing
    # old_speed = time.clock()
    for i, z in enumerate(zs):
        new = taueff_from_new[i, :]
        old = []
        for l in lambdas:
            old.append(mktaueff(l, z))

    #old_speed = time.clock() - old_speed
    #print(new_speed, old_speed)
    #print("Speed-up factor {:f}".format(old_speed/new_speed))

        if plot:
            plt.plot(lambdas, old, 'k-')
            plt.plot(lambdas, new, 'r-')
            plt.show()


        diff = abs(old - new)
        assert all(diff < 1e-10)



test_continuum_gen("tests/data/Sloan_g.txt", "tests/data/Sloan_r.txt", "tests/data/Sloan_z.txt", 
                   "tests/data/QE_mosaic.dat", plot=True, seed=42)
#test_madau(plot = False)
#plt.figure()
#ax = plt.gca()
#test_generate_matrix_of_spectra(array([-5.]), 1e-5, ax=ax, label="Blue")
#test_generate_matrix_of_spectra(array([5.]), 1e-5, ax=ax, label="Red")
#plt.legend()
#plt.xlabel("Wavelength")
#plt.ylabel("Flux Density (micro Janskys)")

#plt.show()
