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
from numpy import arange, log10, power, array, ones, zeros, loadtxt, exp
import astropy.units as u
from speclite.filters import load_filter, FilterResponse
from simcat.continuum_gen import generate_matrix_of_spectra, ContinuumGenerator
from simcat.generate_snrs_from_flim_curve import read_flim_file
from simcat.madau import mktaueff_array, mktaueff

@pytest.fixture
def filter_tophat(datadir):
    fn = datadir.join("tophat_qe.txt").strpath
    wl, resp = loadtxt(fn, unpack=True)
    filter_ = FilterResponse(wavelength=wl*u.Angstrom,
                             response = resp,
                             meta=dict(group_name="test", band_name= "tophat")) 

    filter_.lmin = min(wl[resp >0]) 
    filter_.lmax = max(wl[resp >0])
    
    return filter_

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

@pytest.mark.parametrize("g_filter", ["sdss2010-g", "hsc2017-g"])
@pytest.mark.parametrize("r_filter", ["sdss2010-r", "hsc2017-r"])
@pytest.mark.parametrize("z_filter", ["sdss2010-z", "hsc2017-z"])
def test_continuum_gen(g_filter, r_filter, z_filter, plot=False, seed=None):
    """
    Test continuum gen code runs
    """

    elfluxes = [3e-17, 2e-17, 1e-17]    
    ews = [22.0, 18.0, 34.0]
    zs = [1.8, 2.4, 3.2]
    lambda_els = [3700.5, 4200.2, 5320.1]

    filter_g = load_filter(g_filter)
    filter_r = load_filter(r_filter)
    filter_z = load_filter(z_filter)

    c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, other_els=[4959.0, 5006] , 
                               rel_strengths=[1.0, 2.0], seed_=seed)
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


def test_emission_line_addition(filter_tophat):
    """
    Test adding emission lines changes the flux in the 
    bands in the expected way
    """

    # Load in filters
    filter_r = load_filter("sdss2010-r")
    filter_z = load_filter("sdss2010-z")

    # Wavelengths in, out and on the edge of the tophat filter
    lambda_els = [0.5*(filter_tophat.lmin + filter_tophat.lmax), 
                  filter_tophat.lmax + 100.0, 
                  filter_tophat.lmax]

    # Load up the generator with the desired bands
    c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z)
    bands = ["tophat"]
    c_gen.filter_dict["tophat"] = filter_tophat 

    # Compute the fluxes
    elfluxes_in = [2.0, 2.0, 2.0]
    fluxes_out = c_gen.compute_el_fluxes_in_bands(lambda_els, elfluxes_in, bands)
    fluxes_out = fluxes_out["tophat"]


    # Flux inside tophat should equal flux in
    assert abs(fluxes_out[0] - elfluxes_in[0]) < 0.01

    # Flux outside tophat filter should be zero
    assert abs(fluxes_out[1] ) < 0.01

    # Flux on edge should be about half of flux in (inaccuracy from filter interp.)
    assert  abs(fluxes_out[2] - 0.5*elfluxes_in[2]) < 0.02


@pytest.mark.parametrize("nsubs", [2, 3, 5])
@pytest.mark.parametrize("nobj", [5, 17, 100, 103])
def test_emission_line_addition_subs(nobj, nsubs):
    """
    Test the splitting up int sub catalogues doesn't break anything
    """

    # Load in filters
    filter_r = load_filter("sdss2010-r")
    filter_z = load_filter("sdss2010-z")
    bands = ["r"]

    # Wavelengths and fluxes
    lambda_els = uniform(5500, 7500, size=nobj)
    elfluxes = arange(1, 1e6, 1e6/nobj)
    zs = zeros(nobj)
    ews = 30.0*ones(nobj)

    # Compute the fluxes with subs
    c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, seed_=42)
    fluxes_out_nsub, addl_el_fluxes, gband_corr = c_gen.generate_fluxes(["r"], elfluxes, ews,
                                                                        lambda_els, zs, nsubs=nsubs)
    fluxes_out_nsub = fluxes_out_nsub["r"]

    fluxes_out, addl_el_fluxes, gband_corr = c_gen.generate_fluxes(["r"], elfluxes, ews, lambda_els, zs)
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
    zs = arange(1.7, 3.6, 0.2)
    lambdas = arange(3500.0, 11000, 2)

    # Add filters to see if broad
    # bands affected
    filter_g = load_filter("hsc2017-g")
    filter_r = load_filter("sdss2010-r")
    filter_z = load_filter("sdss2010-z")
 

    new_speed = time.clock()
    taueff_from_new =  mktaueff_array(lambdas, zs)
    new_speed = time.clock() - new_speed

    # Now test the cube against the old slow thing
    # old_speed = time.clock()
    plt.figure(figsize=(11, 5))
    for i, z in enumerate(zs):
        new = taueff_from_new[i, :]
        old = []
        for l in lambdas:
            old.append(mktaueff(l, z))

    #old_speed = time.clock() - old_speed
    #print(new_speed, old_speed)
    #print("Speed-up factor {:f}".format(old_speed/new_speed))

        if plot:
            if z > 2.5:
                #plt.plot(lambdas, exp(-1.0*array(old)), '-')
                plt.plot(lambdas, exp(-1.0*new), '-', label="z={:2.1f}".format(z))
                #plt.axvline((1 + z)*1216, linestyle="--")
            if i == 1:
                plt.axvline((1.88 + 1)*1216, linestyle=":", color="k")
                plt.axvline((3.5 + 1)*1216, linestyle=":", color="k")
                plt.plot(lambdas, max(exp(-1.0*new))*filter_g(lambdas)/max(filter_r(lambdas)), 
                         "k--", zorder=100, lw=2.0, label="HSC g")
                plt.plot(lambdas, max(exp(-1.0*new))*filter_r(lambdas)/max(filter_r(lambdas)), 
                         "b--", zorder=100, lw=2.0, label="SDSS r")
                plt.plot(lambdas, max(exp(-1.0*new))*filter_z(lambdas)/max(filter_z(lambdas)), 
                         "r--", zorder=100, lw=2.0, label="SDSS z")

            #plt.show()


        diff = abs(old - new)
        assert all(diff < 1e-10)


if __name__ == "__main__":
     #test_continuum_gen("hsc2017-g", "sdss2010-r", "sdss2010-z", plot=True, seed=42)
     test_madau(plot = True)
     plt.legend(loc="upper right", prop={"size" : 13.0})
     plt.xlabel("Wavelength", fontsize=13.0)
     plt.ylabel("IGM Transmission (Madau 1995)", fontsize=13.0)
     plt.savefig("madau_test_plot.pdf")


#plt.figure()
#ax = plt.gca()
#test_generate_matrix_of_spectra(array([-5.]), 1e-5, ax=ax, label="Blue")
#test_generate_matrix_of_spectra(array([5.]), 1e-5, ax=ax, label="Red")
#plt.legend()
#plt.show()
