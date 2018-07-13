"""
Test the Malmquist bias module

AUTHOR: Daniel Farrow

"""

from __future__ import absolute_import, print_function

import py
import os
import pytest
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve 
from numpy import (array, linspace, trapz, ones, fabs, isinf, zeros, isfinite, 
                   sqrt, random, histogram)
from simcat.malmquist_biased_distributions import Malmquist
from astropy.table import Table

@pytest.fixture(scope='module')
def datadir():
    """ Return a py.path.local object for the test data directory"""
    return py.path.local(os.path.dirname(__file__)).join('data')

@pytest.fixture(scope='module')
def flim_file(datadir):
    return datadir.join("Line_flux_limit_5_sigma_baseline.dat").strpath

@pytest.fixture(scope='module')
def malmquist(flim_file):

    table_flim = Table.read(flim_file, format='ascii')
    
    leeway_factor = 4.0
    max_fluxerr = 0.2*max(table_flim['col2'])*leeway_factor
    min_fluxerr = 0.2*min(table_flim['col2'])/leeway_factor

    return Malmquist(min_fluxerr, max_fluxerr, nbins=20, test_plot=False, save_pdf=True)


#@pytest.mark.parametrize("flux_oii, sigma_oii, sigma_other_el", [(7e-17, 2.5e-17, 4.8e-18)])

#@pytest.mark.parametrize("line_ratio", [0.23, 2.7])
@pytest.mark.parametrize("line_ratio", [1.0, 1.0])
@pytest.mark.parametrize("flux_oii", [4.8e-18, 5.2e-18, 7e-17, 2.5e-16])
@pytest.mark.parametrize("sigma_oii", [4.8e-18, 7e-18, 2.5e-17])
@pytest.mark.parametrize("sigma_other_el", [4.8e-18, 7e-18, 2.5e-17])
def test_malmquist_pdf(line_ratio, malmquist, flux_oii, sigma_oii, sigma_other_el):
    """ 
    Compare the Malmquist code to 
    a Monte-Carlo generated distribution 
    """
    flim = sigma_oii*5.0
    NSOURCES = 5000000

    # Trick to generate OII sources in appropriatre range flux range
    oii_gaussian = norm(scale=sigma_oii, loc=flux_oii)
    flower = max(flim, flux_oii - 8.0*sigma_oii)
    fupper = flux_oii + 8.0*sigma_oii
    fluxes_for_cdf = linspace(flower, fupper, 10000)    
    gcdf = oii_gaussian.cdf(fluxes_for_cdf) - oii_gaussian.cdf(flower)
    gcdf /= gcdf[-1]
    inverse_pdf = interp1d(gcdf, fluxes_for_cdf)   
    oii_fluxes = inverse_pdf(random.uniform(0.0, 0.9999999, size=NSOURCES))

    # Compare to simple Gaussian
    combined_sigma = sqrt(line_ratio*line_ratio*sigma_oii*sigma_oii + sigma_other_el*sigma_other_el)
    snr_cut = 5.0
    diff_max = 0.08 # Maximum difference fraction
    bins = linspace(-1.5e-16, 1.5e-16,  1000)
    bcens = 0.5*(bins[1:] + bins[:-1])

    # Generate other emission line values
    other_el_fluxes = random.normal(size=NSOURCES, scale=sigma_other_el, loc=flux_oii*line_ratio)

    # Predict the other emission line from OII
    predicted_other_el = oii_fluxes*line_ratio
    diff = predicted_other_el - other_el_fluxes
    hist_mc = histogram(diff, bins=bins)[0]

    # Get the PDF prediction from Malmquist
    ones_array = ones(len(bcens))
    pdf_malm = malmquist.pdf(flux_oii*ones_array, line_ratio*sigma_oii*ones_array,
                             sigma_other_el*ones_array, array(bcens))

    plot = True
    if plot:
        gauss_model = norm(scale=combined_sigma).pdf(bcens)
        print(pdf_malm)
        plt.title("Flux OII {:3.2e} OII Line SNR: {:3.2e} sigma other EL {:3.2e}".format(flux_oii, flux_oii/sigma_oii, sigma_other_el))
        plt.plot(bcens, hist_mc, "k-", label="Monte Carlo Sim")
        plt.plot(bcens, pdf_malm*max(hist_mc)/max(pdf_malm), "r--", lw=2.0, label="Model CDF")
        plt.plot(bcens, gauss_model*max(hist_mc)/max(gauss_model), 'b:', lw=2.0, label="Gaussian Model")
        plt.xlabel("Observed Flux Difference (erg/s/cm^2)")
        plt.ylabel("Probability Density Function")
        plt.xlim(-8.0*combined_sigma, 8.0*combined_sigma)
        plt.legend()
        plt.show()


#@pytest.mark.parametrize("flux_oii, sigma_oii, sigma_other_el", [(5.58405359e-17, 1.91328025e-17, 1.91328025e-17)])#, (5.9e-18, 5.8e-18, 5.8e-18)])

@pytest.mark.parametrize("line_ratio", [0.23, 2.7])
@pytest.mark.parametrize("flux_oii", [4.8e-18, 5.2e-18, 7e-17, 2.5e-16])
@pytest.mark.parametrize("sigma_oii", [4.8e-18, 7e-18, 2.5e-17])
@pytest.mark.parametrize("sigma_other_el", [4.8e-18, 7e-18, 2.5e-17])
def test_malmquist_cdf(line_ratio, malmquist, flux_oii, sigma_oii, sigma_other_el):
    """ 
    Compare the Malmquist code to 
    a directly integrated Gaussian + truncated
    Gaussian distribution 
    """
    combined_sigma = sqrt(line_ratio*line_ratio*sigma_oii*sigma_oii + sigma_other_el*sigma_other_el)
    snr_cut = 5.0
    diff_max = 0.08 # Maximum difference fraction
    flux_bins = linspace(-3.541612e-16, 3.541612e-16,  4000)

    #print(flux_bins)
    # Generate truncated Gaussians
    gauss_trunc = norm(scale=line_ratio*sigma_oii).pdf(flux_bins)
    indices = flux_bins < (snr_cut*sigma_oii - flux_oii)
    gauss_trunc[indices] = 0.0
    gauss_other_el = norm.pdf(flux_bins, scale=sigma_other_el)

    conv = fftconvolve(gauss_trunc, gauss_other_el, mode="same") 

    # Compute CDF
    fluxes_test = []
    cdf_test = []
    N = trapz(conv, x=flux_bins)
    for i in range(0, len(flux_bins), 1):
        flux_here = flux_bins[i]
        fluxes_test.append(flux_here)
        cdf_test.append(trapz(conv[:i], x=flux_bins[:i])/N)

    ones_array = ones(len(fluxes_test))
    cdf_malm = malmquist.cdf(flux_oii*ones_array, line_ratio*sigma_oii*ones_array, 
                             sigma_other_el*ones_array, array(fluxes_test)) 

    plot=True
    if plot:
        plt.plot(fluxes_test, cdf_test, 'k-', marker="", lw=2.0, label="Reference")
        plt.plot(fluxes_test, cdf_malm, 'r--', marker="", lw=2.0, label="Interpolated")
        plt.plot(fluxes_test, norm(scale=combined_sigma).cdf(fluxes_test), "b:", lw=2.0, label="Gaussian")
        plt.xlim(-4e-16, 4e-16)
        plt.xlabel("Observed Flux Difference (erg/s/cm^2)")
        plt.ylabel("Cumalative Density Function")
        plt.title("Flux OII {:3.2e} OII Line SNR: {:3.2e} sigma other EL {:3.2e} Line ratio".format(flux_oii, flux_oii/sigma_oii, 
                                                                                                    sigma_other_el, line_ratio))
        plt.legend()
        plt.show()

    # convert everything to arrays
    cdf_test = array(cdf_test)
    cdf_malm = array(cdf_malm)
    fluxes_test = array(fluxes_test)

    diff = cdf_malm - cdf_test

    print(fluxes_test[fabs(diff) > diff_max], cdf_test[fabs(diff) > diff_max], 
          cdf_malm[fabs(diff) > diff_max])

    assert any(isfinite(cdf_test))
    assert any(cdf_test > 0.0)
    assert all(fabs(diff) < diff_max)












