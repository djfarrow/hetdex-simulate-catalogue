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
                   sqrt, random, histogram, pi, isnan)
from astropy.table import Table

from simcat.universe import   rel_line_strengths


from simcat.luminosity_assigner import LuminosityAssigner
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from line_classifier.misc.tools import generate_cosmology_from_config
from simcat.prepare_random_cats import generate_redshifts
from simcat.malmquist_offsets import MalmquistOffsetCube

@pytest.fixture(scope='module')
def flim_file(datadir):
    return datadir.join("Line_flux_limit_5_sigma_baseline.dat").strpath

@pytest.fixture(scope='module')
def malmquist(datadir):
    filename = datadir.join("malmquist_offsets_multi.fits").strpath
    return MalmquistOffsetCube.from_file(filename)         


@pytest.mark.parametrize("redshift", [0.25])
@pytest.mark.parametrize("line_name", ["NeIII", "OIII5007"])
@pytest.mark.parametrize("sigma_oii", [7e-18, 8e-18, 9.9e-18])
@pytest.mark.parametrize("sigma_other_el", [7e-18, 8e-18, 9.9e-18])
def test_malmquist_with_obs_flux(config, malmquist, line_name, redshift, sigma_oii, sigma_other_el):
    """ 
    Compare the Malmquist code to 
    a Monte-Carlo generated distribution 
    """
    line_ratio = config.getfloat("RelativeLineStrengths", line_name)
    flim = sigma_oii*5.0
    NSOURCES = 1000000 #10M is sensible number
    lassigner = LuminosityAssigner.from_config(config, "OII_LF")
    cosmology = generate_cosmology_from_config(config)
 

    # Compare to simple Gaussian
    combined_sigma = sqrt(line_ratio*line_ratio*sigma_oii*sigma_oii + sigma_other_el*sigma_other_el)
    bins = linspace(-2.5e-16, 2.5e-16,  500)
    bcens = 0.5*(bins[1:] + bins[:-1])
    gauss_model = norm(scale=combined_sigma)
    gauss_model_pdf = gauss_model.pdf(bcens)

    # Generate the true fluxes of OII and the other line
    ldist = cosmology.luminosity_distance(redshift).to("cm")
    ls = lassigner.random_ls(redshift*ones(NSOURCES))
    fluxes = (ls/(4.0*pi*ldist*ldist)).value
    fluxes_other = fluxes*line_ratio

    # Carry out a mock observation
    fluxes_noisey = fluxes + random.normal(scale=sigma_oii, size=NSOURCES)
    fluxes_other_noisey = fluxes_other + random.normal(scale=sigma_other_el, size=NSOURCES)
    det = fluxes_noisey > flim

    # Carry out mock detection
    fluxes_obs = fluxes_noisey[det]
    fluxes_other_el_obs = fluxes_other_noisey[det]    

    # Predict the other emission line from OII
    predicted_other_el = fluxes_obs*line_ratio
    diff = fluxes_other_el_obs - predicted_other_el
    #cuma_hist_mc = [sum(hist_mc[:i]) for i in range(1, len(hist_mc) + 1)]
    #cuma_hist_mc = array(cuma_hist_mc, dtype=float)/cuma_hist_mc[-1]

    # Check when weighting by CDF that the cumalative histogram is flat
    offsets = malmquist.return_offsets(line_name, redshift*ones(len(diff)), 
                                       sigma_oii*ones(len(diff)), sigma_other_el*ones(len(diff)), 
                                       fluxes_obs)

    # Do this in flux bins:
    for flux_max in [6e-17, 2e-16, 4e-16]:
        
        sel = fluxes_obs < flux_max

        if sum(sel) < 100:
            continue
 
        
        diffs_offset_fix = diff[sel] - offsets[sel]
        hist_mc = histogram(diff[sel], bins=bins)[0] 
        hist_mc_fixed = histogram(diffs_offset_fix, bins=bins)[0]
    
        print(sigma_oii, sigma_other_el)
        print(offsets)
        print(diff)
        print(diffs_offset_fix)
      
        plot = True
        if plot:
            plt.figure(1)
            plt.title("Line ratio {:e} Sigma OII {:e} Sigma other EL {:e}".format(line_ratio, sigma_oii, sigma_other_el))
            plt.plot(bcens, hist_mc, "k-", label="Monte Carlo Sim")
            plt.plot(bcens, hist_mc_fixed*max(hist_mc)/max(hist_mc_fixed), 'r-', label="Monte Carlo Sim + corrections")
            plt.plot(bcens, gauss_model_pdf*max(hist_mc)/max(gauss_model_pdf), 'b:', lw=2.0, label="Gaussian Model")
            plt.xlabel("Observed - Predicted (erg/s/cm^2)")
            plt.ylabel("Probability Density Function")
            plt.xlim(-6.0*combined_sigma, 6.0*combined_sigma)
            plt.legend()
    
            plt.show()

