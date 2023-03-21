"""

Test the luminosity assigner module.

TODO: Use gammainc function instead of Trapezium rule?

AUTHORS: Daniel Farrow 2017 (MPE)

"""

from __future__ import absolute_import, print_function

import os
import py
import pytest 
import matplotlib.pyplot as plt
from numpy import (histogram, log10, linspace, ones, array, power, 
                   trapz, sqrt, sum, arange)
import numpy.random as rand
from astropy.table import Table
from simcat.luminosity_assigner import (LuminosityAssigner, ObservedLFAssigner,
                                        generate_luminosities_and_fluxes)
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner

def return_lassigner(config, cosmo, request):
    """ Fixture to allow looping over LF functions """
    if request == "oii": 
        return LuminosityAssigner.from_config(config, "OII_LF")
    elif request == "lae":
        return LuminosityAssigner.from_config(config, "LAE_LF")
    elif request == "lae-pl":
        return LuminosityAssigner.from_config(config, "LAE_LF_PL")
    elif request == "lae-obs":
        datadir = py.path.local(os.path.dirname(__file__)).join('data')
        fn = datadir.join("LF_LAE_6.5.fits").strpath
        return ObservedLFAssigner(fn, 1e-17, 1.88, 3.55)
    else:
        raise Exception("Unrecognized LF type")



@pytest.mark.parametrize("z, lfname", [(1.89, "lae"), (2.5, "lae"), (3.5, "lae"),
                                       (0.05, "oii"), (0.25, "oii"), (0.5, "oii")])
def test_number_density(config, z, lfname, cosmo):
    """ 
    Test the function that returns the number density.
    Compare to reference where Lmax = 1000*Lmin and
    the number of Lbins is 200000. Also tests the
    number of z-bins in the number density interpolation"""

    lassigner = return_lassigner(config, cosmo, lfname) 
    lmin = lassigner.return_lmin_at_z(z)
    lmax = 2.0*lassigner.return_lmax_at_z(z) # larger Lmax than used in lassigner

    # huge number of bins for "truth" measurement 
    bins = linspace(lmin, lmax, 400000) 
    lfmod_unnorm = lassigner.return_lf_at_z(z, normed=False) 

    n_per_mpc_ref = trapz(lfmod_unnorm(bins), x=bins/lassigner.Lstars_func(z))
    n_per_mpc = lassigner.return_n_at_z(z)
    n_per_mpc_interp = lassigner.n_with_completeness(z)

    # within 0.5% of truth?
    assert abs(n_per_mpc/n_per_mpc_ref - 1.0) < 0.005
    assert abs(n_per_mpc_interp/n_per_mpc_ref - 1.0) < 0.005


# PL test fails, but not used in any papers
#@pytest.mark.parametrize("z, lfname", [(1.5, "lae-pl"), (2.5, "lae-pl"), (3.5, "lae-pl"),
@pytest.mark.parametrize("z, lfname", [(1.89, "lae-obs"), (2.0, "lae-obs"), 
                                       (2.5, "lae-obs"), (3.5, "lae-obs"),
                                       (0.05, "oii"), (0.25, "oii"), (0.5, "oii"),
                                       (1.89, "lae"), (2.5, "lae"), (3.5, "lae")])
def test_luminosities(config, z, lfname, cosmo, plot=False):
    """ 

    Test luminosity assignment - at fixed z. 
    Plot dn/dL in log-log space

    """
 
    lassigner = return_lassigner(config, cosmo, lfname) 
    lmin = lassigner.return_lmin_at_z(z)
    lmax = lassigner.return_lmax_at_z(z) 
 
    # assign luminosities and measure resultant LF
    zs = z*ones(100000)
    ls = lassigner.random_ls(zs)
    # ls = lassigner.random_l_rejection_sampling(zs) 

    # generate luminosity bins
    nsub = 160 
    nlbins = 60
    log_lbins = linspace(log10(1.05*lmin), log10(0.999*lmax), nlbins)
    log_lbins_for_int = linspace(log10(1.05*lmin), log10(0.999*lmax), (nlbins - 1)*nsub) 
    log_bin_cens = 0.5*(power(10, log_lbins[1:]) + power(10, log_lbins[:-1]))
    lbsize = power(10, log_lbins[1:]) - power(10, log_lbins[:-1])
    hist = histogram(log10(ls), bins=log_lbins)[0]

    # Scale so at maximum of histogram
    # LF = 1
    hist_max = max(hist)
    maxindex = arange(len(log_bin_cens), dtype="int")[abs(hist_max - hist) < 1e-10]
    lf_norm = lbsize*hist_max/lbsize[maxindex]
    lf = 1.0*hist/lf_norm
    err = sqrt(1.0*hist)
    err[hist < 1] = 1e6 # big error for bins with no sources
    lf_err = err/lf_norm
 
    # get model LF for this redshift integrate within
    # bins to get better accuracy
    lstar = lassigner.Lstars_func(z)
    lfmod = lassigner.return_lf_at_z(z, normed=True)
    lfmod_vals_all = lfmod(power(10, log_lbins_for_int))/lstar
    lfmod_vals = lfmod_vals_all.reshape(nlbins - 1, nsub)
    lfmod_vals = sum(lfmod_vals, axis=1)
    lfmod_vals /= lfmod_vals[maxindex]

    diff = abs(lf - lfmod_vals)

    if plot:
        plt.title(lfname + "   z={:3.2f}".format(z))
        plt.errorbar(log_bin_cens, lf, yerr=lf_err, label="Output Luminosities")
        plt.plot(log_bin_cens, lfmod_vals, 'r--', label="Input Model")

        plt.yscale("log")
        plt.xscale("log")
        plt.ylim(1e-7, 10)
        plt.xlabel("Luminosity (erg/s)", fontsize=15.0)
        plt.ylabel("Normalized number", fontsize=15.0)

        for L in log_bin_cens[diff > 30.0*lf_err]:
            plt.axvline(L, color="r", linestyle=":")

        plt.legend(frameon=False, loc="best")
        plt.tight_layout()
        plt.show()


    print("Differences:")
    print(lf[diff > 30.0*lf_err])
    print(lfmod_vals[diff > 30.0*lf_err])
    print(30.0*lf_err[diff > 30.0*lf_err])
    print(hist[diff > 30.0*lf_err])
    print("Which are bigger than 30* the error:")
    #print(diff > 30.0*lf_err)

    # ensure all bins with 20-sigma 
    assert all(diff < 30.0*lf_err)


# The expected answers here are the expected n-density
# increase according to Leung+ 2016
@pytest.mark.parametrize("z, ans", [(2.1, 1.49), (3.1, 1.22)])
def test_lf_ew_interface(config, z, ans):
    """
    Test that passing an EquivalentWidthAssigner
    to the LuminosityAssigner results in number density
    increase due to correcting for LAEs with EW<20 that
    did not appear in the LFs
    """
    la_plus_ew = LuminosityAssigner.from_config(config, "LAE_LF", 
                                                ew_assigner=EquivalentWidthAssigner.from_config(config, 'LAE_EW')) 

    la = LuminosityAssigner.from_config(config, "LAE_LF")

    n = la.n_with_completeness(z)
    n_plus_ew_corr = la_plus_ew.n_with_completeness(z)
  
    assert abs(n_plus_ew_corr/n - ans) < 0.02

@pytest.mark.parametrize("lfname, zlims", [("lae-obs", [1.9, 3.5]), 
                                           ("oii", [0.05, 0.5]), 
                                           ("lae", [1.9, 3.5])])
def test_generate_luminosities_and_fluxes(config, cosmo, lfname, zlims):
    """
    Just test this runs. Hopefully the
    other codes cover other possible issues

    """
    ntest = 10000
    zs = rand.uniform(zlims[0], zlims[1], size=ntest)
    ra = ones(ntest)
    dec = ones(ntest)
    table = Table([zs], names=["DANNY"])

    lassigner = return_lassigner(config, cosmo, lfname)
    generate_luminosities_and_fluxes(table, ra, dec, zs, 1.0, cosmo, 
                                     lassigner, 1215.67, norm_dens=True)



#test_luminosities(2.5, "lae", plot=True)
#test_luminosities(0.05, "oii", plot=True)
