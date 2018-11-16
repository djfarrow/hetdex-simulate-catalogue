"""
Test the Bayesian classification module

"""
from __future__ import absolute_import, print_function

import py
import os
import pytest
from numpy import array, linspace, trapz, square, pi
from mpmath import gammainc as gammainc_mpmath
from simcat.universe import get_ew_assigner, get_luminosity_assigner_oii, get_luminosity_assigner, get_cosmology, wavelengths
from simcat.generate_snrs_from_flim_curve import read_flim_file
from simcat.bayesian_classification import (ew_prob, LFIntegrator, gamma_integral_limits, luminosity_likelihoods, 
                                            source_prob, prob_additional_line)

@pytest.fixture
def datadir():
    """ Return a py.path.local object for the test data directory"""
    return py.path.local(os.path.dirname(__file__)).join('data')

@pytest.fixture
def flim_file(datadir):
    return datadir.join("Line_flux_limit_5_sigma_baseline.dat").strpath

def return_lassigner(request):
    """ Fixture to allow looping over LF functions. Have to
        use h=0.7 to comapre to Andrew Leung as no LF rescaling
        in his code.  """
    if request == "oii":
        return get_luminosity_assigner_oii(h=0.7)
    elif request == "lae":
        return get_luminosity_assigner(h=0.7)
    else:
        raise Exception("Unrecognized LF type")

@pytest.mark.parametrize("s", [-0.9, 0.4, -0.5, -0.65, 2])
@pytest.mark.parametrize("low, high", [(0.01, 1.0), (1.0, 4.0), (0.56, 3.54), (0.1, 1000)])
def test_gamma_integrator(s, low, high):
    """
    Test the gamma function integrator 
    against mpmath
    """
    mpmath = gammainc_mpmath(s, low, high)
    here = gamma_integral_limits([s], [low], [high])

    assert abs(mpmath - here) < 0.001*here


@pytest.mark.parametrize("case", ["lae_gr17", "oii_ci13"])
def test_ew_assigner(case):
    """
    Trivial test that EW assigner
    returns values that vaguely make sense
    """
    ew_assigner = get_ew_assigner(case)
    prob = ew_prob(array([30.0, 20.0, 10.0]), array([1.5, 2.5, 3.5]), ew_assigner)

    assert all(prob < 1.0)
    assert all(prob > 0.0)  
    

"""
Had to Leung's change O_m and O_lambda to match my cosmology. Also
had to rescale Leung's wavelenght versus sensitivity tabulation to correct for
using 1216.0 for the z->wavelength conversion.

"""
@pytest.mark.parametrize("flux, case, z, expected", [ (9e-17, "oii", 0.363298, 0.041268), # 0.04115855628437545
                                                      (9e-17, "lae", 1.9, 0.147877),
                                                      (9e-17, "lae", 3.18, 0.042753), #0.04349920256021745
                                                      (1.2e-16, "oii", 0.363262, 0.037168), 
                                                      (1.2e-16, "lae", 1.9, 0.100235),
                                                      (1.2e-16, "lae", 3.18, 0.022630)
                                                    ])
def test_luminosity_likelihoods(flux, case, z, expected, flim_file):
    """
    Compare luminoisty likelihoods to results from Andrew Leungs code
    """ 
    lf = return_lassigner(case)
    if case == "lae":
        lambda_ = 1215.668
    elif case == "oii":
        lambda_ = 3727.45
    else:
        assert False 
    
    pl, n = luminosity_likelihoods([300.0], [0.0], [z], [flux], lf, lambda_, flim_file)


    assert pl > 0.0
    assert n > 0.0   
    assert abs(pl - expected) < 0.05*expected



@pytest.mark.parametrize("case, z", [("lae", 2.5), ("oii", 0.3)])
def test_lf_integrator(case, z, flim_file):
    """
    Compare results of the lf_integrator class to
    just doing Trapezium rule on the luminosity
    function

    """

    if case == "lae":
        lambda_ = 1215.67
    elif case == "oii":
        lambda_ = 3727.3
    else:
        assert False 

    lf = return_lassigner(case)
    lf_integrator = LFIntegrator(lf, flim_file)

    lmin = 1e-16*4.0*pi*square(lf.cosmo.luminosity_distance(z).to('cm').value)
    lmax = lf.return_lmax_at_z(z) 

    # huge number of bins to compare to analytic integral 
    bins = linspace(lmin, lmax, 400000) 
    lfmod_unnorm = lf.return_lf_at_z(z, normed=False) 
    n_per_mpc_ref = trapz(lfmod_unnorm(bins), x=bins/lf.Lstars_func(z))

    # compare to lf integrator integral
    integrals, norms = lf_integrator.integrate_lf_limits([100.0], [0.0], [z], [lmin], [lmax], 
                                                         lambda_)

    assert abs(integrals[0] - n_per_mpc_ref) < 0.01*n_per_mpc_ref
   

#
#
# The stuff below is all tested against Andrew Leung's code
#

# 1% of additional line prob as should be near identical
@pytest.mark.parametrize("name, line_fluxes, addl_fluxes, zoiis, epx_oii, epx_lae", [("NeIII", array([9e-17]), array([5e-17]), array([0.00450909]), 0.0029627, 7.945545488e-07),
                                                                                     ("H_beta", array([9e-17]), array([6e-17]), array([0.01755467]), 0.1420576, 1.044719866e-13),
                                                                                     ("OIII5007", array([9e-17]), array([1e-17]), array([0.01755467]), 1.210356811e-203, 0.02188774)
                                                                                    ])

def test_prob_additional_line(name, line_fluxes, addl_fluxes, zoiis, flim_file, epx_oii, epx_lae):

    flims = read_flim_file(flim_file) 
    errors = array(0.2*flims(wavelengths[name]/wavelengths["LAE"] - 1.0)) 

    plae, poii = prob_additional_line(name, line_fluxes, array([0.0]), addl_fluxes, errors, zoiis, flim_file)

    assert abs(plae[0] - epx_lae) < 0.01*epx_lae
    assert abs(poii[0] - epx_oii) < 0.01*epx_oii



# 5% of posterior odds ratio and 5% of prob_lae
# need to be careful here as parameters not valid for any source will raise exception! 
@pytest.mark.parametrize("z, fluxes, ew_obs, addl_fluxes, addl_names, e_ratio, e_prob_lae", 
                                                                   [
                                                                    (1.9, 9e-17, 40, None, None, 1e+32, 1.0),             
                                                                    (2.48, 9e-17, 40, None, None, 6.842283, 0.872486),             
                                                                    (3.18, 9e-17, 40, None, None, 0.142097, 0.124417), 
                                                                    (2.28, 9e-17, 40, [[5e-17]], ["NeIII"], 7.36571, 0.88046),             
                                                                    (2.12, 9e-17, 40, [[6e-17]], ["H_beta"], 1.555e-09, 1.555e-09),             
                                                                    (2.28, 9e-17, 40, [[7e-17], [9e-17*4.752/1.791]], ["OIII4959", "OIII5007"], 0.0, 0.0) 
                                                                   ])  

def test_source_prob(z, fluxes, ew_obs, flim_file, addl_fluxes, addl_names, e_ratio, e_prob_lae):
    """
    Test source probability
    """


    if type(addl_names) != type(None):

        flims = read_flim_file(flim_file) 
        errors = array([0.2*flims(wavelengths[x]/wavelengths["LAE"] - 1.0) for x in addl_names]) 
        posterior_odds, prob_lae_given_data = source_prob([100.0], [0.0], [z], array([fluxes]), array([0.0]), [ew_obs], None, None, array(addl_fluxes), errors, array(addl_names),
                                                          flim_file, h=0.7)  
    else:
        posterior_odds, prob_lae_given_data = source_prob([100.0], [0.0], [z], array([fluxes]), array([0.0]), [ew_obs], None, None, None, None, None,
                                                          flim_file, h=0.7)  

    if e_ratio > 1e-40 : 
        assert abs(e_ratio - posterior_odds) < 0.05*e_ratio
    else:
        assert posterior_odds < 1e-40

    if e_prob_lae > 0.0:
        assert abs(e_prob_lae - prob_lae_given_data) < 0.05*e_prob_lae
    else:
        assert prob_lae_given_data < 1e-40  








