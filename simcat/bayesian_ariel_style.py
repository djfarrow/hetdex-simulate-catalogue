"""

Carry out a Bayesian classification of a line source based off
of Ariel Sanchez's musings

Author: Daniel Farrow 2018 (parts adapted from Andrew Leung)


"""

from numpy import pi, square, exp, array, power, zeros, ones, isnan, sqrt, mean
from simcat.universe import (get_cosmology, get_ew_assigner, get_luminosity_assigner, 
                             get_luminosity_assigner_oii, wavelengths, rel_line_strengths)

from simcat.bayesian_classification import luminosity_likelihoods, LFIntegrator, prob_additional_line, ew_prob
from simcat.equivalent_width import InterpolatedEW

from astropy.table import Table

def return_delta_volume(wl, lambda_, cosmo):
    """
    Return the z*dV/dz at a given wavelength. Scales
    all redshift ranges to the LAE redshift range

    Parameters
    ----------
    wl : array
        the observed wavelengths
    lambda_ : float
        the wavelength of the line to consider

    Returns
    -------
    dvdz_delta_z : array
        dV/dz

    """

    zs = wl/lambda_ - 1.0
   
    # Minimum z for OII 
    bad_indices = zs < 0.05

    dvdz = cosmo.differential_comoving_volume(zs)
    dvdz[bad_indices] = 0.0

    x = cosmo.comoving_distance(zs).to("Mpc")

    # Fixed delta wavelength, no z factors as 
    # should all be Z_lae and all cancel
    return dvdz*wavelengths["LAE"]/lambda_

def return_lf_n(flux, zs, lfa, cosmo, lambda_):
    """
 
    Return (L/L*)*dN/dL for a redhsift of
    zs, for an object of flux flux

    Parameters
    ----------
    flux : array
       the fluxes of the sources
    zs : array
       the redshifts of the sources
    lfa : LuminosityAssigner
       class to return the LFs
    cosmo : astropy.cosmology
       class for the cosmology

    Returns
    -------
    dN/dL : array
       values of dN/dL for the input
       redshifts and luminosity correspoding
       to the input fluxes

    """

    d = cosmo.luminosity_distance(zs).to('cm').value
    ls = flux*(4*pi*d*d)

    # Also can be done faster if need be
    lfs = lfa.return_lf_at_z(zs)

    # Class to integrate the luminosity function  
    #lf_inter = LFIntegrator(lfa, "/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v3/common_configuration_stuff/Line_flux_limit_5_sigma_baseline.dat")

    # 5% range from Andrew Leung's work
    #delta_l = 0.025
    #lupper = (1.0 + delta_l)*ls
    #llower = (1.0 - delta_l)*ls

    # Don't let range drop below Lmin
    #zlaes = (zs + 1.0)*lambda_/wavelengths["LAE"] - 1.0

    #llims = lf_inter.flims(zlaes)*(4.0*pi*d*d)
    #out_of_range_is = llower < llims

    # Set lower limit to flux limit and add missing range to upper limit
    #if any(out_of_range_is):
    #    lrange = lupper[out_of_range_is] - llower[out_of_range_is]
    #    lupper[out_of_range_is] = llims[out_of_range_is] + lrange
    #    llower[out_of_range_is] = 1.0001*llims[out_of_range_is]


    #lf_ints, ns = lf_inter.integrate_lf_limits(zs, zs, zs, llower, 
    #                                           lupper, lambda_)  


    #print("===============================")
    #print(lfa.Lstars_func(zs[:10]), zs[:10])
    #print("===============================")

    # As we want phi(L)dL = schechter d(L/L*)
    lf_here =  lfs(ls)*(ls/lfa.Lstars_func(zs))

    if lfa.ew_assigner:
        lf_here *= lfa.ew_assigner.classification_correction(zs)

    #print("=====LF TESTSTST=========")
    #print(lf_ints[:10], lf_here[:10])
    #print("========================")

    return lf_here
    


def return_ew_n(ew_obs, ew_err, zs, ew_assigner):
    """
 
    Return dN/d(EW) for a redhsift of
    zs, for an object of flux flux

    Parameters
    ----------
    ew_obs : array
       the observed equivalent widths
    ew_err : array
       error on the EW measurements
    zs : array
       the redshifts of the sources
    ew_assigner : 
       class to assign the equivalent
       widths
    """
    ew_rest = ew_obs/(1. + zs)
    #ew_func = ew_assigner.ew_func_convolved(zs)

    #ew_func = ew_assigner.ew_function(zs)

    new = ew_assigner.return_new(zs, ew_rest)*ew_rest   

    #table = Table([new/ew_rest, ew_rest, ew_err/(1.0 + zs)], names=["FEW", "EW_REST", "EW_ERR_REST"])    
    #table.write("ew_test_{:2.1f}_interpfunc.fits".format(mean(zs)))
 
    #new = ew_func(ew_rest)*ew_rest

    return new



def source_prob(ra, dec, zs, fluxes, true_fluxes, flux_errs, ews_obs, ew_err, c_obs, which_color, addl_fluxes, 
                addl_fluxes_error, addl_line_names, flim_file, h=0.67, extended_output=False, 
                oii_zlim=0.05, malmquist_file=None):
    """
    Return P(LAE|DATA)/P(DATA) and P(DATA|LAE)P(LAE)/(P(DATA|OII)P(OII)) given 

    input information about the sources

    Parameters
    ----------
    ra, dec, zs, fluxes, ews_obs, c_obs : array
        positions, redshifts (assuming LAE), line fluxes, errors on
        line fluxes, equivalent widths and colours of the sources
    which_color : str
        which colour is given 
    addl_fluxes : 2D array
        each i of addl_fluxes[i, :] should correspond,
        in order, to the fluxes measured for each source
        for the emission line named at position i in
        addl_line_names. To not use set to None (not an
        array!)
    addl_line_names : array
        names of emission lines stored in addl_fluxes. To
        not use set to None (not an array!)
    flim_file : str
        file containing the flux limits 
    h : float
        Hubbles constant
    extended_output : bool
        Return extended output
    oii_zlim : float
       the lower redshift limit to detect OII
    malmquist_file : str
       the filename of a datacube containing the
       information needed for the Malmquist bias
       correction

    Returns
    -------
    posterior_odds, prob_lae_given_data : float arrays
        posterior_odds = P(DATA|LAE)P(LAE)/(P(DATA|OII)P(OII))
        P(LAE|DATA) = P(DATA|LAE)*P(LAE)/(P(DATA|LAE)*P(LAE) + P(DATA|OII)*P(OII))

    """
    print("Using Hubbles Constant of {:f}".format(h*100))


    lae_ew = get_ew_assigner('lae_gr17')
    lae_ew_obs = InterpolatedEW("lae_log_ew_obs_lae_gr17_0_800_glim25.fits")
    oii_ew = get_ew_assigner('oii_ci13')
    oii_ew_obs = InterpolatedEW("oii_log_ew_obs_0_600_glim25.fits")
    lf_lae = get_luminosity_assigner(ew_assigner=lae_ew, h=h)
    lf_oii = get_luminosity_assigner_oii(h=h)
    cosmo = get_cosmology(h=1.0)

    # Cast everything to arrays
    ra = array(ra)
    dec = array(dec)
    zs = array(zs)
    fluxes = array(fluxes)
    ews_obs = array(ews_obs)
    c_obs = array(c_obs)

    wls = (zs + 1.0)*wavelengths["LAE"]
    zs_oii = wls/wavelengths["OII"] - 1.0

    # Compute the volume elements 
    dvol_lae = return_delta_volume(wls, wavelengths["LAE"], cosmo)
    dvol_oii = return_delta_volume(wls, wavelengths["OII"], cosmo)

    # EW factors
    ew_n_lae = return_ew_n(ews_obs, ew_err, zs, lae_ew_obs)
    ew_n_oii = return_ew_n(ews_obs, ew_err, zs_oii, oii_ew_obs)

    # Always LAE according to Leung+ (seems to be true in the sims, very, very rare for OII)
    # Might need to change if EW_ERR grows for OII
    ew_n_oii[ews_obs < 0.0] = 0.0

    # Upper limit of the OII EW tabulation
    ew_n_oii[ews_obs > 600.0] = 0.0

    # Luminosity function factors
    lf_n_lae = return_lf_n(true_fluxes, zs, lf_lae, cosmo, wavelengths["LAE"])
    lf_n_oii = return_lf_n(true_fluxes, zs_oii, lf_oii, cosmo, wavelengths["OII"])

    # Add additional lines to classification probability
    prob_lines_lae = 1.0
    prob_lines_oii = 1.0
    if type(addl_line_names) != type(None):
        for line_name, taddl_fluxes, taddl_fluxes_errors in zip(addl_line_names, addl_fluxes[:], addl_fluxes_error[:]):

            #print(true_fluxes - fluxes)
            tprob_lines_lae, tprob_lines_oii = prob_additional_line(line_name, true_fluxes, flux_errs, taddl_fluxes, taddl_fluxes_errors, zs_oii, flim_file,
                                                                    malmquist_file = malmquist_file)

            if any(tprob_lines_lae < 0.0) or any(tprob_lines_oii < 0.0):
                dodgy_is = tprob_lines_lae < 0.0
                print(tprob_lines_lae[dodgy_is], fluxes[dodgy_is], taddl_fluxes[dodgy_is], zs_oii[dodgy_is], line_name)
                #raise NegativeProbException("The probability here is negative!")

            # Not an LAE or an OII?
            neither = (tprob_lines_lae + tprob_lines_oii) < 1e-30
            if any(neither):
                print("================================================================")
                print(fluxes[neither], flux_errs[neither], taddl_fluxes[neither], taddl_fluxes_errors[neither], zs_oii[neither], line_name)
                print(flim_file)
                #raise UnrecognizedSourceException("Neither OII or LAE")


            prob_lines_lae *= tprob_lines_lae
            prob_lines_oii *= tprob_lines_oii



    # Expected number divided by infinitesimal EW and L ranges
    nlae = lf_n_lae*dvol_lae
    noii = lf_n_oii*dvol_oii
    prob_lae_given_data_justlum = nlae/(nlae + noii)

    nlae_ew = nlae*ew_n_lae
    noii_ew = noii*ew_n_oii
    prob_lae_given_data_lum_ew = nlae_ew/(nlae_ew + noii_ew)

    nlae_lines = nlae*prob_lines_lae
    noii_lines = noii*prob_lines_oii
    prob_lae_given_data_lum_lines = nlae_lines/(nlae_lines + noii_lines)

    nlae = nlae*prob_lines_lae*ew_n_lae
    noii = noii*prob_lines_oii*ew_n_oii
    prob_lae_given_data = nlae/(nlae + noii)


    #n = 400
    #print("lf_n_lae          lf_n_oii       nlae      noii     dvol_lae dvol_oii    plae")
    #for tra, tdec, a, b, c, d, e, f, g, hz, i in zip(ra[n : n + 15], dec[n : n + 15], lf_n_lae[n : n + 15], lf_n_oii[n : n + 15], nlae[n:n + 15], noii[n:n + 15], 
    #                                                 dvol_lae[n:n + 15], dvol_oii[n:n + 15], true_fluxes[n : n + 15], zs[n : n + 15], prob_lae_given_data[n : n + 15]):
    #    print(tra, tdec, a, b, c, d, e, f, g, hz, i)


    #print(zip(ew_n_lae[:10], ew_n_oii[:10]))

    if not extended_output:
        return prob_lae_given_data
    else:
        return prob_lae_given_data, nlae, noii, prob_lae_given_data_justlum, prob_lae_given_data_lum_ew, prob_lae_given_data_lum_lines 













 
