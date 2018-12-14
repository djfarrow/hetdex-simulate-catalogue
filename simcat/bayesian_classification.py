"""

Carry out a Bayesian classification of a line source based off
of Andrew Leung's paper (Leung+ 2016) and code.

Author: Daniel Farrow 2018 (parts adapted from Andrew Leung)


"""

from __future__ import absolute_import, print_function

from numpy import pi, square, exp, array, power, zeros, ones, isnan, sqrt, abs
from astropy.table import Table
from scipy.stats import norm
from scipy.special import gammainc, gammaincc, gamma
from simcat.universe import (get_cosmology, get_ew_assigner, get_luminosity_assigner, 
                             get_luminosity_assigner_oii, wavelengths, rel_line_strengths)

from simcat.generate_snrs_from_flim_curve import read_flim_file
from simcat.luminosity_assigner import gamma_integral_limits
from simcat.malmquist_offsets import MalmquistOffsetCube

class TooFaintForLimitsException(Exception):
    pass

class NegativeProbException(Exception):
    pass

class UnrecognizedSourceException(Exception):
    pass

class LFIntegrator(object):
    """
    Class to integrate the luminosity function,
    either analytically or numerically when 
    using detection curve

    TODO: Replace flim file with sensitivity cube?

    Parameters
    ----------
    lf : simcat.luminosity_assigner:LuminosityAssigner
        the luminosity function to integrate
    flim_file : str
        the filename of the file containing
        flux limits
        integrate up to a flux limit
    flux_errors : pyhetdex.selfunc.flux_errors:FluxErrors
        Returns flux errors for a given ra, dec, 
        lambda_. Pass to apply Eddington bias to
        luminosity function

    """

    def __init__(self, lf, flim_file, flux_errors=None): 

      
       self.lf = lf
       self.flims = read_flim_file(flim_file)
       self.flux_errors = flux_errors

    def integrate_lf_limits(self, ra, dec, zs, lmins, lmaxes, lambda_):
        """
        Integrate the luminosity between specific
        flux limit. Sets huge norm value for non-physical 
        redshifts (i.e. deals with low redshift limits
        for OII and LAE)

        Parameter
        ---------
        ra, dec, zs : array
            locations to integrate the LF, redshift
            set the LF parameters, zs used for 
            adding Eddington bias if flux_errors passed
            at init. Zs are true redshifts
        lmins, lmaxes : float array
            arrays of limits, each row corresponds
            to ra, dec and zs
        lambda_ : float
            wavelength of line (for z -> wl conversion)
        cosmo : astropy.cosmology
            for flux limit to luminosity conversions,
            must be h=1.0 cosmology

        Returns
        -------
        range_integrals : array
            Integral of LF between lmin and lmax
        norms : array
            Integral of LF from flux limit up to
            infinity
        """

        # Luminosity limits 
        wls = (1.0 + array(zs))*lambda_

        # For flux limit need zs assuming LAE
        zlaes = wls/wavelengths["LAE"] - 1.0

        # Use same cosmology ad luminosity function
        cosmo = self.lf.cosmo

        llims = self.flims(zlaes)*(4.0*pi*square(cosmo.luminosity_distance(zs).to('cm').value)) 
 
        if len(llims) == 1: 
            if lmins < llims:
                raise TooFaintForLimitsException("There are Lmin values less than the limiting L")
        else:
            if any(lmins < llims):
                print(len(lmins[lmins < llims]), lmins[lmins < llims], llims[lmins < llims])
                raise TooFaintForLimitsException("There are Lmin values less than the limiting L")
 
        # If no flux errors included just integrate the luminosity function analytically
        if not self.flux_errors:
         
            # No need to do phi* and stuff here
            phistars = self.lf.phi_star_func(zs) 
            lstars = self.lf.Lstars_func(zs)
            alphas = self.lf.alphas_func(zs)

            # Integrate gamma function
            range_integrals = zeros(len(alphas))
            norms = -99.0*ones(len(alphas))

            # Sources out of range
            undetectable = (llims < 0.1) | (zs < 0.0)
            
            # Sources that are too bright to be likely candidates
            # (otherwise Gamma integral fails)
            undetectable = undetectable | (lmins/lstars >= 25.0)
            detectable = (llims >= 0.1) & (zs >= 0.0)

            # Get lmax from lf
            lmaxes_for_norm = self.lf.return_lmax_at_z(zs)

            # LMAX CHOICE NOT TESTED!!!
            norms[detectable] = phistars[detectable]*gamma_integral_limits(alphas[detectable] + 1,
                                                                           (llims/lstars)[detectable], 
                                                                           (1000*lmaxes_for_norm/lstars)[detectable])
            # Too bright to be likely 
            not_too_bright_det =  (lmins/lstars < 25.0) & detectable
               
            range_integrals[not_too_bright_det] = phistars[not_too_bright_det]*gamma_integral_limits(alphas[not_too_bright_det] + 1.0,  
                                                                                     (lmins/lstars)[not_too_bright_det], 
                                                                                     (lmaxes/lstars)[not_too_bright_det])
            # Correct n-density for the EW
            if self.lf.ew_assigner:
                norms[detectable] *= self.lf.ew_assigner.classification_correction(zs[detectable])
                range_integrals[not_too_bright_det] *= self.lf.ew_assigner.classification_correction(zs[not_too_bright_det])

            return range_integrals, norms
        else:
            raise NotImplementedError()           

def luminosity_likelihoods(ras, decs, zs, fluxes, lf, lambda_, flim_file, delta_l = 0.05):
    """
    Return likelihoods and priors related to the flux of the object.

    Returns
    -------
    as, decs, zs : array
        zs are true redshifts
    prob_flux : array
        P(flux|LF) the probability that an
        observed flux in the range 1 +- delta_l 
        was drawn from a LF
    n_expected : array
        The expected number of sources in a wavelength 
        slice +/- 4A around its wavelength (value to roughly match
        what Andrew Leung used) (assuming 1 steradian of sky)
    """

    # Grab cosmology from luminosity function
    cosmo = lf.cosmo 
    wl = lambda_*(1.0 + array(zs))
    zlaes = wl/wavelengths["LAE"] - 1.0

    # Has to be LAE redshift
    Ls = 4.0*pi*square(cosmo.luminosity_distance(zs).to('cm').value)*fluxes

    # Class to integrate the luminosity function  
    lf_inter = LFIntegrator(lf, flim_file)

    # 5% range from Andrew Leung's work
    lupper = (1.0 + delta_l)*Ls
    llower = (1.0 - delta_l)*Ls

    # Don't let range drop below Lmin
    llims = lf_inter.flims(zlaes)*(4.0*pi*square(cosmo.luminosity_distance(zs).to('cm').value))
    out_of_range_is = llower < llims

    # Set lower limit to flux limit and add missing range to upper limit
    if any(out_of_range_is):
        lrange = lupper[out_of_range_is] - llower[out_of_range_is]
        lupper[out_of_range_is] = llims[out_of_range_is] + lrange
        llower[out_of_range_is] = 1.0001*llims[out_of_range_is]

    lf_ints, ns = lf_inter.integrate_lf_limits(ras, decs, zs, llower, 
                                               lupper, lambda_)  

   # ns_lf_interpo = lf.n_function(zs)
   # table = Table([zs, ns, ns_lf_interpo], names=['zs', 'ns', 'ns_lf_interp'])
 
   # try:
   #     table.write("ndensity_comparisons.fits")
   # except IOError as e:
   #     table.write("ndensity_comparisons_lae.fits")


    # P(flux|LF)
    prob_flux = lf_ints/ns

    # Undetectable stuff
    prob_flux[ns < -98] = 0.0
    ns[ns < -98] = 0.0

    if any(prob_flux < 0.0):
        dodges_is = prob_flux < 0.0
        print("zs, L_lower  L_upper  LF_Integral  Norm")
        print(zs[dodges_is], llower[dodges_is], lupper[dodges_is], lf_ints[dodges_is], ns[dodges_is])
        raise NegativeProbException("The probability here is negative!")

    # Now derive the expected number of sources in the wavelength slices
    zmins = (wl - 4.0)/lambda_ - 1.0
    zmaxes = (wl + 4.0)/lambda_ - 1.0
    vols = cosmo.comoving_volume(zmaxes).to('Mpc3').value - cosmo.comoving_volume(zmins).to('Mpc3').value

    n_expected = vols*ns

    for a, b, c, d in zip(ns, vols, zmins, zmaxes)[:10]:
        print(a, b, c, d, lambda_)

    return prob_flux, n_expected

def ew_prob(ews, zs, ew_assigner):
    """
    Return P(EW|EW_FUNCTION), the likelihood
    an equivalent width +- 5% 
    was drawn from an particular EW 
    distribution

    Parameters
    ----------
    ews, zs : array
        the equivalent widthd of the
        and redshifts of the objects
    ew_assigner : simcat.equivalent_width:EquivalentWidthAssigner 
        the distibution of equivalent widths

    Returns
    -------
    prob : array
        P(EW|EW_FUNCTION)

    """
    w0s = ew_assigner.w0_func(zs)
    ews_rest = ews/(1.0 + zs)
    prob_ew = (exp(-0.95*ews_rest/w0s) - exp(-1.05*ews_rest/w0s))*(1.0/w0s)

    # Deal with negative EW as in Leung+ , negative EW only for
    # really noisey continuum values which should be for LAEs
    #prob_ew[ews_rest < 0.0] = 1.0
   
    return prob_ew


def prob_additional_line(name, line_fluxes, line_flux_errors, addl_fluxes, addl_fluxes_error, zoiis, flim_file,
                         malmquist_file = None):
    """
    Return the probability a line flux would be detected
    for LAEs or OII emitters

    XXX TODO Shouldn't there be additional scatter for the OIIs
             due to the (possible?) scatter in relative line flux 
             relations?

    Parameters
    ----------
    name : str
        name of line
    line_fluxes, line_flux_errors : array or float
        flux(es) and error(s) of the LAE or OII candidate
    addl_fluxes : array or float
        flux(es) of named line
    zoiis : array or float
        redshift(s) assuming OII
    malmquist_file : str
       the filename of a datacube containing the
       information needed for the Malmquist bias
       correction


    Returns
    -------
    pdata_lae, pdata_oii : array
        P(DATA|LAE), P(DATA|OII) for the
        emission line fluxes
    """ 

    # Read in flux limits 
    #flims = read_flim_file(flim_file)
    
    # Read in Malmquist bias file
    if malmquist_file:
         malm = MalmquistOffsetCube.from_file(malmquist_file) 


    # Wavelength if OII
    lambdas_line = wavelengths[name]*(1.0 + zoiis)

    # Error on additional line + error on prediction using relative line
    # strengths
    #flux_limits = flims(lambdas_line/wavelengths["LAE"] - 1.0)
    #stddevs = 0.2*flux_limits
    stddevs = addl_fluxes_error
    stddevs_with_line = sqrt(square(stddevs))# + square(rel_line_strengths[name]*line_flux_errors))

    max_ = 1.05*addl_fluxes
    min_ = 0.95*addl_fluxes

    # If negative, swap limits
    try:
        len(addl_fluxes)
    except TypeError as e:
        if addl_fluxes < 0:
            min_ = 1.05*addl_fluxes
            max_ = 0.95*addl_fluxes
    else:
        ltzero = addl_fluxes < 0.0
        min_[ltzero] = 1.05*addl_fluxes[ltzero]
        max_[ltzero] = 0.95*addl_fluxes[ltzero]

    # Probability line arose due to chance
    pdata_lae = norm.cdf(max_, loc=0.0, scale=stddevs) - norm.cdf(min_, loc=0.0, scale=stddevs)  

    # Probability line is OII
    # Correct for Malmquist
    if malmquist_file: 
        # XXX Deal with these (not sure how it happend)
        stddevs[flux_limits < 1e-30] = 7.1e-18 

        zoiis_cleaned = zoiis
        zoiis_cleaned[zoiis < 0.05] = 0.05 # These are removed later anyway
        offsets = malm.return_offsets(name, zoiis_cleaned, line_flux_errors, stddevs, line_fluxes) 
    else:
        offsets = 0.0    

    # Expected flux too high due to Malmquist biasing
    expected_flux = rel_line_strengths[name]*line_fluxes #+ offsets
    #pdata_oii = norm.cdf(max_, loc=expected_flux,  scale=stddevs_with_line) - norm.cdf(min_, loc=expected_flux, scale=stddevs_with_line)
    #pdata_oii_malm = norm.cdf(max_, expected_flux + offsets,  stddevs_with_line) - norm.cdf(min_, expected_flux + offsets, stddevs_with_line)

    # Cheap integral
    pdata_oii = norm.pdf(addl_fluxes, loc=expected_flux,  scale=stddevs_with_line)*abs(addl_fluxes)
    pdata_lae = norm.pdf(addl_fluxes, loc=0.0,  scale=stddevs_with_line)*abs(addl_fluxes)


    # Output to file as test
    # table = Table([(1.0 + zoiis)*wavelengths["OII"]/wavelengths["LAE"] - 1.0, line_fluxes, addl_fluxes, expected_flux, expected_flux + offsets, pdata_lae, pdata_oii, stddevs_with_line, stddevs], 
    #              names=["z", "flux", "flux_other", "expected", "expected_flux_off", "pdata_lae", "pdata_oii", "stddev_with_line", "stddevs"])

    # table.write("test_oii_{:s}_3.fits".format(name))

    # Leave overall probability unchanged if line out of range or not measured
    out_of_range = (stddevs < 1e-30) | (addl_fluxes < -98)

    # Array or floats passed?
    try:
        len(pdata_lae)
    except TypeError as e:
        if out_of_range:
            pdata_lae = 1.0
            pdata_oii = 1.0
    else:
        pdata_lae[out_of_range] = 1.0 
        pdata_oii[out_of_range] = 1.0

    return pdata_lae, pdata_oii


def source_prob(ra, dec, zs, fluxes, true_fluxes, flux_errs, ews_obs, c_obs, which_color, addl_fluxes, 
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
    oii_ew = get_ew_assigner('oii_ci13')
    lf_lae = get_luminosity_assigner(ew_assigner=lae_ew, h=h)
    lf_oii = get_luminosity_assigner_oii(h=h)

    # Cast everything to arrays
    ra = array(ra)
    dec = array(dec)
    zs = array(zs)
    fluxes = array(fluxes)
    ews_obs = array(ews_obs)
    c_obs = array(c_obs)

    zs_oii = ((zs + 1.0)*wavelengths["LAE"])/wavelengths["OII"] - 1.0

    # Probability of equivalent widths 
    prob_ew_lae = ew_prob(ews_obs, zs, lae_ew)
    prob_ew_oii = ew_prob(ews_obs, zs_oii, oii_ew)

    # Deal with negative and huge EW as in Leung+ , negative or huge EW only for
    # really noisey continuum values which should be for LAEs
    prob_ew_lae[(ews_obs < 0.0) | (ews_obs > 5000.0)] = 1.0
    prob_ew_oii[(ews_obs < 0.0) | (ews_obs > 5000.0)] = 0.0  

    # Add additional lines to classification probability
    prob_lines_lae = 1.0
    prob_lines_oii = 1.0
    if type(addl_line_names) != type(None):
        for line_name, taddl_fluxes, taddl_fluxes_errors in zip(addl_line_names, addl_fluxes[:], addl_fluxes_error[:]):

            #print(true_fluxes - fluxes)
            tprob_lines_lae, tprob_lines_oii = prob_additional_line(line_name, fluxes, flux_errs, taddl_fluxes, taddl_fluxes_errors, zs_oii, flim_file, 
                                                                    malmquist_file = malmquist_file)

            if any(tprob_lines_lae < 0.0) or any(tprob_lines_oii < 0.0):
                dodgy_is = tprob_lines_lae < 0.0
                print(tprob_lines_lae[dodgy_is], fluxes[dodgy_is], taddl_fluxes[dodgy_is], zs_oii[dodgy_is], line_name)
                raise NegativeProbException("The probability here is negative!")

            # Not an LAE or an OII?
            neither = (tprob_lines_lae + tprob_lines_oii) < 1e-30
            if any(neither):
                print("================================================================")
                print(fluxes[neither], flux_errs[neither], taddl_fluxes[neither], taddl_fluxes_errors[neither], zs_oii[neither], line_name)
                print(flim_file)
                raise UnrecognizedSourceException("Neither OII or LAE")


            prob_lines_lae *= tprob_lines_lae
            prob_lines_oii *= tprob_lines_oii

    # Carry out integrals of the luminosity function
    print('Computing OII posteriors')
    prob_flux_oii, noiis = luminosity_likelihoods(ra, dec, zs_oii, fluxes, lf_oii, wavelengths["OII"], flim_file, delta_l=0.05)
    print('Computing LAE posteriors')
    prob_flux_lae, nlaes = luminosity_likelihoods(ra, dec, zs, fluxes, lf_lae, wavelengths["LAE"], flim_file, delta_l=0.05)

    # Compute the LAE/OII priors
    prior_oii = noiis/(nlaes + noiis)
    prior_lae = nlaes/(nlaes + noiis)

    # P(DATA|LAE), P(DATA|OII)
    prob_data_lae = prob_ew_lae*prob_flux_lae*prob_lines_lae
    prob_data_oii = prob_flux_oii*prob_ew_oii*prob_lines_oii

    #prob_data_lae = prob_lines_lae
    #prob_data_oii = prob_lines_oii
  
    table = Table([prob_ew_lae, prob_flux_lae, prob_lines_lae, prob_ew_oii, prob_flux_oii, prob_lines_oii],
                  names=["prob_ew_lae", "prob_flux_lae", "prob_lines_lae", "prob_ew_oii", 
                         "prob_flux_oii", "prob_lines_oii"])

    #table.write("probs_lae.fits")
 
    # Remove anything with too low an OII redshift
    prob_data_oii[zs_oii < oii_zlim] = 0.0
    prior_oii[zs_oii < oii_zlim] = 0.0
    prior_lae[zs_oii < oii_zlim] = 1.0    

    prob_data = prob_data_lae*prior_lae + prob_data_oii*prior_oii 

    # Finally the results!
    posterior_odds = (prob_data_lae*prior_lae)/(prob_data_oii*prior_oii)
    prob_lae_given_data = prob_data_lae*prior_lae/prob_data

    # XXX to do Convert this to a warning?
    if any(prob_lae_given_data < 0.0) or any(isnan(prob_lae_given_data)):
        dodgy_is = (prob_lae_given_data < 0.0) | isnan(prob_lae_given_data)
        print(prob_lae_given_data[dodgy_is], prob_data_lae[dodgy_is], prob_data_oii[dodgy_is], 
              prior_lae[dodgy_is], prior_oii[dodgy_is], prob_ew_lae[dodgy_is], prob_ew_oii[dodgy_is],
              ews_obs[dodgy_is], prob_lines_lae[dodgy_is], prob_lines_oii[dodgy_is], zs_oii[dodgy_is])
        raise NegativeProbException("""The probability here is negative or NAN! Could be low-z OII (z<0.05) or weird 
                                       source neither OII or LAE!""")

    # Not a chance it's OII
    posterior_odds[(prior_oii < 1e-80) | (prob_data_oii < 1e-80)] = 1e32
    prob_lae_given_data[(prior_oii < 1e-80) | (prob_data_oii < 1e-80)] = 1.0

    if not extended_output:
        return posterior_odds, prob_lae_given_data
    else:
        return posterior_odds, prob_lae_given_data, prob_data_lae, prob_data_oii, prior_lae, prior_oii


