"""

Module to model the noise and 
flux limits in the observations

AUTHOR: Daniel Farrow

"""

from abc import ABC
from numpy import multiply
import numpy.random as nr

class Completeness(ABC):
    """
    Class to deal with the completeness and
    flux errors in an ideally self-consistent
    way. This is an abstract class, don't
    call in directly

    """
    @abstractmethod
    def return_noise(ra, dec, wavelength):
        """
        Returns
        -------
        std : array
            An array of the
            standard deviations at the input
            coordinates
        """
        pass

    @abstractmethod
    def add_noise_to_emission_lines(ra, dec, wavelength, fluxes):
        """
        Return
        ------
        line : array
            the input fluxes
            with noise added
        """
        pass
 
    @abstractmethod
    def mock_detection_run(ra, dec, wavelength, flux):
        """
        Returns
        ------
        line : array
            the input fluxes
            with noise added
        
 
        """
        pass


def add_noise_to_emission_lines(ra, dec, fluxes, z, lambda_rest, flux_limits, snr_cut=5.0):
    """
    Add noise to an emission line. If outside
    of spectrograph range return -99.0.

    Parameters
    ----------
    ra, dec : array
        the ra and dec of the
        emission lines
    fluxes : array
        the fluxes of the emission lines
    z : array
        redshifts of emission lines
    lambda_rest : float
        rest wavelength of EL
    flux_limit : callable
        when called with redshift returns
        N-sigma flux limit
    snr_cut : float
        the SNR cut corresponding to the
        flux limit

    Returns
    -------
    fluxes_true: array
        true emission lines fluxes
    fluxes : array
        noisy fluxes for the emission line
    noise_levels: array
        the standard deviation of the added noise

    """
    lambda_el_obs = lambda_rest*(1.0 + z) 
    noise_levels = (1.0/snr_cut)*flux_limits(lambda_el_obs/wavelengths["LAE"] - 1.0)
    noises = noise_levels*normal(size=len(z))

    fluxes += noises
    
    # Out of spectrograph range
    fluxes[noise_levels < 1e-30] = -99.0   

    return fluxes, noise_levels


def add_noisy_ew_and_el_estimate(ra, dec, flux, flux_obs, lambda_obs, ews, g_fnu, r_fnu, z_fnu, im_survey, 
                                 addl_el_names, addl_emission_lines):
    """
    Add noise to the EW, continuum measurements and other
    emission line detections to mimic a real observation. 

    Parameters
    ----------
    ra, dec : array 
        ra, dec of the sources
    lambda_obs : array
        the observed wavelength
    ews : array
        the noise free EWs 
    g_fnu, r_fnu, z_fnu : array
        continuum flux densities
        in frequency units
    im_survey : 
        a class that returns the
        noise in the imaging survey
    addl_el_names : list
        a list of the other   
        emission lines
    addl_emission_lines : dict
        a emission line name
        indexed dictionary of the 
        fluxes of the other emission
        lines detected in the OII
        spectra
    """

    # Add realistic noise to the continuum
    table["g_fnu_err"] = im_survey.return_flux_error("g", ra, dec])
    table["g_fnu_obs"] = g_fnu + multiply(table["g_fnu_err"], nr.normal(size=len(ra)))

    table["r_fnu_err"] = im_survey.return_flux_error("r", ra, dec)
    table["r_fnu_obs"] = r_fnu + multiply(table["r_fnu_err"], nr.normal(size=len(ra)))

    table["z_fnu_err"] = im_survey.return_flux_error("z", ra, dec)
    table["z_fnu_obs"] = z_fnu + multiply(table["z_fnu_err"], nr.normal(size=len(ra)))

    table["rz_fnu_ratio"] = fluxes["r"]/fluxes["z"]

    if type(addl_el_names) != type(None):
        for el_name in addl_el_names:
    
            el_wl = config.getfloat("wavelengths", el_name)

            # Add noise - observed redshift always for OII as for LAE
            # we want to probability the lines appear by chance in the correct location for OII
            zoii = lambda_obs/config.getfloat("wavelengths", "OII") - 1.0
            table[el_name], table[el_name + "_ERROR"] =  add_noise_to_emission_lines(ra, dec, addl_emission_lines[el_wl], zoii, el_wl, 
                                                                                     flux_limits)

    # Compute flux limit (assuming LAE)
    table["g_flambda"] = table["g_fnu_obs"]*const.c.to('angstrom/s').value/multiply(lambda_obs, lambda_obs) 
    table["r_flambda"] = table["r_fnu_obs"]*const.c.to('angstrom/s').value/multiply(lambda_obs, lambda_obs)

    table["EW_OBS"] = divide(flux_obs, g_flambda)
    table["EW_ERR"] = abs(ews)*sqrt(square(table["g_fnu_err"]/table["g_fnu"])  + flux_err/flux)


