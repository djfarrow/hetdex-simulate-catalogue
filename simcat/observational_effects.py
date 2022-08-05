"""

Module to model the noise and 
flux limits in the observations

AUTHOR: Daniel Farrow

"""

from abc import ABC, abstractmethod
from numpy import multiply, array, divide, sqrt, square, ones, unique
from numpy import any as nany

from scipy.interpolate import interp1d
import numpy.random as nr
from scipy.special import erf
from astropy.table import Table
from astropy import constants as const

from hetdex_api.flux_limits.hdf5_sensitivity_cubes import SensitivityCubeHDF5Container
from hetdex_api.flux_limits.shot_sensitivity import ShotSensitivity

SQRT2 = sqrt(2.0)


def gaussian_det_frac(snr, snr_cut):
    """
    Multiply by 0.5 as erf give probability at both ends
    Divide by sqrt so variance = 1/2 as needed by err func
    1 - 0.5*(1 - erf)
    """ 

    return 0.5*erf((snr - snr_cut)/SQRT2) + 0.5


class Completeness(ABC):
    """
    Class to deal with the completeness and
    flux errors in an ideally self-consistent
    way. This is an abstract class, don't
    call in directly

    """
    @abstractmethod
    def return_noise(self, ra, dec, wavelength, datevobs):
        """
        Parameters
        ----------
        ra, dec : array
            right ascension, 
            declination
        wavelength : array
            observed wavelength

        Returns
        -------
        std : array
            An array of the
            standard deviations at the input
            coordinates
        """
        pass
 
    @abstractmethod
    def mock_detection_run(self, ra, dec, wavelength, flux, datevobs=None, linewidths=None):
        """
        Parameters
        ----------
        ra, dec : array
            right ascension, 
            declination
        wavelength : array
            observed wavelength
        flux : array
            true flux of source

        Returns
        ------
        line : array
            the input fluxes
            with noise added
        std : array
            An array of the
            standard deviations at the input
            coordinates 
        det : array
            array of booleans
            indicating detected : True/False        
        compl : array
            array of float that gives the
            true completeness of the source
        """
        pass 

    def add_noise_to_emission_lines(self, ra, dec, wavelength, fluxes):
        """

        Ignore ra/dec. Add Gaussian noise to
        emission lines based off of flux limit curve

        Parameters
        ----------
        ra, dec : array
            right ascension, 
            declination
        wavelength : array
            observed wavelength
        flux : array
            true fluxes of sources

        Return
        ------

        fluxes_out : array
            the input fluxes
            with noise added
        std : array
            An array of the
            standard deviations at the input
            coordinates
 
        """
        std = self.return_noise(ra, dec, wavelength)
        fluxes_out = fluxes + std*nr.normal(size=len(fluxes))
        fluxes_out[std < 0] = -99.0       
 
        return fluxes_out, std 


class OnTheFlyCompleteness():

    def __init__(self, nsigmas, flim_model=None):

        self.nsigmas = nsigmas
        self.flim_model = flim_model

    def mock_detection_run(self, ra, dec, wavelength, flux, 
                           datevobs=None, linewidths=None,
                           hard_cut=1e-17):
        """
        Parameters
        ----------
        ra, dec : array
            right ascension, 
            declination
        wavelength : array
            observed wavelength
        flux : array
            true flux of source

        Returns
        ------
        line : array
            the input fluxes
            with noise added
        std : array
            An array of the
            standard deviations at the input
            coordinates 
        det : array
            array of booleans
            indicating detected : True/False        
        compl : array
            array of float that gives the
            true completeness of the source
        """
        std = -999.*ones(len(ra))
        norm = ones(len(ra))
        not_cut = array([True]*len(ra))

        det = {}
        compl = {}
        for nsigma in self.nsigmas:
            print(nsigma) 
            det[nsigma] = array([False]*len(ra))
            compl[nsigma] = -999.*ones(len(ra))
 
        amp = array(["00000000000_0_multi_000_000_000_LU_000"]*len(ra))

        if type(datevobs) == type(None):
            raise Exception("Need datevobs for this model!")
       
        # Apply a hard cut to avoid looking up sources
        # Which will never be detected (but keep them
        # in for IM stuff
        if hard_cut:
            not_cut[flux < hard_cut] = False

            for nsigma in self.nsigmas:
                compl[nsigma][flux < hard_cut] = 0.0
 
        unique_datevobs = unique(datevobs)
        for dvo in unique_datevobs:
            sel = (dvo == datevobs) & (not_cut)
            ssens = ShotSensitivity(dvo, flim_model=self.flim_model) 

            std[sel], norm[sel], amp[sel] = ssens.get_f50(ra[sel], dec[sel], wavelength[sel], 1.0, 
                                                          return_amp=True, direct_sigmas=True)

            for nsigma in self.nsigmas:
                if isinstance(linewidths, type(None)):
                    f50s = ssens.f50_from_noise(std[sel], wavelength[sel], nsigma)
                else:
                    f50s = ssens.f50_from_noise(std[sel], wavelength[sel], nsigma, 
                                                linewidth=linewidths[sel]) 
                compl[nsigma][sel] = ssens.return_completeness(flux[sel], ra[sel], dec[sel], 
                                                              wavelength[sel],
                                                              nsigma, f50s=f50s)
                det[nsigma][sel] =\
                    compl[nsigma][sel] > nr.uniform(0.0000001, 0.9999999, 
                                                   size=len(ra[sel]))

        line = flux + std*nr.normal(size=len(ra))

        ssens.close()
        return line, std, det, compl, amp, None, norm


class SensitivityCubeCompleteness(Completeness):
    """
    Implements the completeness class for sensitivity
    cubes.

    Parameters 
    ----------
    scube : SensitivityCube 
        a sensitivity cube object to
        use
    nsigma : float
        the number of sigmas corresponding to 
        a detection (used to add realistic 
        noise)
    recalib_fn : str (optional)
        file containing polynomial terms
        to apply as a flux recalibration
    recalib_constant : float (optional)
        constant value to multiply the flux
        limits by
    """
    def __init__(self, scube, nsigma, recalib_constant=1.0, recalib_fn=None):

        self.scube = scube
        self.recalib_fn = recalib_fn

        if self.recalib_fn or (abs(1.0 - recalib_constant) > 1e-6):
            #print("Will apply flux reclibration to cubes!")
            #print(recalib_constant)
            self.scube.apply_flux_recalibration(recalib_constant, 
                                                flux_calib_correction_file=self.recalib_fn)

        self.nsigma = nsigma

    def return_noise(self, ra, dec, wavelengths):
        """
        Return noise based off of the N-sigma curve. 
 
        Returns
        -------
        std : array
            An array of the
            standard deviations at the input
            coordinates
        """

        # Assume noise in the flux limit divided by the nsigma
        # not using this now anyway
        std = self.scube.get_f50(ra, dec, wavelengths, self.nsigma)/self.nsigma
        std[std*self.nsigma > 998.] = -99

        return std
   
    def mock_detection_run(self, ra, dec, wavelength, fluxes, datevobs=None,
                           linewidths=None):
        """
        Return detected sources and fluxes. 

        XXX There no clever modelling of Malmquist bias or
        the noise or nanything, i.e. the noise added to 
        the sources isn't used to compute the fraction 
        detected

        XXX doesn't return the IFUSLOT, unlike
        the HDF5SensitivityCube method of the same name, be nice
        to think of an elegant solution to that

        Returns
        ------
        flux_noisey : array
            the input fluxes
            with noise added
        std : array
            An array of the
            standard deviations at the input
            coordinates 
        det : array
            array of booleans
            indicating detected : True/False        
 
        """
        flux_noisey, std = self.add_noise_to_emission_lines(ra, dec, wavelength, fluxes) 
        compl = self.scube.return_completeness(fluxes, ra, dec, wavelength, self.nsigma)

        #compl = self.scube.return_completeness_hdr1(fluxes, ra, dec, wavelength)

        #print(fluxes, compl)

        det = compl > nr.uniform(0.0000001, 0.9999999, size=len(ra)) 


        return flux_noisey, std, {self.nsigma : det}, {self.nsigma : compl}, None, None, None




class SensitivityHDF5Completeness(Completeness):
    """
    Implementation of the completeness class to 
    use HDF5 containers for flux limits

    Parameters
    ----------
    filename : str
        filename of the HDF5 container. We
        assume it only contains one shot
 
    nsigma : float
        the number of sigmas corresponding to 
        a detection (used to add realistic 
        noise)

    recalib_fn : str
        if passed, recalibrate the sensitivity
        cube using a polynomial

    recalib_constant : float (optional)
        constant value to multiply the flux
        limits by 
 
    mask_filename : str (optional)
        filename of mask to pass to sensitivity 
        cube

    """
    def __init__(self, filename, nsigma, recalib_constant=1.0, 
                 mask_filename = None, recalib_fn=None, flim_model = None):

        self.hdfcont = SensitivityCubeHDF5Container(filename, 
                                                    mask_filename = mask_filename,
                                                    flim_model = flim_model)
        self.nsigma = nsigma
        self.recalib_fn = recalib_fn
        self.recalib_constant = recalib_constant
 

    def compute_ifuslots(self, ra, dec):
        """
        Work out what IFU slot sources belong
        to
    
        Parameters
        ----------
        ra, dec : array
            coordinates of source
  
        Returns
        -------
        ifuslot : array
            the ifuslots ("none"). Assumes only
            one shot in HDF5
        """
        ifuslots = array(["none_none_none"]*len(ra))

        if len(ra) == 0:
            return []

        for ifuslot, scube in self.hdfcont.itercubes():

            xsize = scube.sigmas.shape[2]
            ysize = scube.sigmas.shape[1]
            ix, iy, iz = scube.wcs.all_world2pix(ra, dec, 4000.0, 0)
            ifuslots[(ix < xsize) & (iy < ysize) & (ix > 0) & (iy > 0)] = ifuslot

        return ifuslots


    def return_noise(self, ra, dec, wavelength, ifuslots=None):
        """
        Return the noise at a coordinate
 
        Parameters
        ----------
        ifuslots : array (optional)
            array of IFU slots corresponding to the
            sources, with format `ifuslot_{:03d}`
 

        Returns
        -------
        std : array
            An array of the
            standard deviations at the input
            coordinates
       """
        std = array(-99.0*ones(len(ra)))
        ra = array(ra)
        dec = array(dec)
        wavelength = array(wavelength)

        if type(ifuslots) == type(None):
            ifuslots = self.compute_ifuslots(ra, dec)
       
        for ifuslot, scube in self.hdfcont.itercubes():
            sel = (ifuslots == ifuslot)
            sccube = SensitivityCubeCompleteness(scube, self.nsigma, recalib_constant=self.recalib_constant, 
                                                 recalib_fn=self.recalib_fn)

            if nany(sel):
                std[sel] = sccube.return_noise(ra[sel], dec[sel], wavelength[sel])
        
        return std

    def add_noise_to_emission_lines(self, ra, dec, wavelength, fluxes, ifuslots=None):
        """
        Return detected sources and fluxes. 

        Parameters
        ----------
        ifuslots : array (optional)
            array of IFU slots corresponding to the
            sources, with format `ifuslot_{:03d}` 
 
        Returns
        ------
        flux_noisey : array
            the input fluxes
            with noise added
        std : array
            An array of the
            standard deviations at the input
            coordinates
       """

        std = array(-99.0*ones(len(ra)))
        flux_noisey = array(-99.0*ones(len(ra)))
        ra = array(ra)
        dec = array(dec)
        wavelength = array(wavelength)


        if type(ifuslots) == type(None):
            ifuslots = self.compute_ifuslots(ra, dec)
       
        for ifuslot, scube in self.hdfcont.itercubes():
            sel = (ifuslots == ifuslot)
            sccube = SensitivityCubeCompleteness(scube, self.nsigma, recalib_fn=self.recalib_fn, 
                                                 recalib_constant=self.recalib_constant)

            if nany(sel):
                flux_noisey[sel], std[sel] = sccube.add_noise_to_emission_lines(ra[sel], dec[sel], wavelength[sel], fluxes[sel])

        return flux_noisey, std


 
    def mock_detection_run(self, ra, dec, wavelength, fluxes, ifuslots=None, 
                           datevobs=None, linewidths=None):
        """
        Return detected sources and fluxes. 

        XXX There no clever modelling of Malmquist bias or
        the noise or nanything, i.e. the noise added to 
        the sources isn't used to compute the fraction 
        detected

        Parameters
        ----------
        ifuslots : array (optional)
            array of IFU slots corresponding to the
            sources, with format `ifuslot_{:03d}`
 

        Returns
        ------
        flux_noisey : array
            the input fluxes
            with noise added
         std : array
            An array of the
            standard deviations at the input
            coordinates
         det : array
            array of booleans
            indicating detected : True/False        
 
        """

        std = array(-99.0*ones(len(ra)))
        compl = array(-99.0*ones(len(ra)))
        flux_noisey = array(-99.0*ones(len(ra)))
        det = array([False]*len(ra))

        ra = array(ra)
        dec = array(dec)
        wavelength = array(wavelength)
        fluxes = array(fluxes)
        ifuslots_all = []

        compl_dict = {self.nsigma : compl}
        det_dict = {self.nsigma : det}

        if type(ifuslots) == type(None):
            ifuslots = self.compute_ifuslots(ra, dec)
 
        for ifuslot, scube in self.hdfcont.itercubes():
            # Even count empty IFUs
            ifuslots_all.append(ifuslot)
            sel = (ifuslots == ifuslot)

            sccube = SensitivityCubeCompleteness(scube, self.nsigma, recalib_fn=self.recalib_fn, 
                                                 recalib_constant=self.recalib_constant)

            if nany(sel):
                flux_noisey[sel], std[sel], tdet_dict, tcompl_dict, j, j, j = \
                    sccube.mock_detection_run(ra[sel], 
                                              dec[sel], 
                                              wavelength[sel], 
                                              fluxes[sel])

                det_dict[self.nsigma][sel] = tdet_dict[self.nsigma]
                compl_dict[self.nsigma][sel] = tcompl_dict[self.nsigma]


        return flux_noisey, std, det_dict, compl_dict, ifuslots, ifuslots_all, None


class SNRCUTCompleteness(Completeness):
    """
    Implements the Completeness class
    for the case of having a curve of
    the n-sigma limiting magnitude that
    is uniform across the whole field 
    and a simple 5-sigma cut

    Parameters
    ----------
    nsigma_curve_file : str
       the filepath to an ascii
       file containing the wave

    nsigma : float 
       the number of Nsigmas used
       for the nsigma_curve_file
 
    lambda_lae : float
        the wavelength of LyA
        to do z-> LAE conversion
    """
    def __init__(self, nsigma_curve_file, nsigma, lambda_lae):

        # Read the sensitivity estimates
        table_limit = Table.read(nsigma_curve_file, 
                           names=['redshift',  'vertex', 'centered1', 'centered7'],
                           format='ascii') 
  
        self.flux_limits = interp1d(table_limit["redshift"], table_limit["centered1"], 
                                    bounds_error=False, fill_value=-99.0)
 
        self.lambda_lae = lambda_lae
        self.nsigma = nsigma


    def return_noise(self, ra, dec, wavelengths):
        """
        Return noise based off of the N-sigma curve. Ignores
        ra and dec

        Parameters
        ----------
        see base class
 
        Returns
        -------
        std : array
            An array of the
            standard deviations at the input
            coordinates
        """
 
        zs = array(wavelengths)/self.lambda_lae - 1.0
        limits = self.flux_limits(zs)
        std = limits/self.nsigma
        std[limits < 0.] = -99

        return std


    def mock_detection_run(self, ra, dec, wavelength, fluxes, datevobs=None,
                           linewidths=None):
        """
        Ignores ra, dec. Return detected sources and
        fluxes in a self-consistent way (i.e. with Malmquist
        bias and everything)

        Parameters
        ----------
        see base class

        Returns
        ------
        flux_noisey : array
            the input fluxes
            with noise added
        det : array
            array of booleans
            indicating detected : True/False        
 
        """
        flux_noisey, std = self.add_noise_to_emission_lines(ra, dec, wavelength, fluxes) 
        snr = flux_noisey/std
        det = (snr >= self.nsigma)
        # XXX not tested!
        compl = gaussian_det_frac(snr, self.nsigma) 
        ifuslots = ["unknown"]*len(snr)

        return flux_noisey, std, {self.nsigma : det},\
               {self.nsigma : compl}, ifuslots, ifuslots, \
               None



def add_noise_to_emission_lines(ra, dec, fluxes, z, lambda_rest, flux_limits, snr_cut=5.0):
    """
    XXX Not used ???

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


def add_noisy_ew_and_el_estimate(table, config, ra, dec, flux, flux_obs, lambda_obs, ews, ew_fnu, r_fnu, z_fnu, im_survey, 
                                 completeness, addl_el_names, addl_emission_lines):
    """
    Add noise to the EW, continuum measurements and other
    emission line detections to mimic a real observation. 

    Parameters
    ----------
    table : astropy.table:Table
        table to add stuff to
    config : argparse
        Configuration object
    ra, dec : array 
        ra, dec of the sources
    lambda_obs : array
        the observed wavelength
    ews : array
        the noise free EWs 
    ew_fnu, r_fnu, z_fnu : array
        continuum flux densities
        in frequency units
    im_survey : 
        a class that returns the
        noise in the imaging survey
    completeness : Completeness
        a completeness class object to
        assign noise to the emission lines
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
    table["ew_band_fnu_err"] = im_survey.return_flux_error("ew_band", ra, dec)
    table["ew_band_fnu_obs"] = ew_fnu + multiply(table["ew_band_fnu_err"], nr.normal(size=len(ra)))

    # no IGM absorption in these red bands
    table["r_fnu_err"] = im_survey.return_flux_error("r", ra, dec)
    table["r_fnu_obs"] = r_fnu + multiply(table["r_fnu_err"], nr.normal(size=len(ra)))

    table["z_fnu_err"] = im_survey.return_flux_error("z", ra, dec)
    table["z_fnu_obs"] = z_fnu + multiply(table["z_fnu_err"], nr.normal(size=len(ra)))

    if type(addl_el_names) != type(None):
        for el_name in addl_el_names:
    
            el_wl = config.getfloat("wavelengths", el_name)

            # Add noise - observed redshift always for OII as for LAE
            # we want to probability the lines appear by chance in the correct location for OII
            zoii = lambda_obs/config.getfloat("wavelengths", "OII") - 1.0
            table[el_name], table[el_name + "_ERROR"] =  completeness.add_noise_to_emission_lines(ra, dec, el_wl*(1.0 + zoii), 
                                                                                                  addl_emission_lines[el_wl])

    table["ew_band_flambda"] = table["ew_band_fnu_obs"]*const.c.to('angstrom/s').value/multiply(lambda_obs, lambda_obs) 
    table["r_flambda"] = table["r_fnu_obs"]*const.c.to('angstrom/s').value/multiply(lambda_obs, lambda_obs)

    # make "observed EW" estimate
    table["EW_OBS"] = divide(table["FLUX_OBS"], table["ew_band_flambda"])
    table["EW_ERR"] = abs(ews)*sqrt(square(table["ew_band_fnu_err"]/table["ew_band_fnu"])  + square(table["FLUX_ERR"]/table["FLUX_OBS"]))

    return table

