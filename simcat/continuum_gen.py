"""
Generate continuum for a source
based off of the method and code
of Andrew Leung+ 2016

Daniel Farrow (MPE)

"""
#import matplotlib.pyplot as plt

from scipy.interpolate import interp1d
from numpy.random import normal, seed
from numpy import (loadtxt, log10, arange, tile, multiply, divide, ones, 
                   transpose, power, exp, array, sqrt, pi, log, sum, zeros, concatenate)
from astropy import constants as const
from astropy.table import Table
from simcat.madau import mktaueff_array
from simcat.universe import wavelengths

class Filter(object):
    """
    Contains filter transmission
    curves and effective wavelengths
    for astronomical filters

    Parameters
    ----------
    filter_file : str
        path to file containing
        filter transmission curve
    efficiency_file : str
        path to file containing
        detector efficiency. Set to None
        when filter already contains
        this factor
    lambda_eff : float
        effective wavelength of 
        filter
    filter_in_a : bool
        if True filter lambda in Angstrom,
        otherwise assume nm (default False)
    """ 
    def __init__(self, filter_file, efficiency_file, lambda_eff, filter_in_a=False):

        self.filter_in_a = filter_in_a
        self.lambda_eff = lambda_eff
        self.lmin, self.lmax, self.filter_trans = self.read_filter_file(filter_file)

        if efficiency_file: 
            self.efficiency = self.read_efficiency_file(efficiency_file)
        else:
            self.efficiency = lambda wl : 1.0

    def read_filter_file(self, filter_file, min_val=1e-7):
        """
        Read an SDSS filter file, return
        the minimum and maximum lambda and
        an for the filter interpolation function. 

        Parameters
        ----------
        filter_file : str 
            path to filter file
        min_val : float
            value in filter transmission file
            to define wavelength limits of filter

        Returns
        -------
        lmin, lmax : float
           maximum and minimum of filter transmission
           above specified flux
        func : callable
            interpolation function over unnormalized
            filter
        """
        table = Table.read(filter_file, format='ascii')
        wl = table["col1"]
        trans = table["col2"]
        if not self.filter_in_a:
            wl *= 10 # To convert from nm to Angstrom
        trans /= 100.0 # To convert from percentage to fraction

        wl_cut = wl[trans > min_val]
        lmin = min(wl_cut)
        lmax = max(wl_cut)

        func = interp1d(wl_cut, trans[trans > min_val], fill_value=0.0, bounds_error=False)

        return lmin, lmax, func

    def read_efficiency_file(self, efficiency_file):
        """
        Read the CCD efficiency file and return callable
        interpolation for it (not normalized)
        """
        wl, eff = loadtxt(efficiency_file, unpack=True)
        func = interp1d(wl, eff,  fill_value=0.0, bounds_error=False)

        return func

    def return_total_trans(self, wl):
        """
        Return the total transmission at
        a certain wavelength (filter + CCD efficiency)

        Parameters
        ----------
        wl : float
            wavelength
    
        Returns
        -------
        trans : float
            total transmission from filter
            + CCD efficiency
        """ 

        return self.filter_trans(wl)*self.efficiency(wl)

def add_noise_to_emission_lines(fluxes, z, lambda_rest, flux_limits, snr_cut=5.0):
    """
    Add noise to an emission line. If outside
    of spectrograph range return -99.0.

    Parameters
    ----------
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


class ContinuumGenerator(object):
    """
    Generate continuum emission
    using the approach of Leung+ 2016
 
    Parameters
    ----------
    mean_r_z, std_r_z : float
        the mean and stddev of
        the rz colours of the emission
        line
    filter_r : simcat.continuum_gen:Filter 
        a filter object for the r-band. Copied
        to filter dict under key 'r'
    filter_z : simcat.continuum_gen:Filter
        a filter object for the z-band.
        Copied to filter dict under 'z'
    other_els : array (optional)
        option to specify array of
        rest wavelengths of other emission lines associated
        with that line 
    rel_strengths : array (optional)  
        relative strengths of emission
        lines passed with other_els
    FWHM : float
        size of other emission lines, 
        default set to 5A from Andrew Leung


    Attributes
    ----------
    filter_dict : dictionary
        dictionary of Filter objects. 


    """

    def __init__(self, mean_r_z, std_r_z, filter_r, filter_z, other_els=None, rel_strengths=None,
                 seed_=None, FWHM=5.):

        self.mean_r_z = mean_r_z
        self.std_r_z = std_r_z

        self.filter_dict = {}
        self.filter_dict['r'] = filter_r
        self.filter_dict['z'] = filter_z

        # Quantities for adding other emission lines
        self.other_els = other_els
        self.rel_strengths = rel_strengths
        self.gauss_sigma  = FWHM/(2.0*sqrt(2.0*log(2.0))) # FWHM to sigma conversion
        self.gauss_norm = 1.0/(self.gauss_sigma*sqrt(2.0*pi))

        seed(seed=seed_)


    def _generate_fluxes_worker(self, bands, elflux, ew, lambda_el, zs, wl_bin_size=10.0, 
                                return_spectra=False):
        """
        Generate fluxes and r-z colours 
        consistent with input emission line
        flux.        

        Parameters
        ----------
        bands : iteratable
            magnitude bands to return
        elflux : float
            emission line flux in erg/s/cm^2 (noise free)
        ew : float
            Equivalent width in Angstrom (noise free)
        lambda_el : float
            observed wavelength of emission line
        return_spectra : bool (optional)
            if True return matrix of spectra and an array of the
            wavelengths as well as magnitudes (default: False)

        Returns
        -------
        band_averaged_fnu : dict
            for each band fnu in ergs/s/cm^-2/Hz
        addl_emission_line_fluxes : array
            a dictionary of emission line fluxes,
            indexed by the rest wavelength of the emission
            line 
        continua_fnu : array
            a 2D array where every row is 
            fnu in [erg/s/cm^2/Hz]
        """
        elflux = array(elflux)
        ew = array(ew)
        lambda_el = array(lambda_el)
        zs = array(zs)

        # Continuum flux density at EL in per wavelength units
        f_el_lambda = elflux/ew    #[erg/s/cm^2/A]

        # Consider f_nu dnu = f_lambda dlambda [ergs/s/cm^2/Hz]
        f_el_nu = f_el_lambda * lambda_el * lambda_el / const.c.to('angstrom/s').value

        # wavelength difference between z and r in log-space
        log_wlz_over_wlzr = log10(self.filter_dict['z'].lambda_eff/self.filter_dict['r'].lambda_eff)

        rzcolours = normal(scale=self.std_r_z, loc=self.mean_r_z, size=len(ew))

        # Power law slopes from r - z colours (using lambda_eff is an approximation)
        m = 0.4*rzcolours/log_wlz_over_wlzr

        # Compute intercept from slope and f_el_nu
        b = log10(f_el_nu) - m*log10(lambda_el)

        # Now with power-law continuum, compute spectra and put
        # them in a matrix where every row is a different spectra
        wls = arange(3500, 11000, wl_bin_size)

        # 1 erg reference spectrum converted to f_lambda and ergs/s/cm^-2/A
        # Use this to compute the band averaged continuum, corrected by Madau+ 1995
        ref_spectrum = (const.c.to('angstrom/s').value/(wls*wls))*ones(len(wls)) # extra 1e-29 to go to microJanskys
        ref_matrix = tile(ref_spectrum, (len(zs), 1))

        # Generate power law continua [erg/s/cm^2/Hz]
        continua = generate_matrix_of_spectra(m, b, wls)

        # Continua in flambda [erg/s/cm^2/A]
        continua = const.c.to('angstrom/s').value*divide(continua, wls*wls)

        # IGM absorption
        taueff_matrix = mktaueff_array(wls,zs)

        # Continua in flambda
        continua = multiply(continua, exp(-1*taueff_matrix))

        # Think this is wrong - maybe EW estimates mess up otherwise though?
        ref_matrix = multiply(ref_matrix, exp(-1*taueff_matrix))
 
        # Loop over the other emission lines computing their
        # contribution to the flux
        flambda_sums = {} # Sums over flambda
        band_averaged_fnu = {}
        mags = {}

        addl_emission_line_fluxes = None
        if type(self.other_els) != type(None):
            addl_emission_line_fluxes = zeros((len(self.other_els), len(zs))) 
            for i, (wl_el_cen, rel_strength) in enumerate(zip(self.other_els, self.rel_strengths)):

                if rel_strength > 0.0:
                    addl_emission_line_fluxes[i,:] = rel_strength*elflux
                else:
                    addl_emission_line_fluxes[i,:] = 0

                other_el_dict = self.compute_el_fluxes_in_bands(wl_el_cen*(1.0 + zs), addl_emission_line_fluxes[i,:], bands)
                #print(addl_emission_line_fluxes[i,:])
                #print(other_el_dict)               
 
                # Add emission line flux to continuum (barely makes any difference for OII as so much smaller?)
                # do I also need to add the LAE line here (?)
                for band in bands:
                    if band in flambda_sums:
                        flambda_sums[band] += other_el_dict[band]
                    else: 
                        flambda_sums[band] = other_el_dict[band]
                        

        # Now apply the bandpasses and compute the flux
        for band in bands:
            filter_ = self.filter_dict[band]

            trans = filter_.return_total_trans(wls)

            continua_plus_trans = multiply(trans, continua) 
            reference_plus_trans_band = multiply(trans, ref_matrix)
   
            #plt.plot(wls, continua_plus_trans[1], label=band)
 
            if type(self.other_els) != type(None):
                flambda_sums[band] +=  wl_bin_size*sum(continua_plus_trans*wls, axis=1)
            else:
                flambda_sums[band] =  wl_bin_size*sum(continua_plus_trans*wls, axis=1)

            # This is equation 5 of http://www.astro.ljmu.ac.uk/~ikb/research/mags-fluxes/
            # Convert to Jansky with 1e-23 
            int_ref = wl_bin_size*sum(reference_plus_trans_band*wls, axis=1)
            band_averaged_fnu[band] = divide(flambda_sums[band], int_ref)

            # EW 
            #flambda_over_band = band_averaged_fnu[band]*const.c.to('angstrom/s').value/multiply(lambda_el, lambda_el)
            #ews = divide(elflux, flambda_over_band)
            #mags = -2.5*log10(band_averaged_fnu[band]) - 48.6
            #print(mags)

        # XXX HACK!
        # band_averaged_fnu["g"] = f_el_nu
 
        #plt.legend()
        #plt.show()
        if return_spectra:
            continua_fnu = multiply(continua_plus_trans, wls*wls)/const.c.to('angstrom/s').value
            return band_averaged_fnu, addl_emission_line_fluxes, continua_fnu, wls
        else:
            return band_averaged_fnu, addl_emission_line_fluxes


    def generate_fluxes(self, bands, elflux, ew, lambda_el, zs, wl_bin_size=10.0,
                               return_spectra=False, nsubs=1):
        """
        Generate fluxes and r-z colours 
        consistent with input emission line
        flux. This method split up the catalogue
        into nsubs chunks and processes 
        them separately

        Parameters
        ----------
        bands : iteratable
            magnitude bands to return
        elflux : float
            emission line flux in erg/s/cm^2 (noise free)
        zs : array
            the true source redshift
        ew : float
            Equivalent width in Angstrom (noise free)
        lambda_el : float
            observed wavelength of emission line 
        wl_bin_size : float
            size of wavelength bins in continuum in Angstrom
        return_spectra : bool (optional)
            if True return matrix of spectra and an array of the
            wavelengths as well as magnitudes (default: False). Only
            allowed for nsubs=1
        nsubs : int (optional)
            number of subcatalogues to split the input into
            (default = 1)

        Returns
        -------
        band_averaged_fnu : dict
            for each band fnu in ergs/s/cm^-2/Hz
        addl_emission_line_fluxes : array
            a dictionary of emission line fluxes,
            indexed by the rest wavelength of the emission
            line
        continua_fnu : array
            a 2D array where every row is 
            fnu in [erg/s/cm^2/Hz]
        """
     
        if nsubs == 1:
            return self._generate_fluxes_worker(bands, elflux, ew, lambda_el, zs, wl_bin_size=wl_bin_size,
                                                return_spectra=return_spectra)
 
        if return_spectra:
            raise Exception("Return spectra option not supported for nsubs!=1")

        # Dictionary to store results
        band_averaged_fnu = {}
 
        # Generate limits for the sub catalogues
        nobj = len(elflux)
        sub_size = int(nobj/nsubs)
        bins = sub_size*arange(nsubs)
        bins[-1] = nobj
        first = True
 
        addl_emission_line_fluxes = {}
 
        for sub, (ilow, ihigh) in enumerate(zip(bins[0:-1], bins[1:]),1):
            print("Processing part {:d} of {:d}".format(sub, nsubs))

            telflux = elflux[ilow:ihigh]
            tew = ew[ilow:ihigh]
            tlambda_el = lambda_el[ilow:ihigh]
            tzs = zs[ilow:ihigh]

            # Run for this bit 
            tband_averaged_fnu, taddl_emission_line_fluxes = self._generate_fluxes_worker(bands, telflux, tew, tlambda_el, tzs, wl_bin_size=wl_bin_size,
                                                                                         return_spectra=False)            


            # Concatenate output
            if type(self.other_els) != type(None):
                for el_wl, el_fluxes in zip(self.other_els, taddl_emission_line_fluxes):
                    if first:
                        addl_emission_line_fluxes[el_wl] = array(el_fluxes)
                    else:
                        addl_emission_line_fluxes[el_wl] = concatenate((addl_emission_line_fluxes[el_wl], array(el_fluxes)))

            for band in bands:
                if first:
                    band_averaged_fnu[band] = tband_averaged_fnu[band]
                else:
                    band_averaged_fnu[band] = concatenate((band_averaged_fnu[band], tband_averaged_fnu[band]))
            first = False

        return band_averaged_fnu, addl_emission_line_fluxes



    def compute_el_fluxes_in_bands(self, wl_el_cens, fluxes, bands, lbsize=0.01):
        """
        Compute fluxes of the other emission lines
        in bands

        Parameters
        ----------
        wl_el_cens : float array
            the observer frame central wavelength of the 
            emission lines
        fluxes : float array
            the fluxes and redshifts of the emission lines
        bands : str array
            the names of the bandpasses to compute 
            the flux from

        Return
        ------
        band_fluxes : dict 
            dictionary of arrays of integrated fluxes in 
            each band 

        """

        # Wavelength binning copied from Andrew Leung code version
        el_wls = arange(-15.,15., lbsize)
 
        # Generate a big matrix of emission line templates [len(fluxes), len(el_wls)]
        em_template = self.gauss_norm*exp(-0.5*power(el_wls/self.gauss_sigma, 2)) 
        em_matrix = tile(em_template, (len(fluxes), 1))
 
        # Big matrix of fluxes [len(fluxes), len(el_wls)]
        flux_in_matrix = transpose(tile(fluxes, (len(el_wls), 1)))
 
        # Now fluxes convolved with line profiles
        em_matrix = multiply(flux_in_matrix, em_matrix) 
 
        # Matrix of lambda for every realisation of this emission line [len(fluxes), len(el_wls)]
        wl_el_cen_matrix = transpose(tile(wl_el_cens, (len(el_wls),1)))
        lambda_matrix = tile(el_wls, (len(fluxes), 1))
        lambda_matrix = lambda_matrix + wl_el_cen_matrix
  
        # We now have matrices of lambda and emission line flux for
        # each spectra - apply bandpasses
        band_fluxes = {}
        for band in bands:
            filter_ = self.filter_dict[band]
            transmission_matrix = filter_.return_total_trans(lambda_matrix)
            flux_matrix_band = multiply(transmission_matrix, em_matrix)

            #plt.loglog(lambda_matrix[1], transmission_matrix[1])
            #plt.loglog(lambda_matrix[1], em_matrix[1])
            #plt.loglog(lambda_matrix[1], flux_matrix_band[1])
            #plt.show()

            band_fluxes[band] = lbsize*sum(flux_matrix_band, axis=1)

        return band_fluxes



def generate_matrix_of_spectra(m, b, wls):
    """
    From a list of gradients (m) and intercepts
    (b) create a matrix where every row is a power
    low spectrum with wavelength bins wls

    """
    log_wls = log10(wls)

    # Every row a different spectra
    log_wls_matrix = tile(log_wls, (len(m), 1))

    # Every row should all be same m
    m_matrix = transpose(tile(m, (len(wls), 1)))

    # Every row should all be same b
    b_matrix = transpose(tile(b, (len(wls), 1)))

    #print(m_matrix.shape, b_matrix.shape, log_wls_matrix.shape)
    #print(log_wls, log_wls_matrix, m_matrix, b_matrix)

    # Element wise multiplication and addition
    continua = multiply(m_matrix, log_wls_matrix) + b_matrix

    # Produce final spectra
    continua = power(10, continua)

    return continua










































