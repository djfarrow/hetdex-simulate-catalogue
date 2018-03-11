"""
Generate continuum for a source
based off of the method and code
of Andrew Leung+ 2016

Daniel Farrow (MPE)

"""
from scipy.interpolate import interp1d
from numpy.random import normal, seed
from numpy import (loadtxt, log10, arange, tile, multiply, divide, ones, 
                   transpose, power, exp, array, sqrt, pi, log, sum)
from astropy import constants as const
from simcat.madau import mktaueff_array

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
        detector efficiency
    lambda_eff float
        effective wavelength of 
        filter


    """ 

    def __init__(self, filter_file, efficiency_file, lambda_eff):

        self.lambda_eff = lambda_eff
        self.lmin, self.lmax, self.filter_trans = self.read_filter_file(filter_file)
        self.efficiency = self.read_efficiency_file(efficiency_file)

    def read_filter_file(self, filter_file, min_val=0.1):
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
        wl, trans = loadtxt(filter_file, unpack=True)
        wl *= 10 # To convert from nm to Angstrom
        func = interp1d(wl, trans, fill_value=0.0, bounds_error=False)

        wl_cut = wl[trans > min_val]
        lmin = min(wl_cut)
        lmax = max(wl_cut)

        return lmin, lmax, func

    def read_efficiency_file(self, efficiency_file):
        """
        Read the CCD efficiency file and return callable
        interpolation for it (not normalized)
        """
        wl, eff = loadtxt(efficiency_file, unpack=True)
        func = interp1d(wl, eff)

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
        other emission lines associated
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

#
#             rel_strength   = np.array([0.416, 1., 1.617, 4.752])/1.791      ## Anders_Fritze_2003.dat, metallicity one-fifth solar
            #rel_strength   = np.array([0.300, 1., 1.399, 4.081])/3.010      ## (05-06-15) Anders_Fritze_2003.dat, metallicity 0.5-2 in solar units
#

    def generate_mags(self, bands, elflux, ew, lambda_el, zs, wl_bin_size=10.0, 
                      return_spectra=False):
        """
        Generate magnitudes and r-z colours 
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
            wavelength of emission line
        return_spectra : bool (optional)
            if True return matrix of spectra and an array of the
            wavelengths as well as magnitudes (default: False)

        Returns
        -------
        band_averaged_fnu : dict
            for each band fnu in ergs/s/cm^-2/Hz
        continua_fnu : array
            a 2D array where every row is 
            fnu in [erg/s/cm^2/Hz]
        """
        elflux = array(elflux)
        ew = array(ew)
        lambda_el = array(lambda_el)
        zs = array(zs)

        # Continuum flux density at EL in per wavelength units
        f_el_lamda = elflux/ew    #[erg/s/cm^2/A]

        # Consider f_nu dnu = f_lambda dlambda [ergs/s/cm^2/Hz]
        f_el_nu = f_el_lamda * lambda_el * lambda_el / const.c.to('angstrom/s').value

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
        ref_spectrum = (const.c.to('angstrom/s').value/(wls*wls))*ones(len(wls))
        ref_matrix = tile(ref_spectrum, (len(zs), 1))

        # Generate power law continua [erg/s/cm^2/Hz]
        continua = generate_matrix_of_spectra(m, b, wls)

        # Continua in flambda [erg/s/cm^2/A]
        wl2_matrix = tile(multiply(wls,wls), (len(zs), 1))    
        continua = const.c.to('angstrom/s').value*divide(continua, wl2_matrix)

        # IGM absorption
        taueff_matrix = mktaueff_array(wls,zs)

        # Continua in flambda
        continua = multiply(continua, exp(-1*taueff_matrix))
        ref_matrix = multiply(ref_matrix, exp(-1*taueff_matrix))

        # Loop over the other emission lines computing their
        # contribution to the flux
        flambda_sums = {} # Sums over flambda
        band_averaged_fnu = {}
        mags = {}

        if self.other_els:
            for wl_el_cen, rel_strength in zip(self.other_els, self.rel_strengths):
                other_el_dict = self.compute_el_fluxes_in_bands(wl_el_cen*(1.0 + zs), self.rel_strengths*elflux, bands)

                # Add emission line flux to continuum
                for band in bands:
                    if band in flamda_sums:
                        flamda_sums[band] += other_el_dict[band]
                    else: 
                        flamda_sums[band] = other_el_dict[band]

        # Now apply the bandpasses and compute the flux
        for band in bands:
            filter_ = self.filter_dict[band]

            trans = filter_.return_total_trans(wls)
            trans_matrix = tile(trans, (continua.shape[0], 1))

            continua_plus_trans = multiply(continua, trans_matrix) 
            reference_plus_trans_band = multiply(ref_matrix, trans_matrix)
     
            if self.other_els:
                flambda_sums[band] +=  wl_bin_size*sum(continua_plus_trans, axis=1)
            else:
                flambda_sums[band] =  wl_bin_size*sum(continua_plus_trans, axis=1)

            # This is equation 5 of http://www.astro.ljmu.ac.uk/~ikb/research/mags-fluxes/
            # Convert to Jansky with 1e-23
            band_averaged_fnu[band] = divide(flambda_sums[band], (wl_bin_size*sum(reference_plus_trans_band)))
                            
        if return_spectra:

            continua_fnu = multiply(continua, wl2_matrix)/const.c.to('angstrom/s').value
            return band_averaged_fnu, continua_fnu, wls
        else:
            return band_averaged_fnu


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










































