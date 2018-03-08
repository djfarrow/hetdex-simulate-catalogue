"""
Generate continuum for a source
based off of the method and code
of Andrew Leung+ 2016

Daniel Farrow (MPE)

"""
from scipy.interpolate import interp1d
from numpy import (loadtxt, log10, arange, tile, multiply, 
                   transpose, power)
from astropy import constants as const
from simcat.madau import mktaueff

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
        self.lmin, lmax, self.filter_trans = self.read_filter_file(filter_file)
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
        wl, trans = loadtxt(filter_file, transpose)
        func = interp1d(wl, trans)

        wl_cut = wl[trans > min_val]
        lmin = min(wl_cut)
        lmax = max(wl_cut)

        return lmin, lmax, func

    def read_efficiency_file(self, efficiency_file):
        """
        Read the CCD efficiency file and return callable
        interpolation for it (not normalized)
        """
        wl, eff = loadtxt(filter_file, transpose)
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

    XXX Also need relative strength etc

    Attributes
    ----------
    filter_dict : dictionary
        dictionary of Filter objects. 


    """

    def __init__(mean_r_z, std_r_z, filter_r, filter_z, other_els=[]):

        self.mean_r_z = mean_r_z
        self.std_r_z = std_r_z
        self._filter_dict['r'] = filter_r
        self._filter_dict['z'] = filter_z

        self.other_els = other_els



    def generate_mags(self, bands, elflux, ew, lambda_el, zs, wl_bin_size=10.0):
        """
        Generate magnitudes and r-z colours 
        consistent with input emission line
        flux.        

        Parameters
        ----------
        bands : iteratable
            magnitude bands to return
        elflux : float
            emission line flux (noise free?)
        ew : float
            Equivalent width in Angstrom (noise free)
        lambda_el : float
            wavelength of emission line

        """
        # Continuum flux density at EL in per wavelength units
        f_el_lamda = elflux/ew

        # Consider f_nu dnu = f_lambda dlambda
        f_el_nu = f_el_lamda * lambda_el * lambda_el / const.c.to('angstrom/s')

        # wavelength difference between z and r in log-space
        log_wlz_over_wlzr = log10(filter_dict['z'].lambda_eff/filter_dict['r'].lambda_eff)

        rzcolours = normal(scale=self.std_r_z, loc=self.mean_r_z, size=len(ew))

        # Power law slopes from r - z colours (using lambda_eff is an approximation)
        m = 0.4*rzcolours/log_wlz_over_wlzr

        # Compute intercept from slope and f_el_nu
        b = log10(f_el_nu) - m*log10(lambda_el)

        # Now with power-law continuum, compute spectra for each band 
        # and integrate over them (consider doing over bands to 
        # save memory
        wls = arange(3500, 11000, wl_bin_size)
        continua = generate_matrix_of_spectra(m, b, wls)
        mktaueff(lambdaobsframe,z)

        # 
        #

        for band in bands:
            filter_ = filter_dict[band]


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










































