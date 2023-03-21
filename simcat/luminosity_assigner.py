"""

Define classes and functions to generate 
luminosities for fake sources

AUTHOR: Daniel Farrow (MPE)

"""

from __future__ import (absolute_import, print_function)

import json
from abc import ABC, abstractmethod
from scipy.interpolate import interp1d
from numpy import (linspace, power, log10, trapz, array, digitize, 
                   cumsum, pi, insert, arange, ones, unique, log, isnan)
import numpy.random as rand
from astropy.table import Table
from line_classifier.lfs_ews.luminosity_function import LuminosityFunction 
from line_classifier.misc.tools import generate_cosmology_from_config

from simcat.extinction_wrapper import extinction_at_position

from hetlf.io import load_lfs_from_file

class LuminosityAssignerABC(ABC):
    """

    Abstract base class. Do not call directly,
    call one of it's children


    Attributes
    ----------
    zbins : array
        the redshift bins of the LF
    flim : float
        hard flux limit to cut at  
    ew_assigner : callable
        Return the fraction below
        some EW cut (optional, set
        to None to not use)
    iclfs : 2D array
        the cumulative LFs of the
        luminosity functions in
        z bins
    n_function : callable
        return the number density
        versus redshift
    schechter : bool 
        True if the LF is a Schechter
        function. False otherwise
    """

    @abstractmethod
    def return_lf_at_z(z):
        pass

    @abstractmethod
    def return_lmin_at_z(z):
        pass

    @abstractmethod
    def return_lmax_at_z(z):
        pass


    def _compute_iclfs(self):
        """
        Integrate the luminosity functions
        to create and array of cumulative 
        luminosity functions
        This ignores any L* factors as fixed 
        in redshift bins. Saves the inverse clf (iclf): 
        a function to map a number between 0 and 1 
        to a luminosity

        """
        self.iclfs = []

        for z in self.zbin_cens:
            lf = self.return_lf_at_z(z)
            Lmin = self.return_lmin_at_z(z)
            Lmax = self.return_lmax_at_z(z)

            # Bin in log space
            lbins = power(10, linspace(log10(Lmin),
                                       log10(Lmax), self.nlbins))
            ls = lf(lbins)

            # Do the Trapezium rule for every element
            # y_a = [0.999*y1, y1, y2, y3]; ls = [y1, y2, y3]
            #
            # Set first phi at zero to be very close to  
            # minimum to avoid getting luminosities below
            # Lmin
            array1 = insert(ls, 0,  log10(Lmin*0.9999999))
            # h = [0, h1, h2, h3]
            hs = insert(lbins[1:] - lbins[:-1], 0, 0.0)
            # trap1 = (0 + y1)*0, trap2 = (y2 + y1)*h1/2
            trapzs = (hs/2.0)*(array1[:-1] + ls) 
            clf = cumsum(trapzs)
            clf = array(clf)/max(clf)

            # linear only works with lots of bins
            # lbins_lin = linspace(Lmin, Lmax, self.nlbins)
            # clf_lin = cumsum(lf(lbins_lin))
            # clf_lin = array(clf_lin)/max(clf_lin)

            #import matplotlib.pyplot as plt
            #plt.loglog(lbins, clf, marker="*")
            #plt.loglog(lbins_lin, clf_lin, marker=".")
            #plt.show()


            # Really extrapolate?
            #print(clf, lbins)
            self.iclfs.append(interp1d(clf, lbins, bounds_error=False,
                              fill_value=0))


    def n_with_completeness(self, zs, det_frac_v_z=None):
        """

        Parameters
        ----------
        zs : float or float array
            redshift(s) to return a number density estimate
            with optional completeness at
        det_frac_v_z : str (Optional)
            file name of file containing detected fraction
            as a function of z. If passed, the selection function
            is included when setting the number density, saving
            the user from having to do a full simhetdex run (though no
            flux dependence on det frac though).

        Returns
        -------
        n_per_mpc : float
            the number of galaxies per Mpc

        """
        n_per_mpc = self.n_function(zs)

        # Apply selection function if passed
        if det_frac_v_z:
            table = Table.read(det_frac_v_z)
            detfrac_z_func = interp1d(table["redshift"], table["detfrac"],
                                      fill_value=0, bounds_error=False)
            n_per_mpc *= detfrac_z_func(zs)

        return n_per_mpc



    def return_set_with_correct_ndensity(self, zs, nsim, det_frac_v_z=None,
                                         norm_dens=False):
        """
        Return a logical array which can be used to select rows
        in the table with redshift zs which will give you
        the expected number density given the LF

        Parameters
        ----------
        zs : float array
            the redshifts of the catalogue objects - must be
            the true 

        nsim : float or array
            number density of simulation from
            which object is drawn. Must be for the
            same H0 as the LF.

        det_frac_v_z : str (Optional)
           file name of file containing detected fraction
           as a function of z. If passed, the selection function
           is included when setting the number density, saving
           the user from having to do a full simhetdex run (though no
           flux dependence on det frac though). Has to wrt the true
           redshift

        norm_dens : bool (Optional)
           if True do not return set with correct absolute number
           density but instead a set with the correct relative
           number density across redshift. Useful for generating
           e.g. randoms. If set nsim value is ignored. Default is False.
           Be careful when using this to set a particular absolute
           density as it takes nsim from the maximum density as sampled
           by the input redshifts. 

        Returns
        -------
        selarray : bool array
            a mask that can be used to select
            objects in your catalogue in such a way to
            produce the correct ndensity

        """

        # target number densities
        ntargets = self.n_with_completeness(zs, det_frac_v_z=det_frac_v_z)

        # this can cause issues when trying to set correct absolute density
        if norm_dens:
            nsim = max(ntargets)

        ratios = ntargets/nsim # fraction to keep

        #table_ratios = Table([zs, ntargets, nsim, ratios], names=["zs", "ntargets", "nsim", "ratios"])
        #table_ratios.write("test_ratios_alln2.fits")

        if any(ratios > 1.01):

            #print(self.n_with_completeness(0.05))
            #print(self.n_function(0.05))
            #print(self.return_n_at_z(0.05))

            print("Maximum required density: {:f}".format(max(ntargets)))
            print("Maximum density in sim: {:f}".format(max(nsim)))
            print(max(ratios))
            print(zs[ratios > 1.01])
            raise Exception("Density of objects in input simulation not high enough!")

        # randomly remove objects to hit target density
        return rand.uniform(low=0.0, high=1.0, size=len(zs)) < ratios


    def random_ls(self, zs):
        """
        Generate a luminosity sampled from given LFs.
        Just calling this gives an LF of the correct
        shape but not the correct number density. Does
        this all in redshift bins, with no interpolation.
        Make sure the size of the z-bins is small enough
        to capture the evolution.

        Parameters
        ----------
        zs : float arrays
            redshifts of objects
        """
        L = array([-99.0]*len(zs)) # array of luminosities

        # generate random numbers for all objects
        randn = rand.uniform(low=0.0, high=1.0, size=len(zs))

        # sort into redshift bins
        indices = digitize(zs, bins=self.zbins)

        if any((zs < self.zbins[0]) | (zs > self.zbins[-1])):
            print("WARNING! Redshifts out of LF range")

        # now assign galaxies in each z slice a luminosity
        # print(len(range(1, len(self.zbins))), len(self.iclfs))

        for index in range(1, len(self.zbins) - 1):
            mask = (indices == index)

            self.iclfs[index-1](randn[mask])
 
            # grab luminosities from inverse CLFs
            L[mask] = self.iclfs[index-1](randn[mask])
            #print(min(L[mask]))


        if all(L < 0):
            print(L)
            raise Exception("Luminosity assignment failed!")

        return L

    def return_n_x_arrays(self, cosmo, zmin, zmax, bins=1000):
        """ Return an array of number density versus x """

        zrange = linspace(zmin, zmax, bins)
        xrange_ = cosmo.comoving_distance(zrange).value
        ns = [self.return_n_at_z(x) for x in zrange]

        return xrange_, ns



class LuminosityAssigner(LuminosityFunction, LuminosityAssignerABC):
    """
    Class for assigning luminosities to fake
    galaxies. Pre-tabulates a series of cumulative
    luminosity functions and uses them to assign
    luminosities. Hard coded for the range 
    z=0.001 to z=4.0

    TODO: Better way of choosing Lmax, make
    sure always past knee even when Lmin small?

    Parameters
    ----------
    Lstar, alpha, phi_stars : floats
        the luminosity function
        parameters and different redshifts
    zs : floats
        the redshifts corresponding to the
        LF parameters
    flim : float
       the faintest flux to consider in ergs/s/cm^2
    cosmo : float
       a cosmology with which to compute the 
       Lmins from flim
    zmin, zmax : float
       the range over which a LF is valid
    lmin_lf : float
       the phistar values are expected to be integrated
       down to the luminosity, this is used to convert
       them into regulae phi*
    lf_h : float
       the H/100 of the cosmology appropriate for the
       luminosity function (only passed to store here, not
       used in class)
    zbinsize : float (optional)
        The size of the gaps between the z-bins
        (default 0.002; tested 1% accuracy)
    nlbins : int (optional)
       number of luminosity bins to integrate LF, between Lmin
       and Lmax (default 2000; tested to 1% accuracy)
    ew_assigner : simcat.equivalent_width:EquivalentWidthAssigner
        If passed, increase the predicted n-density values to 
        account for LAEs with EW<20
    """

    def __init__(self, Lstars, alphas, phi_stars, zs, zmin, zmax, lmin_lf, cosmo, flim,
                 zbinsize=0.002, nlbins=2000, **kwargs):

        # Call init of LuminosityFunction
        super(LuminosityAssigner, self).__init__(Lstars, alphas, phi_stars, zs, zmin, zmax, lmin_lf, 
                                                 cosmo, flim, **kwargs)

        self.schechter = True
        self.nlbins = nlbins
        self.zbins = arange(zmin, zmax, zbinsize)
        self.zbin_cens = 0.5*(self.zbins[:-1] + self.zbins[1:])

        # Seed the random number generator, only if asked to
        # otherwise keep previous random state
        if kwargs.get('rseed'):
            rand.seed(seed=kwargs.get('rseed'))

        # precompute densities for a range of redshifts, use for 
        # setting the correct number density when assigning luminosities
        ns = [self.return_n_at_z(x) for x in self.zbins]
        self.n_function = interp1d(self.zbins, ns, bounds_error=False, fill_value=0.0)
        self._compute_iclfs()

        #import matplotlib.pyplot as plt
        # import matplotlib.pyplot as plt
        # ztest = linspace(0.0, 4.0, 20)
        # plt.subplot(121)
        # plt.plot(ztest, self.phi_star_func(ztest))
        # plt.plot(zs, phi_stars, 'k*')
        # plt.ylabel(r"$\phi^{*}$", fontsize=25.0)
        # plt.xlabel("Redshift", fontsize=15.0)
        # plt.subplot(122)
        # plt.plot(ztest, self.Lstars_func(ztest))
        # plt.plot(zs, Lstars, 'k*')
        # plt.ylabel(r"$L^{*}$", fontsize=25.0)
        # plt.xlabel("Redshift", fontsize=15.0)
        # plt.show()

    @classmethod
    def from_config(cls, config, section, lf_h=1.0, **kwargs):
        """
        Return a LuminosityFunction object based off 
        of information in a config file

        Parameters
        ----------
        config : ConfigParser
            a ConfigParser object
        section : str
            name of section to extract 
            parameters from
        """

        rlf_h = config.getfloat(section, "rlf_h")
        Lstars = array(json.loads(config.get(section, "Lstars")))
        alphas = array(json.loads(config.get(section, "alphas")))
        phi_stars = array(json.loads(config.get(section, "phi_stars")))
        zs = array(json.loads(config.get(section, "zs")))
        zmin = config.getfloat(section, "zmin")
        zmax = config.getfloat(section, "zmax")
        lmin_lf = config.getfloat(section, "lmin_lf")
        flim = config.getfloat(section, "flim")

        cosmo = generate_cosmology_from_config(config)
        # Don't want this having units as rlf_h doesn't have any
        lf_h = cosmo.H0.value/100.0

        # Rescale to the target cosmology
        phi_stars *= lf_h/rlf_h * lf_h/rlf_h * lf_h/rlf_h
        Lstars *= rlf_h/lf_h * rlf_h/lf_h
        lmin_lf *= rlf_h/lf_h * rlf_h/lf_h

        # see if there is a power law extension
        if config.has_option(section, "pl_trans_lum"):
            print("Found power law options in config!")
            pl_trans_lum = array(json.loads(config.get(section, "pl_trans_lum")))
            pl_slope = array(json.loads(config.get(section, "pl_slope")))
            pl_intercept = array(json.loads(config.get(section, "pl_intercept")))
        else:
            pl_trans_lum = None
            pl_slope = None
            pl_intercept = None

        return cls(Lstars, alphas, phi_stars, zs, zmin, zmax, lmin_lf, cosmo,
                   flim, lf_h=lf_h, powerlaw_trans_lum=pl_trans_lum,
                   powerlaw_slopes=pl_slope, powerlaw_intercepts=pl_intercept, 
                   **kwargs)



    def return_n_at_z(self, zin, det_frac_v_z=None):
        """
        Return the number density of objects
        within Lmin and Lmax at a particular redshift

        Parameters
        ----------
        zin : float
            redshift to compute density at

        Returns
        -------
        m_per_mpc : float
            the number density per cubic Mpc for 
            the H corresponding to the LF

        """

        Lmin = self.return_lmin_at_z(zin)
        Lmax = self.return_lmax_at_z(zin)

        lbins = power(10, linspace(log10(Lmin), log10(Lmax), self.nlbins))
        lfmod_unnorm = self.return_lf_at_z(zin, normed=False)
        # XXX WONT WORK FOR POWERLAW
        #n_per_mpc = gamma_integral_limits(self.alphas_func(zin) + 1, Lmin/self.Lstars_func(zin), 
        #                                  Lmax/self.Lstars_func(zin))[0]
        n_per_mpc = trapz(lfmod_unnorm(lbins), x=lbins/self.Lstars_func(zin))

        if self.ew_assigner:
            n_per_mpc *= self.ew_assigner.classification_correction(zin)

        return n_per_mpc


    def random_l_rejection_sampling(self, zs):
        """
        Generate a luminosities sampled from given LFs.
        Just calling this gives an LF of the correct
        shape but not number density. This uses rejection
        sampling to produce the distribution. It is much,
        much slower than random_l but it does capture
        the z evolution more accurately. 

        Parameters
        ----------
        z : float
            redshift of object
       """
        #raise Exception("Deprecated! No idea if this works!")

        larray = []
        for z in zs:
            lf = self.return_lf_at_z(z, normed=True)
            lmax = self.return_lmax_at_z(z)
            lmin = self.return_lmin_at_z(z)

            # keep randomly choosing Ls until one is selected 
            accept = False
            while not accept:
                L = rand.uniform(low=lmin, high=lmax)
                p = rand.uniform(low=0.0, high=1.0)
                
                if p < lf(L):
                    accept = True
                    larray.append(L)

        return array(larray)

class ObservedLFAssigner(LuminosityAssignerABC):
    """
    Assign luminosities from a measured
    LF. Measured LF should be dN/dlog10
    (NOT dN/dL). Also remember this
    will give phi in whatever units it
    was measured in (i.e. the value of
    h and the cosmology)

    Parameters
    ----------
    filename : str
        a file containing the
        luminosity function
    flim : float
        a hard flux cut to apply
    zmin, zmax : float
        the maximum and minimum
        redshifts to consider
    zbsize : floati (optional)
        the size of redshift bins in 
        which to compute the 
        cumulative luminosity functions 
        for the assignment of 
        luminosities
    ew_assigner : simcat.equivalent_width:EquivalentWidthAssigner
        If passed, increase the predicted n-density values to 
        account for LAEs with EW<20
 
    """
    def __init__(self, filename, flim, zmin, zmax,
                 ew_assigner=None, zbinsize=0.002,
                 nlbins=8000):

        self.schechter = False
        self.flim = flim
        self.ew_assigner = ew_assigner
        self.nlbins = nlbins

 
        # include for compatibility
        self.Lstars_func = lambda x : 1.0

        self.Ls, zbins_in, self.phi_2d = load_lfs_from_file(filename)

        # Get rid of NaNs
        # XXX raise an exception and fix this
        # issue in LF code
        self.phi_2d[isnan(self.phi_2d)] = 0.0

        self.phi_2d[self.phi_2d < 1e-100] = 1e-20
        self.lmin = min(self.Ls)
        self.lmax = max(self.Ls)
        self.zbins = arange(zmin, zmax, zbinsize)
        self.zbin_cens = 0.5*(self.zbins[:-1] + self.zbins[1:])
        self.interp = interp1d(zbins_in, self.phi_2d.T,
                               fill_value="extrapolate") 

        ns = [self.return_n_at_z(x) for x in self.zbins]

        self.n_function = interp1d(self.zbins, ns, bounds_error=False, fill_value=0.0)
        self._compute_iclfs()

    def return_lf_at_z(self, z, normed=False):
        """
        Return a a function
        that returns the phi value
        given an input luminosity

        """
        # convert from dN/dlog10L to dN/dL
        phi_here = self.interp(z)/(self.Ls*log(10))

        if normed:
            phi_here /= max(phi_here)

        interp = interp1d(log10(self.Ls), phi_here, 
                          fill_value=0,
                          bounds_error=False)

        def positive_capped_interp(L):
            vals = interp(log10(L))
            vals[vals < 0] = 0
            return vals

        return positive_capped_interp


    def return_lmin_at_z(self, z):
        return self.lmin

    def return_lmax_at_z(self, z):
        return self.lmax

    def return_n_at_z(self, zin, det_frac_v_z=None):
        """
        Return the number density of objects
        within Lmin and Lmax at a particular redshift

        Parameters
        ----------
        zin : float
            redshift to compute density at

        Returns
        -------
        m_per_mpc : float
            the number density per cubic Mpc for 
            the cosmology and h corresponding to 
            the LF units

        """

        Lmin = self.return_lmin_at_z(zin)
        Lmax = self.return_lmax_at_z(zin)

        lbins = power(10, linspace(log10(Lmin), log10(Lmax), self.nlbins))
        lfmod_unnorm = self.return_lf_at_z(zin, normed=False)
        n_per_mpc = trapz(lfmod_unnorm(lbins), x=lbins)

        if self.ew_assigner:
            n_per_mpc *= self.ew_assigner.classification_correction(zin)

        return n_per_mpc


def generate_luminosities_and_fluxes(table, ra, dec, z, nsim, cosmo, lassigner,
                                     lambda_, det_frac_z=None, norm_dens=False,
                                     uniflux=False, ids=None):
    """
    Down sample the input table to give the correct number
    density versus z. Assign luminosities and fluxes from 
    a luminosity function. Apply extinction

    Parameters
    ----------
    ra, dec : array
        RA/DEC for applying
        extinction
    z : array 
        input redshifts (no luminosity
        function effects needed)    
    nsim : array or float
        number density of the simulation
        (to do the downsampling)
    cosmo: astropy.cosmology
        a cosmology to use
    lassigner : LuminosityAssigner
        properly initialised object to 
        generate luminosities
    lambda_ : float
        the wavelength to convert the
        input redshifts to wavelengths
    det_frac_z :
        if passed apply a curve of detected
        fraction versus redshift
    norm_dens : bool
        if True return a set of objects
        with correct relative but not absolute
        number density (i.e. for randoms)
    uniflux : bool
        generate source uniform in flux (except for
        extinction), include a number density column 
        that contains the true, astrophysical number 
        density of the galaxies
    """

    # Get number with correct ndensity as function of z
    if not uniflux:
        sel = lassigner.return_set_with_correct_ndensity(z, nsim, norm_dens=norm_dens,
                                                         det_frac_v_z=det_frac_z)

        if sum(sel) == 0:
            print(nsim)
            print(norm_dens)
            raise Exception("Number density downsample removed everything!")            

        table = table[sel]
        ra = ra[sel]
        dec = dec[sel]
        z = z[sel]

        if not type(ids) == type(None):
            ids = ids[sel]

        # now compute luminosities and fluxes
        table["L"] = lassigner.random_ls(z)
        Ldist = cosmo.luminosity_distance(z).to('cm')
        table["flux"] = table["L"]/(4.0*pi*Ldist*Ldist)
    else:

        if not type(ids) == type(None):
            raise Exception("Not implemented here!")

        table["flux"] = rand.uniform(lassigner.flim, 5e-16, size=len(z))
        Ldist = cosmo.luminosity_distance(z).to('cm')
        table["L"] = 4.0*pi*Ldist*Ldist*table["flux"]
        ewc = lassigner.ew_assigner 

        if ewc:
            ewcorrs = ewc.classification_correction(z)
        else:
            ewcorrs = ones(len(z))

        table["ew_corr_applied"] = array(ewcorrs)

        # If the LF is a Schechter function include weights here
        if lassigner.schechter:
            lfn = [((lassigner.return_lf_at_z(y)(x))*1.0/lassigner.Lstars_func(y))[0]
                   for y, x in zip(z, table["L"])]
            table["lf_weight"] = array(lfn)*Ldist*Ldist


        # n is unform initially
        # number density of a particular L required is phi(L)*(L/L*)
        # but actual density is uniform in flux - at fixed z also in luminosity
        # average weight n z slice has to be equal to n

        #table["ndens"] = lassigner.n_with_completeness(z)
        #table["ldist"] = Ldist


    # Flux with galactic extinction
    lambda_obs = lambda_*(1.0 + z)
    table["E(B-V)"], table["EXTINCTION"] = extinction_at_position(ra, dec, lambda_obs)


    # XXX Hack to turn off extinction
    # table["EXTINCTION"] = 1.0

    table["flux_extincted"] = table["flux"]*table["EXTINCTION"]

    # If IDs, copy properties so repeated IDs are the same
    if type(ids) != type(None):
        for id_ in unique(ids):
            sel = (ids == id_) 
            if sum(sel) > 1: 
                for column in ["L", "flux", "flux_extincted"]:
                    cola = table[column]
                    cola[sel] = cola[sel][0]
                    table[column] = cola

    return table

