from __future__ import (absolute_import, print_function)
from scipy.integrate import quad
from scipy.interpolate import interp1d
from numpy import linspace, power, exp, log10, trapz, array, digitize, cumsum, pi
import numpy.random as rand
from astropy.table import Table

def schechter_factory(Lstar, alpha, phi_star):
    """ Return a function that evaluates a Schecter function"""
    def schec(L):
        phi_L = phi_star*power(L/Lstar, alpha)*exp(-1.0*L/Lstar)
        return phi_L

    return schec


class LuminosityAssigner():
    """
    Class for assigning luminosities to fake
    galaxies. Pre-tabulates a series of cumulative
    luminosity functions and uses them to assign
    luminosities. Hard coded for the range 
    z=1.0 to z=4.0!!

    Parameters
    ----------
    Lstar, alpha : floats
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
    Lmax : floats
        the maximum luminosity.
    lf_h : float
       the H/100 of the cosmology appropriate for the
       luminosity function (only passed to store here, not
       used in class)
    """

    def __init__(self, Lstars, alphas, phi_stars, zs, flim, cosmo, Lmax, lf_h=1.0, 
                 det_frac_v_z = None, rseed=None):

        if len(Lstars) != len(alphas) or len(zs) != len(alphas):
            raise ValueError("Lstar, alpha or zs are not all of the same length")

        self.lf_h = lf_h 
        self.zs = []
        self.iclfs = []
        self.flim = flim
        self.cosmo = cosmo 
        self.Lmax = Lmax
        self.nzs = len(self.zs)
        self.zbins = linspace(0.001, 4.0, 1000)
        self.zbin_cens = 0.5*(self.zbins[:-1] + self.zbins[1:])
        self.fourpi = 4.0*pi

        # Seed the random number generator
        rand.seed(seed=rseed) 

        # Note: Robin Ciardullo thinks a better form of evolution would be one 
        # following the star formation rate density of the Universe
        if len(zs) > 1:
            self.alphas_func = interp1d(zs, alphas, fill_value="extrapolate") 
            self.Lstars_func = interp1d(zs, Lstars, fill_value="extrapolate")
            self.phi_star_func = interp1d(zs, phi_stars, fill_value="extrapolate")
        else:
            self.alphas_func = lambda x : alphas[0]        
            self.Lstars_func = lambda x : Lstars[0]        
            self.phi_star_func = lambda x : phi_stars[0]


        # precompute densities for a range of redshifts, use for 
        # setting the correct number density when assigning luminosities
        ns = [self.return_n_at_z(x) for x in self.zbins]
        self.n_function = interp1d(self.zbins, ns, bounds_error=False, fill_value=0.0)

        # precompute cumulative luminosity functions (clf)
        # save inverse clf (iclf): a function to map a number between 0 and 1 
        # to a luminosity
        for z in self.zbin_cens:
            lf = self.return_lf_at_z(z)
            Lmin = self.return_lmin_at_z(z)
            lbins = linspace(Lmin, Lmin*500.0, 1000)

            ls = lf(lbins)
            clf = cumsum(ls)
            clf = array(clf)/max(clf)

            #import matplotlib.pyplot as plt
            #plt.loglog(lbins, clf, 'k-')
            #plt.show()
            self.iclfs.append(interp1d(clf, lbins, fill_value="extrapolate"))

        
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

    def return_lf_at_z(self, zin, normed=False):
        """
        Return a LF at the given redshift. The normed
        option sets the value at Lmin to 1.

        Parameters
        ----------
        zin : float
            the redshift you want a luminosity function 
            for

        """
        thisLstar = self.Lstars_func(zin)
        thisAlpha = self.alphas_func(zin)

        if normed: 
            sf = schechter_factory(thisLstar, thisAlpha, 1.0)
            return schechter_factory(thisLstar, thisAlpha, 1.0/sf(self.Lmin))
        else:
            this_phi = self.phi_star_func(zin)
            return schechter_factory(thisLstar, thisAlpha, this_phi)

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

        #for z in linspace(0.0, 2.0, 100):
        #    print(z, self.n_function(z))

        #import sys
        #sys.exit(1)


        # Apply selection function if passed
        if det_frac_v_z:
            table = Table.read(det_frac_v_z)
            detfrac_z_func = interp1d(table["redshift"], table["detfrac"], 
                                      fill_value=0, bounds_error=False)
            n_per_mpc *= detfrac_z_func(zs)
 
        return n_per_mpc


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
        lbins = linspace(Lmin, self.Lmax, 120) 
        lfmod_unnorm = self.return_lf_at_z(zin, normed=False)
        n_per_mpc = trapz(lfmod_unnorm(lbins), x=lbins/self.Lstars_func(zin))
        

        return n_per_mpc

    def return_lmin_at_z(self, z):
        """ Convert flux limit to minimum L """

        d = self.cosmo.luminosity_distance(z).to('cm').value 
        Lmin = self.flim*self.fourpi*d*d

        return Lmin

    def return_n_x_arrays(self, zmin, zmax, bins=1000):
        """ Return an array of number density versus x """
  
        zrange = linspace(zmin, zmax, bins)
        xrange_ = self.cosmo.comoving_distance(zrange).value  

        ns = [self.return_n_at_z(x) for x in zrange]

        print(ns[0])
        return xrange_, ns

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

        # now assign galaxies in each z slice a luminosity
        print(len(range(1, len(self.zbins))), len(self.iclfs))

        for index in range(1, len(self.zbins) - 1):
            mask = (indices == index)

            # grab luminosities from inverse CLFs
            L[mask] = self.iclfs[index-1](randn[mask])


        return L
      

    def random_l_rejection_sampling(self, z):
        """
        Generate a luminosity sampled from given LFs.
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
  
        lf = self.return_lf_at_z(z, normed=True) 

        # keep randomly choosing Ls until one is selected 
        accept = False
        while not accept:
            L = rand.uniform(low=self.Lmin, high=self.Lmax)
            p = rand.uniform(low=0.0, high=1.0)
            
            if p < lf(L):
                accept = True

        return L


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

        Returns
        -------
        selarray : bool array
            a mask that can be used to select
            objects in your catalogue in such a way to
            produce the correct ndensity
 
        """

        # target number densities
        ntargets = self.n_with_completeness(zs, det_frac_v_z=det_frac_v_z)

        if norm_dens:
            nsim = max(ntargets)

        ratios = ntargets/nsim # fraction to keep

        if any(ratios > 1.01):

            print(self.n_with_completeness(0.05))
            print(self.n_function(0.05))
            print(self.return_n_at_z(0.05))

            print("Maximum required density: {:f}".format(max(ntargets)))
            print("Maximum density in sim: {:f}".format(max(nsim)))
            print(max(ratios))
            raise Exception("Density of objects in input simulation not high enough!") 

        # randomly remove objects to hit target density
        return rand.uniform(low=0.0, high=1.0, size=len(zs)) < ratios


