from __future__ import (absolute_import, print_function)
from scipy.integrate import quad
from scipy.interpolate import interp1d
from numpy import (seterr, linspace, power, exp, log10, trapz, array, digitize, 
                   cumsum, pi, array, insert, arange)
import numpy.random as rand
from astropy.table import Table
from scipy.special import gammainc, gammaincc, gamma

def gamma_integral_limits(s, min_, max_):
    """
    Integrate a gamm function between  
    max_ and min_

    Parameters
    ----------
    s : array
        int_a_b t^{s - 1} e^{-t}    

    max_, min_ : array
        the limits of the integration

    """

    try:
        iter(s < -1.0)
    except TypeError:
        if (max_ <= 0.0) | (min_ <= 0.0):
            raise Exception("Limits must both be positive and greater than 0!")
        if s < -1.0:
            raise Exception("Input s must be > -1.0")
    else:
        if any(array(max_) <= 0.0) | any(array(min_) <= 0.0):
            raise Exception("Limits must both be positive and greater than 0!")
        if any(s < -1.0):
            raise Exception("Input s must be > -1.0")


    try:
        len(s)
    except TypeError: 
        s = [s]
        max_ = [max_]
        min_ = [min_]
 
    s = array(s)
    max_ = array(max_)
    min_ = array(min_)


   # if len(s) > 1:
   #    print(s + 1, max_, min_)
   #    print(gamma(s+1))
   #    print(gammainc([0.2, 0.2], [0.9, 0.98]))
   #    print(max_)
   #    print(gammainc((s + 1)[1:10], max_[1:10]))

    # Use integration by parts to prove this
    gplus1 = array(gamma(s+1))*(gammainc(s + 1, max_) - gammainc(s + 1, min_)) 
    gplus1 += power(max_, s)*exp(-1.0*array(max_))
    gplus1 -= power(min_, s)*exp(-1.0*array(min_))

    return gplus1/s


def schechter_factory(Lstar, alpha, phi_star):
    """ Return a function that evaluates a Schecter function"""
    def schec(L):
        #print(phi_star, Lstar, alpha)
        phi_L = phi_star*power(L/Lstar, alpha)*exp(-1.0*L/Lstar)
        return phi_L

    return schec


class LuminosityAssigner():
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
    ew_assigner : simcat.equivalent_width:EquivalentWidthAssigner
        If passed, increase the predicted n-density values to 
        account for LAEs with EW<20
    NLBINS : int (optional)
       number of luminosity bins to integrate LF, between Lmin
       and Lmax (default 2000; tested to 1% accuracy)
    interpolate_log : bool (optional)
       interpolate the lumonisity in log10 (default: True)
    """

    def __init__(self, Lstars, alphas, phi_stars, zs, flim, cosmo, zmin, zmax, lmin_lf,
                 lf_h=1.0, det_frac_v_z = None, rseed=None, zbinsize=0.002, 
                 ew_assigner=None, NLBINS=2000, interpolate_log=True):

        if len(Lstars) != len(alphas) or len(zs) != len(alphas):
            raise ValueError("Lstar, alpha or zs are not all of the same length")

        self.lf_h = lf_h 
        self.zs = []
        self.iclfs = []
        self.flim = flim
        self.cosmo = cosmo 
        self.nzs = len(self.zs)
        self.zmin = zmin
        self.zmax = zmax
        self.zbins = arange(zmin, zmax, zbinsize)
        self.zbins = arange(zmin, zmax, zbinsize)
        self.zbin_cens = 0.5*(self.zbins[:-1] + self.zbins[1:])
        self.fourpi = 4.0*pi
        self.NLBINS = NLBINS
        self.ew_assigner = ew_assigner

        # Seed the random number generator
        rand.seed(seed=rseed) 

        # Note: Robin Ciardullo thinks a better form of evolution would be one 
        # following the star formation rate density of the Universe
        if len(zs) > 1:
            self.alphas_func = interp1d(zs, alphas, fill_value="extrapolate") 
            if interpolate_log:
                self.interpo_func = interp1d(zs, log10(Lstars), fill_value="extrapolate")
                self.Lstars_func = lambda x : power(10, self.interpo_func(x))
                self.interpo_func_phi = interp1d(zs, log10(phi_stars), fill_value="extrapolate")
                # Divide by this integral as expecting phi_star values integrated up to a minimum L
                self.phi_star_func = lambda x : power(10, self.interpo_func_phi(x))/gamma_integral_limits(self.alphas_func(x) + 1.0,
                                                                                                          (lmin_lf)/self.Lstars_func(x),
                                                                                                          (10**80.0)/self.Lstars_func(x))
            else:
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
        #import matplotlib.pyplot as plt
        for z in self.zbin_cens:
            lf = self.return_lf_at_z(z)
            Lmin = self.return_lmin_at_z(z)
            Lmax = self.return_lmax_at_z(z)

            # Bin in log space
            # if do log space try taking log of L before passing to interp func
            lbins = power(10, linspace(log10(Lmin), log10(Lmax), self.NLBINS))
            ls = lf(lbins)

            # Do the Trapezium rule for every element
            array1 = insert(ls, 0, 0.0) # y_a = [0, y1, y2, y3]; ls = [y1, y2, y3]
            hs = insert(lbins[1:] - lbins[:-1], 0, 0.0) # h = [0, h1, h2, h3]
            trapzs = (hs/2.0)*(array1[:-1] + ls) # trap1 = (0 + y1)*0, trap2 = (y2 + y1)*h1/2
            clf = cumsum(trapzs)
            clf = array(clf)/max(clf)

            # linear only works with lots of bins
            # lbins_lin = linspace(Lmin, Lmax, self.NLBINS)
            # clf_lin = cumsum(lf(lbins_lin))
            # clf_lin = array(clf_lin)/max(clf_lin)

            #plt.loglog(lbins, clf, marker="*") 
            #plt.loglog(lbins_lin, clf_lin, marker=".")
            #plt.show()

            self.iclfs.append(interp1d(clf, lbins, fill_value="extrapolate"))
            #self.iclfs.append(interp1d(clf, lbins))

        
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
        Lmin = self.return_lmin_at_z(zin)

        if zin < self.zmin or zin > self.zmax:
            raise Exception("Redshift {:f} out of valid range for LF {:f}<z<{:f}".format(zin, self.zmin, self.zmax))

        if normed: 
            sf = schechter_factory(thisLstar, thisAlpha, 1.0)
            return schechter_factory(thisLstar, thisAlpha, 1.0/sf(Lmin))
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
        Lmax = self.return_lmax_at_z(zin)
        lbins = power(10, linspace(log10(Lmin), log10(Lmax), self.NLBINS))
        lfmod_unnorm = self.return_lf_at_z(zin, normed=False)
        n_per_mpc = trapz(lfmod_unnorm(lbins), x=lbins/self.Lstars_func(zin))        

        if self.ew_assigner:
            n_per_mpc *= self.ew_assigner.classification_correction(zin)

        return n_per_mpc

    def return_lmin_at_z(self, z):
        """ Convert flux limit to minimum L """

        d = self.cosmo.luminosity_distance(z).to('cm').value 
        Lmin = self.flim*self.fourpi*d*d

        return Lmin

    def return_lmax_at_z(self, z):
        """ Assume Lmax of 3000*Lmin - tested n-density to 1%"""

        lmin = self.return_lmin_at_z(z)

        return lmin*3000
 

    def return_n_x_arrays(self, zmin, zmax, bins=1000):
        """ Return an array of number density versus x """
  
        zrange = linspace(zmin, zmax, bins)
        xrange_ = self.cosmo.comoving_distance(zrange).value  
        ns = [self.return_n_at_z(x) for x in zrange]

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
        # print(len(range(1, len(self.zbins))), len(self.iclfs))

        for index in range(1, len(self.zbins) - 1):
            mask = (indices == index)

            # grab luminosities from inverse CLFs
            L[mask] = self.iclfs[index-1](randn[mask])


        return L
      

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

        #table_ratios = Table([zs, ratios])
        #table_ratios.write("test_ratios.fits")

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


