"""

Module to simulate LAE and OII
equivalent widths based off of Leung+ 2016
(and some of his code as well)


Daniel Farrow 2018 (MPE)

"""
from __future__ import absolute_import

from numpy import log, exp, sqrt, square
from numpy.random import uniform, seed
from scipy.interpolate import interp1d
from scipy.special import erfc

class EquivalentWidthAssigner(object):
    """
    Generate rest frame equivalent widths from
    an analytical perscription. Does
    linear interpolation with redshift
    with the different w0 values

    Parameters
    ----------
    w0s : float array
        the w0 of exponential
        form fits to the EW distribution
    zs : float array
        the redshifts corresponding to
        the w0 values passed
    seed : integer (optional)
        an integer seed for the RNG

    Attributes
    ----------
    w0_func : callable
        interpolation function over
        w0 and z

    """
    def __init__(self, zs, w0s, seed_=None):

        self.w0s = w0s
        self.zs = zs
        if len(self.zs) > 1:
            self.w0_func = interp1d(self.zs, self.w0s, fill_value="extrapolate")
        else:
            self.w0_func = lambda x : self.w0s[0]

        seed(seed=seed_)

    def classification_correction(self, zin, ew_cut=20.0):
        """
        Increase number density in mocks 
        to account for the fact the measured
        LFs we use assume that EWs<20A are OII
        emitters (see Leung+ 2016)

        Parameters
        ----------
        zin : float or array
            redshifts to return boost factor
            at
        ew_cut : float (optional)
            the EW cut used for the LF
   
        Returns
        -------
        boost : float or array
            the correction factor 
            to multiply n with i.e. the
            fraction of LAEs with EWs
            less than the cut         
        """

        ws = self.w0_func(zin)
        boost = 1.0/(exp(-1.0*ew_cut/ws))

        return boost

    def ew_function(self, z):
        """
        Return the functional
        fit to the EW distribution
        at redshift z

        Parameters
        ----------
        z : float
            redshift of EW function
      
        Returns
        -------
        ew_func : callable
            the EW function

        """

        w0 = self.w0_func(z)

        def ew_func(w):
            return exp(-1.0*w/w0)/w0

        return ew_func

    def ew_func_convolved(self, z):
        """
        Return a function describing
        the EW distribution convolved
        with flux error

        Parameters
        ----------
        z : float
            redshift of EW function
      
        Returns
        -------
        ew_func_conv : callable
            the EW function. Two arguments
            EW and EW_ERROR

        """

        w0 = self.w0_func(z)

        def ew_func_conv(w, werr):
            """
            The convolution of an error function
            and a Gaussian, see e.g.

            http://www.np.ph.bham.ac.uk/research_resources/programs/halflife/gauss_exp_conv.pdf

            (accessed 09/11/2018)

            or

            Eli Grushka 1972 

            https://pubs.acs.org/doi/abs/10.1021/ac60319a011

            """
            norm = 1.0/(2.0*w0)
            werr2 = square(werr)
            conv = norm*exp((werr2 - 2.0*w*w0)/(2.0*w0*w0))
            conv = conv*erfc((werr2/w0 - w)/(sqrt(2.0)*werr))

            return conv

        return ew_func_conv


    def gen_ews(self, zin):
        """
        Generate rest-frame EWs for input
        redshifts

        Parameters
        ----------
        zin : array
            the redshifts of the 
            emission lines

        Returns
        -------
        ews : array
            noise free equivalent
            widths in units of 1/w0
        """

        # Random values to map to EWs (I think 1 results in ew=inf)
        rans = uniform(0.0, 0.999999, size=len(zin))
 
        # w values for the redshifts
        ws = self.w0_func(zin)
        
        # inverse of CDF for each source
        ews = -1.0*ws*log(1.0 - rans)

        return ews









