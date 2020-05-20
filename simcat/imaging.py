"""
Code to simulate an imaging survey

Daniel Farrow (MPE)

"""
from six import iteritems
from numpy import power, ones

class ImagingSurvey(object):
 
    # Wold et al 2018 SHELA field r-band 5 sigma (for 70% flux) is 24.6 (at least averaged of four fields)
    def __init__(self, five_sig_mags = {"g" : 25.1, "r" : 25.1, "z" : 25.1, "ew_band" : 24.6}):

        self.band_errors = {}
        
        for band, lim_mag in iteritems(five_sig_mags):
             
            # Convert to error in ergs/s/cm^-2/Hz^{-1}
            # Oke & Gunn 1983
            flux_err = 0.2*power(10, -0.4*(lim_mag + 48.6)) 
            self.band_errors[band] = flux_err


    def return_flux_error(self, band, ra, dec):
        """
        Return flux error for observations are ra, dec
        in band

        Parameters
        ----------
        band : str
           label for the band
        ra, dec : array
           the ra, dec of the objects

        Returns
        -------
        flux_error : str
            realistic flux error
        """

        return self.band_errors[band]*ones(len(ra))



