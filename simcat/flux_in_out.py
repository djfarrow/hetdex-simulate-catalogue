"""

Module to deal with flux in versus flux out
errors

AUTHOR: Daniel Farrow (MPE; 2021)


"""

import matplotlib.pyplot as plt

from logging import getLogger
from numpy import (linspace, logspace, histogram, histogramdd, isnan, 
                   cumsum, sum, meshgrid, ones_like, array, append, copy)
from numpy.random import uniform, choice
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from astropy.table import Table
from astropy.io import fits

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 
from sklearn.neighbors import KNeighborsRegressor

class FluxInFluxOut(object):
    """
    
    Class to deal with flux input versus 
    flux measured corrections
    
    Parameters
    ----------
    sbcens, fbcens, fdiff_cens : 1D array
        the sigma, input flux and flux
        difference bins corresponding
        to the 0th, 1st and 2nd axes of
        the histogram
        
    hist : 3D array
        histogram of number of sources in
        the sigma, input/output flux and flux
        difference bins. Do no divide by the
        bin sizes to give densities, pass the 
        raw number. This is because we compute 
        the sum of the 3rd axis to evaluate the 
        integral, without multiplying by bin
        sizes. 
        
    """
    def __init__(self, sbcens, fbcens, fdiff_cens, fdiff_bsize, 
                 hist, input_mode="flux_in"):

        log = getLogger("FluxInFluxOut")
        
        # Save these values for diagnostic plots
        self.hist = hist
        self.fbcens = fbcens
        self.sbcens = sbcens
        self.fdiff_cens = fdiff_cens
        self.fdiff_bsize = fdiff_bsize
        self.input_mode = input_mode       
 
        # These will be the values corresponding to cells 
        # in the 3D histogram
        s3d, f3d, fd3d = meshgrid(sbcens, fbcens, fdiff_cens, 
                                  indexing='ij')
        
        # This mask keeps track of points with
        # data we want to pass to the interpolation
        # routine
        self.mask = ones_like(self.hist, dtype=int)

        log.info("Producing cumulative histogram")

        # Convert to a cumalative histogram to more easily 
        # generate fake output fluxes
        self.cuma_hist = cumsum(self.hist, axis=2)
        
        for i in range(self.cuma_hist.shape[0]):
           for j in range(self.cuma_hist.shape[1]):
        
                if self.cuma_hist[i, j, -1] > 0:
                    self.cuma_hist[i, j, :] /= self.cuma_hist[i, j, -1]
 
       
                # Remove duplicate points to not break interpolation routine
                for k in range(1, self.cuma_hist.shape[2]):
                    if abs(self.cuma_hist[i, j, k] - self.cuma_hist[i, j, k - 1]) < 1e-9:
                        self.mask[i, j, k] = 0

 
        
        # These are all the arrays we feed into the interpolator
        bool_mask = (self.mask == 1)
        s3d = s3d.ravel()
        f3d = f3d.ravel()
        fd3d = fd3d.ravel()
        rcuma_hist = self.cuma_hist.ravel()
        rbool_mask = bool_mask.ravel() 
        
        log.debug(self.mask)
        log.debug(bool_mask)
        log.debug(rcuma_hist)
 
        # Finally create an interpolator to generate output fluxes with
        log.info("Generating interpolators (this make take a while)....")
        print("Generating interpolators (this make take a while)....") 
 
        points = array([s3d[rbool_mask], f3d[rbool_mask], rcuma_hist[rbool_mask]]).T
        points_pdf = array([s3d, f3d, fd3d]).T

        #print(min(s3d), max(s3d), min(f3d), max(f3d), min(fd3d), max(fd3d))

        # Interpolator for the 3D PDF of the output flux differences
        #self.interp_pdf = LinearNDInterpolator(points_pdf, self.hist.ravel(), rescale=True) 

        self.reg = Pipeline([('scaler', StandardScaler()), 
                             ('knn', KNeighborsRegressor())])


        #if any(isnan(points.ravel())):
        #    print("NaNs found!")
        #    print(sum(points.ravel()))


        self.reg.fit(points, fd3d[rbool_mask])
        print("Model trained!")

        self.interp = lambda X : self.reg.predict(X)
       
        # Interpolator to give flux difference given number 0->1 
        #self.interp = LinearNDInterpolator(points, fd3d[rbool_mask], 
        #                                   rescale=True) 

      
    @classmethod
    def load(cls, filename):
        """
        Load the object from a 
        file

        Parameters
        ----------
        filename : str 
            the file to
            load
        """

        hdulist = fits.open(filename)
        hist = hdulist[0].data
        input_mode = hdulist[0].header["INPUTMO"]
        sbcens = hdulist[1].data
        fbcens = hdulist[2].data 
        fdiff_cens = hdulist[3].data

        # XXX HACK 
        fdiff_bsize = fdiff_cens[1:] - fdiff_cens[:-1] 

        return cls(sbcens, fbcens, fdiff_cens,
                   fdiff_bsize, hist)

    def save(self, filename): 
        """
        Save the object to
        a file

        Parameters
        ----------
        filename : str
            file name to output to

        """
        pdhu = fits.PrimaryHDU(self.hist)
        pdhu.header["INPUTMO"] = self.input_mode
        shdu = fits.ImageHDU(self.sbcens)
        fbhdu = fits.ImageHDU(self.fbcens)
        fdhdu = fits.ImageHDU(self.fdiff_cens)

        hdufile = fits.HDUList([pdhu, shdu, fbhdu, 
                                fdhdu]) 
        hdufile.writeto(filename)
 
    def random_fs(self, sigmas, fins):
        """
        
        Generate mock true/measured fluxes 
        suitable for the given input 
        noise and measured/true flux vales
       

        Parameters
        ----------
        sigma : array
            noise in erg/s/cm2
        flux : array 
            flux in erg/s/cm2

        Returns
        -------
        flux : array
            aperture corrected 
            fluxes consistent with the
            true input flux and noise
            in erg/s/cm2 

        """
        
        # If out of range, adjust to be just in range
        isigmas = copy(sigmas)
        ifins = copy(fins)
        fins = fins*1e17

        isigmas[sigmas < self.sbcens[0]] = self.sbcens[0]
        ifins[fins < self.fbcens[0]] = self.fbcens[0]
        isigmas[sigmas > self.sbcens[-1]] = self.sbcens[-1]
        ifins[fins > self.fbcens[-1]] = self.fbcens[-1]     
        
        rand = uniform(size=len(sigmas))
        flux_diff = self.interp(array([isigmas, ifins, rand]).T)

        flux = flux_diff*sigmas + fins*1e-17

        return flux
        
        
    @classmethod
    def from_simulation_file(cls, fn, sncut=4.8, apcor_min=0.6, 
                             linewidth_max=7, ns=100, nfin=100,
                             nfdiff=400, input_mode="flux_in"):
        """
        
        Parameters
        ----------
        fn : str or astropy.table:Table
            simulation filename
        input_mode : str
            what you want the input to
            be when generating
            fluxes, flux_in (to generate mock
            output fluxes) or flux_out (to
            generate possible input fluxes)

        """
        
        log = getLogger("FluxInFluxOut")

        log.info("Generating FluxInFluxOut from a simulated source catalogue")
       
        if type(fn) != str:
            t = fn
        else:
            t = Table.read(fn)
        
        # Apply cuts to select detected "good" sources. Should match 
        # selection applied to real sources
        t = t[(t["sn"] > sncut) & (t["sigma_3_3.5"] < 998)]
        t = t[(t["norm_3_3.5"] > apcor_min) & (t["lw"] <= linewidth_max)]
        t = t[((t["sn"] > 7.0) & (t["chi"] < 2.5)) | (t["chi"] < 1.2)]
       
        # Consider setting bin limits as optional parameter
        sigma_bins = logspace(-16.9, -16.0, ns)
        flux_bins = linspace(0, 100, nfin)
        fdiff_bins = linspace(-50, 50, nfdiff)
        fdiff_bsize = fdiff_bins[1:] - fdiff_bins[:-1]
        
        sbcens = 0.5*(sigma_bins[:-1] + sigma_bins[1:])
        fbcens = 0.5*(flux_bins[:-1] + flux_bins[1:])
        fdiff_cens = 0.5*(fdiff_bins[:-1] + fdiff_bins[1:])
         
        # 3D histogram of number versus input flux, noise and output flux
        # Apply aperture correction to output flux, otherwise we'd have
        # to include apcor in the nD array 
        diff = 1e-17*(t["flux"]/t["norm_3_3.5"] - t["flux_in"])/t["sigma_3_3.5"] 

        if input_mode == "flux_in":

            hist = histogramdd((t["sigma_3_3.5"], t["flux_in"], 
                                diff), 
                                bins = [sigma_bins, flux_bins, fdiff_bins])[0] 
        elif input_mode == "flux_out":

            hist = histogramdd((t["sigma_3_3.5"], t["flux"], 
                                -1.0*diff), 
                                bins = [sigma_bins, flux_bins, fdiff_bins])[0] 
        else:
            raise Exception("Not a valid input mode: {:s}".format(input_mode)) 


        log.info("2D histograms made")
                          
        return cls(sbcens, fbcens, fdiff_cens, fdiff_bsize, hist, input_mode=input_mode)


if __name__ == "__main__":

    table = Table.read("karl_sim_comparison/karl_sims/combined_onfly_3.5_3.fits")
    table = choice(table, replace=False, size=100000)
    for sncut in [5.0]:  #, 5.5, 6.0, 6.5]:

        finout = FluxInFluxOut.from_simulation_file(table, sncut = sncut, 
                                                    input_mode="flux_out")
        finout.save("flux_out_to_in_{:2.1f}.fits".format(sncut))

        finout = FluxInFluxOut.from_simulation_file(table, sncut = sncut, 
                                                    input_mode="flux_in")
        finout.save("flux_in_to_out_{:2.1f}.fits".format(sncut))
 

