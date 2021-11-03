"""

Module to deal with flux in versus flux out
errors

AUTHOR: Daniel Farrow (MPE; 2021)


"""


from logging import getLogger
from numpy import (linspace, logspace, histogram, histogramdd, isnan, 
                   cumsum, sum, meshgrid, ones_like, array, append, copy)
from scipy.interpolate import LinearNDInterpolator
from astropy.table import Table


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
        the sigma, input flux and flux
        difference bins. Do no divide by the
        bin sizes to give densities, pass the 
        raw number. This is because we compute 
        the sum of the 3rd axis to evaluate the 
        integral, without multiplying by bin
        sizes. 
        
    """
    def __init__(self, sbcens, fbcens, fdiff_cens, fdiff_bsize, 
                 hist):

        log = getLogger("FluxInFluxOut")
        
        # Save these values for diagnostic plots
        self.hist = hist
        self.fbcens = fbcens
        self.sbcens = sbcens
        self.fdiff_cens = fdiff_cens
        self.fdiff_bsize = fdiff_bsize
        
        # These will be the values corresponding to cells 
        # in the 3D histogram
        s3d, f3d, fd3d = meshgrid(sbcens, fbcens, fdiff_cens, 
                                  indexing='ij')
        
        # This mask keeps track of points with
        # data we want to pass to the interpolation
        # routine
        self.mask = ones_like(self.hist, dtype=int)

        # Convert to a cumalative histogram to more easily 
        # generate fake output fluxes
        
        self.cuma_hist = cumsum(hist, axis=2)
        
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
        
        points = array([s3d[rbool_mask], f3d[rbool_mask], rcuma_hist[rbool_mask]]).T
        
        # Finally create an interpolator to generate output fluxes with
        log.info("Generating interpolator (this make take a while)....")
                
        self.interp = LinearNDInterpolator(points, fd3d[rbool_mask], rescale=True)
        
        
    def random_fouts(self, sigmas, fins, fmin=0.0002, max_tries=100):
        """
        
        Generate mocks measured fluxes 
        suitable for the given input 
        noise and input flux vales
       

        Returns
        -------
        flux_out : array
            aperture corrected "measured"
            fluxes consistent with the
            true input flux and noise
             

        """
        
        # If out of range, adjust to be just in range
        isigmas = copy(sigmas)
        ifins = copy(fins)
        isigmas[sigmas < self.sbcens[0]] = self.sbcens[0]
        ifins[fins < self.fbcens[0]] = self.fbcens[0]
        isigmas[sigmas > self.sbcens[-1]] = self.sbcens[-1]
        ifins[fins > self.fbcens[-1]] = self.fbcens[-1]     
        
        rand = uniform(size=len(sigmas))
        flux_diff = self.interp(array([isigmas, ifins, rand]).T)
        flux_out = 1e17*flux_diff*sigmas + fins
        
        # Redraw sources less than fmin
        iredo = 0
        nredo = sum(flux_out < fmin)
       
        # XXX hacked to be turned off 
        nredo = 0
        
        while nredo > 0:
            
            if iredo == max_tries:
                raise Exception("Still fluxes below fmin after max try limit hit")
            
            sel = flux_out < fmin
            rand = uniform(size=nredo)
            flux_diff = self.interp(array([isigmas[sel], ifins[sel], rand]).T)
            flux_out[sel] = 1e17*flux_diff*sigmas[sel] + fins[sel]
            
            nredo = sum(flux_out < fmin)
            print(nredo)
            iredo = iredo + 1
        
        return flux_out
        
        
    @classmethod
    def from_simulation_file(cls, fn, sncut = 4.8, apcor_min = 0.6, 
                             linewidth_max = 7, ns=10, nfin = 200,
                             nfdiff = 200):
        """
        
        Parameters
        ----------
        fn : str
            simulation filename
        
        """
        
        log = getLogger("FluxInFluxOut")

        log.info("Generating FluxInFluxOut from a simulated source catalogue")
        
        t = Table.read("/home/idies/workspace/hetdex_workspace/dfarrow/combined_onfly_3.5_3.fits")
        
        # Apply cuts to select detected "good" sources. Should match 
        # selection applied to real sources
        t = t[(t["sn"] > sncut) & (t["sigma_3_3.5"] < 998)]
        t = t[(t["norm__3_3.5"] > apcor_min) & (t["linewidth"] <= linewidth_max)]
        t = t[((t["sn"] > 7.0) & (t["chi2"] < 2.5)) | (t["chi2"] < 1.2)]
        
        # Consider setting bin limits as optional parameter
        sigma_bins = logspace(-16.9, -16.0, ns)
        flux_bins = linspace(0, 100, nfin)
        
        # Log near center
        #fdiff_bins_1 = logspace(-1, 2.0, int(nfdiff/2))
        #fdiff_bins = append(-1.0*fdiff_bins_1[::-1], fdiff_bins_1)
        
        fdiff_bins = linspace(-50, 50, nfdiff)
        fdiff_bsize = fdiff_bins[1:] - fdiff_bins[:-1]
        
        
        sbcens = 0.5*(sigma_bins[:-1] + sigma_bins[1:])
        fbcens = 0.5*(flux_bins[:-1] + flux_bins[1:])
        fdiff_cens = 0.5*(fdiff_bins[:-1] + fdiff_bins[1:])
        
        
        # 3D histogram of number versus input flux, noise and output flux
        # Apply aperture correction to output flux, otherwise we'd have
        # to include apcor in the nD array
        diff = 1e-17*(t["flux_out"]/t["norm__3_3.5"] - t["flux"])/t["sigma_3_3.5"]
        
        hist = histogramdd((t["sigma_3_3.5"], t["flux"], 
                            diff), 
                            bins = [sigma_bins, flux_bins, fdiff_bins])[0]        
        
        log.info("2D histograms made")
                          
        return cls(sbcens, fbcens, fdiff_cens, fdiff_bsize, hist)
    

