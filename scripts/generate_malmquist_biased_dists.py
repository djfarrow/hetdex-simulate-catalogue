"""

Generate Malmquist biased distributions of
the difference between the observed values 
of emission lines in OII spectra. 

Things this could depend on:

(1) Redshift 
(2) Observed OII flux
(3) Line ratio
(4) Error on OII flux
(5) Flux limit 
(6) Error on other emission line flux (convolve after?)

AUTHOR: Daniel Farrow (MPE)

"""
from __future__ import print_function
import sys
import signal
from multiprocessing import Pool
import matplotlib
import matplotlib.colors as colors
import matplotlib.cm as cm
import matplotlib.pyplot as plt
matplotlib.rcParams['ps.useafm'] = True
matplotlib.rcParams['pdf.use14corefonts'] = True
matplotlib.rcParams['font.family'] = 'serif'
from six import iteritems, viewitems
from numpy import array, ones, linspace, random, histogram, digitize, sum, pi, sqrt, mean 
from scipy.stats import norm
from scipy.optimize import curve_fit
from simcat.universe import (get_luminosity_assigner_oii, get_cosmology, 
                             rel_line_strengths)

from simcat.malmquist_offsets import MalmquistOffsetCube

# Get LF and cosmo. Do it here as can't be serialized 
# in the multiprocessing approach
lassigner = get_luminosity_assigner_oii()
cosmology = get_cosmology()


class MeasureOffsetArgs(object):
      """
      Class to store arguments to pass to _measure_offsets_worker. See
      measure_offsets for documentation of the input parameters

      """
      def __init__(self, redshift, sigma_oii, flux_limit, line_ratio, sigma_other_el,
                   bins, bins_oii_flux):

          self.redshift = redshift
          self.sigma_oii = sigma_oii
          self.flux_limit = flux_limit
          self.line_ratio = line_ratio
          self.sigma_other_el = sigma_other_el
          self.bins = bins
          self.bins_oii_flux = bins_oii_flux

def _measure_offsets_worker(args):
    """ Worker for parallelising measure_offsets """
    lassigner = get_luminosity_assigner_oii()
    cosmology = get_cosmology()
 
    return measure_offsets(args.redshift, args.sigma_oii, args.flux_limit, args.line_ratio, 
                           args.sigma_other_el, lassigner, cosmology, args.bins, 
                           args.bins_oii_flux)

def measure_offsets(redshift, sigma_oii, flux_limit, line_ratio, sigma_other_el, 
                    lassigner, cosmology, bins, bins_oii_flux):

    """
    Parameters
    ----------
    redshift : float
        the redshift to generate this at. This 
        sets the luminosity distance and the 
        luminosity function.
    sigma_oii : float
        the error on the OII flux
    flux_limit : float
        the flux limit (duh)
    line_ratio : float
        the ratio of the OII flux
        and the flux of the other
        line
     sigma_other_el : float
        the error on the other
        emission line
     lassigner : simcat.luminosity_assigner:LuminosityAssigner
        the class that generates OII luminosities from
        a luminosity function
     cosmology : 
        an astropy cosmology object

    Returns
    -------
    offsets : array
       the shift in Observed - Predicted
       caused by Malmquist bias, in bins of
       OII flux
    nempty : int
       the number of bins where an offset
       could not be measured due to insufficient
       data
    """
    
    nempty = 0

    #return redshift*ones(len(bins_oii_flux) - 1), 0

    gauss_sum = sqrt(line_ratio*line_ratio*sigma_oii*sigma_oii + sigma_other_el*sigma_other_el)

    oii_fluxes, diff = generate_measured_differences(redshift, sigma_oii, flux_limit, 
                                                     line_ratio, sigma_other_el, lassigner, cosmology)

    # Generate histogram
    offsets = []
    indices = digitize(oii_fluxes, bins_oii_flux)
    for index in range(1, len(bins_oii_flux)):
        diffs_here = diff[indices == index]  
        if len(diffs_here) == 0:
            nempty += 1
            offsets.append(-99)
            continue            
        hist_here = histogram(diffs_here, bins=bins)[0]
 
        # Normalize
        bsize = bins[1] - bins[0]
        hist_here = array(hist_here, dtype=float)/sum(bsize*hist_here)

        # Fit with Gaussian. Use mean offset as first guess
        mean_ = mean(diffs_here)

        def gaussian(x, loc):
            """ Wrapper for scipy Gaussian """
            return norm.pdf(x, loc=loc, scale=gauss_sum)

        bcens = 0.5*(bins[1:] + bins[:-1])
        popt, pcov = curve_fit(gaussian, bcens, hist_here, p0=[mean_])
        offsets.append(popt[0])
        fit_quality = hist_here/gaussian(bcens, popt[0]) # Do something with this!
 
    return offsets, nempty 


 
def generate_measured_differences(redshift, sigma_oii, flux_limit, line_ratio, 
                                  sigma_other_el, lassigner, cosmology, nsources=int(1e8)):
    """
    Generate a realistic catalogue of observed OII fluxes, and the 
    difference between the OII flux predicted flux of another
    emission line and the measured flux of another emission line. The
    relationship between the OII flux and the other emission line
    flux is oii_flux*line_ratio

    Parameters
    ----------
    redshift : float
        the redshift to generate this at. This 
        sets the luminosity distance and the 
        luminosity function.
    sigma_oii : float
        the error on the OII flux
    flux_limit : float
        the flux limit (duh)
    line_ratio : float
        the ratio of the OII flux
        and the flux of the other
        line
     sigma_other_el : float
        the error on the other
        emission line
     lassigner : simcat.luminosity_assigner:LuminosityAssigner
        the class that generates OII luminosities from
        a luminosity function
     cosmology : 
        an astropy cosmology object
     nsources : int
        the number of sources to
        generate

    Returns
    -------
    oii_flux, diff : array
        arrays of the OII flux and
        the difference between the observed
        and predicted flux of the other
        emission line (Obs - Pred)
    """
    # Generate the true fluxes of OII and the other line
    ldist = cosmology.luminosity_distance(redshift).to("cm")
    ls = lassigner.random_ls(redshift*ones(nsources))
    fluxes = (ls/(4.0*pi*ldist*ldist)).value
    fluxes_other = fluxes*line_ratio

    # Carry out a mock observation
    fluxes_noisey = fluxes + random.normal(scale=sigma_oii, size=nsources)
    fluxes_other_noisey = fluxes_other + random.normal(scale=sigma_other_el, size=nsources)
    det = fluxes_noisey > flux_limit

    # Carry out mock detection
    fluxes_obs = fluxes_noisey[det]
    fluxes_other_el_obs = fluxes_other_noisey[det] 
    diff = fluxes_other_el_obs - line_ratio*fluxes_obs

    return fluxes_obs, diff


def generate_offset_cube(zmin, zmax, nz, sigma_min, sigma_max, nsigma, nflux_bins, snr_cut = 5.0, 
                         plot=False, nproc = 1, timeout=80000.0):
    """

    Parameters
    ----------
    zmin, zmax : float
       redshift range
    nz : int
       number of redshift bins
    sigma_min, sigma_max : float
       sigma range
    nsigma : int
       number of sigma bins
    nflux_bins : int
       number of bins in observed OII flux
    snr_cut : float
       the signal to noise value that defines
       a flux cut
    plot : boolean
       plot the distributions (interactively)?
    nproc : int
       number of processors to use

    Parameters
    ----------
    malmquist_dict : dictionary
        data cubes of the mean offset of the
        distribution of observed fluxes of the other
        emission line caused by Malmquist bias of the 
        OII emitter. The cubes are stored in a dictionary
        with keys set to the name of the other line
 
    """
    # Cube axes
    redshifts = linspace(zmin, zmax, nz)
    sigmas = linspace(sigma_min, sigma_max, nsigma)

    # Bins to store the distributions in
    bins = linspace(-4.0e-17, 4.0e-17,  50)
    bcens = 0.5*(bins[1:] + bins[:-1])
    bsize = bins[1] - bins[0]

    # OII flux bins
    bins_oii_flux = linspace(snr_cut*sigma_min, (snr_cut + 2.0)*sigma_max, nflux_bins + 1) 
    bcens_oii_flux = 0.5*(bins_oii_flux[1:] + bins_oii_flux[:-1])

    if plot:
        cNorm = colors.Normalize(vmin=min(bins_oii_flux)*1e17, vmax=max(bins_oii_flux)*1e17)
        scalarMap = cm.ScalarMappable(norm=cNorm, cmap=cm.jet)

    if nproc > 1:
        # Work in parallel
        print("Running in parallel!")
        signal_handler = signal.signal(signal.SIGINT, signal.SIG_IGN) # ignore Ctrl-C
        pool = Pool(nproc)
        # pool created - take note of Ctrl-C again
        signal.signal(signal.SIGINT, signal_handler)
  
    # Generate the cube!
    malmquist_dict = {}
    print("Working", end="")
    for iline, (line_name, line_ratio) in enumerate(iteritems(rel_line_strengths)): 

        # First compute the offsets
        malmquist_offsets = -99.0*ones((nz, nsigma, nsigma, nflux_bins))
        nempty_total = 0
        big_offset_list = [] # A big list of all the offsets 
        args = [] # store args for parallel processing
        for iredshift, redshift in enumerate(redshifts):    
            for isigma_oii, sigma_oii in enumerate(sigmas): 
                for isigma_other_el, sigma_other_el in enumerate(sigmas):
 
                    flux_limit = snr_cut*sigma_oii

                    if nproc < 2:
                        # Work in serial
                        offsets, nempty = measure_offsets(redshift, sigma_oii, flux_limit, line_ratio, sigma_other_el, 
                                                          lassigner, cosmology, bins, bins_oii_flux)
                        nempty_total += nempty
                        big_offset_list.append(offsets)
                        print(".", end="")
                        sys.stdout.flush()
                    else:
                       args.append(MeasureOffsetArgs(redshift, sigma_oii, flux_limit, line_ratio, sigma_other_el,
                                                      bins, bins_oii_flux))


        # Run in parallel
        if nproc > 1:
            try:
                result_obj = pool.map_async(_measure_offsets_worker, args)
                results = result_obj.get(timeout)
            except KeyboardInterrupt:
                print("Received keyboard interrupt. Aborting")
                pool.terminate()
                sys.exit(1)

            for offsets, nempty in results:
                nempty_total += nempty
                big_offset_list.append(offsets)


        if nempty_total > 0:
            print("""Warning! When computing offsets for {:s} {:d} offsets could not 
                     be calculated due to lack of sources""".format(line_name, nempty_total))


        # Now save and optionally plot the offsets
        off_index = 0
        for iredshift, redshift in enumerate(redshifts):    
            for isigma_oii, sigma_oii in enumerate(sigmas): 
                for isigma_other_el, sigma_other_el in enumerate(sigmas):

                    offsets = big_offset_list[off_index]
                    off_index += 1
 
                    for index, off in enumerate(offsets):
                        malmquist_offsets[iredshift, isigma_oii, isigma_other_el, index] = off                       
                        if plot:

                            color = scalarMap.to_rgba(bcens_oii_flux[index]*1e17)

                            plt.figure(1)
                            plt.title("OII flux {:e} flux limit {:e}".format(bcens_oii_flux[index], flux_limit)) 
                            plt.plot(bcens, hist_here, 'k', linestyle="-", linewidth=2.0, label="Sim")
                            plt.plot(bcens, gaussian(bcens, off), 'r', linestyle="--", linewidth=2.0, label="Offset Gauss")
                            plt.plot(bcens, gaussian(bcens, 0.0), 'b', linestyle=":", linewidth=2.0, label="Gauss, loc=0.0")
                            plt.xlabel("Observed - Predicted Flux", fontsize=14.0)
                            plt.legend()
                            plt.xlim(-3e-17, 3e-17)

                            plt.figure(2)
                            plt.plot(bcens/gauss_sum, fit_quality, linestyle="-", color=color, lw=2.0)
                            plt.plot(bcens/gauss_sum, hist_here/gaussian(bcens, 0.0), linestyle="--", color=color, lw=2.0)
                            plt.xlabel("Observed - Predicted Flux (in units of $\sigma_{\mathrm{Tot}})$", fontsize=14.0)
                            plt.ylabel("Mock/Model", fontsize=14.0)
                            plt.xlim(-5, 5)

                    if plot:
                        scalarMap._A = []
                        fig = plt.gcf()
                        cb = fig.colorbar(scalarMap, ax=plt.gca())
                        cb.set_label(label="Flux of OII line $10^{-17}$ erg/s/cm$^-2$", size=14.0)
                        plt.show()

        malmquist_dict[line_name] = malmquist_offsets
    print("\nCubes generated!")

    if nproc > 1:
        pool.close()

    return malmquist_dict, redshifts, sigmas, sigmas, bcens_oii_flux


if __name__ == "__main__":

    malmquist_dict, redshifts, sigmas_oii, sigmas_other, oii_flux_bins = generate_offset_cube(0.05, 0.5, 10, 7.0e-18, 1.78e-17, 10, 10, 
                                                                                              nproc = 12, plot=False)
    malmquist = MalmquistOffsetCube(malmquist_dict, redshifts, sigmas_oii, sigmas_other, oii_flux_bins)
    malmquist.save_cube("malmquist_offsets_multi_1e8sources.fits")

    #malmquist.save_cube("redshift_test_cube.fits")
    #malmquist = MalmquistOffsetCube.from_file("big_cube.fits")     
    #malmquist.save_cube("big_cube3.fits")

 









