"""

Generate Malmquist biased distributions of the 
observed - predicted strengths of other emission lines. Do this 
by convolving a truncated Gaussian (the OII observed emission line flux)
with a Gaussian (the flux error of the other emission line)

AUTHOR: Daniel Farrow (MPE)

"""
from __future__ import absolute_import, print_function

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.cm as cm
from numpy import linspace, dot, tile, transpose, zeros, trapz, array, sum, isfinite, interp
from scipy.stats import norm
from scipy.signal import fftconvolve
from scipy.interpolate import RegularGridInterpolator


class UnsavedPDFException(Exception):
    pass

def generate_observed_flux_distribution(bins, flux_line_true, sigma, flim, plot=False):
    """
    Given a flux limit and an true flux generate
    possible possible values of Measured - True Flux
    that do not drop below the flux limit 

    Parameters
    ----------

    bins : array
        bins of possible values of 
        the Measured - True Flux
    flux_line_true : float
        flux of the emission line
    sigma : float
        noise on measurement
    flim : float
        flux limit
    plot : bool (Optional)
         Plot the result?

    Returns 
    -------
    gauss_truncated : array
        normalised histogram of
        the Measured - True Flux
    """

    x_template_array = tile(bins, (len(bins), 1))

    gauss_truncated = norm.pdf(bins, scale=sigma)
    gauss_truncated[bins < (flim - flux_line_true)] = 0.0
 
    if plot:
        plt.plot(bins, gauss_truncated)
        plt.show()

    return gauss_truncated


def compute_pdfs_and_cdfs(diffs, fluxes_line_obs, sigmas_line_obs, sigmas_other_el, sigma_max = 6.0, ngauss_bins=1000,
                          snr_cut = 5.0):
    """

    """

    flims = sigmas_line_obs*snr_cut
    pdfs = []
    cdfs = []

    for diff, flux_line_obs, sigma, sigma_other_el, flim in zip(diffs, fluxes_line_obs, sigmas_line_obs, sigmas_other_el, flims):

        gaussian_bins = linspace(-1.0*sigma_max, 1.0*sigma_max, ngauss_bins) 
        bins_in_flux_units = gaussian_bins*sigma 
        pdf, cdf = compute_pdf_cdf(flux_line_obs, sigma, sigma_other_el, bins_in_flux_units, flim)
        pdfs.append(interp(diff, bins_in_flux_units, pdf))
        cdfs.append(interp(diff, bins_in_flux_units, cdf))

    pdfs = array(pdfs)/max(pdfs)

    return pdfs, array(cdfs)


def compute_pdf_cdf(flux_line, sigma, sigma_other_el, bins, flim):
    """
    Compute the CDF and PDF of a distribution of the difference
    between predicted and observed emission line fluxes; where
    the prediction comes from a ditribution that is truncated
    at the flux limit

    Parameters
    ----------
    flux_line : float
        the observed emission line 
        flux
    sigma : float
        the error on the predicted emission line
        flux
    sigma_other_el : float
        the error on the other emission line
    bins : array
        bins to compute the PDF/CDF in
    flim : float
        the flux limit to apply to the
        observed emission line
    """
 
    obs_flux_dist = generate_observed_flux_distribution(bins, flux_line, sigma, flim)
    other_el_gaussian = norm.pdf(bins, scale=sigma_other_el) 
    
    # Convolve the prediction for the observed OII/LAE fluxes with the 
    # distribution of measured - true other emission line flux
    convolved = fftconvolve(other_el_gaussian, obs_flux_dist, mode="same")
    convolved /= max(convolved)  # Should this be the integral?

 
    # Integrate the curves to compute the CDFs
    integrated = []
    for i in range(1, len(bins) + 1):
        integrated.append(trapz(convolved[:i], x=bins[:i]))

    integrated /= integrated[-1]

    return convolved, array(integrated)



class Malmquist(object):
    """
    Parameters
    ---------
    ferr_low, ferr_high : float
        range of the flux errors to
        consider
    nbins : int (optional)
        the number of bins. The more
        bins the more accurate the 
        calculation. You should check
        this converges! Lots of bins
        means lots of memory is needed. 
        Default: 100.
    snr_cut : float (optional)
        the SNR cut of sources selected
        default: 5
    sigma_max : float (optional)
        sets the flux range to compute
        CDFs in (+/-sigma_max*ferr_high)

    """
    def __init__(self, ferr_low, ferr_high, nbins=50, snr_cut=5.0, sigma_max=8.0, test_plot=False, save_pdf=False):

        self.sigma_bins = linspace(ferr_low, ferr_high, nbins)

        # Define a flux range to work with
        self.flux_max = ferr_high*2*snr_cut # Assume twice SNR cut always detected
        self.flux_min = ferr_low # Assume 1-sigma never detected
        self.flux_bins = linspace(self.flux_min, self.flux_max, nbins)
        self.nbins = len(self.sigma_bins)
        self.snr_cut = snr_cut
        self.sigma_max = sigma_max
        self.save_pdf = save_pdf

        print("Flux error range {:3.2e} {:3.2e}".format(ferr_low, ferr_high))
        print("OII/LAE Flux range {:3.2e}, {:3.2e}".format(self.flux_min, self.flux_max))

        self._precompute_convolutions(test_plot=test_plot)


    def _precompute_convolutions(self, ngauss_bins=2000, test_plot=False):
        """
        Compute integrals of the convolution
        of the truncated and not-truncated Gaussian
        
        Parameters
        ----------
        ngauss_bins : int
            has to be even?

        """
        if test_plot:
            convolved_for_plot = []
            oii_sigmas_for_plot = []
            integrated_for_plot = []
            sigma_bin_to_plot = 1
            fbin_to_plot = 1

        gaussian_bins = linspace(-1.0*self.sigma_max, 1.0*self.sigma_max, ngauss_bins) # go up to 6-sigma 
        self.bins_in_flux_units = gaussian_bins*self.sigma_bins[-1]

        print(self.bins_in_flux_units[0], self.bins_in_flux_units[-1])

        # Generate the array of other emission line (e.g. NeIII, OIII etc) errors
        # x coordinate for the Gaussians
        x_template_array = tile(self.bins_in_flux_units, (self.nbins, 1))

        # Generate the error Gaussians for the other emission line measurement
        sigma_templates = transpose(tile(self.sigma_bins, (ngauss_bins, 1)))

        # x_vals are how far from zero in units of sigma of that particular realisation
        x_vals = x_template_array/sigma_templates            
        other_el_gaussians = norm.pdf(x_vals)

        integrated = zeros((len(self.flux_bins), len(self.sigma_bins), len(self.sigma_bins), ngauss_bins))
        convolved = zeros((len(self.flux_bins), len(self.sigma_bins), len(self.sigma_bins), ngauss_bins))

        # Now convolve the sigma_templates with truncated Gaussians representing the LAE/OII line
        for fbin, flux_line_obs in enumerate(self.flux_bins):
            for sbin, sigma in enumerate(self.sigma_bins):
    
                flim = self.snr_cut*sigma

                # Generate distribution of measured - true fluxes given this flux
                obs_flux_dist = generate_observed_flux_distribution(self.bins_in_flux_units, 
                                                                     flux_line_obs, sigma, flim)
 
                # Convolve the prediction for the observed OII/LAE fluxes with the 
                # distribution of measured - true other emission line flux
                for i in range(0, self.nbins):
                    convolved[fbin, sbin, i, :] = fftconvolve(other_el_gaussians[i, :], obs_flux_dist, mode="same")

                # Integrate the curves to compute the CDFs
                for i in range(0, ngauss_bins):
                    integrated[fbin, sbin, :, i] = trapz(convolved[fbin, sbin, :, :i], x=self.bins_in_flux_units[:i], axis=1)

                # Normalize everything by area
                norms = integrated[fbin, sbin, :, -1]  # 1-D array
                norms = transpose(tile(norms, (ngauss_bins, 1)))
                integrated[fbin, sbin, :, :] /= norms
                convolved[fbin, sbin, :, :] /= norms

                # Crash tests
                finite_test = isfinite(array(integrated[fbin, sbin, :, :] + convolved[fbin, sbin, :, :]))
                nonzero_test = (array(integrated[fbin, sbin, :, :]) > 0) & (array(convolved[fbin, sbin, :, :]) > 0)
 
                if not all(finite_test.flatten()):
                    print(flux_line_obs, sigma, obs_flux_dist)
                    print(norms)
                    Exception("Computation failed! Infinite values in result!")

                if not any(nonzero_test.flatten()):
                    print(flux_line_obs, sigma, obs_flux_dist)
                    print(norms)
                    Exception("Computation failed! All values zero!")

                if test_plot and fbin == fbin_to_plot: 
                    convolved_for_plot.append(convolved[fbin, sbin, sigma_bin_to_plot, :])
                    #convolved_for_plot.append(other_el_gaussians[sigma_bin_to_plot, :])
                    #convolved_for_plot.append(gauss_truncated_array[sigma_bin_to_plot, :])
                    oii_sigmas_for_plot.append(sigma)
                    integrated_for_plot.append(integrated[fbin, sbin, sigma_bin_to_plot, :])
    
        # Now generate a 3D interpolator
        self.interpolator = RegularGridInterpolator((self.flux_bins, self.sigma_bins, self.sigma_bins, self.bins_in_flux_units), integrated, 
                                                    method="linear")

        if self.save_pdf:
            self.interpolator_pdf = RegularGridInterpolator((self.flux_bins, self.sigma_bins, self.sigma_bins, self.bins_in_flux_units), convolved,
                                                                  method="linear")


            self.integrated = integrated

        if test_plot:

            sigma_bins_rescale = self.sigma_bins*1e17
            cNorm = colors.Normalize(vmin=min(sigma_bins_rescale), vmax=max(sigma_bins_rescale))
            scalarMap = cm.ScalarMappable(norm=cNorm, cmap=cm.rainbow)
            colorVals = scalarMap.to_rgba(sigma_bins_rescale)

            bins_scaled = self.bins_in_flux_units*1e17

            for conv_gauss, sigma, col in zip(convolved_for_plot, oii_sigmas_for_plot, colorVals):

                plt.title("$\sigma_{\mathrm{other\,EL}}$ " 
                          + "{:4.3e} ".format(self.sigma_bins[sigma_bin_to_plot])
                          + "$f_{\mathrm{OII}}$ " 
                          + " {:4.3e}".format(self.flux_bins[fbin_to_plot]))

                plt.plot(bins_scaled, conv_gauss/1e16, color=col)
                plt.xlabel("Flux $10^{-17}$ erg/s/cm$^-2$")
                plt.ylabel("PDF (arbitrary units)")
                plt.show()
                #plt.ylabel("CDF")

            plt.axvline(0.0, linestyle="--", color='k', lw=0.8)
            scalarMap._A = []
            fig = plt.gcf()
            fig.colorbar(scalarMap, ax=plt.gca(), label="Flux error of OII line $10^{-17}$ erg/s/cm$^-2$")
            plt.show()

    def cdf(self, flux_line, sigma_truncated, sigma, flux):
        """
        Return the integral of the convolution of
        a Gaussian truncated at the flux limit with variance
        sigma_truncated^2 and a Gaussian with variance
        sigma^2 up to flux

        Parameters
        ----------
        flux_line : array
            fluxes of the suspected OII or LAE 
            line
        sigma_truncated : array
            the sigmas of the truncated Gaussian,
            for the emission line modelling stuff
            this should be sqrt(line_ratio)*sigma_oii
        sigma : array
            the sigma of the not truncated
            Gaussian. For the emission line modelling
            the error on the other emission line
        flux : array
            a flux limit to integrate the PDF
            to

        Returns
        -------
        integrals : array
            Integrals of the convolved Gaussians
        """


        # Don't extrapolate, just stick to egdes
        flux_line[flux_line > self.flux_max] = self.flux_max
        flux[flux > self.bins_in_flux_units[-1]] = self.bins_in_flux_units[-1] 
        flux[flux < self.bins_in_flux_units[0]] = self.bins_in_flux_units[0]
 
        # Reorganise the data to the expected input
        pts = transpose([flux_line, sigma_truncated, sigma, flux])
        integrals = array(self.interpolator(pts))

        return integrals

    def pdf(self, flux_line, sigma_truncated, sigma, flux):
        """
        Return the convolution of a Gaussian truncated at the flux limit 
        with variance sigma_truncated^2 and a Gaussian with variance
        sigma^2 ay flux

        Parameters
        ----------
        flux_line : array
            fluxes of the suspected OII or LAE 
            line
        sigma_truncated, sigma : array
            the sigmas of the two Gaussians
        flux : array
            the flux at which to evaluate the PDF

        Returns
        -------
        pdf : array
            pdf of the convolved Gaussians
        """
        if not self.save_pdf:
            raise UnsavedPDFException("Please initialise class with save_pdf=True")


        # Don't extrapolate, just stick to egdes
        flux_line[flux_line > self.flux_max] = self.flux_max
        flux[flux > self.bins_in_flux_units[-1]] = self.bins_in_flux_units[-1] 
        flux[flux < self.bins_in_flux_units[0]] = self.bins_in_flux_units[0]
 
        # Reorganise the data to the expected input
        pts = transpose([flux_line, sigma_truncated, sigma, flux])
        pdfs = array(self.interpolator_pdf(pts))

        return pdfs



if __name__ == '__main__':
    malm = Malmquist(7e-18, 1e-17, nbins=3, test_plot=True)
    print(malm.cdf([1e-17], [9e-18], [7.2e-18], [2*5e-18]))


