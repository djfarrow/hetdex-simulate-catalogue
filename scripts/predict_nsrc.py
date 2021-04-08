"""

Predict the number of sources by integrating the 
luminosity function, rather than doing a full
simulation

AUTHOR: Daniel Farrow

"""

import matplotlib.pyplot as plt
from numpy.random import normal
from numpy import (loadtxt, pi, array, linspace, sqrt, interp, 
                   arange, polyval, log10, power, histogram, mean)
from scipy.interpolate import interp1d
from scipy.integrate import quad
from scipy.special import erf
from configparser import ConfigParser 
import astropy.units as u
from astropy.table import Table
from hetdex_api.flux_limits.sensitivity_cube import fleming_function

from line_classifier.lfs_ews.luminosity_function import LuminosityFunction
from line_classifier.misc.tools import generate_cosmology_from_config
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from simcat.luminosity_assigner import LuminosityAssigner
 

SQRT2 = sqrt(2.0)
IFUSIDE = 48.0

class Integrand(object):
    """
    Gives product of the luminosity
    function and a completenesss function
    that simulates the flux limits 

    Parameters
    ----------
    compl : logical
       turn on completeness modeling,
       otherwise just integrate down to
       Lmin. If alpha and compl_interp
       not set use Gaussian model completeness
    compl_interp : callable
       a function given flux, returns
       completeness
    alpha : float
       if not None, use Fleming model of completeness
       instead of the Gaussian one or the interpolation.

    """

    def __init__(self, lstar, lf, fmin, dl, sigcut, f50=None, alpha=None, compl=False, 
                 compl_interp=None, lowcut=0.5, ext=0.949):
        file_sigma = 5.0
        self.lf = lf
        self.divider = 4*pi*dl*dl
        self.fmin = fmin
        self.bgvar = (fmin/file_sigma)*(fmin/file_sigma)
        self.lstar = lstar
        self.compl = compl
        self.alpha = alpha
        self.f50 = f50
        self.compl_interp = compl_interp
        self.lowcut = lowcut
        self.sigcut = sigcut
        self.ext = ext

    def integrand(self, l, print_compl=False):
        flux = l/self.divider
        if self.compl:

            # shot noise ???
            signal = flux*self.ext
            noise = sqrt(self.bgvar)
            snr = signal/noise
            if self.alpha:
                compl_vals = fleming_function(signal, self.f50, self.alpha)
                #compl_vals = fleming_function(snr, sigcut_conv, self.alpha)
                # truncate!
                #try:
                #    compl_vals[snr < self.lowcut] = 0.0
                #except TypeError:
                #    if snr < self.lowcut:
                #        compl_vals = 0.0

            elif self.compl_interp: 
                compl_vals = self.compl_interp(signal)
            else:
                compl_vals = gaussian_det_frac(snr, self.sigcut)

            if print_compl:
                print(compl_vals)

            return compl_vals*self.lf(l)/self.lstar
        else:
            return self.lf(l)/self.lstar

def return_completeness_interpolator(table, sncut):
    """
    Return and interpolator between flux and completeness,
    from a simulation table. All hard coded for
    a particular type of simulation so be careful
    """
    bins = linspace(0, 1e-16, 12)

    # select stuff in the IFU and detected
    MAXPIX = 0.5 * (IFUSIDE/52.0) # IFU 52" during pixelisation
    sel = (abs(table["ix"]) < MAXPIX) & (abs(table["iy"]) < MAXPIX) & (table["wl_in"] > 4000.0)
    table = table[sel]

    matched = table["matched"] & (table["S/N_out"] > sncut) 

    inhist = histogram(table["flux_in"], bins=bins)[0]
    outhist = histogram(table[matched]["flux_in"], bins=bins)[0]
   
    flux = 0.5*(bins[1:] + bins[:-1])
    detfrac = (1.0*outhist)/inhist
    detfrac[outhist < 1] = 0.0

    print("Lowest flux bins: ", flux[:3], detfrac[:3])
    return interp1d(flux, detfrac, bounds_error=False, fill_value=(0.0, detfrac[-1])) 


def gaussian_det_frac(snr, sigcut):
    """
    Multiply by 0.5 as erf give probability at both ends
    Divide by sqrt so variance = 1/2 as needed by err func
    1 - 0.5*(1 - erf)
    """ 

    return 0.5*erf((snr - sigcut)/SQRT2) + 0.5

def test_det_frac_func():
    """
    Test the model of detecting sources 
    with Gaussian noise against some fake
    data

    """

    snr = linspace(-1.0, 10.0, 30)
    
    frac_det = []
    number = 100000
    for sn in snr:
        sns =  normal(loc=sn, size=number)
        number_det = 1.0*sum(sns > 5.0)
        frac_det.append(number_det/number)

    compl_vals = gaussian_det_frac(snr, 5.0)


    plt.plot(snr, compl_vals, "k-")
    plt.plot(snr, frac_det, "r--")
    plt.show()


def test_completeness_interp(table_sim, alpha, noise):
 
    for col, sigcut in zip(["r", "g", "b", "m"], arange(4.0, 6.0, 0.5)):

        fluxes = linspace(5e-18, 2e-16, 1000)
        interp = return_completeness_interpolator(table_sim, sigcut)
        plt.plot(fluxes, interp(fluxes), color=col,
                 linestyle="-", label="S/N>{:2.1f} Simulation".format(sigcut))

        sigcut_conv = polyval([1.53443956, 0.70424829], sigcut)
        compl_vals = fleming_function(fluxes/noise, sigcut_conv, alpha)
        plt.plot(fluxes, compl_vals, color=col, linestyle="--", 
                 label="S/N>{:2.1f} Fleming".format(sigcut))

    plt.xlabel("Flux [erg/s/cm$^2$]")
    plt.ylabel("Completeness")
    plt.legend() 
    plt.show()

def return_ndensity(cosmo, lf, zs, flims, sigcut, compl=False, 
                    plot=False, lmin_from_lf=False, flem_file=None,
                    compl_interp=None, lim_test_fac_low=10.0, 
                    lim_test_fac_high=2.0, line="LAE", 
                    include_masking=True, ext=0.949):
    """

    Parameters
    ----------
    lmin_from_lf : bool
       if true take the Lmin from the
       one derived from the fmin in the LF,
       otherwise compute from the flims
       that were passed. Latter is only
       sensible in compl=False and you
       just want to integrate to a given flux
       limit
    compl : bool
       apply the erf completeness model. Otherwise
       just use Lmin as a hard limit
    flem_file : str
       file with Fleming parameters in redshift  
       bins

    """
    n = []
  
    print("*******") 
    print(ext)
 
    if flem_file:
        wllo, wlhigh, f50s, alphas, norms = loadtxt(flem_file, unpack=True)
        zflem = 0.5*(wllo + wlhigh)/1215.67 - 1.0

    for z, fmin in zip(zs, flims):

        dl = cosmo.luminosity_distance(z).to("cm").value

        if lmin_from_lf:
            lmin = (sigcut/5.0)*lf.return_lmin_at_z(z)/lim_test_fac_low
        else:
            lmin = (fmin)*(4*pi*dl*dl)/ext 
 
        if flem_file:
            alpha = interp(z, zflem, alphas)
            f50 = interp(z, zflem, f50s)
            norm = interp(z, zflem, norms)
        else:
            alpha = None
            f50 = None
            norm = 1.0 

        tlf = lf.return_lf_at_z(z)
        lstar = lf.Lstars_func(z)
        inte = Integrand(lstar, tlf, fmin, dl, sigcut, compl=compl, 
                         f50=f50, alpha=alpha, compl_interp=compl_interp, 
                         ext=ext)

        # lim_test_frac breaks stuff - weird
        lmax = 6000*lmin*lim_test_fac_high
 
        result, err = quad(inte.integrand, lmin, lmax, epsabs=1.5e-10, epsrel=1.5e-10)

        if include_masking:
            result *= norm   

        #print("Slice {:4.4f} density {:e}".format(z, result))
        n.append(result) 

    # Just plot last redshift bin
    if plot:

           if alpha:
               label = "Fleming function"
           elif compl_interp:
               label = "Completeness from Sim"
           elif compl:
               label = "Gaussian model completeness"
           else:
               label = "No Completeness modeling"

           ls = linspace(0.01*lmin, lmax, 100000)


           plt.loglog(ls, lstar*inte.integrand(ls, print_compl=True), "-", label=label)
           plt.axvline(5e-17*4*pi*dl*dl, linestyle=":", color="k")

           plt.xlabel("L [erg/s]")
           plt.ylabel("$\phi(L)$ [Mpc$^{-3}$]")
           
           plt.xlim(lmax, lmin)
           plt.ylim(0.01*max(lstar*inte.integrand(ls)), 4.0*max(lstar*inte.integrand(ls)))
           plt.show()

    return array(n)

def test_against_niv():
    """
    Test against the Wiki predictions
    """
    # Config with Niv's parameters
    #cfg_fn = "/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/simulate_catalogue/test.cfg"
    config_root = "/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v7/common_configuration_stuff/"
    cfg_fn = config_root + "lae_universe_fall.cfg"

    cfg = ConfigParser()
    cfg.read(cfg_fn)

    # Generate cosmology
    cosmo = generate_cosmology_from_config(cfg)
    lf = LuminosityFunction.from_config(cfg, "LAE_LF")

    # Ew corrections
    ew = EquivalentWidthAssigner.from_config(cfg, 'LAE_EW')

    # Read in Wiki prediction
    zs_raw, flims_raw, n_niv_raw = loadtxt("N_objects_5_sigma_baseline.dat", unpack=True) 

    resample_fac = 1
    if resample_fac > 1:
        zs = linspace(min(zs_raw), max(zs_raw), int(len(zs_raw)*resample_fac))
        flims = interp(zs, zs_raw, flims_raw)
        n_niv = interp(zs, zs_raw, n_niv_raw)
    else:
        zs = zs_raw
        flims = flims_raw
        n_niv = n_niv_raw

    # Compute our prediction (don't think any galactic extinction accounted for)
    ext = 1.0  
    print("0.2 mag extinction: ", ext)
    ns = return_ndensity(cosmo, lf, zs, flims, 5.0, 
                         lmin_from_lf=False, ext=ext)
 
    # Compute volume (area from Yorick)
    area_shot = 51.04167/3600.0
    area = 4000 * area_shot * (pi/180.0) * (pi/180.0)
    sky_fraction = area/(4*pi)

    # Needs to have equal sized bins
    zbsize = (zs[1] - zs[0])
    zmaxes = zs + 0.5*zbsize
    zmins = zs - 0.5*zbsize
    vols = sky_fraction*(cosmo.comoving_volume(zmaxes) - cosmo.comoving_volume(zmins))
    ndanny = ns*vols
    #ndanny *= ew.classification_correction(zs)

    print("Total volume: ", sum(vols))
    print("Total sources: ", sum(ndanny))


    # Plot comparison
    plt.plot(zs, ndanny/zbsize, "k--", label="Danny")
    plt.plot(zs, n_niv*1e6, "r-", label="Yorick + Wiki Forecasts (Niv I think)")
    plt.legend(prop={"size" : 12}, frameon=False)
    plt.xlabel("Redshift", fontsize=14.0)
    plt.ylabel("dn/dz", fontsize=14.0)
    plt.tight_layout()
    plt.show()


def test_n_from_integrals(cfg, cosmo, lf, zs, centered1):

    # Compute test n-density for LF assigner comparison
    ns_here = return_ndensity(cosmo, lf, zs, centered1, 5.0, lmin_from_lf=True)
    ew = EquivalentWidthAssigner.from_config(cfg, 'LAE_EW')
    #lfa = LuminosityAssigner.from_config(cfg, "LAE_LF", ew_assigner=ew)
    lfa = LuminosityAssigner.from_config(cfg, "LAE_LF", ew_assigner=None)
    ns_lfa = lfa.n_function(zs)

    print(ns_here/ns_lfa)
#
    plt.plot(zs, ns_here/ns_lfa, "r--", label="This code")
    plt.legend()
    plt.xlabel("Redshift")
    plt.ylabel("This/Mock")
    plt.show()
 
if __name__ == "__main__":

    # options 
    test = False
    # always lower case
    line="oii"
    #field="shots_2000_hdr2pt1"
    field="fall"
    resample_fac = 8
    flem_file = "full_shot_fleming_fits.txt"
    config_root = "/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v7/common_configuration_stuff/"

    if field == "ifu" or field == "shots_2000_hdr2pt1":
        cfg_fn = config_root + "lae_universe_fall.cfg"
    else:
        cfg_fn = config_root + "lae_universe_{:s}.cfg".format(field) 

    #cfg_fn = "test.cfg" 
    cfg = ConfigParser()
    cfg.read(cfg_fn)

    # Generate cosmology
    cosmo = generate_cosmology_from_config(cfg)

    # Ew corrections
    ew = EquivalentWidthAssigner.from_config(cfg, 'LAE_EW')
  
    # Read flux limit file
    zs_raw, vertex_raw, centered1_raw, centered7_raw = loadtxt(cfg.get("Simulation", "flux_limits"), unpack=True)

    if line == "lae":
        lf = LuminosityFunction.from_config(cfg, "LAE_LF")
        zlow = 1.87829
    elif line == "oii": 
        lf = LuminosityFunction.from_config(cfg, "OII_LF")
        zcut = 0.05
        zlow = (1.0 + zcut)*cfg.getfloat("wavelengths", "OII")/cfg.getfloat("wavelengths", "LAE") - 1.0
    else:
        raise Exception("Unrecognized line!")

    print("Minimum z: {:f}".format(zlow))

    # Integrate using z bins from flim file, or finer bins?
    if resample_fac > 1:
        zs = linspace(zlow, 3.5, int(len(zs_raw)*resample_fac))
        centered1 = interp(zs, zs_raw, centered1_raw)
    else:
        zs = zs_raw[zs_raw > zlow]
        centered1 = centered1_raw[zs_raw > zlow]

    # Need the real redshift for the luminosity function
    if line == "oii":
        zs = (1.0 + zs)*cfg.getfloat("wavelengths", "LAE")/cfg.getfloat("wavelengths", "OII") - 1
    elif line == "lae":
        pass
    else:
        raise Exception("Unrecognized line")

    zbsize = zs[1] - zs[0]
    zmins = zs - zbsize*0.5
    zmaxs = zs + zbsize*0.5

    # Configure survey parameters
    # mean exinction over field assuming SFD and Fitzpatrick (1999) 
    if field == "fall":
        area_full = 150.0*(pi/180.0)*(pi/180.0)
        area = 0.008300716164428217 # Fall field - Donghui mask
        ext = 0.904
    elif field == "spring":    
        area_full = 390.0*(pi/180.0)*(pi/180.0)
        area = 0.01694  # Full Spring Field - Donghui mask
        ext = 0.949
    elif field == "bias":
        area = 0.00036 # HDR1 bias strip
        ext = 0.949
        print("Warning! Using Spring extinction for bias field")
    elif field == "ifu":
        area = (48*48)/(3600*3600)
        area = area*(pi/180.0)*(pi/180.0)
        area_full = area
        ext = 0.949
    elif field == "shots_2000_hdr2pt1":
        # nifus 9916
        area = 0.0005826748330642366
        area_full = area/4.5 
        ext = 0.949
    else:
        raise Exception("Unsupported field!")

    print(area)
    area_ifu_deg = IFUSIDE*IFUSIDE/3600/3600
    area_ifu_str = area_ifu_deg*(pi/180.0)*(pi/180.0)
 
    sky_fraction = area/(4*pi)
    vols = sky_fraction*(cosmo.comoving_volume(zmaxs) - cosmo.comoving_volume(zmins))
    vols_full = (cosmo.comoving_volume(zmaxs) - cosmo.comoving_volume(zmins))*area_full/(4*pi)

    # Run tests
    if test: 
        #test_completeness_interp(table_sim, -1.9, mean(centered1[zs > 2.29])/5.0)
        #test_det_frac_func()
        #test_n_from_integrals(cfg, cosmo, lf, zs, centered1)
        test_against_niv()

    # Number density treating flim as a limit (always 5-sigma!)
    n_as_lim = return_ndensity(cosmo, lf, zs, centered1, 5.0, 
                               compl=False, plot=True, 
                               lmin_from_lf=False, line=line,
                               ext=ext)

    if line == "lae":
        n_as_lim *= ew.classification_correction(zs)
  
    ntot_as_lim = n_as_lim*vols

    print("Volume total (w fibers): ", sum(vols))
    print("Volume total (sparse): ", sum(vols_full))
    print("z-range {:3.2f} to {:3.2f}".format(zs[0], zs[-1])) 
    print("Total number of sources {:e} (5-sigma flux limit only)".format(sum(ntot_as_lim.value)))

    # Compute n-density
    sigcuts = arange(4.0, 5.5, 0.5)
    sigcuts = [5.0]
    plot = False
    with open("nums_{:s}.txt".format(line), "w") as fp:
        fp.write("# sncut ngauss nflem\n")
        for sigcut in sigcuts:
    
            # Always have lmin from lf true in order to integrate past the limit
            # just Gauss model
            ngauss = return_ndensity(cosmo, lf, zs, centered1, sigcut, 
                                     compl=True, plot=plot, 
                                     lmin_from_lf=True, ext=ext)
    
    
            # Using Fleming model with SN rescale
            nflem = return_ndensity(cosmo, lf, zs, centered1, sigcut, 
                                    compl=True, plot=plot, 
                                    lmin_from_lf=True, flem_file=flem_file,
                                    ext=ext)
   
            if plot:
                plt.legend()
                plt.savefig("lf_snr_cut_{:2.1f}.pdf".format(sigcut))
    
            # Work out number in each slice
            ntot_gauss_ew_cut = ngauss*vols
            if line == "lae":
                ngauss *= ew.classification_correction(zs)
                nflem *= ew.classification_correction(zs)
            ntot_gauss = ngauss*vols
            ntot_flem = nflem*vols
 
            fp.write("{:2.1f} {:3.2f} {:3.2f} \n".format(sigcut, sum(ntot_gauss.value), 
                                                         sum(ntot_flem.value)))

    # Read in from file
    #zs_file, x_file, n_file = loadtxt("lae_ndens_test.txt", unpack=True) 

    #plt.figure(1)
    #plt.plot(zs_file, n_file, "r-")
    #plt.plot(zs, ntot_as_lim, "--", label="Flux cut")
    #plt.plot(zs, ngauss, "--", label="Gauss model")
    #plt.plot(zs, nflem. "g--", label="Fleming from sim")
    #plt.xlim(1.7, 3.55)
    #plt.xlabel("Redshift")
    #plt.ylabel("n [Mpc/h]$^{-3}$")

    print("Total number of sources {:e} (completeness modelled)".format(sum(ntot_gauss.value)))
    print("Total number of sources {:e} (sim Fleming modelled)".format(sum(ntot_flem.value)))
 
    plt.figure(2)
    # read in from Niv's file

    zs_file, flim_file, n_file = loadtxt("N_objects_5_sigma_baseline.dat", unpack=True) 
    plt.plot(zs_file, 1e6*n_file, "r-", label="Wiki Prediction")
    plt.plot(zs, ntot_as_lim/zbsize, "k--", label="Danny Prediction")
    #plt.plot(zs, ntot_as_lim/zbsize, "r-", label="Completeness modelled")


    plt.legend()
    plt.xlabel("Redshift")
    plt.ylabel("dN/dz")

    #plt.show() 
