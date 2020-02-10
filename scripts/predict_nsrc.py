"""

Predict the number of sources by integrating the 
luminosity function, rather than doing a full
sim

AUTHOR: Daniel Farrow

"""

import matplotlib.pyplot as plt
from numpy.random import normal
from numpy import loadtxt, pi, array, linspace, sqrt, interp
from scipy.integrate import quad
from scipy.special import erf
from configparser import ConfigParser 
import astropy.units as u
from line_classifier.lfs_ews.luminosity_function import LuminosityFunction
from line_classifier.misc.tools import generate_cosmology_from_config
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from simcat.luminosity_assigner import LuminosityAssigner
 

SQRT2 = sqrt(2.0)
# mean exinction over HETDEX field assuming SFD and Fitzpatrick (1999) 
MEAN_EXT = 0.949 

class Integrand(object):
    """
    Gives product of the luminosity
    function and an error function
    that simulates the flux limits 
    
    """

    def __init__(self, lstar, lf, fmin, dl, compl=False):
        self.lf = lf
        self.divider = 4*pi*dl*dl
        self.fmin = fmin
        self.bgvar = (fmin/5.0)*(fmin/5.0)
        self.lstar = lstar
        self.compl = compl

    def integrand(self, l):
        flux = l/self.divider
        if self.compl:

            # shot noise ???
            signal = flux*MEAN_EXT
            noise = sqrt(self.bgvar)
            snr = signal/noise

            compl_vals = gaussian_det_frac(snr)
            return compl_vals*self.lf(l)/self.lstar
        else:
            return self.lf(l)/self.lstar

def gaussian_det_frac(snr):
    """
    Multiply by 0.5 as erf give probability at both ends
    Divide by sqrt so variance = 1/2 as needed by err func
    1 - 0.5*(1 - erf)
    """ 

    return 0.5*erf((snr - 5.0)/SQRT2) + 0.5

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

    compl_vals = gaussian_det_frac(snr)


    plt.plot(snr, compl_vals, "k-")
    plt.plot(snr, frac_det, "r--")
    plt.show()


def return_ndensity(cosmo, lf, zs, flims, compl=False, plot=False, lmin_from_lf=False):
    """

    Parameters
    ----------
    lmin_from_lf : bool
       if true take the Lmin from the
       one derived from the fmin in the LF,
       otherwise compute from the flims
       that were passed
    compl : bool
       apply the erf completeness model. Otherwise
       just use Lmin as a hard limit

    """
    n = []
    for z, fmin in zip(zs, flims):

        dl = cosmo.luminosity_distance(z).to("cm").value

        if lmin_from_lf:
            lmin = lf.return_lmin_at_z(z)
        else:
            lmin = (fmin)*(4*pi*dl*dl)

        tlf = lf.return_lf_at_z(z)
        lstar = lf.Lstars_func(z)
        inte = Integrand(lstar, tlf, fmin, dl, compl=compl)
        lmax = 6000*lmin
        
        if plot:
           ls = linspace(0.01*lmin, lmax, 10000)
           plt.axvline(lmin)
           plt.loglog(ls, inte.integrand(ls), "k-")
           plt.show()

        if compl:
            result, err = quad(inte.integrand, lmin, lmax, epsabs=1e-10)
        else:
            result, err = quad(inte.integrand, lmin, lmax, epsabs=1e-10)
        #print("Slice {:4.4f} density {:e}".format(z, result))
        n.append(result) 

    return array(n)

def test_n_from_integrals(cfg, cosmo, lf, zs, centered1):

    # Compute test n-density for LF assigner comparison
    ns_here = return_ndensity(cosmo, lf, zs, centered1, lmin_from_lf=True)
    ew = EquivalentWidthAssigner.from_config(cfg, 'LAE_EW')
    #lfa = LuminosityAssigner.from_config(cfg, "LAE_LF", ew_assigner=ew)
    lfa = LuminosityAssigner.from_config(cfg, "LAE_LF", ew_assigner=None)
    ns_lfa = lfa.n_function(zs)


    plt.plot(zs, ns_here/ns_lfa, "r--", label="This code")
    plt.legend()
    plt.xlabel("Redshift")
    plt.ylabel("This/Mock")
    plt.show()
 
if __name__ == "__main__":

    # options 
    test = True
    resample_fac = 8

    cfg_fn = "/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v6/common_configuration_stuff/lae_universe.cfg" 
    cfg = ConfigParser()
    cfg.read(cfg_fn)

    # Generate cosmology
    cosmo = generate_cosmology_from_config(cfg)

    # Ew corrections
    ew = EquivalentWidthAssigner.from_config(cfg, 'LAE_EW')
  
    # Read flux limit file
    zs_raw, vertex_raw, centered1_raw, centered7_raw = loadtxt(cfg.get("Simulation", "flux_limits"), unpack=True)
    if resample_fac > 1:
      #zs = linspace(zs_raw[0], zs_raw[-1], int(len(zs_raw)*resample_fac))

      zs = linspace(1.88, 3.5, int(len(zs_raw)*resample_fac))
      centered1 = interp(zs, zs_raw, centered1_raw)
    else:
        zs = zs_raw
        centered1 = centered1_raw


    zbsize = zs[1] - zs[0]
    zmins = zs - zbsize*0.5
    zmaxs = zs + zbsize*0.5

    # Compute volumes
    area = 0.01682 # str from Mangle mask
    sky_fraction = area/(4*pi)
    vols = sky_fraction*(cosmo.comoving_volume(zmaxs) - cosmo.comoving_volume(zmins))

    lf = LuminosityFunction.from_config(cfg, "LAE_LF")

    # Run tests
    if test:
        test_det_frac_func()
        test_n_from_integrals(cfg, cosmo, lf, zs, centered1)
 

    # Compute n-density
    n = return_ndensity(cosmo, lf, zs, centered1, 
                        compl=True, plot=False, 
                        lmin_from_lf=True)

    # Number density treating flim as a limit
    n_as_lim = return_ndensity(cosmo, lf, zs, centered1, 
                               compl=False, plot=False, 
                               lmin_from_lf=False)

 
    # Read in from file
    #zs_file, x_file, n_file = loadtxt("lae_ndens_test.txt", unpack=True) 

    n *= ew.classification_correction(zs)
    n_as_lim *= ew.classification_correction(zs)

    #plt.figure(1)
    #plt.plot(zs_file, n_file, "r-")
    #plt.plot(zs, n_as_lim, "k-")
    #plt.xlim(1.7, 3.55)

    # Work out number in each slice
    ntot = n*vols
    ntot_as_lim = n_as_lim*vols

    print("z-range {:3.2f} to {:3.2f}".format(zs[0], zs[-1])) 
    print("Total number of sources {:e} (completeness modelled)".format(sum(ntot.value))) 
    print("Total number of sources {:e} (flux limit only)".format(sum(ntot_as_lim.value)))
    print("Average number in catalogues {:e}".format(6.3655e5)) 
    plt.figure(2)
    plt.plot(zs, ntot_as_lim/zbsize, "k--", label="Down to flim")
    plt.plot(zs, ntot_as_lim/zbsize, "r-", label="Completeness modelled")

    plt.legend()
    plt.xlabel("Redshift")
    plt.ylabel("dN/dz")

    plt.show() 
