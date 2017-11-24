"""
A module to store and provide cosmology and luminosity functions
across multiple simulation scripts
"""

from numpy import array, power
from astropy.cosmology import FlatLambdaCDM
from simhetdex.misc.luminosity_assigner import LuminosityAssigner

def get_cosmology(h=0.67):
    """
    Return the cosmological model currently in
    use
   
    Parameters
    ----------
    h : float
        H/100     

    """
    
    # Planck LCDM (from Ariel)
    hubble = 100.0*h
    ombh2 = 0.0220
    omch2 = 0.12
    omnuh2 = 6.356E-04
    omk = 0
    Neff = 3.04
    sigma8_0=  0.83411169
    sigma8_25 = 0.30005085

    _flc = FlatLambdaCDM(hubble, (omch2 + ombh2)/(0.67*0.67))  #ignore neutrinos

    return _flc


def get_luminosity_assigner(h=0.7, rseed=None):
    """
    Return the luminosity assigner class. Scale
    luminosity function by h

    Parameters
    ----------
    h   : float (optional)
        desired H/100 
    rseed : int (optional)
        seed for the random 
        number generator
    """

    # This is the z=3.1 Ciardullo 2012
    # now test the luminosity assignment stuff    
    ciardullo_h = 0.7
    Lmin = 1e42
    Lmax = 1e44 
    # in randoms smallest and biggest L are 1.09e42 8.66e43 

    print("Using luminosity function scaled to h={:f}".format(h))
    # smaller h -> bigger size -> smaller phi*
    phi_stars = array([6.76e-4]) * h/ciardullo_h * h/ciardullo_h * h/ciardullo_h  
    # smaller h -> bigger size -> (smaller flux) brighter L
    Lstars = array([5.75e42]) * ciardullo_h/h * ciardullo_h/h 
    alphas = [-1.65]
    zs = [3.113]
    #Lmin *= (ciardullo_h/h * ciardullo_h/h)
    flim = 3e-17 # really small number in ergs/s/cm^-2
    Lmax *= (ciardullo_h/h * ciardullo_h/h)

    cosmo = get_cosmology(h = h)
    lassigner =  LuminosityAssigner(Lstars, alphas, phi_stars, zs, flim, cosmo, Lmax, lf_h=h, rseed=rseed)
 
    return lassigner


def get_luminosity_assigner_oii(h=0.7, rseed=None):
    """
    Return the luminosity assigner class. Scale
    luminosity function by h

    Parameters
    ----------
    h   : float (optional)
        desired H/100 
    rseed : int (optional)
        seed for the random 
        number generator
    """

    # Chi-Ting Numbers
    # lowz [0<z<0.1419]:
    logLstar1 = 41.07
    alpha1 = -1.2
    logphistar1 = -2.34

    # highz [0.1419<z<0.4682];
    # logLstar = 41.395
    # alpha = -1.2
    # logphistar = -2.385

    phi_stars = array([power(10, logphistar1)])
    Lstars = array([power(10, logLstar1)])
    alphas = [alpha1]

    lf_h = 0.7
    Lmin = 1e39
    Lmax = 1e43 

    print("Using luminosity function scaled to h={:f}".format(h))

    # smaller h -> bigger size -> smaller phi*
    phi_stars = phi_stars * h/lf_h * h/lf_h * h/lf_h  

    # smaller h -> bigger size -> (smaller flux) brighter L
    Lstars = Lstars * lf_h/h * lf_h/h 
    zs = [0.1]
    flim = 3e-17 # really small number in ergs/s/cm^-2
    Lmax *= (lf_h/h * lf_h/h)

    cosmo = get_cosmology(h = h)
    lassigner =  LuminosityAssigner(Lstars, alphas, phi_stars, zs, flim, cosmo, Lmax, lf_h=h, rseed=rseed)
 
    return lassigner











