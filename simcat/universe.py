"""
A module to store and provide cosmology and luminosity functions
across multiple simulation scripts
"""

from numpy import array, power
from astropy.cosmology import FlatLambdaCDM
from luminosity_assigner import LuminosityAssigner
from simcat.equivalent_width import EquivalentWidthAssigner

wavelengths = { "LAE" : 1215.668,
                "OII" : 3727.45, 
                "NeIII" : 3869.00,
                "H_beta" : 4861.32,
                "OIII4959" : 4958.91,
                "OIII5007" : 5006.84}

# Values and comment from Andrew Leung code:
# Anders_Fritze_2003.dat, metallicity one-fifth solar
rel_line_strengths = {"NeIII" : 0.416/1.791, # relative strength to OII
#rel_line_strengths = {"NeIII" : 0.0, # relative strength to OII
                      "H_beta" : 1./1.791, 
                      "OIII4959" : 1.617/1.791, 
                      "OIII5007" : 4.752/1.791}      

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
    Neff = 3.046 # Standard model
    sigma8_0=  0.83411169
    sigma8_25 = 0.30005085

    # Always divide by Planck cosmology as only want units in H=100
    _flc = FlatLambdaCDM(hubble, (omch2 + ombh2)/(0.67*0.67))  #ignore neutrinos

    #_flc = FlatLambdaCDM(hubble, (omch2 + ombh2)/(h*h))  #ignore neutrinos
    #_flc = FlatLambdaCDM(hubble, 0.3) # Leung cosmology

    return _flc


def get_luminosity_assigner(h=0.7, case="gronwall17", ew_assigner=None, rseed=None):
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
    ew_assigner : simcat.equivalent_width:EquivalentWidthAssigner
        If passed, increase the predicted n-density values to 
        account for LAEs with EW<20
    """

    from simcat.bayesian_classification import gamma_integral_limits

    cosmo = get_cosmology(h = h)
    flim = 6.0e-18 # really small number in ergs/s/cm^-2 # Already pretty small

    if case == "ciardullo12_no_ev": 
        rlf_h = 0.7
        parray = array([6.76e-4])
        larray = array([5.75e42])
        alphas = [-1.65]
        zs = [3.113]

    # paper in prep but parameters from Leung+2016 
    elif case == "gronwall17":
      
        rlf_h = 0.7
        larray = array([power(10, 42.61), power(10, 42.77)])
        alphas = [-1.65, -1.65]

        # Gronwall LF parameters are integral of LF for >1.5e42
        parray = array([power(10, -3.08), power(10, -2.98)
                        ])

        zs = [2.063, 3.104]

    else:

        raise Exception("Luminosity function not found!")


    print("Using {:s} luminosity function scaled to h={:f}".format(case, h))

    # smaller h -> bigger size -> smaller phi*
    phi_stars = parray * h/rlf_h * h/rlf_h * h/rlf_h  

    # smaller h -> bigger size -> (smaller flux) brighter L
    Lstars = larray * rlf_h/h * rlf_h/h 
    Lmin = 1.5e42 * rlf_h/h * rlf_h/h

    lassigner =  LuminosityAssigner(Lstars, alphas, phi_stars, zs, flim, cosmo, 1.5, 3.6, Lmin, lf_h=h, 
                                    ew_assigner=ew_assigner, rseed=rseed)
 
    return lassigner


def get_luminosity_assigner_oii(h=0.7, case="ciardullo13", rseed=None, noisey=False):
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

    flim = 4e-18 # really small number in ergs/s/cm^-2 this is less than 1-sigma
 
    # Use Ciardullo 2013+, phi* computed by Leung+
    if case == "ciardullo13":
        rlf_h = 0.7
        larray = array([power(10, x) for x in [41.07, 41.29, 41.50, 41.68]])
        #parray = array([power(10, x) for x in [-2.33838, -2.33863, -2.43118, -2.536621]])
        parray = array(([power(10, x) for x in [-2.30, -2.12, -2.07, -2.07]]))
        alphas = array([-1.2, -1.2, -1.2, -1.2])
        zs = array([0.1, 0.2625, 0.3875, 0.5050])
    elif case == "test_no_ev":
        rlf_h = 0.7
        larray = array([power(10, 42.0)])
        parray =  array([power(10, -3.00)])
        alphas = array([-1.2])
        zs = array([0.1])

    else:
        raise Exception("Unrecognized luminosity function choice!")

    if noisey:
        print("Using {:s} luminosity function for OII scaled to h={:f}".format(case, h))

    # smaller h -> bigger size -> smaller phi*
    phi_stars = parray * h/rlf_h * h/rlf_h * h/rlf_h  

    # smaller h -> bigger size -> (smaller flux) brighter L
    Lstars = larray * rlf_h/h * rlf_h/h 
    Lmin = power(10,40.5) * rlf_h/h * rlf_h/h

    cosmo = get_cosmology(h = h)
    lassigner =  LuminosityAssigner(Lstars, alphas, phi_stars, zs, flim, cosmo, 0.0, 0.6, Lmin, lf_h=h, rseed=rseed)
 
    return lassigner



def get_ew_assigner(case):
    """
    Return a equivalent width
    assigner for different specified cases

    Parameters
    ----------
    case : str
        the type of EW assigner you want
    
    """

    if case == "lae_gr17":
        zs = [2.063, 3.104]
        #zs = [2.1, 3.1]
        w0s = [50.01, 100.01] 
    elif case == "oii_ci13":
        zs = [0.1, 0.2625, 0.3875, 0.5050]
        w0s = [8, 11.5, 16.6, 21.5]
    elif case == "lae_fixed":
        zs = [2.5]
        w0s = [120.0]
    else:
        raise Exception("EW assigner choice not supported!")
 

    return EquivalentWidthAssigner(zs, w0s) 







