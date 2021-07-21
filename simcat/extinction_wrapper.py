"""
A wrapper of other extinction python libraries to return
extinction as a function of lambda, ra & dec

AUTHOR Daniel Farrow 

"""
from __future__ import (absolute_import, print_function)

from numpy import power, array
import astropy.units as u
from astropy.coordinates import SkyCoord
from dustmaps.sfd import SFDQuery
import extinction

def return_extinction_at_wl(lambda_, EBV,  A1micron_o_ebv=0.78*1.32, R=3.1, law="fitzpatrick99"):
    """
    Return transparency at a given
    wavelength. Wrapper for kbarbary's 
    extinction module.

    Parameters
    ----------
    lambda_ : array
        the wavelength in Angstroms 
    EBV : array
        the E(B-V) selective extinction 
    A1micron_o_ebv : float (optional)
        The extinction at 1 micron for E(B-V) = 1.0,
        default is Schlafly+ 2010 for the
        SFD dustmaps A1micron/E(B-V)=0.78*1.32
    R : float (optional)
        the ratio of total to selective
        extinction (default is mean value R=3.1)
    law : str (optional)
        the name of the dust law to
        use, listed in the docs for
        the extinction library

        http://extinction.readthedocs.io/en/latest/index.html

        Default is Fitzpatrick (1999) model

    Returns
    -------
    trans : array
       the transparency factor to multiply 
       flux by 

    """
    ext_func = getattr(extinction, law)
    ext_mags = ext_func(lambda_, 1.0, r_v=R, unit='aa')
    ext_mag_1micron =  ext_func(array([1e4]), 1.0, r_v=R, unit='aa')

    A = A1micron_o_ebv*EBV*ext_mags/ext_mag_1micron

    #if abs(R - 3.1) < 1e-6:
    #    print("***************")
    #    #ratio = 2.857
    #    ratio = 2.742
    #    print(max(A/ext_func(lambda_, ratio*EBV, r_v=R, unit='aa')), min(A/ext_func(lambda_, ratio*EBV, r_v=R, unit='aa')))
    #    print("***************") 

    # Hack to turn off extinction
    return power(10, -0.4*A)
    #return 1.0


def extinction_at_position(ra, dec, lambda_,  A1micron_o_ebv=0.78*1.32, R=3.1, law="fitzpatrick99"):
    """
    Return transparency at a given position and wavelength
    wavelength. Wrapper for kbarbary's extinction module and 
    Gregory Green's dustmaps module.

    For optional parameters see documentation for 
    return_extinction_at_wl

    Parameters
    ----------
    lambda_ : array
        the wavelength in Angstroms 
    ra, dec : array
        the RA and Dec in degrees.

    Returns
    -------
    E(B-V) : array
       difference in extinction between B and V bands
    trans : array
       the transparency factor to multiply 
       flux by 

    """

    sfd = SFDQuery()

    # See if arrays or astropy quantities
    try:
        ra.unit
    except AttributeError:
        # Add units if not there already
        coords = SkyCoord(ra*u.degree, dec*u.degree)
    else:
        if ra.unit: 
            # use existing units if they are
            coords = SkyCoord(ra, dec)
        else:
            coords = SkyCoord(ra*u.degree, dec*u.degree)

    ebv = sfd(coords)

    #ebv = 0
    return ebv, return_extinction_at_wl(lambda_, ebv, A1micron_o_ebv=A1micron_o_ebv, R=R, law=law)
