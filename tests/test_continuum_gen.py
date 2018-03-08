"""

Test the continuum gen module.

AUTHORS: Daniel Farrow 2017 (MPE)

"""

from __future__ import absolute_import

import pytest 
import time
import matplotlib.pyplot as plt
from numpy import arange, log10, power, array
from simcat.continuum_gen import generate_matrix_of_spectra
from simcat.madau import mktaueff_array, mktaueff

@pytest.mark.parametrize("f_el_nu", [1e-6, 1e-5, 1e-4])
# Gradient range set by 3-sigma largest and smallest expected r - z colours
@pytest.mark.parametrize("m", [(array([-9., -4., -1.])), (array([0., 1., 3., 5.]))]) 
def test_generate_matrix_of_spectra(m, f_el_nu, ax=None, label=None):
    """
    Test the generation of cubes of power laws

    Parameters
    ----------
    m : array
        array of m values for spectra
    f_vu_el : float 
        spectral flux density 
    """

    wls = arange(3500, 5500, 10)
    b = log10(f_el_nu) - m*log10(4500)    

    continua = generate_matrix_of_spectra(m, b, wls)
    print("========")
    print(continua)    
    print("========")

    for i, (tm, tb) in enumerate(zip(m, b)):
        expected = power(10, tb)*power(wls, tm)
        diff = continua[i, :] - expected
        passes = abs(diff) < 1e-6
        assert all(passes)
    
    if ax:
        ax.plot(wls, 1e6*continua[0,:], label=label)



def test_madau(plot=False):
    """
    Test the rewrite of the Madau code didn't
    break anything
    """
    zs = arange(1.8, 3.5, 0.1)
    lambdas = arange(3500.0, 11000, 2)

    new_speed = time.clock()
    taueff_from_new =  mktaueff_array(lambdas, zs)
    new_speed = time.clock() - new_speed

    # Now test the cube against the old slow thing
    # old_speed = time.clock()
    for i, z in enumerate(zs):
        new = taueff_from_new[i, :]
        old = []
        for l in lambdas:
            old.append(mktaueff(l, z))

    #old_speed = time.clock() - old_speed
    #print(new_speed, old_speed)
    #print("Speed-up factor {:f}".format(old_speed/new_speed))

        if plot:
            plt.plot(lambdas, old, 'k-')
            plt.plot(lambdas, new, 'r-')
            plt.show()


        diff = abs(old - new)
        assert all(diff < 1e-10)




#test_madau(plot = False)
#plt.figure()
#ax = plt.gca()
#test_generate_matrix_of_spectra(array([-5.]), 1e-5, ax=ax, label="Blue")
#test_generate_matrix_of_spectra(array([5.]), 1e-5, ax=ax, label="Red")
#plt.legend()
#plt.xlabel("Wavelength")
#plt.ylabel("Flux Density (micro Janskys)")
#plt.show()
