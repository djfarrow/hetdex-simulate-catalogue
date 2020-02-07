"""

Test the generation of redshifts
in real and redshift space

AUTHOR: Daniel Farrow (MPE)

"""
import pytest
from numpy import linspace
from numpy.random import uniform

from simcat.redshift_space import produce_r_to_z_spline, generate_redshifts, return_rsd_z, return_lae_offset_z


def test_produce_r_to_z_spline(cosmo):
    """
    Test the number of bins is sufficient 
    in the comoving distance to redshift
    spline

    """ 

    # Random test zs
    test_zs = uniform(0.0, 6.0, size=200)
    test_rs = cosmo.comoving_distance(test_zs)

    test_spline = produce_r_to_z_spline(cosmo)

    assert test_spline(test_rs) == pytest.approx(test_zs, rel=0.0001)


@pytest.mark.parametrize("zmin, zmax", [(0.0, 5.0), (1.8, 3.5)])
def test_generate_redshifts(cosmo, zmin, zmax):
    """
    Test redshift generation
    """
    rdist, zs = generate_redshifts(zmin, zmax, cosmo, 1000)

    assert all(zs < zmax)
    assert all(zs > zmin)


def test_return_lae_offset_z(config):
    n = 200
    zs = uniform(1.9, 3.5, size=n)
    zs = return_lae_offset_z(zs, config)

    assert all(zs > 0.0)
    assert all(zs < 5.0) 


#@pytest.mark.parametrize(
#def test_return_rsd_z(x, y, z, vx, vy, vz, zz, z_expected):
    


