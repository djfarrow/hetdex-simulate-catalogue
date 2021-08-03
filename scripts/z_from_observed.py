"""

Add redshifts drawn from observed n(z) distributions

"""
from numpy import loadtxt, cumsum
from numpy.random import uniform
from scipy.interpolate import interp1d

from astropy.table import Table

class RedshiftAssigner(object):

    def __init__(self, fname):

        # Need to get the z bins matching the z range of the randoms
        zbins, nz = loadtxt(fname, unpack=True)
        nzcum = cumsum(nz)
        nzcum /= nzcum[-1]       

        nzcum[0] = 0.
        self.interp = interp1d(nzcum, zbins) 
        
    def generate_zs(self, n):

        values = uniform(size=n)
        zs = self.interp(values)

        return zs

 

zass = RedshiftAssigner("../nz_comb_1.txt")

table = Table.read("randoms_fall.fits")
table["z"] = zass.generate_zs(len(table)) 
table.write("randoms_obs_dist_z_fall.fits")


