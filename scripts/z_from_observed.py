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

 

zass = RedshiftAssigner("clustering_6.5_spring_LAE/nz_All.dat")

table = Table.read("randoms_6.5_LAE_v2_spring/randoms_spring_gaia_match.fits")

# APPLY APCOR CUT
table = table[table["APCOR"] > 0.6]
table["z"] = zass.generate_zs(len(table)) 
table["z_realspace_true"] = zass.generate_zs(len(table)) 
table.write("randoms_6.5_LAE_v2_spring/randoms_spring_gaia_match.obsz.fits")


