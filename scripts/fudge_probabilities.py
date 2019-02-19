"""

Fudge the probabilities to force them
to be correct - useful for testing
pair weighting methods


AUTHOR: Daniel Farrow


"""
import argparse
from astropy.table import Table
from scipy.interpolate import interp1d

def return_fudge_factor_interp(filename):
    """
 
    Return a callable interpolation
    function that returns the fudge 
    factor

    Parameters
    ----------
    filename : str
        file containing the
        PLAE and the deficit of
        the values (i.e. true prob - PLAE)

    Returns
    -------
    function : callable
        With this function do 
        PLAE_FUDGED = PLAE + function(PLAE)

    """

    table = Table.read(filename, format='ascii')
    return interp1d(table["PLAE"], table["PLAE_DEFICIT"], fill_value="extrapolate")
   

parser = argparse.ArgumentParser(description="Fudge P(LAE) values")
parser.add_argument("fudgefile", help="Ascii file of PLAE and PLAE_DEFICIT", type=str)
parser.add_argument("fin", help="Fits file with P(LAE)", type=str)
parser.add_argument("fout", help="Output fits files", type=str)
opts = parser.parse_args()


fudge = return_fudge_factor_interp(opts.fudgefile)
table = Table.read(opts.fin)
table["PLAE"] = table["PLAE"] - fudge(table["PLAE"])
table["PLAE"][table["PLAE"] > 1.0] = 1.0
table["PLAE"][table["PLAE"] < 0.0] = 0.0

table.write(opts.fout)
