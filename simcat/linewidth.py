"""

Generate linewidths from observed
distributions

"""

from numpy.random import uniform
from scipy.interpolate import interp1d
from astropy.table import Table


class LinewidthAssigner(object):
    """
    Class to assign linewidths
    to sources

    Parameters
    ----------
    linewidth_file : str
        path to a file containing
        cumalative distribution of 
        linewidths

    """
    def __init__(self, linewidth_file):

        table = Table.read(linewidth_file, format='ascii')    
        lw = table["col1"]
        cdf = table["col2"]
        # causes a slight preference for the edge values
        # but really small so long as ends of cdf near
        # 0 and 1
        self.interp = interp1d(cdf, lw, bounds_error=False,
                               fill_value = (lw[0], lw[-1]))     


    def __call__(self, size):

        vals = uniform(size=size)
        return self.interp(vals)

