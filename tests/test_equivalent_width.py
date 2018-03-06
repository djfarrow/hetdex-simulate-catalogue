"""

Test the equivalent width module.

AUTHORS: Daniel Farrow 2017 (MPE)

"""

from __future__ import absolute_import

import pytest 
import matplotlib.pyplot as plt
from numpy import abs, exp, full, histogram, linspace, sqrt
from simcat.equivalent_width import EquivalentWidthAssigner

# Expected results from Leung+ 2016
@pytest.mark.parametrize("z, answer", [(2.1, 1.49), (3.1, 1.22)])
def test_classification_correction(z, answer):
    """ 
    Test using Gronwall in prep values given in 
    Leung+ 2016
    """
    # Gronwall values
    zs = [2.1, 3.1]
    w0s = [50, 100]      

    ewa = EquivalentWidthAssigner(zs, w0s)

    assert abs(ewa.classification_correction(z) - answer) < 0.01

# Again uses Gronwall in prep EWs, also use Ciardull+ 13 for OII
@pytest.mark.parametrize("zs, w0s, z",[([2.1, 3.1], [50, 100], 1.5),
                                       ([2.1, 3.1], [50, 100], 2.5),
                                       ([2.1, 3.1], [50, 100], 3.5),
                                       ([0.1, 0.26, 0.39, 0.51], [8, 11.5, 16.6, 21.5], 0.05),
                                       ([0.1, 0.26, 0.39, 0.51], [8, 11.5, 16.6, 21.5], 0.25),
                                       ([0.1, 0.26, 0.39, 0.51], [8, 11.5, 16.6, 21.5], 0.5)])
                                                                       
def test_ews(zs, w0s, z, plot=False):
    """
    Test equivalent widths are correctly generated
    """
    ewa = EquivalentWidthAssigner(zs, w0s)
    zels = full(1000000, z) # redshifts to pass EW generator
    ews = ewa.gen_ews(zels) 

    print(ews[:20])

    # Histogram of widths assigned    
    bins = linspace(0, 200, 50)
    bsize = bins[1] - bins[0]
    bcens = 0.5*(bins[1:] + bins[:-1])
    raw_hist = histogram(ews, bins=bins)[0]
    err = sqrt(raw_hist)
    hist = 1.0*raw_hist/(sum(raw_hist)*bsize)
    err = err/(sum(hist)*bsize)

    # Model at z
    ew_mod = ewa.ew_function(z) 
    model = ew_mod(bcens)

    if plot:
        plt.plot(bcens, hist, 'r-')
        plt.plot(bcens, model, 'k--')
        plt.xlabel("Equivalent Width")
        plt.ylabel("Prob per A")
        plt.show()

    # Check they roughly agree within error
    # cab sometimes fail due to random chance!
    diffs = model - hist
    fails = diffs > 5.0*err
    print(fails)
    nfail = sum(fails[raw_hist > 5])
    
    assert nfail < 3

#test_ews([2.1, 3.1], [50, 100], 2.1, plot=True)
#test_ews([0.1, 0.26, 0.39, 0.51], [8, 11.5, 16.6, 21.5], 0.05, plot=True)


