"""

Combine OII and LAE random catalogues with
an appropriate ratio of OII and LAE emitters

AUTHOR: D Farrow

"""

import argparse 
from astropy.table import Table, vstack
from numpy import array
from numpy.random import choice

class NotEnoughOIIsException(Exception):
    pass

parser = argparse.ArgumentParser(description="Combine OII and LAE catalogues in a specified ratio. Randomly downsample the OIIs")
parser.add_argument("lae_cat_fn", type=str)
parser.add_argument("oii_cat_fn", type=str)
# v4 mocks
#parser.add_argument("--lae_over_oii_ratio", default=1.674306, type=array)
# v6 mocks - can't remember why so different!
parser.add_argument("--lae_over_oii_ratio", default=1.357354289736, type=array)
parser.add_argument("output_fn", type=str)
opts = parser.parse_args()

lae_cat = Table.read(opts.lae_cat_fn)
lae_cat["ID"] = array(lae_cat["ID"], dtype=int)
lae_cat["ra"] = array(lae_cat["ra"], dtype=float)
lae_cat["dec"] = array(lae_cat["dec"], dtype=float)
nlaes = len(lae_cat)

oii_cat = Table.read(opts.oii_cat_fn)
oii_cat["ID"] = array(oii_cat["ID"], dtype=int)
oii_cat["ra"] = array(oii_cat["ra"], dtype=float)
oii_cat["dec"] = array(oii_cat["dec"], dtype=float)
noii = len(oii_cat)

# Down sample OII catalogue to get request LAE/OII ratio
noii_target = int(nlaes/opts.lae_over_oii_ratio)
if noii_target > noii:
    raise NotEnoughOIIsException("OII cat not big enough!")
indices = choice(noii, size=noii_target, replace=False)
oii_cat_cut = oii_cat[indices]

# Combine and output
lae_cat["TYPE"] = "LAE"
oii_cat_cut["TYPE"] = "OII"
combined = vstack([lae_cat, oii_cat_cut])
combined.write(opts.output_fn)
