"""

Combine OII and LAE random catalogues with
an appropriate ratio of OII and LAE emitters

AUTHOR: D Farrow

"""

import argparse 
from astropy.table import Table, vstack
from numpy import array, linspace, histogram, interp 
from numpy.random import choice, uniform

class NotEnoughOIIsException(Exception):
    pass

parser = argparse.ArgumentParser(description="Combine OII and LAE catalogues in a specified ratio. Randomly downsample the OIIs")
parser.add_argument("lae_cat_fn", type=str)
parser.add_argument("oii_cat_fn", type=str)

# v4 mocks
#parser.add_argument("--lae_over_oii_ratio", default=1.674306, type=array)

# v6 mocks - can't remember why so different! 
# parser.add_argument("--lae_over_oii_ratio", default=1.357354289736, type=array)
# more recent measurement from 200 mocks, what did I screw up ?!?!? 1.522606863263339
#parser.add_argument("--lae_over_oii_ratio", default=1.522606863263339, type=float)

# v7 mocks - different again! Statistical error should be ~0.4% on this mean
#parser.add_argument("--lae_over_oii_ratio", default=1.4354, type=float)

# Varies from field to field, so alway specify explicitly
parser.add_argument("lae_over_oii_ratio", type=float)

parser.add_argument("--match-ratios", action="store_true", help="Downsample the OIIs to fix n-density")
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

if opts.match_ratios:
    oii_cat_cut = oii_cat_cut[oii_cat_cut["z"] > 2.2195]
    lae_cat = lae_cat[lae_cat["z"] > 2.2195]
    zbins = linspace(2.22, 3.5, 40) 
    zbcens = 0.5*(zbins[1:] + zbins[:-1])
    lae_hist = histogram(lae_cat["z"], bins=zbins)[0]
    oii_hist = histogram(oii_cat_cut["z"], bins=zbins)[0]
    oii_over_lae = (1.0*oii_hist)/(lae_hist)

    # Selecting this fraction should keep the
    # relative number the same
    max_keep = min(oii_over_lae)
    keep_frac = max_keep/oii_over_lae

    # downsample OIIs
    sel = uniform(size=len(oii_cat_cut)) < interp(oii_cat_cut["z"], zbcens, 
                                                  keep_frac)
    oii_cat_cut = oii_cat_cut[sel]

    # Save down sample fractions to a file
    table_downsamp = Table([zbcens, keep_frac], names=["z", "frac"])
    table_downsamp.write("downsamp_frac.fits")

#oii_cat_cut.write("oii_cat_downsampled.fits")

# Combine and output
lae_cat["TYPE"] = "LAE"
oii_cat_cut["TYPE"] = "OII"
combined = vstack([lae_cat, oii_cat_cut])
combined.write(opts.output_fn)
