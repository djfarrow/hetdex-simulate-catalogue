"""

Plot PLAE against fraction of sources that
are LAE

AUTHOR: Daniel Farrow (MPE)

"""

import argparse
import matplotlib.pyplot as plt
from numpy import histogram, linspace, sqrt, isfinite, isnan, pi, log10
from astropy.table import Table
from simcat.universe import wavelengths, get_cosmology

def read_danny_catalogue(fname):
    """
    Read a Danny-style catalogue and return
    LAE redshifts and probabilities
    """
    table = Table.read(fname)

    # XXX Cut down to the expected number of sources
    # in each catalogue
    # if "lae" in fname:
    #    table = table[:670206]
    # else:
    #    table = table[:424560]


    #ztrue = table["z_redshift_space_true"]
    #if ztrue[1] < 1.0:
    #    ztest = (ztest + 1.0)*wavelengths["LAE"]/wavelengths["OII"] - 1.0


    z = table["z"]
    plae = table["PLAE"]

    try:
        plae_ew = table["PLAE_ew"]
        plae_lum = table["PLAE_lum"]
        plae_lines = table["PLAE_lines"]
    except KeyError as e:
        plae_ew = None
        plae_lum = None
        plae_lines = None

    try:
        prior = table["prior_lae"] 
    except KeyError as e:
        prior = table["z"]

    try:
        plae_leung = table["PLAE_new"]
    except KeyError as e:
        plae_leung = None

   

    return z, plae, prior, plae_leung, plae_ew, plae_lum, plae_lines

def read_leung_cat(fname):
    """
    Read one of Andrew Leungs catalogues
    """
    table = Table.read(fname)
    table_oii = table[table["col5"] == "OII"] 
    table_lae = table[table["col5"] == "LAE"]

    zoii_oii = table_oii['col2'] 
    zlae_oii = (1.0 + zoii_oii)*wavelengths["OII"]/wavelengths["LAE"] - 1.0
    zlae_lae = table_lae['col2']
 
    plae_oii = table_oii['col4']
    plae_lae = table_lae['col4']
 
    plae_lae[isnan(plae_lae)] = 0.0 
    plae_oii[isnan(plae_oii)] = 0.0

    if not all(isfinite(plae_lae)):
        not_finite = (isfinite(plae_lae) != True)  
        print(plae_lae[not_finite])  

    return zlae_oii, zlae_lae, plae_oii, plae_lae


def compute_prob_ratios(plae_lae, plae_oii, bins):

    phist_lae = histogram(plae_lae[isfinite(plae_lae)], bins=bins)[0]
    phist_oii = histogram(plae_oii[isfinite(plae_oii)], bins=bins)[0]
    ratio = 1.0*phist_lae/(phist_lae + phist_oii)
    
    return ratio, phist_lae, phist_oii


# argument parser
parser = argparse.ArgumentParser(description="Plot PLAE versus the fraction of sources that are LAEs")
parser.add_argument('lae_catalogue', help="A catalogue containing confirmed LAE emitters")
parser.add_argument('oii_catalogue', help="A catalogue containing confirmed OII emitters")
parser.add_argument('--malmcorr', nargs=2, default=None)
parser.add_argument('--leung-cat', help="Andrew Leung style catalogue")
opts = parser.parse_args()

# define bins (don't go right up to 1.0 or 0.0 or causes issues)
bins = linspace(0.0001, 0.9999, 60)
bcens = 0.5*(bins[0:-1] + bins[1:])
bsize = bins[1] - bins[0]

print("Read in LAEs") 
zlae_lae, plae_lae, priorlae_lae, plae_danny_leung_lae, plae_ew_lae, plae_lum_lae, plae_lines_lae = read_danny_catalogue(opts.lae_catalogue)
print("Read in OIIs")
zlae_oii, plae_oii, priorlae_oii, plae_danny_leung_oii, plae_ew_oii, plae_lum_oii, plae_lines_oii = read_danny_catalogue(opts.oii_catalogue)

if opts.leung_cat:
    zlae_oii_leu, zlae_lae_leu, plae_oii_leu, plae_lae_leu = read_leung_cat(opts.leung_cat)
    ratio_leu = compute_prob_ratios(plae_lae_leu, plae_oii_leu, bins)

ratio, phist_lae, phist_oii = compute_prob_ratios(plae_lae, plae_oii, bins)
ratio_priors, prhist_lae, prhist_oii = compute_prob_ratios(priorlae_lae, priorlae_oii, bins)

#
# Plot of posteriors
#
f, (ax1, ax2) = plt.subplots(2,1, sharex=True)
plt.sca(ax1)

if opts.leung_cat:
    plt.plot(bcens, ratio_leu - bcens, "b^", linestyle="--", label="Leung Catalogue")

#
# Leung plot using Danny catalogue
#
if type(plae_danny_leung_lae) != type(None) :
    ratio_danny_leung, phist_lae_leung, phist_oii_leung = compute_prob_ratios(plae_danny_leung_lae, plae_danny_leung_oii, bins)
    plt.plot(bcens, ratio_danny_leung - bcens, 'k^', linestyle="-.", label="New P(LAE) cubes") #"Danny cat, Leung Prob")

#
# Test of individual combinations of information for P(LAE) plot
#
if type(plae_ew_lae) != type(None):

    ratio_lum, jhist1, jhist2 = compute_prob_ratios(plae_lum_lae, plae_lum_oii, bins)
    plt.plot(bcens, ratio_lum - bcens, 'k', linestyle=":", label="P(LAE|DATA) L, z")

    ratio_ew, jhist1, jhist2 = compute_prob_ratios(plae_ew_lae, plae_ew_oii, bins)
    plt.plot(bcens, ratio_ew - bcens, 'b', linestyle=":", label="P(LAE|DATA) L, z, EW")

    ratio_lines, jhist1, jhist2 = compute_prob_ratios(plae_lines_lae, plae_lines_oii, bins)
    plt.plot(bcens, ratio_lines - bcens, 'g', linestyle=":", label="P(LAE|DATA) L, z, lines")


plt.plot(bcens, ratio - bcens, "r*", linestyle="--", label="P(LAE|DATA) full")

table_shifts = Table([bcens, bcens - ratio], names=["PLAE", "PLAE_DEFICIT"])
table_shifts.pprint()

if opts.malmcorr:
   zlae_lae_malm, plae_lae_malm, priorlae_lae_malm, plae_danny_leung_lae_malm = read_danny_catalogue(opts.malmcorr[0])
   zlae_oii_malm, plae_oii_malm, priorlae_oii_malm, plae_danny_leung_oii_malm = read_danny_catalogue(opts.malmcorr[1])
   ratio_malm = compute_prob_ratios(plae_lae_malm, plae_oii_malm, bins)
   plt.plot(bcens, ratio_malm, "b.", linestyle="-", label="Danny Classification + Malm")


#plt.plot([-0.1, 1.1], [-0.1, 1.1], 'k-')
plt.axhline(0.0)
plt.xlabel("$P(\mathrm{LAE}|\mathrm{DATA})$")
plt.ylabel("$\mathrm{Fraction\ of\ LAEs} - P(\mathrm{LAE|DATA})$")
plt.xlim(0.0, 1.0)
#plt.ylim(-0.055, 0.022)
plt.legend(loc='best', frameon=False)

#plt.figure(2)
#plt.title("Danny Catalogue")
#plt.plot(zlae_lae, plae_lae, 'r.', markersize=0.5)
#plt.plot(zlae_oii, plae_oii, 'b.', markersize=0.5)
#plt.xlabel("z assuming LAE")
#plt.ylabel("P(LAE|DATA)")
#plt.xlim(1.8, 3.6)

#
# Plot of priors
#
#plt.figure(3)
#plt.plot(bcens, ratio_priors, 'r*', linestyle=":")
#plt.plot([-0.1, 1.1], [-0.1, 1.1], 'k-')
#plt.xlabel("LAE prior")
#plt.ylabel("Fraction of LAEs")
#plt.xlim(0.0, 1.0)
#plt.ylim(0.0, 1.0)

#
# Plot of probabilities
#
plt.sca(ax2)
plt.plot(bcens, log10(phist_lae/(sum(phist_lae)*bsize)), 'r-', label="LAEs")
plt.plot(bcens, log10(phist_oii/(sum(phist_oii)*bsize)), 'b-', label="OIIs")
plt.ylabel("$\mathrm{log}_{10}\,\mathrm{d}N/\mathrm{d}P(\mathrm{LAE|DATA})$")
plt.xlabel("$P(LAE|DATA)$")
plt.legend(frameon=False)
plt.subplots_adjust(hspace=0.0)

#
# Leung plot
#
if opts.leung_cat:
    plt.figure(4)
    plt.title("Leung Catalogue")
    plt.plot(zlae_lae_leu, plae_lae_leu, 'r.', markersize=0.3, label="LAEs")
    plt.plot(zlae_oii_leu, plae_oii_leu, 'b.', markersize=0.3, label="OIIs")
    plt.xlabel("z assuming LAE")
    plt.ylabel("P(LAE|DATA)")
    plt.xlim(1.8, 3.6)

plt.show()
