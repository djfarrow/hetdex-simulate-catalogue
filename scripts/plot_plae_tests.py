"""

Plot PLAE against fraction of sources that
are LAE

AUTHOR: Daniel Farrow (MPE)

"""

import argparse
import matplotlib.pyplot as plt
from numpy import histogram, linspace, sqrt, isfinite, isnan, pi
from astropy.table import Table
from simcat.universe import wavelengths, get_cosmology

def read_danny_catalogue(fname):
    """
    Read a Danny-style catalogue and return
    LAE redshifts and probabilities
    """

    cosmo = get_cosmology(h = 1.0)

    ztest = 3.4964420320395568
    ftest = 5.8507246576825323e-17
    delta = 0.05 # Must be small

    table = Table.read(fname)
    #table = table[table["z"] > 2.5]

    ztrue = table["z_redshift_space_true"]

    if ztrue[1] < 1.0:
        ztest = (ztest + 1.0)*wavelengths["LAE"]/wavelengths["OII"] - 1.0

    d = cosmo.luminosity_distance(ztrue).to('cm').value
    lum = table["flux"]*4.0*pi*d*d
    dtest = cosmo.luminosity_distance(ztest).to('cm').value
    ltest = ftest*4.0*pi*dtest*dtest

    #table = table[table["SNR"] > 8.0]
    #table = table[(lum > ltest*(1.0 - delta)) & (lum < ltest*(1.0 + delta))]
    #ztrue = table["z_redshift_space_true"]
    #table = table[(ztrue > ztest*(1.0 - delta)) & (ztrue < ztest*(1.0 + delta)) ] 

    #table = table[table["NeIII_ERROR"] > 1e-19]
    #plae = table["prior_lae"]*table["pdata_lae"]/(table["prior_oii"]*table["pdata_oii"] + table["prior_lae"]*table["pdata_lae"])
    #plae = table["plae_ratios"]

    z = table["z"]
    plae = table["PLAE_new"]
    #plae = table["plae_lae_ariel"]
    #plae = table["plae_ratios"]

    print(len(plae), ztrue[1], min(plae), max(plae))

    try:
        prior = table["prior_lae"] 
    except KeyError as e:
        prior = table["z"]

    try:
        plae_leung = table["PLAE_leung"]
    except KeyError as e:
        plae_leung = None

    prior = table["PLAE"]

    return z, plae, prior, plae_leung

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
    
    return ratio


# argument parser
parser = argparse.ArgumentParser(description="Plot PLAE versus the fraction of sources that are LAEs")
parser.add_argument('lae_catalogue', help="A catalogue containing confirmed LAE emitters")
parser.add_argument('oii_catalogue', help="A catalogue containing confirmed OII emitters")
parser.add_argument('--malmcorr', nargs=2, default=None)
parser.add_argument('--leung-cat', help="Andrew Leung style catalogue")
opts = parser.parse_args()

# define bins
bins = linspace(0.0, 1.0, 60)
bcens = 0.5*(bins[0:-1] + bins[1:])

print("Read in LAEs") 
zlae_lae, plae_lae, priorlae_lae, plae_danny_leung_lae = read_danny_catalogue(opts.lae_catalogue)
print("Read in OIIs")
zlae_oii, plae_oii, priorlae_oii, plae_danny_leung_oii = read_danny_catalogue(opts.oii_catalogue)

if opts.leung_cat:
    zlae_oii_leu, zlae_lae_leu, plae_oii_leu, plae_lae_leu = read_leung_cat(opts.leung_cat)
    ratio_leu = compute_prob_ratios(plae_lae_leu, plae_oii_leu, bins)

ratio = compute_prob_ratios(plae_lae, plae_oii, bins)
ratio_priors = compute_prob_ratios(priorlae_lae, priorlae_oii, bins)

#
# Plot of posteriors
#
plt.figure(1)
plt.plot(bcens, ratio, "r*", linestyle=":", label="Danny Classification")

if opts.leung_cat:
    plt.plot(bcens, ratio_leu, "b^", linestyle="--", label="Leung Catalogue")

#
# Leung plot using Danny catalogue
#
if type(plae_danny_leung_lae) != type(None) :
    ratio_danny_leung = compute_prob_ratios(plae_danny_leung_lae, plae_danny_leung_oii, bins)
    plt.plot(bcens, ratio_danny_leung, 'k^', linestyle="-.", label="Danny cat, Leung Prob")

if opts.malmcorr:
   zlae_lae_malm, plae_lae_malm, priorlae_lae_malm, plae_danny_leung_lae_malm = read_danny_catalogue(opts.malmcorr[0])
   zlae_oii_malm, plae_oii_malm, priorlae_oii_malm, plae_danny_leung_oii_malm = read_danny_catalogue(opts.malmcorr[1])
   ratio_malm = compute_prob_ratios(plae_lae_malm, plae_oii_malm, bins)
   plt.plot(bcens, ratio_malm, "b.", linestyle="-", label="Danny Classification + Malm")


plt.plot([-0.1, 1.1], [-0.1, 1.1], 'k-')
plt.xlabel("P(LAE|DATA)")
plt.ylabel("Fraction of LAEs")
plt.xlim(0.0, 1.0)
plt.ylim(0.0, 1.0)
plt.legend(loc='best')

plt.figure(2)
plt.title("Danny Catalogue")
plt.plot(zlae_lae, plae_lae, 'r.', markersize=0.5)
plt.plot(zlae_oii, plae_oii, 'b.', markersize=0.5)
plt.xlabel("z assuming LAE")
plt.ylabel("P(LAE|DATA)")
plt.xlim(1.8, 3.6)

#
# Plot of priors
#
plt.figure(3)
plt.plot(bcens, ratio_priors, 'r*', linestyle=":")
plt.plot([-0.1, 1.1], [-0.1, 1.1], 'k-')
plt.xlabel("LAE prior")
plt.ylabel("Fraction of LAEs")
plt.xlim(0.0, 1.0)
plt.ylim(0.0, 1.0)

#
# Leung plot
#
if opts.leung_cat:
    plt.figure(4)
    plt.title("Leung Catalogue")
    plt.plot(zlae_lae_leu, plae_lae_leu, 'r.', markersize=0.3)
    plt.plot(zlae_oii_leu, plae_oii_leu, 'b.', markersize=0.3)
    plt.xlabel("z assuming LAE")
    plt.ylabel("P(LAE|DATA)")
    plt.xlim(1.8, 3.6)

plt.show()
