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
    table = Table.read(fname)

    ztrue = table["z_redshift_space_true"]

    #table = table[table["SNR"] > 8.0]

    z = table["z"]
    plae = table["PLAE"]
    plae_new = table["PLAE_new"]

    print(len(plae), ztrue[1], min(plae), max(plae))


    try:
        plae_leung = table["PLAE_leung"]
    except KeyError as e:
        plae_leung = None

    return z, plae, plae_new, plae_leung


def compute_prob_ratios(plae_lae, plae_oii, bins):

    phist_lae = histogram(plae_lae[isfinite(plae_lae)], bins=bins)[0]
    phist_oii = histogram(plae_oii[isfinite(plae_oii)], bins=bins)[0]
    ratio = 1.0*phist_lae/(phist_lae + phist_oii)
    
    return ratio


bins = linspace(0.0, 1.0, 20)
bcens = 0.5*(bins[0:-1] + bins[1:])


# Test plots for the broad band stuff
broad_band = True
if broad_band:
    lae_cats = ["lae_lognormal_rlz8888_seed6390_newcode_bbfnu_alllines_bigfix_full_nolines_noewerroradded.fits",
                "lae_lognormal_rlz8888_seed6390_newcode_bbfnu_alllines_bigfix_full_noewerroradded.fits",
                "lae_lognormal_rlz8888_seed6390_newcode_bbfnu_alllines_bigfix_full_nolines_noewerroradded_nooiilowzcut.fits"]

    oii_cats = ["oii_lognormal_rlz8888_seed2390_newcode_bbfnu_alllines_bigfix_full_nolines_noewerroradded.fits",
                "oii_lognormal_rlz8888_seed2390_newcode_bbfnu_alllines_bigfix_full_noewerroradded.fits",
                "oii_lognormal_rlz8888_seed2390_newcode_bbfnu_alllines_bigfix_full_nolines_noewerroradded_nooiilowzcut.fits"]

    labels = ["EW_ERR ignored, no emission lines", "EW_ERR ignored, with emission lines", 
              "EW_ERR ignored, no emission lines, bug where at zoii<0.05 PLAE<1.0"]


else:
    # Test plots using correct fnu, not from broad band
    lae_cats = ["lae_lognormal_rlz8888_seed6390_newcode_nofnuerr_alllines_bigfix_full_noewerr_nolines_added.fits",
                "lae_lognormal_rlz8888_seed6390_newcode_nofnuerr_alllines_bigfix_full_noewerr_added.fits",
                "lae_lognormal_rlz8888_seed6390_newcode_nofnuerr_alllines_bigfix_full_ewerr_nolines_added.fits"]
    
    oii_cats = ["oii_lognormal_rlz8888_seed2390_newcode_nofnuerr_alllines_bigfix_full_noewerr_nolines_added.fits",
                "oii_lognormal_rlz8888_seed2390_newcode_nofnuerr_alllines_bigfix_full_noewerr_added.fits",
                "oii_lognormal_rlz8888_seed2390_newcode_nofnuerr_alllines_bigfix_full_ewerr_nolines_added.fits"]
    
    labels = ["EW_ERR ignored, no emission lines", "EW_ERR ignored, with emission lines", "EW_ERR used, no emission lines"]  

for lae_catalogue, oii_catalogue, label in zip(lae_cats, oii_cats, labels):

    print("Read in LAEs") 
    zlae_lae, plae_lae, plae_lae_new, plae_danny_leung_lae = read_danny_catalogue(lae_catalogue)

    print("Read in OIIs")
    zlae_oii, plae_oii, plae_oii_new, plae_danny_leung_oii = read_danny_catalogue(oii_catalogue)


    ratio = compute_prob_ratios(plae_lae, plae_oii, bins)
    ratio_new = compute_prob_ratios(plae_lae_new, plae_oii_new, bins)

    plt.plot(bcens, ratio_new - bcens, linestyle="--", label=label, lw=2.0)

# And the ones in the original catalogue
plt.plot(bcens, ratio - bcens, linestyle="--", label="EW_ERR used, with emission lines", lw=2.0)


#plt.plot([-0.1, 1.1], [-0.1, 1.1], 'k-', zorder="-1")
plt.axhline(0.0)
plt.xlabel("P(LAE|DATA)")
plt.ylabel("P(LAE|DATA) - Fraction of LAEs")
plt.xlim(0.0, 1.0)
#plt.ylim(0.0, 1.0)
plt.legend(loc='upper left', frameon=0.0, framealpha=1.0)
#plt.title("fnu not from broad bands and no error, i.e. true fnu")
plt.title("fnu from broad bands, with error")
plt.ylim(-0.05, 0.05)
plt.show()
