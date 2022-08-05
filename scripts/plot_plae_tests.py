"""

Plot PLAE against fraction of sources that
are LAE

AUTHOR: Daniel Farrow (MPE)

"""

import argparse
import matplotlib as mpl

mpl.rcParams["xtick.labelsize"] = 14.0
mpl.rcParams["ytick.labelsize"] = 14.0

import matplotlib.pyplot as plt
from numpy import (histogram, linspace, sqrt, isfinite, isnan, 
                   pi, log10, concatenate, array, isinf, ones)
from astropy.table import Table
#from simcat.universe import wavelengths, get_cosmology

def read_danny_catalogue(fname, plae_cols):
    """
    Read a Danny-style catalogue and return
    LAE redshifts and probabilities
    """
    table = Table.read(fname)
    #table = table[table["z"] < 3.4]

    z = table["z"]
 

    plae_dict = {}
    for col in plae_cols:
        plae_dict[col] = table[col]
 
    return z, plae_dict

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


def produce_weighted_hists(zlae_lae, zlae_oii, w_lae, w_oii, ds_lae, ds_oii):

    lae_zhist_lae_weight = histogram(zlae_lae, bins=zbins, weights=w_lae)[0]*ds_lae
    oii_zhist_lae_weight = histogram(zlae_oii, bins=zbins, weights=w_oii)[0]*ds_oii
    comb_hist_lae = lae_zhist_lae_weight + oii_zhist_lae_weight
 
    lae_zhist_oii_weight = histogram(zlae_lae, bins=zbins, weights=1.0 - w_lae)[0]*ds_lae
    oii_zhist_oii_weight = histogram(zlae_oii, bins=zbins, weights=1.0 - w_oii)[0]*ds_oii
    comb_hist_oii = lae_zhist_oii_weight + oii_zhist_oii_weight
 
    return comb_hist_lae, comb_hist_oii



# argument parser
parser = argparse.ArgumentParser(description="Plot PLAE versus the fraction of sources that are LAEs")
parser.add_argument('lae_catalogue', help="A catalogue containing confirmed LAE emitters")
parser.add_argument('oii_catalogue', help="A catalogue containing confirmed OII emitters")
parser.add_argument('--plot', action="store_true", help="Make plots of the catalogue")
parser.add_argument('--leung-cat', help="Andrew Leung style catalogue")
parser.add_argument('--outfile', default=None, help="Output ratios to this file")
parser.add_argument('--downsamp', default=None, help="File of NLAE/NOII to downsample OII/LAE catalogues")
opts = parser.parse_args()

# define bins (don't go right up to 1.0 or 0.0 or causes issues)
nbins = 60
bins = linspace(0.0001, 0.9999, nbins)
bcens = 0.5*(bins[0:-1] + bins[1:])
bsize = bins[1] - bins[0]
zbins = linspace(1.85, 3.5, nbins)
zbcens = (zbins[1:] + zbins[:-1])*0.5


#plae_cols = #["PLAE_new", "PLAE_ew_new", "PLAE_lum_new", "PLAE_lines_new", "PLAE_noerr", "PLAE_ignore_errors",
plae_cols = ["PLAE_noerr", "PLAE_ew_noerr", "PLAE_lum_noerr", "PLAE_lines_noerr",
             "PLAE_ignore_errors", "PLAE_ew_ignore", "PLAE_lum_ignore", "PLAE_lines_ignore"]
    #         "PLAE_no_flux_err", "PLAE_ew_no_flux_err", "PLAE_lum_no_flux_err", "PLAE_lines_no_flux_err",
    #         "PLAE_new_fcube", "PLAE_ew_new_fcube", "PLAE_lum_new_fcube", "PLAE_lines_new_fcube"]
    #         "PLAE_new_fcube_lerrig", "PLAE_ew_new_fcube_lerrig", "PLAE_lum_new_fcube_lerrig", "PLAE_lines_new_fcube_lerrig"]

print("Read in LAEs") 
zlae_lae, plae_dict_lae = read_danny_catalogue(opts.lae_catalogue, plae_cols)
print("Read in OIIs")
zlae_oii, plae_dict_oii = read_danny_catalogue(opts.oii_catalogue, plae_cols)

if opts.leung_cat:
    zlae_oii_leu, zlae_lae_leu, plae_oii_leu, plae_lae_leu = read_leung_cat(opts.leung_cat)
    ratio_leu = compute_prob_ratios(plae_lae_leu, plae_oii_leu, bins)


if opts.downsamp:
    table = Table.read(opts.downsamp)

    # ratios of LAE/OII to force the n(z) to be the same
    ds_oii = table["mean_lae_over_oii"]
    ds_lae = 1.0/ds_oii

    # dont correct twice - only ever downsample
    ds_oii[ds_oii > 1.0] = 1.0
    ds_lae[ds_lae > 1.0] = 1.0

    # Get rid of bits with no OII/LAE emitters
    ds_oii[isinf(ds_oii)] = 0.0
    ds_lae[isinf(ds_lae)] = 0.0
else:
    ds_oii = ones(len(zbins) - 1) 
    ds_lae = ds_oii

zhist_lae = histogram(zlae_lae, bins=zbins)[0]*ds_lae
zhist_oii = histogram(zlae_oii, bins=zbins)[0]*ds_oii

#Compute ratios and weighted histograms
weighted_hists = {}
plae_ratios = {}
for plae_col in plae_cols:

    weighted_hists["zhist_lae_" + plae_col], weighted_hists["zhist_oii_" + plae_col] = produce_weighted_hists(zlae_lae, zlae_oii, plae_dict_lae[plae_col], plae_dict_oii[plae_col], ds_lae, ds_oii)
    plae_ratios["ratio_" + plae_col], plae_ratios["phist_lae_" + plae_col], plae_ratios["phist_oii_" + plae_col] = compute_prob_ratios(plae_dict_lae[plae_col], plae_dict_oii[plae_col], bins)
    
    
if type(opts.outfile) != type(None):
    
    weighted_hists["zhist_lae"] = zhist_lae
    weighted_hists["zhist_oii"] = zhist_oii

    weighted_hists["zbins"] = zbcens
    weighted_hists["bcens"] = bcens

    dict_out = {}
    dict_out.update(weighted_hists)
    dict_out.update(plae_ratios)
 
    table = Table(dict_out)
    table.write(opts.outfile)



##plt.plot([-0.1, 1.1], [-0.1, 1.1], 'k-')
#FS=15.0
#plt.axhline(0.0)
#plt.xlabel("$P(\mathrm{LAE}|\mathrm{DATA})$", fontsize=FS)
#plt.ylabel("$\mathrm{Fraction\ of\ LAEs} - P(\mathrm{LAE|DATA})$", fontsize=FS)
#plt.xlim(0.0, 1.0)
##plt.ylim(-0.055, 0.022)
#plt.legend(loc='best', frameon=False, prop={"size" : FS})
#
## Plot of probabilities
##
#plt.sca(ax2)
#plt.plot(bcens, log10(phist_lae/(sum(phist_lae)*bsize)), 'r-', label="LAEs")
#plt.plot(bcens, log10(phist_oii/(sum(phist_oii)*bsize)), 'b-', label="OIIs")
#plt.ylabel("$\mathrm{log}_{10}\,\mathrm{d}N/\mathrm{d}P(\mathrm{LAE|DATA})$", fontsize=FS)
#plt.xlabel("$P(LAE|DATA)$", fontsize=FS)
#plt.legend(frameon=False, prop={"size" : FS})
#plt.subplots_adjust(hspace=0.0)
#
##
## Leung plot
##
#if opts.leung_cat:
#    plt.figure(4)
#    plt.title("Leung Catalogue")
#    plt.plot(zlae_lae_leu, plae_lae_leu, 'r.', markersize=0.3, label="LAEs")
#    plt.plot(zlae_oii_leu, plae_oii_leu, 'b.', markersize=0.3, label="OIIs")
#    plt.xlabel("z assuming LAE")
#    plt.ylabel("P(LAE|DATA)")
#    plt.xlim(1.8, 3.6)
#
##plt.savefig("plae_ringberg_err_ignore.png")
##plt.savefig("plae_ringberg_both.png")
#plt.show()
