"""

Plot the P(LAE|Data) measured from multiple
mock catalogues and add error bars based on
the scatter

AUTHOR:Daniel Farrow (MPE)

"""

import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.default'] = 'regular' 
matplotlib.rcParams['xtick.labelsize'] = 12
matplotlib.rcParams['ytick.labelsize'] = 12
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from argparse import ArgumentParser
from astropy.table import Table
from numpy import std, sqrt, mean, log10

class UnmatchedBinsException(Exception):
    pass


def compute_means(ratios, N):

    mean_ratios = mean(ratios, axis=0)
    std_ratios = std(ratios, axis=0)
    err = std_ratios/sqrt(N)

    return mean_ratios, err   


parser = ArgumentParser(description="Plot ratios including the error bars")
parser.add_argument("files", nargs="+", help="Files to plot")
opts = parser.parse_args()

ratios = []
ratios_no_flux_err = []
ratios_errignore = []
hists_oii = []
hists_lae = []

table1 = Table.read(opts.files[0])
bins = table1["bcens"]
hists_oii.append(table1["phist_oii_PLAE_new"])
hists_lae.append(table1["phist_lae_PLAE_new"])

ratios.append(table1["ratio_PLAE_lines_new"])
ratios_no_flux_err.append(table1["ratio_PLAE_lines_new_fcube"])
ratios_errignore.append(table1["ratio_PLAE_ignore_errors"])


for fn in opts.files[1:]:
    with open(fn, 'rb') as file_:
        table = Table.read(file_)

        if any(table["bcens"] - bins > 0):
            raise UnmatchedBinsException("File {:s} has unmatched bins".format(fn))

        hists_oii.append(table["phist_oii_PLAE_new"])
        hists_lae.append(table["phist_lae_PLAE_new"])

        ratios.append(table["ratio_PLAE_lines_new"])
        ratios_no_flux_err.append(table["ratio_PLAE_lines_new_fcube"])
        ratios_errignore.append(table["ratio_PLAE_ignore_errors"])


mean_ratios, err = compute_means(ratios, len(opts.files))
mean_ratios_no_flux_err, err_no_flux_err = compute_means(ratios_no_flux_err, len(opts.files))
mean_err_ignore, err_err_ignore = compute_means(ratios_errignore, len(opts.files))
mean_oii, err_oii = compute_means(hists_oii, len(opts.files))
mean_lae, err_lae = compute_means(hists_lae, len(opts.files))

# Convert to dN/dP
bsize = bins[1] - bins[0]
mean_oii /= bsize
err_oii /= bsize
mean_lae /= bsize
err_lae /= bsize


FS= 15.0
mult = 3.0

fig = plt.figure()
gs =fig.add_gridspec(5, 1)
ax1 = fig.add_subplot(gs[:4])
ax2 = fig.add_subplot(gs[4])

plt.sca(ax1)
plt.fill_between([0.0, 1.0], 0.02, y2=-0.02, step="post", color="k", alpha=0.125)
plt.fill_between([0.0, 1.0], 0.01, y2=-0.01, step="post", color="k", alpha=0.25)


#plt.errorbar(bins, mean_ratios_no_flux_err - bins, linestyle="--", color="k", 
#             lw=1.5, yerr=mult*err_no_flux_err, label="without flux errors")

plt.errorbar(bins, mean_ratios_no_flux_err - bins, linestyle="--", color="k", 
             lw=1.5, yerr=mult*err_no_flux_err, label="new interpolation for f and EW ")


#plt.errorbar(bins, mean_err_ignore - bins, linestyle=":", color="b", 
#             lw=2.0, yerr=mult*err_err_ignore, label="with flux and EW errors")
plt.errorbar(bins, mean_err_ignore - bins, linestyle=":", color="b", 
             lw=2.0, yerr=mult*err_err_ignore, label="ignore errors")
plt.errorbar(bins, mean_ratios - bins, linestyle="-", color="r", 
             lw=2.0, yerr=mult*err, label="with new interpolated method")


plt.axhline(0.0, linestyle=":", color="k")
plt.text(0.15, -0.075, "Error bars increased by factor of 3", fontsize=FS)
plt.legend(loc="upper right", frameon=False, prop={"size" : 12.0})
plt.ylabel(r"$\mathrm{LAE\ fraction} - \mathrm{P}(\mathrm{LAE})$", fontsize=FS)
ax1.xaxis.set_ticklabels([])
plt.xlim(0.0, 1.0)
#plt.ylim(-0.1, 0.1)

plt.sca(ax2)

err_up = [log10(x + y) - log10(x) for x, y in zip(mean_lae, mult*err_lae)]
err_down = [log10(x) - log10(x - y) for x, y in zip(mean_lae, mult*err_lae)]
plt.errorbar(bins, log10(mean_lae), yerr=[err_down, err_up], color="r", linestyle="--", label="LAE")

err_up = [log10(x + y) - log10(x) for x, y in zip(mean_oii, mult*err_oii)]
err_down = [log10(x) - log10(x - y) for x, y in zip(mean_oii, mult*err_oii)]
plt.errorbar(bins, log10(mean_oii), yerr=[err_down, err_up], color="b", linestyle=":", label="OII")
plt.legend(loc="best", frameon=False, prop={"size" : 12.0})


plt.ylabel(r"$\log_{10} \frac{\mathrm{d}N}{\mathrm{dP}}$", fontsize=FS)
plt.xlabel(r"$\mathrm{P}(\mathrm{LAE})$", fontsize=FS)
plt.xlim(0.0, 1.0)

plt.show()







