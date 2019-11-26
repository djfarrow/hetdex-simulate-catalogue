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
ratios_new = []
hists_oii = []
hists_lae = []

table1 = Table.read(opts.files[0])
bins = table1["bins"]
hists_oii.append(table1["hist_oii"])
hists_lae.append(table1["hist_lae"])

ratios.append(table1["ratios"])
ratios_new.append(table1["ratios_new"])


for fn in opts.files[1:]:
    with open(fn, 'rb') as file_:
        table = Table.read(file_)

        if any(table["bins"] - bins > 0):
            raise UnmatchedBinsException("File {:s} has unmatched bins".format(fn))

        hists_oii.append(table["hist_oii"])
        hists_lae.append(table["hist_lae"])

        ratios.append(table["ratios"])
        ratios_new.append(table["ratios_new"])


mean_ratios, err = compute_means(ratios, len(opts.files))
mean_ratios_new, err_new = compute_means(ratios_new, len(opts.files))
mean_oii, err_oii = compute_means(hists_oii, len(opts.files))
mean_lae, err_lae = compute_means(hists_lae, len(opts.files))

# Convert to dN/dP
bsize = bins[1] - bins[0]
mean_oii /= bsize
err_oii /= bsize
mean_lae /= bsize
err_lae /= bsize


FS= 15.0
mult = 5.0

fig = plt.figure()
gs =fig.add_gridspec(5, 1)
ax1 = fig.add_subplot(gs[:4])
ax2 = fig.add_subplot(gs[4])

plt.sca(ax1)
plt.fill_between([0.0, 1.0], 0.025, y2=-0.025, step="post", color="k", alpha=0.125)
plt.fill_between([0.0, 1.0], 0.01, y2=-0.01, step="post", color="k", alpha=0.25)
plt.errorbar(bins, mean_ratios_new - bins, linestyle="-", color="r", 
             lw=2.0, yerr=mult*err_new)
plt.axhline(0.0, linestyle=":", color="k")
plt.text(0.15, -0.065, "Error bars increased by factor of 5", fontsize=FS)
plt.ylabel(r"$\mathrm{LAE\ fraction} - \mathrm{P}(\mathrm{LAE})$", fontsize=FS)
ax1.xaxis.set_ticklabels([])
plt.xlim(0.0, 1.0)
plt.ylim(-0.1, 0.1)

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







