"""

Plot a catalogue that is very wide in RA
but small in DEC in slices so that the
distortion is minimised

AUTHOR: Daniel Farrow

"""
from __future__ import print_function
import argparse
import matplotlib.pyplot as plt
from astropy.table import Table
from numpy import mean, cos, linspace, deg2rad


parser = argparse.ArgumentParser(description="""Plot a catalogue that is very wide in RA
                                                but small in DEC in slices so that the
                                                distortion is minimised""")

parser.add_argument("cat", type=str, help="Input catalogue to plot")
parser.add_argument("--npanels", type=int, help="Maximum number of panels", default=10)
parser.add_argument("--aspect", type=float, help="Target aspect ratio", default=1.0)
parser.add_argument("--racol", type=str, default="ra", help="Ra column name")
parser.add_argument("--deccol", type=str, default="dec", help="Dec column name")
args = parser.parse_args()

table = Table.read(args.cat)
ra = table[args.racol]
dec = table[args.deccol]

# Number of panels to have equal(ish) extent in RA and DEC
ra_splits = linspace(min(ra), max(ra), args.npanels)
for i, (ra_min, ra_max) in enumerate(zip(ra_splits[0:-1], ra_splits[1:]), 1):
    plt.subplot(args.npanels, 1, i)
    indices = (ra > ra_min) & (ra <= ra_max)
    plt.plot(ra[indices], dec[indices], 'k.', markersize=0.2)
    plt.ylabel("$\delta\ \mathrm{(deg.)}$")
    plt.ylim(min(dec), max(dec))
    plt.xlim(ra_min, ra_max)
    plt.gca().set_aspect(args.aspect)

plt.xlabel("$\mathrm{RA\ (deg.)}$")
plt.subplots_adjust(hspace=0.5)
plt.show()











