# coding: utf-8
import matplotlib.pyplot as plt
import speclite.filters
from numpy import linspace
from simcat.continuum_gen import Filter

wls = linspace(2800.0, 12500.0, 8000)

first = True
for band in ["g", "r", "z"]:
    gfiltspeclite = speclite.filters.load_filter("sdss2010-{:s}".format(band))
    gold = Filter("stuff_from_leung/Sloan_{:s}.txt".format(band), "stuff_from_leung/QE_mosaic.dat", 4500.0)
    gnew = Filter("sdss_jun2001_{:s}_atm.dat".format(band), None, 4500.0, filter_in_a = True)

    if first:
        plt.plot(wls, gold.return_total_trans(wls)/max(gold.return_total_trans(wls)), 
                 "r--", label="From Leung's code", lw=2.0)
        plt.plot(wls, gnew.return_total_trans(wls)/max(gnew.return_total_trans(wls)), "k-", 
                 label="SDSS website (Gunn June 2001)", lw=2.0)
        plt.plot(wls, gfiltspeclite(wls)/max(gfiltspeclite(wls)), "g:", 
                 label="speclite Doi+ 2010", lw=4.0)
    else:
        plt.plot(wls, gold.return_total_trans(wls)/max(gold.return_total_trans(wls)), 
                 "r--", lw=2.0)
        plt.plot(wls, gnew.return_total_trans(wls)/max(gnew.return_total_trans(wls)), "k-", lw=2.0)
        plt.plot(wls, gfiltspeclite(wls)/max(gfiltspeclite(wls)), "g:", lw=4.0)

    first = False

# Add DEcam r
decamr = speclite.filters.load_filter("decam2014-r")
plt.plot(wls, decamr(wls)/max(decamr(wls)), 
         "m:", label="DEcam 2014")

plt.legend()
plt.xlabel("Wavelength (A)")
plt.ylabel("Transmission")
plt.ylim(0.0, 1.3)
plt.show()
