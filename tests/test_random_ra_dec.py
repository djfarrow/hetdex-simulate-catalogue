
import pytest

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from numpy import (unique, sin, cos, deg2rad, arange,
                   loadtxt)
from numpy.random import uniform
from hetdex_api.survey import Survey
from hetdex_api.config import HDRconfig
from simcat.random_ra_dec import shot_voronoi_for_overlaps 

@pytest.fixture()
def survey():
    return Survey("hdr3")

@pytest.fixture()
def badshots():
    cfg = HDRconfig(survey="hdr3")
    return loadtxt(cfg.badshot)


@pytest.fixture()
def shotlist(datadir):
    shotlist = []
    with open(datadir.join("spring_datevshot").strpath) as fp:
        for line in fp:
            shotlist.append(line.strip())
    return shotlist


@pytest.mark.parametrize("datevobs", ["20190302v032", "20170222v012", "20180815v016"])
def test_generate_rands_with_overlaps(survey, shotlist, badshots, datevobs, plot=False):
    """ Just check it runs really """

    id_ = arange(0, 2000, 1)
    z = uniform(1.9, 3.5, size=2000)

    table, odatevobs = \
       shot_voronoi_for_overlaps(survey, shotlist, badshots, datevobs, 
                                 id_, z, z)

    print(unique(odatevobs))
    ra = table["ra"]
    dec = table["dec"]

    if plot:
        fig = plt.figure()

        ax = fig.add_subplot(111)
        sel = [odatevobs == datevobs]
        sc = ax.scatter(ra, dec, 
                       s=4.0, c=table["r"], cmap="seismic")
        plt.colorbar(sc, label="Distance (arcsec)")


        for dvo in unique(odatevobs):
            s = survey[survey.datevobs == dvo]
    
            if dvo == datevobs:
                ax.scatter(s.ra, s.dec, s=52.0, c='g', marker="*")
            else:
                ax.scatter(s.ra, s.dec, s=24.0, c='g', marker="s")

        plt.xlabel("Right Ascension")
        plt.ylabel("Declination")
        plt.tight_layout()
        plt.show()


