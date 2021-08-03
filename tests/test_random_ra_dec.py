
import pytest

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from numpy import unique, sin, cos, deg2rad
from hetdex_api.survey import Survey
from simcat.random_ra_dec import generate_rands_with_overlaps 

@pytest.fixture()
def survey():
    return Survey("hdr2.1")


@pytest.mark.parametrize("datevobs", ["20190302v032", "20170222v012", "20180815v016"])
def test_generate_rands_with_overlaps(survey, datevobs, plot=False):
    """ Just check it runs really """
    ra, dec, r, odatevobs = \
       generate_rands_with_overlaps(survey, datevobs, 2000)

    print(unique(odatevobs))

    if plot:
        fig = plt.figure()

        ax = fig.add_subplot(111)
        sel = [odatevobs == datevobs]
        sc = ax.scatter(ra, dec, 
                       s=4.0, c=r, cmap="seismic")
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


