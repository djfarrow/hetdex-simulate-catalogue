"""

Module that generates ra/dec for random
catalogues

"""

import numpy.random as nr
from numpy import abs as nabs
from numpy import array, concatenate, sqrt, isnan
from pyhetdex.coordinates.tangent_projection import TangentPlane
from astropy.table import Table, vstack
from astropy.coordinates import SkyCoord


def generate_rands_with_overlaps(survey, badshots, datevobs, id_, z,
                                 z_realspace_true, boxsize=1140):
    """
    Generate ra/dec/z randoms in the region 
    closer to this shot then any other shot.
    Repeat sources if could be seen in multiple
    shots

    Parameters
    ----------
    survey : hetdex_api.survey:Survey 
        survey class to look for nearby
        shots
    badshots : list
        list of bad shots to not consider
    racen, deccen : float
        the center of the shot
    boxsize :  float
        side of square region in arcseconds
        to generate
        randoms, default 19' i.e.,
        19*60. = 1140
    """

    # Generate the shot astrometry
    shot = survey[survey.datevobs == datevobs] 
    other_shots_all = survey[survey.datevobs != datevobs]


    # Remove bad shots from the other shot list
    sel = [True if x not in badshots else False for x in other_shots_all.shotid]
    other_shots = other_shots_all[sel]

    racen = shot.ra[0]
    deccen = shot.dec[0]
    tp = TangentPlane(racen, deccen, 0.)

    # Generate random points within the focal plane
    nrands = len(id_)
    x = nr.uniform(-boxsize/2., boxsize/2., nrands) 
    y = nr.uniform(-boxsize/2., boxsize/2., nrands)
    r2 = x*x + y*y

    # Convert to ra/dec
    ra, dec = tp.xy2raDec(x, y)

    # Keep only randoms closer to this shot than
    # any other, first find nearby shots
    coord_shot = SkyCoord(racen, deccen, unit="deg")
    coord_all = SkyCoord(other_shots.ra, other_shots.dec, unit="deg")
    seps = coord_shot.separation(coord_all)

    # Select nearby shots (square root two boxsize then some)
    selshots = seps.to("arcsecond").value < 1.42*boxsize

    if sum(selshots) > 0:

        # Loop over the other shots, remove
        # stuff closer to other shots
        for oshot in other_shots[selshots]:

            # Astrometry for other shot
            ora = oshot.ra
            odec = oshot.dec

            otp = TangentPlane(ora, odec, 0.)    
            ox, oy = otp.raDec2xy(ra, dec)
            ro2 = ox*ox + oy*oy

            # Cut stuff closer to other shot
            # XXX Issue with stuff perfectly on borders!
            closest = r2 < ro2

            ra = ra[closest]
            dec = dec[closest]
            r2 = r2[closest]
            x = x[closest]
            y = y[closest]
            id_ = id_[closest]
            z = z[closest]
            z_realspace_true = z_realspace_true[closest]

    t = Table()

    t["ID"] = id_
    t["ra"] = ra
    t["dec"] = dec
    t["r"] = sqrt(r2)
    t["z"] = z
    t["z_realspace_true"] = z_realspace_true

    if len(t) > 0:
        t["datevobs"] = datevobs

    return t, other_shots[selshots]



def repeat_in_overlaps(table, other_shots, boxsize=1140):

    """
    Repeat source if in other shots
    """

    ra = table["ra"]
    dec = table["dec"]

    all_tables = []
    all_tables.append(table)

    for oshot in other_shots:

        # Astrometry for other shot
        ora = oshot.ra
        odec = oshot.dec

        otp = TangentPlane(ora, odec, 0.)    
        ox, oy = otp.raDec2xy(ra, dec)
        ro2 = ox*ox + oy*oy

        # Forget about stuff not in other shot
        sel = (nabs(ox) < boxsize/2.) & (nabs(oy) < boxsize/2.)

        # Everything else repeat!
        n = sum(sel)
        if n > 0:
            table_here = table[sel]
            table_here["datevobs"] = oshot.datevobs
            table_here["r"] = sqrt(ro2[sel])
            all_tables.append(table_here)

    t = vstack(all_tables)

    return t


