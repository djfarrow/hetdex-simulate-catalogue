"""

Module that generates ra/dec for random
catalogues

"""

import numpy.random as nr
from numpy import abs as nabs
from numpy import array, concatenate, sqrt, isnan, array
from pyhetdex.coordinates.tangent_projection import TangentPlane
from astropy.table import Table, vstack
from astropy.coordinates import SkyCoord


def shot_voronoi_for_overlaps(survey, shotlist, badshots, datevobs, id_, z,
                              z_realspace_true, boxsize=1140, table=None):
    """
    Generate ra/dec/z randoms in the region 
    closer to this shot then any other shot.
    If you pass a table with ra and dec you 
    can also just do the voronoi cut on your
    input catalogue 

    Parameters
    ----------
    survey : hetdex_api.survey:Survey 
        survey class to look for nearby
        shots
    shotlist : list
        a list of shots to simulate. Only
        these shots will be considered when
        constructing overlaps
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

    # Only consider good shots we're simulating
    sel = [True if x not in badshots else False for x in other_shots_all.shotid]

    #for dvo in other_shots_all[sel].datevobs:
    #    if not dvo in shotlist:
    #        print(dvo)  

    inshotlist = [(x in shotlist) for x in other_shots_all.datevobs]
    other_shots = other_shots_all[array(sel) & array(inshotlist)]

    racen = shot.ra[0]
    deccen = shot.dec[0]
    tp = TangentPlane(racen, deccen, 0.)


    if isinstance(table, type(None)):
        # Generate random points within the focal plane
        nrands = len(id_)
        x = nr.uniform(-boxsize/2., boxsize/2., nrands) 
        y = nr.uniform(-boxsize/2., boxsize/2., nrands)
    
        # Convert to ra/dec
        ra, dec = tp.xy2raDec(x, y)

        table = Table()
        table["ID"] = id_
        table["ra"] = ra
        table["dec"] = dec
        table["z"] = z
        table["z_realspace_true"] = z_realspace_true
    else:
        ra = table["ra"]
        dec = table["dec"] 
        x, y = tp.raDec2xy(ra, dec)

    r2 = x*x + y*y
    table["r"] = sqrt(r2)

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

            print("Running on {:s}".format(oshot.datevobs))
  
            # Astrometry for other shot
            ora = oshot.ra
            odec = oshot.dec

            otp = TangentPlane(ora, odec, 0.)    
            ox, oy = otp.raDec2xy(ra, dec)
            ro2 = ox*ox + oy*oy

            # Cut stuff closer to other shot
            # XXX Issue with stuff perfectly on borders!
            closest = r2 < ro2

            print("Lost {:d} sources which are closer to {:s}".format(sum(r2 > ro2), oshot.datevobs))

            table = table[closest]
            ra = ra[closest]
            dec = dec[closest]
            r2 = r2[closest]

    if len(table) > 0:
        table["datevobs"] = datevobs

    return table, other_shots[selshots]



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


