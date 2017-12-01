"""

Take a lognormal catalogue from the Eiichiro/Aniket/Chi-Ting 
code and carry out the necessary rotations to assign ra, dec
and redshift. Also generate a flux from a luminosity
function. Can optionally pass a fraction of sources
detected versus redshift to add in a radial selection
function.

The outputs can then either be passed to simsrc or 
passed to another code to add the selection function.

For lines that aren't LAE, redshifts refer to their derived redshift
assuming they are LAE, whereas "_true" indicates values
assuming their real wavelength

"""

from __future__ import print_function, absolute_import

import argparse
from scipy.interpolate import interp1d
from numpy import (einsum, array, cos, sin, deg2rad, rad2deg, arcsin, arctan2, 
                   sqrt, linspace, pi, transpose, dot, arange, ones)

import numpy.random as rand
import astropy.units as units
from pymangle import Mangle
from astropy import constants as const
from astropy.io.fits import getheader
from astropy.table import Table
from simcat.universe import get_cosmology, get_luminosity_assigner, get_luminosity_assigner_oii


def rotation_matrix(angle, axis):
    """
    Produce a 3D rotation matrix for a rotation of
    angle about unit vector axis

    Uses Euler-Rodrigues Formula

    """
    angle_rad = deg2rad(angle)
    a = cos(angle_rad/2.0)
    sina = sin(angle_rad/2.0)
    b = axis[0]*sina
    c = axis[1]*sina
    d = axis[2]*sina

    mat = [[a*a + b*b - c*c - d*d, 2.0*(b*c - a*d), 2.0*(b*d + a*c)],
           [2.0*(b*c + a*d), a*a + c*c - b*b - d*d, 2.0*(c*d - a*b)],
           [2.0*(b*d - a*c), 2.0*(c*d + a*b), a*a + d*d - b*b - c*c]]

    return mat


def produce_r_to_z_spline(cosmo, zmin=0.0, zmax=6.0):
    
    zs = linspace(zmin, zmax, 400)
    rs = cosmo.comoving_distance(zs)

    return interp1d(rs, zs, fill_value="extrapolate")


def compute_observer_position(Ly, Lz, zmin, phi_fov, theta_fov, cosmo):
    """
    Compute the location of the observer wrt to a simulation
    box of Lx, Ly, Lz in size. Placing the observer a sufficient
    distance for zmin and phi_fov and theta_fov to fit in the box
    
    Parameters
    ----------
    Lx, Ly : floats
        boxsize in Mpc
    zmin : float
        minimum redshift
    phi_fov, theta_fov : floats
        ra and dec field of view
    cosmo : astropy cosmology object 

    Returns
    -------
    x, y, z : float
        the position of the observer in Mpc/h
    """
    y = Ly/2.0
    z = Lz/2.0

    rmin = cosmo.comoving_distance(zmin)
    x = -1.0*rmin*cos(deg2rad(theta_fov/2.0))*cos(deg2rad(phi_fov/2.0))

    return x.value, y, z

def compute_ra_dec_z(table, racen, deccen, ra_fov, dec_fov, zmin, cosmo, debug=False, lambda_=1215.67):
    """
    Add RA and Dec to the catalogue in Table

    """    
    # Convert x,y,z to this cosmology 
    h = cosmo.h
    x = table['xcart']/h
    y = table['ycart']/h
    z = table['zcart']/h

    vvec = array([table['vx'], table['vy'], table['vz']])

    # compute a position for the observer 
    xearth, yearth, zearth = compute_observer_position(max(y), max(z), zmin, 1.1*ra_fov, 1.1*dec_fov, cosmo)
    print("Putting observer at:")
    print(xearth, yearth, zearth)
    
    # distances from observer
    pos = array([array(x) - xearth, array(y) - yearth, array(z) - zearth])
    Rorig = sqrt(pos[0]*pos[0] + pos[1]*pos[1] + pos[2]*pos[2])
    vlos = einsum('ij,ij->j', pos, vvec)/Rorig
   
    #print(vvec[:,0], pos[:,0], Rorig[0], vlos[0])

    # in this coordinate frame (0,0) is the ra, dec center. Do a rotation to get this in the right place
    mat1 = rotation_matrix(racen, [0, 0, 1]) # ra
    mat2 = rotation_matrix(-1.0*deccen, dot(mat1, [0, 1, 0])) # dec

    rpos = dot(mat2, dot(mat1, pos)) # does not commute
    
    if debug:
        table['vlos'] = vlos
        table['xrot'] = rpos[0]
        table['yrot'] = rpos[1]
        table['zrot'] = rpos[2]
        table['xdiff'] = pos[0]
        table['ydiff'] = pos[1]
        table['zdiff'] = pos[2]
    
    R = sqrt(rpos[0]*rpos[0] + rpos[1]*rpos[1] + rpos[2]*rpos[2]) 
    if any(abs(R - Rorig) > 0.01):
        raise Exception("Error! Rotation may have changed distances!")
    
    
    table["ra_unrot"] = rad2deg(arctan2(pos[1], pos[0])) % 360.0
    table["dec_unrot"] = rad2deg(arcsin(pos[2]/R))
    table["ra"] = rad2deg(arctan2(rpos[1], rpos[0])) % 360.0
    table["dec"] = rad2deg(arcsin(rpos[2]/R))
    table["rdist"] = R

    # convert distances to redshift - the real redshift of the line
    zfunc = produce_r_to_z_spline(cosmo)
    table["zreal_true"] = zfunc(table["rdist"])
    table["z_true"] = table["zreal"] + (1.0 + table["zreal"])*vlos/(const.c.to('km/s').value)
  
    # convert to a redshift that would be measured if assuming LAE (same for real LAE)
    table["zreal"] = (1.0 + table["zreal"])*lambda_/1215.67 - 1.0
    table["z"] = (1.0 + table["z_true"])*lambda_/1215.67 - 1.0

#@profile
def main():    
    DEBUG = True
    
    #
    # Read in the arguments and parse them
    #
    parser = argparse.ArgumentParser(description="Convert a lognormal catalogue to simhetdex")
    parser.add_argument('file', type=str, help="The lognormal file (xyz in units of Mpc/h")
    parser.add_argument('out', type=str, help="The output file")
    parser.add_argument('--debug', action='store_true', help="Output debugging info into catalogue")
    parser.add_argument('--const-n', default=-1.0, type=float, help="If positive value passed, degrade catalogue "
                                                                    " to that number density (default -1)")

    parser.add_argument('--det-frac-z', help="File containing fraction detected as a function"
                        " of redshift. Suppresses normal output, goes direct to xi2d style catalogue", 
                        type=str, default=None)
    parser.add_argument('--seed', type=int, help="A seed for the random number generator (otherwise seed chosen by numpy)", default=None)

    parser.add_argument('--ra-fov', default=42.0, type=float, help="Field of view in RA direction (default is 42 for full HETDEX)")
    parser.add_argument('--dec-fov', default=7.0, type=float, help="Field of view in RA direction (default is 7 for full HETDEX)")
    parser.add_argument('--racen', default=195.0, type=float, help="RA of field center (default 195.0 for HETDEX)")

    parser.add_argument('--deccen', default=53.0, type=float, help="DEC of field center (default -53.0 for HETDEX)")
    parser.add_argument('--to-xi2d', action='store_true', help="Output an ascii file ready to be fed to Ariel's xi2d code")
    parser.add_argument('--ascii-out', action='store_true', help="Similar output to to-xi2d flag, but with additional information. Also ascii.")

    parser.add_argument('--line', default="LAE", choices=["LAE", "OII"])

    args = parser.parse_args()

    # FOV size
    ra_fov = args.ra_fov
    dec_fov = args.dec_fov

    zmin = 1.8785
    zmax = 3.5
    
    with open(args.file, 'rb') as fp:
        header = getheader(fp, extname="lognormal")
    
    # compute volume in h^-1 units
    Lx = header['Lx']
    Ly = header['Ly']
    Lz = header['Lz']
    volume = Lx*Ly*Lz

    table = Table.read(args.file, format='fits')
 
    # Define cosmology. Get it from simhetdex 
    cosmo = get_cosmology()
    h = cosmo.h    

    # XXX Add CIII (?) lambda (according to SDSS): 1908.734 A 
    if args.line == "LAE":
        lambda_ = 1215.67
        lassigner = get_luminosity_assigner(h=cosmo.h, rseed=args.seed)
    elif args.line == "OII":
        lambda_ = 3727.3
        lassigner = get_luminosity_assigner_oii(h=cosmo.h, rseed=args.seed)
    else:
        raise Exception("Unrecognized option!")

    # Generate RA and Dec and redshift, rescale min redshift to account for line that's not LAE
    zmin_true = (zmin + 1.0)*(lambda_/1215.67) - 1.0
    zmax_true = (zmax + 1.0)*(lambda_/1215.67) - 1.0
    print("Computed zmin_true: {:f} and zmax_true: {:f}".format(zmin_true, zmax_true))
    compute_ra_dec_z(table, args.racen, args.deccen, ra_fov, dec_fov, zmin_true, cosmo, lambda_=lambda_,
                     debug=args.debug)
 
    # Compute density of objects in lognormal simulation
    ngals_tot = 1.0*len(table['xcart'])
    print(ngals_tot, volume)
    nsim = ngals_tot/volume # this is in h^-1 units
    print("NSIM h=1 {:f}".format(nsim))
    # smaller h -> bigger universe -> smaller n
    nsim *= cosmo.h*cosmo.h*cosmo.h # now in correct units for this cosmology
    print("Computed simulated number density of {:f}".format(nsim))
    
    # apply redshift window (in LAE space) 
    print("Applying redshift window")
    table = table[(table["z"] >= zmin) & (table["z"] <= zmax)]

    # cut out HETDEX field, add a 10% extra area for astrometry issues XXX need to cut out properly later
    print("Cutting out broad shape of HETDEX field")
    table = table[(table["ra_unrot"] >= 360.0 - 1.1*ra_fov/2.0) | (table["ra_unrot"] <= 1.1*ra_fov/2.0)]
    table = table[(table["dec_unrot"] <= 1.1*dec_fov/2.0) & (table["dec_unrot"] >= -1.1*dec_fov/2.0)]
    
    # reject objects to achieve the desired number density
    if args.const_n > 0:  
        const_n = args.const_n*cosmo.h*cosmo.h*cosmo.h # now in correct units for this cosmology
        ratio = const_n/nsim
        if ratio > 1.0:
            raise Exception("Not enough points in catalogue for requested n density!")
        sel = rand.uniform(low=0.0, high=1.0, size=len(table)) < ratio
    else:
        sel = lassigner.return_set_with_correct_ndensity(table["zreal"], nsim, 
                                                         det_frac_v_z=args.det_frac_z)
    table = table[sel]
   
    if args.det_frac_z is None:

        # assign luminosities if needed
        print("Assigning luminosities. This is really SLOW")
        # cast to float to free up memory
        table["L"] = array(lassigner.random_ls(table["zreal"]), dtype=float)
        
        # assign flux - NB this needs to be the real distance!
        Ldist = array(cosmo.luminosity_distance(table["zreal"]).to('cm'), dtype=float)
        table["Ldist"] = Ldist
        table["flux"] = table["L"]/(4.0*pi*Ldist*Ldist)
 
    # add an ID and a flux
    table["ID"] = arange(len(table["ra"]))
    table["lambda"] = 1215.7
 
    # compute number density
    lassigner_h1 = get_luminosity_assigner(h=1.0)

    # set on observed redshift 
    if args.det_frac_z:
        table["ndens"] = lassigner_h1.n_with_completeness(table["z"], 
                                                          det_frac_v_z=args.det_frac_z)

    # suppress normal output -> straight to Xi2d
    if args.to_xi2d:
        with open(args.out, 'w') as fp:
            fp.write(str(len(table)) + "\n")
        
            table_short = Table([table["ra"], table["dec"], table["z"]])

            table_short["ndens"] = table["ndens"]
            table_short["weight1"] = ones(len(table), dtype=float)
            table_short["weight2"] = table_short["weight1"]
            table_short["weight3"] = table_short["weight1"]

            table_short.write(fp, format="ascii.no_header", formats={'ra' : "{:9.6f}", 
                                                                     'dec': "{:9.6f}",
                                                                     'z' : "{:7.6f}",
                                                                     'weight1' : "{:2.1f}",
                                                                     'weight2' : "{:2.1f}",
                                                                     'ndens' :   "{:6.5f}", 
                                                                     'weight3' : "{:2.1f}"
                                                                      })

    elif args.ascii_out:

        table_short = Table([table["ra"], table["dec"], table["z"], table["L"], table["flux"], table["ID"]])
        table_short.write(args.out, format='ascii.commented_header')

    else:

        table.write(args.out, format='ascii')


if __name__ == '__main__':
    main()

