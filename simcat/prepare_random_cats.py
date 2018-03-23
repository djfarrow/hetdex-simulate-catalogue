"""

Generate a random catalogue

AUTHOR: Daniel Farrow (MPE) 


"""

from __future__ import print_function, absolute_import

import argparse
import gc
from numpy import sqrt, pi, cbrt, array, histogram
from numpy.random import uniform
from astropy.table import Table
from simcat.prepare_lognormal_cats import produce_r_to_z_spline
from simcat.universe import get_cosmology, get_luminosity_assigner
from simcat.generate_snrs_from_flim_curve import read_flim_file, generate_snr_values

# decided against this as might imprint LSS into randoms
##def return_set_with_specified_density(z, ndensity_file, norm_dens=False):
#    """
#    Return an array with true or false, that can be
#    used to select a sample with a certain number of sources
#    in redshift bins
#
#    Parameters
#    ----------
#    z : array
#        array of redshifts 
#    ndensity_file : str
#        filename of file containing redshift, number, error
#        columns
#    norm_dens : bool
#        normalize the density file, to achieve a
#        certain relative density
#    """
#
#    if ndensity_file:
#        table = Table.read(ndensity_file)
#        detfrac_z_func = interp1d(table["redshift"], table["n"], 
#                                  fill_value=0, bounds_error=False)
#     
#    # generate histogram bins
#    bins = linspace(1.5, 3.5, 800)
#    bcens = 0.5*(bins[1:] + bins[0:-1])
#
#    # Work out what fraction to keep
#    hist = histogram(z, bins=bins)[0]
#    indices = digitize(z, bins=bins)
#    if norm_dens:
#        norm = max(hist)/max(table["n"])
#    else:
#        norm = 1.0
#
#    ratios = detfrac_z_func(bcens)/(hist*norm)
#
#    # Keep that fraction
#    rs = uniform(size=len(z))
#    keep = 



def generate_redshifts(zmin, zmax, cosmo, size):
    """ 
    Generate redshifts uniform in the cube root of comoving distance 

    TODO - Generate from n-density file instead of uniform in r

    """

    zfunc = produce_r_to_z_spline(cosmo)

    # compute random distances and redshifts
    r3min = cosmo.comoving_distance(zmin)*cosmo.comoving_distance(zmin)*cosmo.comoving_distance(zmin)
    r3max = cosmo.comoving_distance(zmax)*cosmo.comoving_distance(zmax)*cosmo.comoving_distance(zmax)

    r3 = uniform(r3min.value, r3max.value, size=size)
  
    rdist = cbrt(r3)
    z = zfunc(rdist)

    return rdist, z

def process_catalogue(table, lower, upper, zmin, zmax, cosmo, args, flux_limits, snr_lim=4.5):
    """ Generate the randoms """

    stable = table[lower:upper]

    # Random redshifts
    stable["rdist"], stable["z"] = generate_redshifts(zmin, zmax, cosmo, len(stable))

    # Get number with correct RELATIVE ndensity as function of z
    lassigner = get_luminosity_assigner(h=cosmo.h)

    sel = lassigner.return_set_with_correct_ndensity(array(stable["z"]), 1.0, norm_dens=True, 
                                                     det_frac_v_z=args.det_frac_z)

    stable = stable[sel]
 
    # now compute luminosities and fluxes
    stable["L"] = lassigner.random_ls(stable["z"])
    Ldist = cosmo.luminosity_distance(stable["z"]).to('cm')
    #stable["Ldist"] = Ldist
    stable["flux"] = stable["L"]/(4.0*pi*Ldist*Ldist)
    #stable["lambda"] = 1215.7 

   
    if not args.det_frac_z:
        # Add SNR
        print("Generating SNR values")
        stable["SNR"], stable["SNR_OBS"], stable["FLUX_OBS"] = generate_snr_values(flux_limits, stable["z"], stable["flux"])
        sel = stable["SNR"] > snr_lim
        stable = stable[sel]
 
    if args.nsplit > 1:
        stable.write(args.out + '{:f}_{:d}.fits'.format(snr_lim, n))
    else:
        stable.write(args.out + '{:f}.fits'.format(snr_lim))

    del stable
    gc.collect()

def main(args=None):
    # Read in the arguments and parse them
    #
    parser = argparse.ArgumentParser(description="Convert a Mangle ransack catalogue to simhetdex")
    parser.add_argument('file', type=str, help="The ransack catalogue (ascii format)")
    parser.add_argument('flux_limits', type=str, help="The flux limits file")
    parser.add_argument('out', type=str, help="The output file")
    parser.add_argument('--fits', help="Input file in FITs format", action="store_true")
    parser.add_argument('--add-self-error', type=float, default=-1.0, help="If positive, add a random error to the depth estimate")
    parser.add_argument('--det-frac-z', type=str, help="File containing fraction of detected sources as a function of z",
                        default=None)
    parser.add_argument('--nsplit', type=int, help="Number of sub catalogues to split the randoms into", default=1)
    args = parser.parse_args(args=args)
    
    # get the cosmology of the simulation
    cosmo = get_cosmology()
    zmin = 1.8785
    zmax = 3.5
    
    # open the randoms file from ransack
    if not args.fits:
        table = Table.read(args.file, format='ascii', names=['ra', 'dec', 'ID'], data_start=2)
    else:
        table = Table.read(args.file)    

    ntot = len(table)
    ssize = int(ntot/args.nsplit) + 1 # Make bigger and compensate by smaller last sample
   
    # Load flux limit file 
    flux_limits = read_flim_file(args.flux_limits)

    # output new table in chunks
    for n in range(args.nsplit):
        lower = ssize*n
        upper = min(ssize*(n + 1), ntot)
        process_catalogue(table, lower, upper, zmin, zmax, cosmo, args, flux_limits, n)

if __name__ == "__main__":
    main()

    
