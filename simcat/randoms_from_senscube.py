from __future__ import print_function, absolute_import

import argparse
from os.path import basename
from numpy import cos, deg2rad, pi, zeros, array
from numpy.random import uniform, seed
from astropy.table import Table
from pyhetdex.selfunc.sensitivity_cube import SensitivityCube
from simcat.universe import get_cosmology, get_luminosity_assigner
from simcat.prepare_random_cats import generate_redshifts
from simcat.extinction_wrapper import extinction_at_position 

def generate_randoms_for_cube(scube, n_at_equator, name=None):
    """
    Generate randoms across an IFU and
    compute detected fraction from
    sensitivity cube

    Parameters
    ----------
    scube : pyhetdex.selfunc.sensitivity_cube:SensitivityCube
        a sensitivity cube for the IFU
    n_at_equator : float
        number of randoms for IFU at equator 
        (multiply by cos(dec))
    """
    table = Table()
    
    # Compute appropriate number for dec
    dec = scube.wcs.to_header()["CRVAL2"] 
    number = int(n_at_equator*cos(deg2rad(dec)))

    # Generate redshifts and wavelengths
    cosmo = get_cosmology()
    zmin = 1.8785
    zmax = 3.5
    rdist, table["z"] = generate_redshifts(zmin, zmax, cosmo, number)
    table["lambda"] = (table["z"] + 1.0)*1215.67
    
    # Generate randoms in pixel coords
    x = uniform(0, scube.f50vals.shape[2] - 1, size=number)
    y = uniform(0, scube.f50vals.shape[1] - 1, size=number)
    coords = scube.wcs.all_pix2world(x, y, zeros(len(x)), 0)
    table["ra"] = coords[0]
    table["dec"] = coords[1]

    # Generate luminosities
    lassigner = get_luminosity_assigner()
    table["L"] = lassigner.random_ls(table["z"])
    Ldist = cosmo.luminosity_distance(table["z"]).to('cm')
    table["flux_noext"] = table["L"]/(4.0*pi*Ldist*Ldist)
 
    # Add extinction 
    table["EBV"], ext = extinction_at_position(table["ra"], table["dec"], table["lambda"])
    table["flux"] = table["flux_noext"]*ext
 
    # Ensure correct relative ndensity
    sel = lassigner.return_set_with_correct_ndensity(array(table["z"]), 1.0, norm_dens=True)
    table = table[sel]
 
    table["detfrac"] = scube.return_completeness(table["flux"], table["ra"], table["dec"], 
                                                 table["lambda"]) 

    table["detected"] = (table["detfrac"] > uniform(0, 1.0, size=len(table)))

    # Add optional name
    if name:
        table["SHOT_NAME"] = name

    return table

def parse_fleming_alpha_file(name, fn):
    """
    Parse the Fleming file

    Parameters
    ----------
    name : str
        Name to look up the alphas
    fn : str
        Filename of alphas
    """
    table = Table.read(fn, format='ascii')
    line = table[table["shot"] == name]

    wls = []
    alphas = []
    for col in line.colnames:
        if "a" in col:
            wls.append(float(col.split("_")[1]))
            alphas.append(line[col][0])

    return wls, alphas

def main(args=None):

    parser = argparse.ArgumentParser(description="Generate randoms for selfunc cube")
    parser.add_argument('--number', type=int, default=50000, 
                        help="Number to generate for IFU at dec=0, 1% detected")
    parser.add_argument('fn', type=str, help="Filename of selection function cube")
    parser.add_argument('alpha_file', type=str, help="Filename with alphas")
    parser.add_argument('fout', type=str, help="Output filename")
    parser.add_argument('--detonly', action="store_true", help="Only output detected sources")

    opts = parser.parse_args()

    # get the alpha values
    name = opts.fn.split("_")[0]
    wls, alphas = parse_fleming_alpha_file(name, opts.alpha_file)
 
    print(wls, alphas)

    # Generate the randoms
    scube = SensitivityCube(opts.fn, wls, alphas) 
    rtable = generate_randoms_for_cube(scube, opts.number, name=basename(opts.fn))

    # Remove undetected sources
    if opts.detonly:
        rtable = rtable[rtable["detected"]]

    rtable.write(opts.fout)

if __name__ == "__main__":
    main()

