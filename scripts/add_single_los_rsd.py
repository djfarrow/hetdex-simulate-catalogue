"""

Add redshift space distortions to a 
cube assuming a single line of sight
and periodic boundary conditions. Output
ascii file readable by Ariel's code

AUTHOR: Daniel Farrow (MPE)


"""

import argparse
from configparser import ConfigParser
from numpy import zeros, linspace, interp, sqrt, einsum
from astropy.cosmology import z_at_value
from astropy.table import Table
import astropy.constants as const

from simcat.redshift_space import return_rsd_z
from line_classifier.misc.tools import generate_cosmology_from_config

def return_rsd_r(x, y, z, vx, vy, vz, zz):
    """
    Return RSD offset in Mpc/h units

    Parameters
    ----------
    x, y, z : array
        position wrt to observer
    vx, vy, vz : array
        velocity in km/s

    """
    pos = [x, y, z]
    vvec = [vx, vy, vz]    
    R = sqrt(pos[0]*pos[0] + pos[1]*pos[1] + pos[2]*pos[2])

    vlos = einsum('ij,ij->j', pos, vvec)/R

    print("aH from RSD cubes: {:f}".format(cosmo.H(zz)/(1.0 + zz)))

    return vlos*(1.0 + zz)/(cosmo.H(zz).value)



parser = argparse.ArgumentParser(description="Add RSD to cube, output xi2d style file")
parser.add_argument("config", help="Config file with cosmology")
parser.add_argument("fn", help="Filename of cube to convert")
parser.add_argument("fn_out", help="Filename of output file")
parser.add_argument("--lx", default=1230, type=float, help="x-axis length")
args = parser.parse_args()

# Read cosmology from config
config= ConfigParser()
config.read(args.config)
cosmo = generate_cosmology_from_config(config)

# Add RSD'ed x-axis coordinate
table = Table.read(args.fn)

# Test box size
max_ratio = max(table["xcart"])/args.lx
if max_ratio < 0.98 or max_ratio > 1.02:
    print("Warning! Check --lx parameter")


# Need to recompute redshifts assuming single LOS
#zbins = linspace(0.0, 5.0, 5000)
#rbins = cosmo.comoving_distance(zbins)

# Offset cubes so that range is over correct redshift
#offset = cosmo.comoving_distance(1.878).value
#zz = interp(table["zcart"] + offset, rbins, zbins)
# In Marta's cubes redshift fixed
#z = 1.0

# Fixed redshift for HETDEX cubes
zz=config.getfloat("General", "zmed")

print("Using redshift {:f} for the RSD".format(zz))


#zz_rs = return_rsd_z(table["xcart"], zeros(len(table)), zeros(len(table)),

#zz_rs = return_rsd_z(zeros(len(table)), zeros(len(table)), table["zcart"],
#                     table["vx"], table["vy"], table["vz"], zz)

#print(zz)
#print(min(zz), max(zz))

# Compute new coords 
#delta_z = zz_rs - zz
#cart_rs = table["zcart"] + delta_z*const.c.to('km/s').value/cosmo.H(zz).value 
cart_rs = table["zcart"] + return_rsd_r(zeros(len(table)), zeros(len(table)), table["zcart"],  table["vx"], table["vy"], table["vz"], zz)
#cart_rs = table["xcart"] + return_rsd_r(table["xcart"], zeros(len(table)), zeros(len(table)),  table["vx"], table["vy"], table["vz"], zz)

# Apply periodic boundary conditions to RSD coords
cart_rs[cart_rs > args.lx] = cart_rs[cart_rs > args.lx] - args.lx
cart_rs[cart_rs < 0] = cart_rs[cart_rs < 0] + args.lx

# Output Ariel-style file 
table_out = Table([table["xcart"], table["ycart"], table["zcart"], cart_rs], names=["xcart", "ycart", "zcart", "cart_rs"])

with open(args.fn_out, 'w') as fout:
    fout.write("{:d}\n".format(len(table_out)))
    table_out.write(fout, format='ascii.no_header')
