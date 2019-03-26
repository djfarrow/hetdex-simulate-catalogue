"""

Add redshift space distortions to a 
cube assuming a single line of sight
and periodic boundary conditions. Output
ascii file readable by Ariel's code

AUTHOR: Daniel Farrow (MPE)


"""

import argparse
from configparser import ConfigParser
from numpy import zeros, linspace, interp
from astropy.cosmology import z_at_value
from astropy.table import Table
from simcat.redshift_space import return_rsd_z
from line_classifier.misc.tools import generate_cosmology_from_config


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
zbins = linspace(0.0, 5.0, 5000)
rbins = cosmo.comoving_distance(zbins)
zz = interp(table["xcart"], rbins, zbins)

zz_rs = return_rsd_z(table["xcart"], zeros(len(table)), zeros(len(table)),
                     table["vx"], table["vy"], table["vz"], zz)
xcart_rs = cosmo.comoving_distance(zz_rs).value

# Apply periodic boundary conditions to RSD coords
xcart_rs[xcart_rs > args.lx] = xcart_rs[xcart_rs > args.lx] - args.lx
xcart_rs[xcart_rs < 0] = xcart_rs[xcart_rs < 0] + args.lx

# Output Ariel-style file 
table_out = Table([table["xcart"], table["ycart"], table["zcart"], xcart_rs])

with open(args.fn_out, 'w') as fout:
    fout.write("{:d}\n".format(len(table_out)))
    table_out.write(fout, format='ascii.no_header')
