"""

Add LAE/OII probability to to an existing catalogue

"""

import argparse
from numpy import array
from astropy.table import Table
from simcat.bayesian_ariel_style import source_prob


parser = argparse.ArgumentParser(description="Add P(LAE) to a catalogue")
parser.add_argument("filename", help="Name of file to add P(LAE) to")
parser.add_argument("ofilename", help="Name of file to output to")
parser.add_argument("--h0", help="H(z=0)/100", default=1.0)
opts = parser.parse_args()


# Other emission lines to include, set to None to not use this
addl_el_names = ["NeIII", "H_beta", "OIII4959", "OIII5007"]

table = Table.read(opts.filename)

# Prepare suitable lists of the flux of other emission lines
# and their names
if type(addl_el_names) != type(None):
    addl_fluxes = array([table[x] for x in addl_el_names])
    addl_fluxes_error = array([table[x + "_ERROR"] for x in addl_el_names])
else:
    addl_fluxes = None
    addl_fluxes_error = None

#ewerr_save = table["EW_ERR"]
table["EW_ERR"] = 0
table["PLAE"], table["nlae"], table["noii"], table["PLAE_lum"], table["PLAE_ew"], table["PLAE_lines"]  = source_prob(table["ra"], table["dec"], table["z"], table["FLUX_OBS"], table["flux"], 
                                                                                                                     table["FLUX_ERR"], table["EW_OBS"], table["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                                                                                                     addl_fluxes_error, addl_el_names, "../common_configuration_stuff/Line_flux_limit_5_sigma_baseline.dat", h=opts.h0, 
                                                                                                                     malmquist_file = None, extended_output=True)
#table["EW_ERR"] = ewerr_save 

table.write(opts.ofilename)
