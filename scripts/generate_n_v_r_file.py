"""

Create an array with the expected number density
of HETDEX detections 

AUTHOR: Daniel Farrow 2018 (MPE)

"""

import numpy as np
#from simcat.universe import get_luminosity_assigner_oii 
#from simcat.universe import get_luminosity_assigner, get_ew_assigner, get_cosmology
from configparser import ConfigParser
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from line_classifier.misc.tools import generate_cosmology_from_config
from simcat.luminosity_assigner import LuminosityAssigner

cfg = ConfigParser()
cfg.read("common_configuration_stuff/lae_universe.cfg")

cosmo = generate_cosmology_from_config(cfg)

la_oii = LuminosityAssigner.from_config(cfg, "OII_LF")
x_oii, n_oii = la_oii.return_n_x_arrays(0.01, 0.6, bins=2000) 

# Add a bookend to avoid interpolation issues
x_oii_end = cosmo.comoving_distance(2.0)
x_oii = np.append(x_oii, x_oii_end)
n_oii = np.append(n_oii, n_oii[-1])

# add 10% extra to be safe
#np.savetxt('oii_ndens_flim_6e-18_ciarevol.txt', np.transpose([x_oii, 1.1*np.array(n_oii)]))


ew_lae = EquivalentWidthAssigner.from_config(cfg, "LAE_EW") 
la_lae = LuminosityAssigner.from_config(cfg, "LAE_LF", ew_assigner=ew_lae)
x_lae, n_lae = la_lae.return_n_x_arrays(1.5, 3.6, bins=6000) 

# Add a bookends to avoid interpolation issues
x_lae_end = cosmo.comoving_distance(20.0).value
x_lae = np.append(x_lae, x_lae_end)
n_lae = np.append(n_lae, n_lae[-1])

x_lae_start = cosmo.comoving_distance(0.5).value
x_lae = np.insert(x_lae, 0, x_lae_start)
n_lae = np.append(n_lae, n_lae[0])

# add 10% extra to be safe
#np.savetxt('lae_ndens_flim_3e-18_ewcorr_lae_gr17.txt', np.transpose([x_lae, 1.1*np.array(n_lae)]))

#np.savetxt('lae_ndens_flim_6e-18_noew_lae_cia_noev.txt', np.transpose([x_lae, 1.1*np.array(n_lae)]))

zs = np.linspace(1.5, 3.6, 6000)
zs = np.insert(0.5, 0, zs)
zs = np.append(zs, 20.0)

np.savetxt('lae_ndens_test.txt', np.transpose([np.array(x_lae), 1.1*np.array(n_lae)]))
# Combined number density
# x = np.concatenate((x_oii, x_lae))
# n = np.concatenate((n_oii, n_lae))
