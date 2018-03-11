"""

Create an array with the expected number density
of HETDEX detections 

AUTHOR: Daniel Farrow 2018 (MPE)

"""
import numpy as np
from simcat.universe import get_luminosity_assigner_oii 
from simcat.universe import get_luminosity_assigner, get_ew_assigner

la_oii = get_luminosity_assigner_oii(h=1.0)
x_oii, n_oii = la_oii.return_n_x_arrays(0.01, 0.6, bins=2000) 

# add 10% extra to be safe
np.savetxt('oii_ndens_flim_6e-18_ciarevol.txt', np.transpose([x_oii, 1.1*np.array(n_oii)]))

ew_lae = get_ew_assigner("lae_gr17") 
la_lae = get_luminosity_assigner(h=1.0, ew_assigner=ew_lae)
x_lae, n_lae = la_lae.return_n_x_arrays(1.5, 3.6, bins=6000) 

# add 10% extra to be safe
np.savetxt('lae_ndens_flim_6e-18_ewcorr_lae_gr17.txt', np.transpose([x_lae, 1.1*np.array(n_lae)]))

# Combined number density
# x = np.concatenate((x_oii, x_lae))
# n = np.concatenate((n_oii, n_lae))
