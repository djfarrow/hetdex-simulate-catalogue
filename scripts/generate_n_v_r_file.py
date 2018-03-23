"""

Create an array with the expected number density
of HETDEX detections 

AUTHOR: Daniel Farrow 2018 (MPE)

"""
import numpy as np
from simcat.universe import get_luminosity_assigner_oii 
from simcat.universe import get_luminosity_assigner, get_ew_assigner, get_cosmology

cosmo = get_cosmology(h=1.0)

la_oii = get_luminosity_assigner_oii(h=1.0)
x_oii, n_oii = la_oii.return_n_x_arrays(0.01, 0.6, bins=2000) 

# Add a bookend to avoid interpolation issues
x_oii_end = cosmo.comoving_distance(2.0)
x_oii = np.append(x_oii, x_oii_end)
n_oii = np.append(n_oii, n_oii[-1])

# add 10% extra to be safe
#np.savetxt('oii_ndens_flim_6e-18_ciarevol.txt', np.transpose([x_oii, 1.1*np.array(n_oii)]))

ew_lae = get_ew_assigner("lae_gr17") 
la_lae = get_luminosity_assigner(h=1.0, ew_assigner=ew_lae)
x_lae, n_lae = la_lae.return_n_x_arrays(1.5, 3.6, bins=6000) 

# Add a bookends to avoid interpolation issues
x_lae_end = cosmo.comoving_distance(20.0)
x_lae = np.append(x_lae, x_lae_end)
n_lae = np.append(n_lae, n_lae[-1])

x_lae_start = cosmo.comoving_distance(1.0)
x_lae = np.insert(x_lae, 0, x_lae_start)
n_lae = np.append(n_lae, n_lae[0])

# add 10% extra to be safe
np.savetxt('lae_ndens_flim_6e-18_ewcorr_lae_gr17_leung_cosmo.txt', np.transpose([x_lae, 1.1*np.array(n_lae)]))

#np.savetxt('lae_ndens_flim_6e-18_noew_lae_cia_noev.txt', np.transpose([x_lae, 1.1*np.array(n_lae)]))
# Combined number density
# x = np.concatenate((x_oii, x_lae))
# n = np.concatenate((n_oii, n_lae))
