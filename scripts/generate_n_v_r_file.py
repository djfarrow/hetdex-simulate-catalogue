"""

Create an array with the expected number density
of HETDEX detections 

AUTHOR: Daniel Farrow 2018 (MPE)

"""
import numpy as np
from simcat.universe import get_luminosity_assigner_oii 
from simcat.universe import get_luminosity_assigner

la_oii = get_luminosity_assigner_oii(h=1.0)
x_oii, n_oii = la_oii.return_n_x_arrays(0.001, 1.0, bins=2000) 

# add 10% extra to be safe
np.savetxt('oii_ndens_flim_1e-18.txt2', np.transpose([x_oii, 1.1*np.array(n_oii)]))

la_lae = get_luminosity_assigner(h=1.0)
x_lae, n_lae = la_lae.return_n_x_arrays(1.0, 4.0, bins=6000) 

# add 10% extra to be safe
np.savetxt('lae_ndens_flim_1e-18.txt2', np.transpose([x_lae, 1.1*np.array(n_lae)]))

# Combined number density
x = np.concatenate((x_oii, x_lae))
n = np.concatenate((n_oii, n_lae))

#np.savetxt('oii_and_lae_ndens_flim_1e-18.txt2', np.transpose([x, 1.1*np.array(n)]))
