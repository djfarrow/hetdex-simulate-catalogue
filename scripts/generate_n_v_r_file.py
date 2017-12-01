import numpy as np
from simcat.universe import get_luminosity_assigner_oii 

z = np.linspace(0.0, 4.0, 10000)

la= get_luminosity_assigner_oii(h=1.0)
x, n = la.return_n_x_arrays(0.001, 4.0, bins=10000) 

# add 10% extra to be safe
np.savetxt('oii_ndens_flim_3e-17.txt', np.transpose([x, 1.1*np.array(n)]))
