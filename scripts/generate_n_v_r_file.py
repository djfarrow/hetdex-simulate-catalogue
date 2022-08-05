"""

Create an array with the expected number density
of HETDEX detections. Convert to Mpc/h units
to be ready to use with the lognormal code 

AUTHOR: Daniel Farrow 2018 (MPE)

"""

import numpy as np
#from simcat.universe import get_luminosity_assigner_oii 
#from simcat.universe import get_luminosity_assigner, get_ew_assigner, get_cosmology
from configparser import ConfigParser
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from line_classifier.misc.tools import generate_cosmology_from_config
from simcat.luminosity_assigner import LuminosityAssigner, ObservedLFAssigner

cfg = ConfigParser()
cfg.read("common_configuration_stuff/lae_universe_spring.cfg")

do_oii = False
do_lae = True


cosmo = generate_cosmology_from_config(cfg)

if do_oii:
    la_oii = LuminosityAssigner.from_config(cfg, "OII_LF")
    
    x_oii, n_oii = la_oii.return_n_x_arrays(cosmo, 0.01, 0.6, bins=2000) 

    x_oii = x_oii*cosmo.h
    n_oii = n_oii/(cosmo.h**3)
       
    # Add a bookend to avoid interpolation issues
    x_oii_end = cosmo.comoving_distance(2.0).value
    x_oii = np.append(x_oii, x_oii_end)
    n_oii = np.append(n_oii, n_oii[-1])
    
    # add 10% extra to be safe
    np.savetxt('oii_ndens_flim_4e-18_ciarevol.txt', np.transpose([x_oii, 1.1*np.array(n_oii)]))

if do_lae:

    if cfg.has_option("LAE_LF", "obs_lae_lf"):
        print("Using observed LAE LF") 
        la_lae = ObservedLFAssigner(cfg.get("LAE_LF", "obs_lae_lf"),
                                    cfg.getfloat("LAE_LF", "flim"), 
                                    cfg.getfloat("LAE_LF", "zmin"),
                                    cfg.getfloat("LAE_LF", "zmax"))
    else:
        ew_lae = EquivalentWidthAssigner.from_config(cfg, "LAE_EW") 
        ew_lae = None
        la_lae = LuminosityAssigner.from_config(cfg, "LAE_LF", ew_assigner=ew_lae)

    x_lae, n_lae = la_lae.return_n_x_arrays(cosmo, 1.5, 3.6, bins=6000) 
    x_lae = x_lae*cosmo.h
    n_lae = n_lae/(cosmo.h**3)
 
    print(n_lae[:10], n_lae[-10:])   
 
    # Add a bookends to avoid interpolation issues
    x_lae_end = cosmo.comoving_distance(20.0).value
    x_lae = np.append(x_lae, x_lae_end)
    n_lae = np.append(n_lae, n_lae[-1])
   
     
    x_lae_start = cosmo.comoving_distance(0.5).value
    # used to be a bug here, but shouldn't effect the results
    # as incorrect n-density tracked through
    # and dealt with by down sampling later.
    x_lae = np.insert(x_lae, 0, x_lae_start)
    n_lae = np.insert(n_lae, 0, n_lae[0])
    

    # add 10% extra to be safe
    np.savetxt('lae_ndens_flim_{:2.1e}_obs.txt'.format(cfg.getfloat("LAE_LF", "flim")), 
               np.transpose([x_lae, 1.1*np.array(n_lae)]))
    
    # Combined number density
    # x = np.concatenate((x_oii, x_lae))
    # n = np.concatenate((n_oii, n_lae))
