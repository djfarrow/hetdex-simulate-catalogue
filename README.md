# HETDEX simulated catalogues

This code is used for the HETDEX galaxy survey to

1. Post-process lognormal mock catalogues to add realistic HETDEX properties, as used in [Farrow et al 2021](https://ui.adsabs.harvard.edu/abs/2021MNRAS.507.3187F/abstract)
2. Generate random catalogues for measuring correlation functions of real and simulated HETDEX catalogues. It uses the API based detection model, rather than direct source simulations

## Column Info

* xcart, ycart, zcart: coordinates from the simulation - ignore [Mpc/h]
* vx, vy, vz: Simulation velocities [km/s] 
* ra, dec: Source location on sky [deg.]
* ra\_obs, dec\_obs: Source location that is observed with errirs [deg.]
* ra\_unrot, dec\_unrot: Source location if HETDEX was on the equator - ignore [deg.] 
* z: Observed (redshift space) source redshift assuming LAE 
* ndens: Number density in simulation before flux limit applied - ignore [Mpc^-3]
* ID: Unique source ID
* z\_realspace\_true: Real space, true redshift of the source
* z\_obs: Real space redshift with observational wavelength errors added
* z\_realspace: Observed real space redshift assuming LAE
* z\_redshift\_space\_true: Redshift space, true redshift of the source
* zoii: Observed (redshift space) source redshift assuming OII
* L : Input source luminosity [erg/s]
* flux: True, noise free source flux [erg/s/cm^2]
* E(B-V): The selective extinction from the SFD dustmaps at this position
* EXTINCTION: The fraction of flux extincted at the wavelength using Fitzpatrick (1999) model
* flux\_extincted: True, noise free source flux times EXTINCTION [erg/s/cm^2]
* FLUX\_OBS\_EXT, FLUX\_ERR\_EXT: Noisy observed flux and error with EXTINCTION [erg/s/cm^2]
* FLUX\_OBS, FLUX\_ERR: Extinction corrected, noisy observed flux and error [erg/s/cm^2]
* EW\_TRUE: True value of the observer frame equivalent width [AA]
* X\_fnu: True X-band continuum flux density assuming SDSS filters [ergs/s/cm^2/Hz]
* X\_fnu\_obs, X\_fnu\_err: Observed, noisy continuum flux density assuming SDSS filters [ergs/s/cm^2/Hz]
* LINE, LINE\_ERROR: Observed NeIII, OIII, etc.. emission line flux and error [erg/s/cm^2]
* g\_flambda, r\_flambda: Continuum flux density assuming SDSS filters in wavelength units [ergs/s/cm^2/A]
* EW\_OBS, EW\_ERR: Observed noisy equivalent width and error estimated assuming linear error propagation [A]
* PLAE: Posterior probability of the source being LAE given the data
* PLAE\_lum: Posterior probability of the source being LAE given the data ignoring EW and other emission lines
* PLAE\_ew: Posterior probability of the source being LAE given the data ignoring line flux and other emission lines
* PLAE\_lines: Posterior probability of the source being LAE given the data ignoring line flux and EW
