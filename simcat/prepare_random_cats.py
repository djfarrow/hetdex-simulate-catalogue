"""

Generate a random catalogue

AUTHOR: Daniel Farrow (MPE) 


"""

from __future__ import print_function, absolute_import

import argparse
import ConfigParser
import gc
from numpy import sqrt, pi, cbrt, array, histogram
from numpy.random import uniform
from astropy.table import Table
from simcat.prepare_lognormal_cats import produce_r_to_z_spline, add_equivalent_width_and_els

from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from line_classifier.misc.tools import generate_cosmology_from_config
from line_classifier.probs.classification_prob import source_prob

from simcat.luminosity_assigner import LuminosityAssigner
from simcat.generate_snrs_from_flim_curve import read_flim_file, generate_snr_values
from simcat.continuum_gen import Filter, ContinuumGenerator, add_noise_to_emission_lines
from simcat.imaging import ImagingSurvey 
from simcat.extinction_wrapper import extinction_at_position


# decided against this as might imprint LSS into randoms
##def return_set_with_specified_density(z, ndensity_file, norm_dens=False):
#    """
#    Return an array with true or false, that can be
#    used to select a sample with a certain number of sources
#    in redshift bins
#
#    Parameters
#    ----------
#    z : array
#        array of redshifts 
#    ndensity_file : str
#        filename of file containing redshift, number, error
#        columns
#    norm_dens : bool
#        normalize the density file, to achieve a
#        certain relative density
#    """
#
#    if ndensity_file:
#        table = Table.read(ndensity_file)
#        detfrac_z_func = interp1d(table["redshift"], table["n"], 
#                                  fill_value=0, bounds_error=False)
#     
#    # generate histogram bins
#    bins = linspace(1.5, 3.5, 800)
#    bcens = 0.5*(bins[1:] + bins[0:-1])
#
#    # Work out what fraction to keep
#    hist = histogram(z, bins=bins)[0]
#    indices = digitize(z, bins=bins)
#    if norm_dens:
#        norm = max(hist)/max(table["n"])
#    else:
#        norm = 1.0
#
#    ratios = detfrac_z_func(bcens)/(hist*norm)
#
#    # Keep that fraction
#    rs = uniform(size=len(z))
#    keep = 



def generate_redshifts(zmin, zmax, cosmo, size):
    """ 
    Generate redshifts uniform in the cube root of comoving distance 

    TODO - Generate from n-density file instead of uniform in r

    """

    zfunc = produce_r_to_z_spline(cosmo)

    # compute random distances and redshifts
    r3min = cosmo.comoving_distance(zmin)*cosmo.comoving_distance(zmin)*cosmo.comoving_distance(zmin)
    r3max = cosmo.comoving_distance(zmax)*cosmo.comoving_distance(zmax)*cosmo.comoving_distance(zmax)

    r3 = uniform(r3min.value, r3max.value, size=size)
  
    rdist = cbrt(r3)
    z = zfunc(rdist)

    return rdist, z

def process_catalogue(config, table, lower, upper, zmin, zmax, cosmo, args, flux_limits, lassigner, ew, c_gen, lambda_, 
                      im_survey, addl_el_names, n, snr_lim=5.0):
    """ 
    Generate the randoms 
 
    Parameters
    ----------
    config : 
        configuration object
    table : astropy.table:Table
        table of ransack randoms
    lower, upper : int
        range of the table to
        consider
    zmin, zmax : float
        redshift range
    cosmo : astropy.cosmology
        cosmology object
    args : dict
        dictionary of arguments
    flux_limits : callable
        the flux limit function
    lassigner : LuminosityAssigner
        object to generate luminosities
    ew : EquivalentWidth
       object to assign equivalent wigths
    c_gen : 
       continuum generator object
    lambda_ : float
       TRUE rest wavelength of the 
       chosen emission line (different
       from prepare_lognormal code!)
    im_survey : ImagingSurvey
       class to give flux limit of
       broad-band imaging
    addl_el_names : list
       list of names of emission lines
    n : int
       number to append to output catalogue
       filename
    snr_lim : float (Optional)
       the SNR limit of the survey
    
    """

    stable = table[lower:upper]

    # Random redshifts
    stable["rdist"], stable["z_realspace_true"] = generate_redshifts(zmin, zmax, cosmo, len(stable))

    # Realspace stuff
    lambda_lae = config.getfloat("wavelengths", "LAE") 
    lambda_oii = config.getfloat("wavelengths", "OII")
    stable['z_realspace'] = (stable['z_realspace_true'] + 1.0)*(lambda_/lambda_lae) - 1.0

    # Redshift space stuff
    stable['z_redshift_space_true'] = stable["z_realspace_true"]
    stable['zoii'] = (stable['z_redshift_space_true'] + 1.0)*(lambda_/lambda_oii) - 1.0
    stable['z'] = (stable['z_redshift_space_true'] + 1.0)*(lambda_/lambda_lae) - 1.0

    # Get number with correct RELATIVE ndensity as function of z
    sel = lassigner.return_set_with_correct_ndensity(array(stable["z_realspace_true"]), 1.0, norm_dens=True, 
                                                     det_frac_v_z=args.det_frac_z)

    stable = stable[sel]
 
    # now compute luminosities and fluxes
    stable["L"] = lassigner.random_ls(stable["z_realspace_true"])
    Ldist = cosmo.luminosity_distance(stable["z_realspace_true"]).to('cm')
    #stable["Ldist"] = Ldist
    stable["flux"] = stable["L"]/(4.0*pi*Ldist*Ldist)

    # Flux with galactic extinction (need observed wavelength)
    stable["E(B-V)"], stable["EXTINCTION"] = extinction_at_position(stable["ra"], stable["dec"], lambda_*(1.0 + stable['z_redshift_space_true']))
    stable["flux_extincted"] = stable["flux"]*stable["EXTINCTION"]
  


 
    if not args.det_frac_z:
        # Add SNR
        print("Generating SNR values")
        stable["SNR"], stable["SNR_OBS"], stable["FLUX_OBS_EXTINCTED"], stable["FLUX_ERR_EXTINCTED"] = generate_snr_values(flux_limits, stable["z"], stable["flux_extincted"])
        detected = stable["SNR_OBS"] > snr_lim
        stable = stable[detected]

        stable["FLUX_OBS"] = stable["FLUX_OBS_EXTINCTED"]/stable["EXTINCTION"]
        stable["FLUX_ERR"] = stable["FLUX_ERR_EXTINCTED"]/stable["EXTINCTION"]

    print("Detected sources ", len(stable))

    # Add equivalent widths if requested
    if args.add_ew:
        print("Adding the following additional emission lines: ", addl_el_names)
        add_equivalent_width_and_els(config, stable, ew, c_gen, im_survey, flux_limits, addl_el_names)

        # Add P_LAE to catalogue 
        print("Carrying out Bayesian classification")

        if type(addl_el_names) != type(None):
            addl_fluxes = array([stable[x] for x in addl_el_names])
            addl_fluxes_error = array([stable[x + "_ERROR"] for x in addl_el_names])
        else:
            addl_fluxes = None
            addl_fluxes_error = None
     
        # Add LAE prob
        if args.extended_output:
            stable["PLAE"], stable["PLAE_lum"], stable["PLAE_ew"], stable["PLAE_lines"]  = source_prob(config, stable["ra"], stable["dec"], stable["z"], stable["FLUX_OBS"], stable["FLUX_ERR"], 
                                                                                                       stable["EW_OBS"], stable["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                                                                                       addl_fluxes_error, addl_el_names, "", extended_output=True)
        else:
            stable["PLAE"] = source_prob(config, stable["ra"], stable["dec"], stable["z"], stable["FLUX_OBS"], stable["FLUX_ERR"],
                                         stable["EW_OBS"], stable["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                         addl_fluxes_error, addl_el_names, "", extended_output=False)
  
    if args.nsplit > 1:
        stable.write(args.out + '{:f}_{:d}.fits'.format(snr_lim, n))
    else:
        stable.write(args.out + '{:f}.fits'.format(snr_lim))

    del stable
    gc.collect()

def main(args=None):
    # Read in the arguments and parse them
    #
    parser = argparse.ArgumentParser(description="Convert a Mangle ransack catalogue to simhetdex")
    parser.add_argument('file', type=str, help="The ransack catalogue (ascii format)")
    parser.add_argument("config_file", type=str, help="Config file")
    parser.add_argument('out', type=str, help="The output file")
    parser.add_argument('--seed', default=None, type=int)
    parser.add_argument('--fits', help="Input file in FITs format", action="store_true")
    parser.add_argument('--add-ew', action='store_true', help="Add equivalent width to the data")
    parser.add_argument('--add-self-error', type=float, default=-1.0, help="If positive, add a random error to the depth estimate")
    parser.add_argument('--det-frac-z', type=str, help="File containing fraction of detected sources as a function of z",
                        default=None)
    parser.add_argument('--nsplit', type=int, help="Number of sub catalogues to split the randoms into", default=1)
    parser.add_argument('--extended_output', action='store_true', help="Output extended debug information for the Bayesian estimator")
    args = parser.parse_args(args=args)
    
    # read config file 
    config= ConfigParser.ConfigParser()
    config.read(args.config_file)

    # get the cosmology of the simulation
    cosmo = generate_cosmology_from_config(config)
    im_survey = ImagingSurvey()

    # redshift range
    zmin = config.getfloat("Simulation", "zlow") 
    zmax = config.getfloat("Simulation", "zhigh")
 
    # set up code to generate continuum values
    if args.add_ew: 
        filter_g = Filter(config.get("Filters", "g"), config.get("Filters", "qe_eff"), config.getfloat("Filters", "g_lambda_eff"))   
        filter_r = Filter(config.get("Filters", "r"), config.get("Filters", "qe_eff"), config.getfloat("Filters", "r_lambda_eff"))  
        filter_z = Filter(config.get("Filters", "z"), config.get("Filters", "qe_eff"), config.getfloat("Filters", "z_lambda_eff"))  

    # Other emission lines to include
    addl_el_names = ["NeIII", "H_beta", "OIII4959", "OIII5007"]

    other_els = array([config.getfloat("wavelengths", x) for x in addl_el_names])
    rel_strengths = array([config.getfloat("RelativeLineStrengths", x) for x in addl_el_names])

    line = config.get('Simulation', 'line')
    if line == "LAE":

        lambda_ = config.getfloat("wavelengths", "LAE")
        ew = EquivalentWidthAssigner.from_config(config, 'LAE_EW')  

        # The other emission lines should all have zero flux relative to 
        # the LyA
        rel_strengths = rel_strengths*0.0
        
        if args.add_ew:
            # Leung 2016 HPS numbers for colour etc
            c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, other_els=other_els, rel_strengths=rel_strengths)

            # Add g-filter
            c_gen.filter_dict["g"] = filter_g

            lassigner = LuminosityAssigner.from_config(config, "LAE_LF", ew_assigner=ew)
        else:
            lassigner = LuminosityAssigner.from_config(config, "LAE_LF") 
            c_gen = None

    elif line == "OII":

        lambda_ = config.getfloat("wavelengths", "OII")
        ew = EquivalentWidthAssigner.from_config(config, 'OII_EW')

        # Don't pass EW assigner to OII code, so we don't correct for ew<20A
        lassigner = LuminosityAssigner.from_config(config, "OII_LF")

        if args.add_ew:
             # Leung 2016 HPS numbers
             c_gen = ContinuumGenerator(0.53, 0.28, filter_r, filter_z, other_els=other_els, rel_strengths=rel_strengths) 

             # Add g-filter
             c_gen.filter_dict["g"] = filter_g
 
    elif line == "CIII":
        lambda_ = 1908.734 # from SDSS folk
        raise Exception("Not supported yet!")
    else:
        raise Exception("Unrecognized option!")

    # Redshift range to generate sources over
    # convert to  (input assuming LAE)
    lae_lambda = config.getfloat("wavelengths", "LAE")
    zmin = (1.0 + zmin)*lae_lambda/lambda_ - 1.0
    zmax = (1.0 + zmax)*lae_lambda/lambda_ - 1.0

    # open the randoms file from ransack
    if not args.fits:
        table = Table.read(args.file, format='ascii', names=['ra', 'dec', 'ID', 'polyid'], data_start=2)
    else:
        table = Table.read(args.file)
        table = table[1:]
        try:
            table.rename_column('col1', 'ra')    
            table.rename_column('col2', 'dec')    
            table.rename_column('col3', 'ID')    
        except KeyError as e:
            table.rename_column('az(d)', 'ra')
            table.rename_column('el(d)', 'dec')
            table.rename_column('id', 'ID')

    ntot = len(table)
    ssize = int(ntot/args.nsplit) + 1 # Make bigger and compensate by smaller last sample

    # Always has to be LAE wavelength because stupid
    table["lambda"] = config.getfloat("wavelengths", "LAE")

    # Load flux limit file 
    flux_limits = read_flim_file(config.get('Simulation', 'flux_limits'))

    # Assigner for equivalent widths

    # output new table in chunks
    for n in range(args.nsplit):
        lower = ssize*n
        upper = min(ssize*(n + 1), ntot)
        process_catalogue(config, table, lower, upper, zmin, zmax, cosmo, args, flux_limits, lassigner, 
                          ew, c_gen, lambda_, im_survey, addl_el_names, n)

if __name__ == "__main__":
    main()

    
