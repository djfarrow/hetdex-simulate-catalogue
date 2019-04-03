"""
Module to take a lognormal catalogue
from the Danny-edited version of lognormal_galaxies
and add proper redshifts, ra, dec and luminosity as
well as apply a selection function model


AUTHORS: Daniel Farrow (MPE)

"""

from __future__ import absolute_import, print_function

import glob
import argparse
from configparser import ConfigParser
import numpy.random as nr
from numpy import array, pi, arange, linspace, sqrt, cos, deg2rad, multiply, divide, zeros, square
from scipy.interpolate import interp1d
from astropy.table import Table
from astropy import constants as const

from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from line_classifier.misc.tools import generate_cosmology_from_config
from line_classifier.probs.classification_prob import source_prob

from simcat.luminosity_assigner import LuminosityAssigner
from simcat.rotate import do_rotation
from simcat.redshift_space import add_observed_redshift 
from simcat.mangle import apply_mangle_mask
from simcat.generate_snrs_from_flim_curve import read_flim_file, generate_snr_values
from simcat.continuum_gen import Filter, ContinuumGenerator, add_noise_to_emission_lines
from simcat.imaging import ImagingSurvey 
from simcat.extinction_wrapper import extinction_at_position
#from pyhetdex.selfunc.sensitivity_cube import SensitivityCube


def produce_r_to_z_spline(cosmo, zmin=0.0, zmax=6.0):

    zs = linspace(zmin, zmax, 400)
    rs = cosmo.comoving_distance(zs)

    return interp1d(rs, zs, fill_value="extrapolate")


def compute_observer_position(Ly, Lz, zmin, phi_fov, theta_fov, cosmo):
    """
    Compute the location of the observer wrt to a simulation
    box of Lx, Ly, Lz in size. Placing the observer a sufficient
    distance for zmin and phi_fov and theta_fov to fit in the box
    
    Parameters
    ----------
    Lx, Ly : floats
        boxsize in Mpc
    zmin : float
        minimum redshift
    phi_fov, theta_fov : floats
        ra and dec field of view
    cosmo : astropy cosmology object 

    Returns
    -------
    x, y, z : float
        the position of the observer in Mpc/h
    """
    y = Ly/2.0
    z = Lz/2.0

    rmin = cosmo.comoving_distance(zmin)
    x = -1.0*rmin*cos(deg2rad(theta_fov/2.0))*cos(deg2rad(phi_fov/2.0))

    return x.value, y, z

#def apply_sencubes(ra, dec, lambda_, flux, fleming_fn, sencube_template, start=0, end=-1):
#    """
#    Apply sensitivity cubes to a catalogue, return
#    fraction of detected sources
# 
#    Parameters
#    ----------
#    ra, dec : array
#        position of the source
#    lambda_ : array
#        wavelength in A
#    flux : array
#        flux in erg/s/cm^-2
#    fleming_fn : str
#        filename containing list of
#        alpha values and flux limits
#    sencube_template : str
#        template to read data cubes containing
#        the flux limits. Should have a {:s}, that
#        corresponds to first column of fleming file 
#        (i.e. para.txt)
#    start, end : int
#        specify a range of the fleming_fn
#        to be processed (default start=0, end=-1)
#
#    Returns
#    -------
#    detfrac : array
#        Detected fractions, set to zero
#        for stuff falling outside of the cube
#    """
# 
#    # Loop over all cubes in the table
#    table = Table.read(fleming_fn, format='ascii')
#    table = table[start:end]
#
#    # Initialise output array
#    detfrac = zeros(len(ra))
#
#    for line in table:
#        shot_name = line["shot"]
#        wls = []
#        alphas = []
#        for col in line.colnames:
#            if "a" in col:
#                wls.append(float(col.split("_")[1]))
#                alphas.append(line[col])
#
#        # Add selection function info for this cube 
#        cube_fn = sencube_template.format(shot_name)
#        files = glob.glob(cube_fn)
#        for fn in files:
#            scube = SensitivityCube(fn, wls, alphas)
#
#            maxx = scube.f50vals.shape[2]
#            maxy = scube.f50vals.shape[1]
#            maxz = scube.f50vals.shape[0]        
#            x, y, z = scube.radecwltoxyz(ra, dec, lambda_)
#            sel = (x >= 0) & (x < maxx) & (y >= 0) & (y < maxy) & (z >= 0) & (z < maxz)
#
#            detfrac[sel] = scube.return_completeness(flux[sel], ra[sel], dec[sel], lambda_[sel])
#  
#    return detfrac


def add_equivalent_width_and_els(config, table, ew, c_gen, im_survey, flux_limits, addl_el_names, 
                                 nsubs=60):
    """
    Add equivalent widths and emission lines to 
    simulation. Then carry out a Leung+ style
    Bayesian method to compute PLAE and POII

    Parameters
    ----------
    table : astropy.table:Table
        table of detected sources. They have
        to be detected to allow the Bayesian
        stuff to work. Also have to use the 5-sigma
        cut detection model
    ew : 
        Equivalent width assigner
    c_gen : ContinuumGenerator
        Object to generate simulated continuum to
        compute EWs
    im_survey :
        Object that returns the noise of the 
        imaging survey
    flux_limits :
        Returns the lines flux limit of the 
        survey versus redshift
    extended_output : bool (optional)
        if True return P(DATA|LAE) and
        other terms of the Bayesian
        calculation in addition to P(LAE|DATA)
    addl_el_names : list
        list of strings naming the emission lines to 
        add (must correspond to keys in config section
        "wavelengths")
    """

    lambda_obs = config.getfloat("wavelengths", "LAE")*(1.0 + table["z"]) 

    print("Generating equivalent widths")
    # Base off of true redshift? Convert to observed-frame redshift
    table["EW_TRUE"] = ew.gen_ews(table["z_redshift_space_true"])*(1.0 + table["z_redshift_space_true"])

    print("Generating continuum fluxes!")
    fluxes, addl_emission_lines = c_gen.generate_fluxes(["g", "r", "z"], table["flux"], table["EW_TRUE"],
                                                        lambda_obs, table["z_realspace_true"], nsubs=nsubs)    

    #table["g_fnu_true"] = fluxes["g_true"]
    table["g_fnu"] = fluxes["g"]
    table["r_fnu"] = fluxes["r"]
    table["z_fnu"] = fluxes["z"]

    # Add realistic noise
    table["g_fnu_err"] = im_survey.return_flux_error("g", table["ra"], table["dec"])
    table["g_fnu_obs"] = table["g_fnu"] + multiply(table["g_fnu_err"], nr.normal(size=len(table["ra"])))
 
    table["r_fnu_err"] = im_survey.return_flux_error("r", table["ra"], table["dec"])
    table["r_fnu_obs"] = table["r_fnu"] + multiply(table["r_fnu_err"], nr.normal(size=len(table["ra"])))

    table["z_fnu_err"] = im_survey.return_flux_error("z", table["ra"], table["dec"])
    table["z_fnu_obs"] = table["z_fnu"] + multiply(table["z_fnu_err"], nr.normal(size=len(table["ra"])))

    table["rz_fnu_ratio"] = fluxes["r"]/fluxes["z"]


    if type(addl_el_names) != type(None):
        for el_name in addl_el_names:
        
            el_wl = config.getfloat("wavelengths", el_name)
    
            # Add noise - observed redshift always for OII as for LAE
            # we want to probability the lines appear by chance in the correct location for OII
            table[el_name], table[el_name + "_ERROR"] =  add_noise_to_emission_lines(addl_emission_lines[el_wl], table["zoii"], el_wl, flux_limits)

    # Compute flux limit (assuming LAE)
    g_flambda = table["g_fnu_obs"]*const.c.to('angstrom/s').value/multiply(lambda_obs, lambda_obs) 
    r_flambda = table["r_fnu_obs"]*const.c.to('angstrom/s').value/multiply(lambda_obs, lambda_obs)

    table["EW_OBS"] = divide(table["FLUX_OBS"], g_flambda)
    table["EW_OBS_r"] = divide(table["FLUX_OBS"], r_flambda)

    table["EW_ERR"] = abs(table["EW_TRUE"])*sqrt(square(table["g_fnu_err"]/table["g_fnu"])  + square(table["FLUX_ERR"]/table["flux"]))
    table["EW_ERR_r"] = abs(table["EW_OBS_r"])*sqrt(square(table["g_fnu_err"]/table["g_fnu_obs"]) + square(table["FLUX_ERR"]/table["FLUX_OBS"]))

    # Ignore the errors
    # table["EW_ERR"] = 0.0


def prepare_lognormal_catalogue(args = None):

    # command line options
    parser = argparse.ArgumentParser(description="Process the new version of the lognormal catalogue")
    parser.add_argument("config_file", type=str, help="Config file")
    parser.add_argument("fname", type=str, help="Input file name")
    parser.add_argument("outname", type=str, help="Output file name")
    parser.add_argument('--seed', default=None, help="Seed for RNG", type=int) #XXX doesn't seem to work properly?
    parser.add_argument('--mangled_fn', default=None, help="Output masked file to the specified filename (default: None)", type=str)
    parser.add_argument('--old_input', action='store_true', help="Compatibility mode with old style input")
    parser.add_argument('--add-ew', action='store_true', help="Add equivalent width to the data")
    parser.add_argument('--shot_range', type=int, nargs=2, help="Range of Fleming file to loop over, only used when sensitivity cubes used. Default: 0,-1", default=[0, -1])
    parser.add_argument('--extended_output', action='store_true', help="Output extended debug information for the Bayesian estimator")
    parser.add_argument('--fracgals', type=float, help="Fraction of galaxies to use (otherwise randomly downsample) default=1.0 (i.e. all)", default=1.0)
    opts = parser.parse_args(args=args)
   
    # seed RNG
    nr.seed(seed=opts.seed)
    print(nr.rand(4))
    opts.seed += 1
 
    # read config file 
    config = ConfigParser.ConfigParser()
    config.read(opts.config_file)

    # set up code to generate continuum values
    if opts.add_ew: 
        filter_g = Filter(config.get("Filters", "g"), config.get("Filters", "qe_eff"), config.getfloat("Filters", "g_lambda_eff"))   
        filter_r = Filter(config.get("Filters", "r"), config.get("Filters", "qe_eff"), config.getfloat("Filters", "r_lambda_eff"))  
        filter_z = Filter(config.get("Filters", "z"), config.get("Filters", "qe_eff"), config.getfloat("Filters", "z_lambda_eff"))  

    # Other emission lines to include
    addl_el_names = ["NeIII", "H_beta", "OIII4959", "OIII5007"]
    other_els = array([config.getfloat("wavelengths", x) for x in addl_el_names])
    rel_strengths = array([config.getfloat("RelativeLineStrengths", x) for x in addl_el_names])

    # Uncomment to turn off emission lines
    #addl_el_names = None
    #other_els = None

    # Set up imaging survey to add realistic noise
    im_survey = ImagingSurvey()

    # work out wavelength and select luminosity function based on line 
    h = 1.0 # everything in h=1 units 
    line = config.get('Simulation', 'line')
    if line == "LAE":
        lambda_ = config.getfloat("wavelengths", "LAE")
        ew = EquivalentWidthAssigner.from_config(config, 'LAE_EW')   # Not the one with errors here
        # The other emission lines should all have zero flux relative to 
        # the LyA
        rel_strengths = rel_strengths*0.0
        
        if opts.add_ew:
            # Leung 2016 HPS numbers for colour etc
            c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, other_els=other_els, rel_strengths=rel_strengths,
                                       seed_=opts.seed)

            # Add g-filter
            c_gen.filter_dict["g"] = filter_g
 
            lassigner = LuminosityAssigner.from_config(config, "LAE_LF", rseed=opts.seed, ew_assigner=ew)
        else:
            lassigner = LuminosityAssigner.from_config(config, "LAE_LF", rseed=opts.seed)

    elif line == "OII":
        lambda_ = config.getfloat("wavelengths", "OII")
        ew = EquivalentWidthAssigner.from_config(config, 'OII_EW')

        # Don't pass EW assigner to OII code, so we don't correct for ew<20A
        lassigner = LuminosityAssigner.from_config(config, "OII_LF", rseed=opts.seed)

        if opts.add_ew:
             # Leung 2016 HPS numbers
             c_gen = ContinuumGenerator(0.53, 0.28, filter_r, filter_z, other_els=other_els, rel_strengths=rel_strengths, 
                                        seed_=opts.seed) 

             # Add g-filter
             c_gen.filter_dict["g"] = filter_g
 

    elif line == "CIII":
        lambda_ = 1908.734 # from SDSS folk
        raise Exception("Not supported yet!")
    else:
        raise Exception("Unrecognized option!")

    cosmo = generate_cosmology_from_config(config)

    # read input
    table = Table.read(opts.fname)
    if opts.fracgals < 0.99999:
        rsamp = nr.uniform(size=len(table)) < opts.fracgals
        table = table[rsamp]

    # Stuff for old catalogue versions
    if opts.old_input:
        print("Adding extra info for legacy support") 
        table["ndens"] = 0.005459*(h*h*h) # smaller h -> bigger U. -> smaller n 

        # Convert lengths to this cosmology
        table["xcart"] /= h 
        table["ycart"] /= h
        table["zcart"] /= h

        zlow = config.getfloat('Simulation', 'zlow') 
        xobs, yobs, zobs = compute_observer_position(4500.0/h, 1001.95/h, zlow, 42.0, 7.0, cosmo)

        table["xcart"] -= xobs 
        table["ycart"] -= yobs
        table["zcart"] -= zobs

        zfunc =  produce_r_to_z_spline(cosmo)
        table["z"] = zfunc(sqrt(table["xcart"]*table["xcart"] +
                                table["ycart"]*table["ycart"] +
                                table["zcart"]*table["zcart"] ))
    else:

        # Convert lengths to this cosmology
        table["xcart"] /= h 
        table["ycart"] /= h
        table["zcart"] /= h

        # Convert number density to this cosmology 
        table["ndens"] *= h*h*h


    # add an ID and a wavelength
    table["ID"] = arange(len(table["ra"]))
    # Needed in other bits of the code
    #table["lambda"] = lambda_


    print("Adding redshifts")
    add_observed_redshift(table, config, lambda_=lambda_)

    print("Cutting redshift range")
    zlow = config.getfloat('Simulation', 'zlow') 
    zhigh = config.getfloat('Simulation', 'zhigh')
    sel = (table["z"] > zlow) & (table["z"] < zhigh)
    table = table[sel]

    if len(table) == 0: 
        raise Exception("No objects survived the redshift cut!")

    print("Setting correct number density")
    sel = lassigner.return_set_with_correct_ndensity(table["z_realspace_true"], table["ndens"])
    table = table[sel]

    print("Applying Mangle mask")
    mask_fname = config.get('Simulation', 'mask')
    mangle_bin = config.get('Paths', 'mangle_bin')
    sel2, polyids = apply_mangle_mask(table["ra"], table["dec"], mask_fname, mangle_bin, tmpname=opts.fname + ".txt")
    table = table[sel2]
    table["SHOT_NAME"] = polyids

    if opts.mangled_fn :
        table.write(opts.mangled_fn)

    if len(polyids) == 0:
        raise Exception("No objects in mask!")

    if not config.has_option('Simulation', 'det_frac_z'):
       
        # assign luminosities if needed
        print("Assigning luminosities. This is really SLOW")

        # cast to float to free up memory
        table["L"] = array(lassigner.random_ls(table["z_realspace_true"]), dtype=float)

        # assign flux - NB this needs to be the real distance!
        Ldist = array(cosmo.luminosity_distance(table["z_realspace_true"]).to('cm'), dtype=float)
        table["Ldist"] = Ldist
        table["flux"] = table["L"]/(4.0*pi*Ldist*Ldist)
    
        # Flux with galactic extinction
        lambda_obs = config.getfloat("wavelengths", "LAE")*(1.0 + table["z"]) 
        table["E(B-V)"], table["EXTINCTION"] = extinction_at_position(table["ra"], table["dec"], lambda_obs)
        table["flux_extincted"] = table["flux"]*table["EXTINCTION"]
 
    print("Generating SNR values")
    if not config.has_option('Simulation', 'fleming_file'):
        flux_limits = read_flim_file(config.get('Simulation', 'flux_limits'))
        opts.seed += 1
        # Has to be LAE redshift here 
        table["SNR"], table["SNR_OBS"], table["FLUX_OBS_EXTINCTED"], table["FLUX_ERR_EXTINCTED"] = generate_snr_values(flux_limits, table["z"], table["flux_extincted"], seed=opts.seed)
        detected = table["SNR_OBS"] > 5.0 # Has to correspond to flux in the flim file

    else:
        # XXX DOUBLE CHECK THE CORRECT REDSHIFT IS USED HERE!!! XXX don't use table["lambda"]
        table["DETFRAC"]  = apply_sencubes(table["ra"], table["dec"], table["lambda"]*(1.0 + table["z"]), table["flux"], 
                                           config.get('Simulation', 'fleming_file'), config.get('Simulation', 'sencube_template'), 
                                           start=opts.shot_range[0], end=opts.shot_range[1])
        detected = table["DETFRAC"] > nr.uniform(0.0, 1.0, size=len(table))

    table["FLUX_OBS"] = table["FLUX_OBS_EXTINCTED"]/table["EXTINCTION"]
    table["FLUX_ERR"] = table["FLUX_ERR_EXTINCTED"]/table["EXTINCTION"]

    # Add equivalent widths if requested
    if opts.add_ew:
        # Have to do this as Bayesian stuff assumes a minimum flux
        table = table[detected]
        print("Adding the following additional emission lines: ", addl_el_names)
        add_equivalent_width_and_els(config, table, ew, c_gen, im_survey, flux_limits, addl_el_names)

        # Add P_LAE to catalogue 
        print("Carrying out Bayesian classification")

        if type(addl_el_names) != type(None):
            addl_fluxes = array([table[x] for x in addl_el_names])
            addl_fluxes_error = array([table[x + "_ERROR"] for x in addl_el_names])
        else:
            addl_fluxes = None
            addl_fluxes_error = None


        if opts.extended_output:
            table["PLAE"], table["PLAE_lum"], table["PLAE_ew"], table["PLAE_lines"]  = source_prob(config, table["ra"], table["dec"], table["z"], table["FLUX_OBS"], table["FLUX_ERR"], 
                                                                                                   table["EW_OBS"], table["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                                                                                   addl_fluxes_error, addl_el_names, "", extended_output=True)
        else:
            table["PLAE"] = source_prob(config, table["ra"], table["dec"], table["z"], table["FLUX_OBS"], table["FLUX_ERR"],
                                        table["EW_OBS"], table["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                        addl_fluxes_error, addl_el_names, "", extended_output=False)

    table.write(opts.outname)

if __name__ == '__main__':
    prepare_lognormal_catalogue()
