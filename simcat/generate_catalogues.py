"""

Tools and commands to generate catalogues that
include observational effects. Can either use
existing catalogues as input (e.g. lognormals)
or generate random points.

AUTHOR: Daniel Farrow (2021; 2022; MPE/USM)


"""
from os.path import basename
from numpy import (cos, multiply, array, arange, 
                   linspace, unique, pi, concatenate, 
                   loadtxt, deg2rad)
from numpy.ma import asarray
import json
import numpy.random as nr
import argparse
from configparser import ConfigParser

from tables import open_file

from astropy.table import Table
from astropy import constants as const

from speclite.filters import load_filter
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from line_classifier.misc.tools import generate_cosmology_from_config
from line_classifier.probs.classification_prob import source_prob


from hetdex_api.config import HDRconfig
from hetdex_api.survey import Survey
from hetdex_api.extinction import get_2pt1_extinction_fix
from hetdex_api.flux_limits.hdf5_sensitivity_cubes import SensitivityCubeHDF5Container
from hetdex_api.flux_limits.generate_simulation_inputs import generate_sencube_hdf, split_into_ifus

from simcat.mangle import apply_mangle_mask
from simcat.redshift_space import add_observed_redshift, generate_redshifts, produce_r_to_z_spline
from simcat.luminosity_assigner import (LuminosityAssigner, generate_luminosities_and_fluxes,
                                        ObservedLFAssigner)
from simcat.continuum_gen import ContinuumGenerator
from simcat.imaging import ImagingSurvey
from simcat.equivalent_width import add_continuum_ew_and_els
from simcat.observational_effects import (SNRCUTCompleteness, SensitivityHDF5Completeness,
                                          add_noisy_ew_and_el_estimate, OnTheFlyCompleteness)
from simcat.extinction_wrapper import extinction_at_position
from simcat.random_ra_dec import shot_voronoi_for_overlaps, repeat_in_overlaps
from simcat.linewidth import LinewidthAssigner

# has to match flim cube size
IFUSIZE = 62.0
RELEASE = "hdr5"

def compute_n_per_ifu(lassigner, config, cosmo, zlow, zhigh, mult,
                      cube_size=IFUSIZE):
    """
    Compute the number of randoms needed per IFU,
    for a simulation based on the highest density
    within the redshift range zlow to zhigh. Pick
    the highest n(z), as later we'll downsample this
    catalogue to get the correct n(z)

    Parameters
    ----------
    lassigner : LuminosityAssigner
        to compute the required densities.
        Must use same cosmology and
        h as the cosmo object
    config : configparser:ConfigParser
        config containing wavelengths
        of the LAE and OII emission
        lines
    cosmo :
        astropy cosmology object to
        compute volumes
    zlow, zhigh : float
        the redshift range (always
        if LAE redshifts)
    mult : float
        a multiplier for the actual density

    Returns
    -------
    nsrc : int
        number of sources per IFU
    """
    # Fraction of sky in a cube
    skyfrac_ifu = cube_size*cube_size/(3600.0*3600.0*41252.96124941928)

    # Convert to redshift of a different line if needed
    lambda_ = config.getfloat("wavelengths", config.get("Simulation", "line"))
    lambda_lae = config.getfloat("wavelengths", "LAE")
    zlow = (zlow + 1.)*lambda_lae/lambda_ - 1.0
    zhigh = (zhigh + 1.)*lambda_lae/lambda_ - 1.0

    zs = linspace(zlow, zhigh, 100000)

    # Density per Mpc
    maximum_dens = max(lassigner.n_with_completeness(zs))
    vol_in_mpc = cosmo.comoving_volume(zhigh) - cosmo.comoving_volume(zlow)

    # Sanity check stuff
    zmids = 0.5*(zs[:-1] + zs[1:])
    volslices = cosmo.comoving_volume(zs[1:]).value - cosmo.comoving_volume(zs[:-1]).value
    nreally = volslices*lassigner.n_with_completeness(zmids)
    nreallytot = sum(nreally)*skyfrac_ifu

    #table = Table([zmids, nreally, volslices, lassigner.n_with_completeness(zmids)])
    #table.write("lowz.fits")

    print("Expect {:f} sources per {:f}*{:f} arcsec IFU".format(nreallytot, IFUSIZE, IFUSIZE))

    return int((vol_in_mpc.value)*mult*maximum_dens*skyfrac_ifu), maximum_dens


def randoms_from_hdf_scubes(filename, config, cosmo, nsrc,
                            file_opened=False):
    """
    Generate a set of random positions and redshifts from an
    HDF5 sensitivity cube container, using the
    included WCS. Return in the form of a table

    Parameters
    ----------
    filename : str
        the filename of the HDF5
    config :
        the configuration object
    cosmo :
        an astropy cosmology object
    nsrc : int
        the number of sources per IFU
    file_opended : bool
        if True, filename is an HDF object not
        a filename
    """
    if not file_opened:
        hdfcont = SensitivityCubeHDF5Container(filename)
    else:
        hdfcont = filename

    ras = []
    decs = []
    ifuslots = []
    xs = []
    ys = []
    ifu_ra = []
    ifu_dec = []

    for ifuslot, scube in hdfcont.itercubes():

        # Draw actual nsrc for this IFU with Poisson
        # sampling
        nsrc_ifu = nr.poisson(nsrc)

        # Generate randoms in pixel space then transform
        xsize = scube.sigmas.shape[2]
        ysize = scube.sigmas.shape[1]

        x = nr.uniform(0, xsize - 1, size=nsrc_ifu)
        y = nr.uniform(0, ysize - 1, size=nsrc_ifu)
        z = [500]*nsrc_ifu
        ra, dec, lambda_ = scube.wcs.all_pix2world(x, y, z, 0)
        ifra, ifdec, l = scube.wcs.all_pix2world(xsize/2 - 0.5, ysize/2. - 0.5, 0, 0)

        print("Inserted {:d} in {:s}".format(len(ra), ifuslot))

        xs.extend(x)
        ys.extend(y)
        ras.extend(ra)
        decs.extend(dec)
        ifuslots.extend([ifuslot]*len(ra))
        ifu_ra.extend([ifra]*len(ra))
        ifu_dec.extend([ifdec]*len(ra))

    table = Table([array(ras), array(decs), array(ifuslots), array(xs), array(ys), array(ifu_ra), array(ifu_dec)],
                  names=["ra", "dec", "ifuslot", "x", "y", "ifu_ra", "ifu_dec"])

    # Generate redshifts
    zlow = config.getfloat('Simulation', 'zlow')
    zhigh = config.getfloat('Simulation', 'zhigh')

    # Convert to redshift of a different line if needed
    lambda_ = config.getfloat("wavelengths", config.get("Simulation", "line"))
    lambda_lae = config.getfloat("wavelengths", "LAE")
    zlow = (zlow + 1.)*lambda_lae/lambda_ - 1.0
    zhigh = (zhigh + 1.)*lambda_lae/lambda_ - 1.0

    rdist, z = generate_redshifts(zlow, zhigh, cosmo, len(table))

    # Redshift assuming LAE
    table["z"] = (z + 1.0)*lambda_/lambda_lae - 1.0

    # True redshift
    table["z_realspace_true"] = z
    if not file_opened:
        shot = hdfcont.h5file.list_nodes(hdfcont.h5file.root)[0]
        table["datevshot"] = (shot._v_name).strip('virus_')

    return table



def read_ransack_file(filename, config, cosmo, fits=True, relabel_columns=False):
    """
    Open the randoms file from ransack
    and add redshifts, to return a table
    or ra, dec and redshift

    Parameters
    ----------
    filename : str
        the filename of the ransack file
    fits : bool (Optional)
        is input in fits file format
        (default: True)

    """

    # Read in the catalogue
    if not fits:
        table = Table.read(filename, format='ascii', names=['ra', 'dec', 'ID', 'polyid'], data_start=2)
    else:
        table = Table.read(filename)
        table = table[1:]

        try:
            table.rename_column('col1', 'ra')
            table.rename_column('col2', 'dec')
            table.rename_column('col3', 'polyid')
        except KeyError as e:
            table.rename_column('az(d)', 'ra')
            table.rename_column('el(d)', 'dec')
            table.rename_column('id', 'polyid')

    table["ID"] = arange(len(table))
    table = add_redshifts_to_table(config, table, cosmo)

    return table

def add_redshifts_to_table(config, table, cosmo):
    """
    Add redshift function for randoms without RSD

    """

    # Generate redshifts (always should be in LAE redshifts)
    zlow = config.getfloat('Simulation', 'zlow')
    zhigh = config.getfloat('Simulation', 'zhigh')

    # Convert to redshift of a different line if needed
    lambda_ = config.getfloat("wavelengths", config.get("Simulation", "line"))
    lambda_lae = config.getfloat("wavelengths", "LAE")
    zlow = (zlow + 1.)*lambda_lae/lambda_ - 1.0
    zhigh = (zhigh + 1.)*lambda_lae/lambda_ - 1.0

    rdist, z = generate_redshifts(zlow, zhigh, cosmo, len(table))

    # Redshift assuming LAE
    table["z"] = (z + 1.0)*lambda_/lambda_lae - 1.0

    # True realspace redshift
    table["z_realspace_true"] = z

    return table

def read_lognormal_sim(filename, config, h=1.0, old_input=False, fracgals=1.0):
    """

    Read in a lognormal simulation file and
    return a table of ra, dec and redshifts

    Parameters
    ----------
    filename : str
        the filename of the FITs catalogue
    config : configparser
        a configuration object
    h : float
        H0/100 - used to scale the
        h-units of the lognormal
        simulation to Mpc units
    old_input : bool
        if True assume input is old
        style catalogues (closer to
        original lognormal output)
    fracgals : float
        if less than 1.0, downsample

    Returns
    -------
    table : astropy.table:Table
        table with ra, dec, and
        redshifts

    """

    # read input
    table = Table.read(filename)
    if fracgals < 0.99999:
        rsamp = nr.uniform(size=len(table)) < fracgals
        table = table[rsamp]

    # Stuff for old catalogue versions
    if old_input:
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


    print("Adding redshifts")
    lambda_ = config.getfloat("wavelengths", config.get("Simulation", "line"))
    add_observed_redshift(table, config, lambda_=lambda_)

    return table


def setup_l_con_ew_assigners(config, cosmo, addl_el_names):
    """
    Setup the continuum, luminosity and EW
    assigners. Not at the moment it's hard
    coded that no EW correction factor is
    applied to the luminosity functions.

    Parameters
    ----------
    config :
        the configuration object
    cosmo : astropy.cosmology
        an object containing the cosmology
        for the observed LF assigner
    addl_el_names : list
        list of emission lines to include

    Returns
    -------
    lassigner : simcat.luminosity_assigner:LuminosityAssigner
        a luminosity assigner
    c_gen : simcat.continuum_gen:ContinuumGenerator
        the continuum generator
    ew : line_classifier.lfs_ews.equivalent_width:EquivalentWidthAssigner
        the class to assign equivalent widths
    """

    # Define the filters to use for the continuum
    filter_ew_band = load_filter(config.get("Filters", "ew_band"))
    filter_r = load_filter(config.get("Filters", "r"))
    filter_z = load_filter(config.get("Filters", "z"))

    # Other emission lines to include
    other_els = array([config.getfloat("wavelengths", x) for x in addl_el_names])
    rel_strengths = array([config.getfloat("RelativeLineStrengths", x) for x in addl_el_names])

    line = config.get('Simulation', 'line')
    ew = EquivalentWidthAssigner.from_config(config, line + '_EW')   # Not the one with errors here

    if line == "LAE":

        # The other emission lines should all have zero flux relative to  the LyA
        rel_strengths = rel_strengths*0.0

        # Leung 2016 HPS numbers for colour etc
        c_gen = ContinuumGenerator(0.1, 0.55, filter_r, filter_z, other_els=other_els,
                                   rel_strengths=rel_strengths)

        if config.has_option("LAE_LF", "obs_lae_lf"):
            fn = config.get("LAE_LF", "obs_lae_lf")
            zlow = config.getfloat('Simulation', 'zlow')
            zhigh = config.getfloat('Simulation', 'zhigh')
            flim =  config.getfloat('LAE_LF', 'flim')
            print("Ignoring Schechter function parameters and using observed LF")
            lassigner = ObservedLFAssigner(fn, flim, zlow,
                                           zhigh, ew_assigner=None)
        else:
            lassigner = LuminosityAssigner.from_config(config, "LAE_LF",
                            ew_assigner=None)

    elif line == "OII":

        if config.has_option("OII_LF", "obs_oii_lf"):

            fn = config.get("OII_LF", "obs_oii_lf")

            zlow = config.getfloat('Simulation', 'zlow')
            zhigh = config.getfloat('Simulation', 'zhigh')
            lambda_ = config.getfloat("wavelengths", config.get("Simulation", "line"))
            lambda_lae = config.getfloat("wavelengths", "LAE")
            zlow = (zlow + 1.)*lambda_lae/lambda_ - 1.0
            zhigh = (zhigh + 1.)*lambda_lae/lambda_ - 1.0

            flim =  config.getfloat('LAE_LF', 'flim')
            print("Ignoring Schechter function parameters and using observed LF")
            lassigner = ObservedLFAssigner(fn, flim, zlow,
                                           zhigh, ew_assigner=None)
        else:
            lassigner = LuminosityAssigner.from_config(config, "OII_LF",
                                                       ew_assigner=None)

        # Leung 2016 HPS numbers
        c_gen = ContinuumGenerator(0.53, 0.28, filter_r, filter_z,
                                   other_els=other_els, rel_strengths=rel_strengths)


    # Add g-filter
    c_gen.filter_dict["ew_band"] = filter_ew_band

    return lassigner, c_gen, ew

def return_shotlist(config):
    """
    Return the list of shots in the full
    survey we're simulating, by reading
    a file from the config. This is needed
    to do the Voronoi on the shots to
    avoid different runs of the code assigning
    different luminosities to the same
    overlapping sources.

    Parameters
    ----------

    config : configparser
        a configuration object


    Returns
    -------
    shotlist : list
        a list of shots

    """
    shotlist = []
    with open(config.get("General", "shot_list"), 'r') as fp:
        for line in fp:
            shotlist.append(line.strip())

    vtest = ["v" in x for x in shotlist]

    if not any(vtest):
        raise Exception("Are you sure the shot_list file contains datevobs? Cannot find 'v'")
    return shotlist


def generate_catalogue(args = None):

    # command line options
    parser = argparse.ArgumentParser(description="Generate catalogues with flux limits and source properties.")
    parser.add_argument("config_file", type=str, help="Config file")
    parser.add_argument("fname", type=str, help="Input file name (or datevshot str for sim inputs)")
    parser.add_argument("outname", type=str, help="Output file name (or folder name for sim inputs)")
    parser.add_argument("--mask", type=str, help="Mask file to pass to use with sensitivity cube", default=None)
    parser.add_argument('--seed', default=None, help="Seed for RNG", type=int)
    parser.add_argument("--flim-model", default=None, type=str)
    parser.add_argument('--lae-lines-only', action="store_true", help="Only produce the LyA line catalogue, not EW, P(LAE) etc.")
    parser.add_argument('--nsrc-only', action="store_true", help="Only produce the number of sources per IFU, not the catalogues")
    parser.add_argument('--mult', default=20.0, type=float, help="How many more randoms than data? (default: 20.0)")
    parser.add_argument('--input-mode', const="lognorm", nargs="?", default="lognorm", choices=["lognorm",
                        "ransack", "sencubes", "sim-random-shot", "on-the-fly"],
                        help="The type of input file")
    parser.add_argument('--compl-model', const="sncut", nargs="?", default="sncut", choices=["sncut",
                       "sencubes", "on-the-fly"],
                        help="The type of completeness model")
    parser.add_argument('--datevobs', type=str, help="Specify datevobs for on-the-fly completeness model. If None, try to read from table",
                        default=None)
    parser.add_argument('--old_input', action='store_true', help="Compatibility mode with lognormal style input from the unmodified code")
    parser.add_argument('--extended_output', action='store_true', help="Output extended debug information for the Bayesian estimator")
    parser.add_argument('--fracgals', type=float, help="Fraction of galaxies to use (i.e. randomly downsample) default=1.0 (i.e. all)",
                        default=1.0)
    parser.add_argument('--skip_plae', action="store_true", help="Don't add P(LAE) to catalogue")
    parser.add_argument('--hdf5compl', type=str, help="If in sencubes-lognorm mode use this to specify sensitivity cube")
    parser.add_argument('--uniflux', action="store_true", help="Uniform flux distribution mode")
    opts = parser.parse_args(args=args)

    # seed RNG
    nr.seed(seed=opts.seed)

    # read config file
    config = ConfigParser()
    config.read(opts.config_file)

    # Set up imaging survey to add realistic noise
    im_survey = ImagingSurvey()

    # We usually need these
    survey_obj = Survey(survey=RELEASE)
    cfg = HDRconfig(survey=RELEASE)

    # work out wavelength and select luminosity function based on line
    line = config.get('Simulation', 'line')

    # get the various tools to assign luminosities and fluxes
    cosmo = generate_cosmology_from_config(config)
    h = cosmo.h # everything in units without h (e.g. Mpc etc.)

    addl_el_names = ["NeIII", "H_beta", "OIII4959", "OIII5007"]
    lassigner, c_gen, ew = setup_l_con_ew_assigners(config, cosmo, addl_el_names)

    zlow = config.getfloat('Simulation', 'zlow')
    zhigh = config.getfloat('Simulation', 'zhigh')
    lambda_ = config.getfloat("wavelengths", config.get("Simulation", "line"))

    # Read in the catalogue
    print("Reading from file or generating sources")
    if opts.input_mode == "lognorm":
        table = read_lognormal_sim(opts.fname, config, h=h,  old_input=opts.old_input,
                                   fracgals=opts.fracgals)
        badshots = loadtxt(cfg.badshot)
        shotlist = return_shotlist(config)
        table, other_shots = shot_voronoi_for_overlaps(survey_obj, shotlist,
                                                       badshots, opts.datevobs,
                                                       None, None,
                                                       None, table=table)
        ndens = table["ndens"]
    elif opts.input_mode == "ransack":
        table = read_ransack_file(opts.fname, config, cosmo)
        ndens = None
    elif opts.input_mode == "sencubes":
        nsrc, ndens = compute_n_per_ifu(lassigner, config, cosmo, zlow, zhigh, opts.mult)
        print("initially adding {:d} sources per ifu".format(nsrc))
        table = randoms_from_hdf_scubes(opts.fname, config, cosmo, nsrc)
        ndens = None
    elif opts.input_mode =="sim-random-shot":
        #nsrc, ndens_true = compute_n_per_ifu(lassigner, config, cosmo, zlow,
        #                                     zhigh, opts.mult)
        nsrc = 1000000

        # do this to avoid downsampling to LF normalisation
        ndens = None
        print("Adding {:f} in {:f}x{:f} region".format(nsrc, IFUSIZE, IFUSIZE))
        shot = survey_obj[survey_obj.datevobs == opts.fname]
        print("Running from Survey class.")
        mock_sencube_hdf = generate_sencube_hdf(shot.datevobs[0], shot.ra[0],
                                                shot.dec[0], shot.pa[0], "fplanes",
                                                31, 31, 1036, IFUSIZE)
        table = randoms_from_hdf_scubes(mock_sencube_hdf, config, cosmo,
                                        nsrc, file_opened=True)
        table["field"] = opts.fname
    elif opts.input_mode == "on-the-fly":

        badshots = loadtxt(cfg.badshot)
        shotlist = return_shotlist(config)
        nsrc, ndens_true = compute_n_per_ifu(lassigner, config, cosmo, zlow, zhigh,
                                             opts.mult, cube_size=1140)

        # do this to avoid downsampling to LF normalisation
        ndens = None
        print("initially adding {:d} sources into focal plane".format(nsrc))
        print("number density input in {:f}".format(ndens_true))

        table = Table()
        table["ID"] = arange(nsrc)

        table = add_redshifts_to_table(config, table, cosmo)
        table, other_shots = shot_voronoi_for_overlaps(survey_obj, shotlist,
                                                       badshots, opts.fname,
                                                       table["ID"], table["z"],
                                                       table["z_realspace_true"])

        if len(table) == 0:
            print("This shot has no sources closer to it than other shots")
            print("EMPTY: {:s}".format(basename(opts.outname)))
            return 0
    else:
        raise Exception("Didn't recognize input type {:s}".format(opts.input_mode))

    # Catalogue type selected, time to process
    print("Cutting redshift range")
    sel = (table["z"] > zlow) & (table["z"] < zhigh)
    table = table[sel]

    if len(table) == 0:
        raise Exception("No objects survived the redshift cut!")

    if "lognorm" in opts.input_mode and not "on-the-fly" in opts.compl_model:
        print("Applying Mangle mask")
        mask_fname = config.get('Simulation', 'mask')
        mangle_bin = config.get('Paths', 'mangle_bin')
        sel2, polyids = apply_mangle_mask(table["ra"], table["dec"], mask_fname,
                            mangle_bin, tmpname=opts.fname + ".txt")

        #XXX also a hack
        table = table[sel2]

    if len(table) == 0:
        raise Exception("No objects survived the mangle mask cut!")

    # Ndens only array for lognorm mode
    if "lognorm" in opts.input_mode:
        ndens = ndens[sel]
        # Only apply Mangle mask if not using a cube or on the fly model
        if not (("sencubes" in opts.compl_model) or ("on-the-fly" in opts.compl_model)):
            ndens = ndens[sel2]

    print("Generating luminosities and fluxes")
    lambda_lae = config.getfloat("wavelengths", "LAE")

    if not isinstance(ndens, type(None)):
        # if number density available use it
        # just be careful with the h units and
        # cosmology of the LF jere
        print("Downsampling so absolute densities should be correct")
        table = generate_luminosities_and_fluxes(table, table["ra"], table["dec"],
                                                 table["z_realspace_true"],
                                                 ndens, cosmo, lassigner,
                                                 lambda_ = lambda_)
    else:
        # otherwise just normalise the number density
        # the way number density is dealt with is not reliable if you want the
        # correct absolute n density here
        print("Relative densities should be correct")
        ndens = -99
        table = generate_luminosities_and_fluxes(table, table["ra"], table["dec"],
                                                 array(table["z_realspace_true"]),
                                                 -99.0, cosmo, lassigner,
                                                 lambda_ = lambda_, norm_dens = True,
                                                 uniflux = opts.uniflux)



    # Repeat detections in overlapping shots (should also add datevobs)
    if (opts.input_mode == "on-the-fly") or ("lognorm" in opts.input_mode):
        print("Repeating sources in overlaps")
        table = repeat_in_overlaps(table, other_shots)

        # Need to do this after repeating in overlaps
        if config.has_option("Simulation", "wave_err_AA"):
            print("Adding wavelength errors!")
            err_AA = config.getfloat("Simulation", "wave_err_AA")
            wave_err = nr.normal(size=len(table), scale=err_AA)

            ll = (table["z_realspace_true"] + 1.0) * lambda_ + wave_err
            table["z_obs"] = ll / lambda_ - 1.0


        if len(table) == 0:
            raise Exception("After overlap repeats no sources left!")

    # Need datevobs in data for the on-the-fly approach
    if opts.compl_model == "on-the-fly":

            # Unfortunately not implemented P(LAE) for this yet
            print("Note: cannot produce P(LAE) with on the fly model as yet")
            opts.lae_lines_only = True

            # XXXX This is tricky
            if opts.datevobs:
                print("Setting datevobs to {:s}. This overrides anything in catalogue".format(opts.datevobs))
                table["datevobs"] = opts.datevobs

            if "datevobs" not in table.columns:
                raise Exception("datevobs must be either in the catalogue or passed as an option for this input mode")


    # Optional flux recalibration
    if config.has_option('General', 'flux_recalib_fn'):
        recalib_fn = config.get('General', 'flux_recalib_fn')
    else:
        recalib_fn = None

    if config.has_option('General', 'flux_recalib_constant'):
        recalib_constant = config.getfloat('General', 'flux_recalib_constant')
    else:
        recalib_constant = 1.0

    # If generating simulation outputs stop here
    if opts.input_mode == "sim-random-shot":
        ifus = unique(table["ifuslot"])
        table["wave"] = (1.0 + table["z"])*config.getfloat("wavelengths", "LAE")
        #split_into_ifus(table, [opts.fname], ifus, opts.outname, NMAX=250)
        table.write(opts.outname + "/{:s}_full_catalogue.fits".format(opts.fname))
        return

    print("Adding noise to the main emission line and mocking detection!")

    # What S/N cuts to consider
    nsigmas = json.loads(config.get('General', 'nsigmas'))

    if not "on-the-fly" in opts.compl_model:
        nsigma = nsigmas[0]
        nsigmas = [nsigma]
        try:
            if len(nsigmas) > 1:
                print(""""Warning! Array of different sigmas only supported for
                          on the fly completeness. Only taking first nsigma
                          value.""")
        except TypeError:
            # Has no length so it's fine
            pass


    # define model of completeness
    if "on-the-fly" in opts.compl_model:
        completeness = OnTheFlyCompleteness(nsigmas, flim_model=opts.flim_model)
    elif "sncut" in opts.compl_model:
        completeness = SNRCUTCompleteness(config.get('Simulation', 'flux_limits'),
                                          nsigma, config.getfloat("wavelengths", "LAE"))
    elif "sencubes" in opts.compl_model:
        if "sencubes" in opts.input_mode:
            # XXX nsigma=1 hard coded for the flim cube values
            completeness = SensitivityHDF5Completeness(opts.fname, nsigma, recalib_constant=recalib_constant,
                                                       recalib_fn=recalib_fn,
                                                       mask_filename = opts.mask, flim_model=opts.flim_model)
        else:
            if opts.hdf5compl:
                completeness = SensitivityHDF5Completeness(opts.hdf5compl, nsigma, recalib_constant=recalib_constant,
                                                           recalib_fn=recalib_fn, mask_filename = opts.mask,
                                                           flim_model=opts.flim_model)
            else:
                raise Exception("Need to pass --hdf5compl if using sencubes completeness but not using sencubes as input")
    else:
        # this should never happen
        raise Exception("Completeness model not recognized")


    if not "on-the-fly" in opts.compl_model:
        datevobs = None
    else:
        datevobs = table["datevobs"]

    line_name = config.get("Simulation", "line")
    lf_sect = "{:s}_LF".format(line_name)
    if config.has_option(lf_sect, "linewidth_cdf"):
        lwa = LinewidthAssigner(config.get(lf_sect, "linewidth_cdf"))
        linewidths = lwa(len(table))
        table["linewidths"] = linewidths
    else:
        linewidths = None

    # the flux errors will be a little off ...
    table["FLUX_OBS_EXT"], table["FLUX_ERR_EXT"], dets, fracs, table["ifu"], ifuslots_all, apcor = \
                                              completeness.mock_detection_run(table["ra"], table["dec"],
                                                                              lambda_lae*(1.0 + table["z"]),
                                                                              table["flux_extincted"],
                                                                              datevobs=datevobs,
                                                                              linewidths=linewidths)


    # Detection info for the array of S/N cuts
    for nsigma in nsigmas:
        table["detected_{:2.1f}".format(nsigma)] = dets[nsigma]
        table["FRACDET_{:2.1f}".format(nsigma)] = fracs[nsigma]


    if type(apcor) != type(None):
        table["APCOR"] = apcor

    # Compatibility with some old
    # bug in an earlier release
    table["karl_ext_corr"] = 1.0

    # Cut to detected sources - without this super slow!!!
    #table = table[det]
    # and remove masked regions
    table = table[table["FLUX_ERR_EXT"] < 998]
    # Remove stuff not on any fiber
    table = table[table["ifu"] != "00000000000_0_multi_000_000_000_LU_000"]


    # Just output detected number
    if opts.nsrc_only:

        if not "sencubes" in opts.input_model or "lognorm" in opts.input_mode:
            print("WARNING: NSRC mode only tested for randoms!")

        with open(opts.outname, "w") as fp:
            for slot in ifuslots_all:
                n = len(table[table["ifuslot"] == slot])
                if "sencubes" in opts.mode and not "lognorm" in opts.mode:
                    n /= opts.mult
                fp.write("{:s} {:f}\n".format(slot.strip("ifuslot_"), n))

        return


    # Correct for extinction (removing Karl correction if needed)
    table["FLUX_OBS"] = table["FLUX_OBS_EXT"]/table["EXTINCTION"]/table["karl_ext_corr"]
    table["FLUX_ERR"] = table["FLUX_ERR_EXT"]/table["EXTINCTION"]/table["karl_ext_corr"]

    # Add observational errors to RA/DEC
    if config.has_option("Simulation", "astrom_err_as"):

        err_as = config.getfloat("Simulation", "astrom_err_as")
        err_dec = nr.normal(size=len(table), scale=err_as)
        err_ra = nr.normal(size=len(table), scale=err_as) / cos(deg2rad((table["dec"])))

        table["ra_obs"] = table["ra"] + err_ra / 3600.
        table["dec_obs"] = table["dec"] + err_dec / 3600.

    if not opts.lae_lines_only:
        print("Adding EW and other emission lines!")
        table, addl_emission_lines = add_continuum_ew_and_els(config, table, table["flux"], array(table["z_realspace_true"]),
                                                              ew, c_gen, nsubs=60)

        print("Adding noise to EW and other emission lines!")
        table = add_noisy_ew_and_el_estimate(table, config, table["ra"], table["dec"], table["flux"],
                                             table["FLUX_OBS"], lambda_lae*(1.0 + table["z"]),
                                             table["EW_TRUE"], table["ew_band_fnu"], table["r_fnu"], table["z_fnu"], im_survey,
                                             completeness, addl_el_names, addl_emission_lines)


        # Add P_LAE to catalogue
        print("Carrying out Bayesian classification")

        if type(addl_el_names) != type(None):
            addl_fluxes = array([table[x] for x in addl_el_names])
            addl_fluxes_error = array([table[x + "_ERROR"] for x in addl_el_names])
        else:
            addl_fluxes = None
            addl_fluxes_error = None

        if not opts.skip_plae:
            if opts.extended_output:

                table["PLAE_noerr"], table["PLAE_lum_noerr"], table["PLAE_ew_noerr"], table["PLAE_lines_noerr"]  = \
                    source_prob(config, table["ra"], table["dec"], table["z"], table["flux"], table["FLUX_ERR"],
                                table["EW_TRUE"], table["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                addl_fluxes_error, addl_el_names, "", extended_output=True, ignore_noise=True)

                table["PLAE_ignore_errors"], table["PLAE_lum_ignore"], table["PLAE_ew_ignore"], table["PLAE_lines_ignore"]  = \
                    source_prob(config, table["ra"], table["dec"], table["z"], table["FLUX_OBS"], table["FLUX_ERR"],
                                table["EW_OBS"], table["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                addl_fluxes_error, addl_el_names, "", extended_output=True, ignore_noise=True)

            else:
                table["PLAE"] = source_prob(config, table["ra"], table["dec"], table["z"], table["FLUX_OBS"], table["FLUX_ERR"],
                                            table["EW_OBS"], table["EW_ERR"], [None]*len(table), None, addl_fluxes,
                                            addl_fluxes_error, addl_el_names, "", extended_output=False)


    table.write(opts.outname)
