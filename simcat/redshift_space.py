"""
Module to deal with adding redshifts

AUTHOR: Daniel Farrow (MPE)

"""
from numpy import sqrt, einsum, linspace, cbrt
from numpy.random import uniform, normal
from scipy.interpolate import interp1d
import astropy.constants as const

def produce_r_to_z_spline(cosmo, nbins=4000, zmin=0.0, zmax=6.0):
    """
    Produce a spline to go from comoving distance
    to redshift

    """
    zs = linspace(zmin, zmax, nbins)
    rs = cosmo.comoving_distance(zs)

    return interp1d(rs, zs, fill_value="extrapolate")


def generate_redshifts(zmin, zmax, cosmo, size):
    """
    Generate redshifts uniform in the cube root of comoving distance

    Parameters
    ----------
    zmin, zmax : float
        minimum and maximum
        redshifts
    cosmo: astropy.cosmology
        a cosmology to use
    size : long
        the desired number of redshifts

    """

    zfunc = produce_r_to_z_spline(cosmo)

    # compute random distances and redshifts
    r3min = cosmo.comoving_distance(zmin)*cosmo.comoving_distance(zmin)*cosmo.comoving_distance(zmin)
    r3max = cosmo.comoving_distance(zmax)*cosmo.comoving_distance(zmax)*cosmo.comoving_distance(zmax)

    r3 = uniform(r3min.value, r3max.value, size=size)

    rdist = cbrt(r3)
    z = zfunc(rdist)

    return rdist, z


def return_rsd_z(x, y, z, vx, vy, vz, zz):
    """
    Return redshift with RSD effects.

    Parameters
    ----------
    x, y, z : array
        position wrt to observer
    vx, vy, vz : array
        velocity in km/s

    """
    pos = [x, y, z]
    vvec = [vx, vy, vz]
    R = sqrt(pos[0]*pos[0] + pos[1]*pos[1] + pos[2]*pos[2])

    vlos = einsum('ij,ij->j', pos, vvec)/R

    zz_rs = zz + (1.0 + zz)*vlos/(const.c.to('km/s').value)

    return zz_rs


def return_lae_offset_z(zz, config):
    """
    Return a redshift with an offset
    from the systemic redshift based
    off of Marcello Crosta's Master's
    thesis

    """

    mean_voffset = config.getfloat("LaeOffsets", "meanvoffset")
    sigma = config.getfloat("LaeOffsets", "sigma")
    vels = normal(size=len(zz), scale=sigma, loc=mean_voffset)

    zz_offset = zz + (1.0 + zz)*vels/(const.c.to('km/s').value)

    return zz_offset


def add_observed_redshift(table, config, wave_errs=None,
                          lambda_=1215.668):

    """
    Add observed redshifts to a catalogue, for
    line assumed to be an LAE with a true lambda
    give by lambda_

    Parameters
    ----------
    table: astropy.table:Table
        data table
    config: ConfigParser
        configuration containing the wavelengths
    wave_errs: array (optional)
        If not None add errors to the
        observed wavelength to make z_obs.
        (Default: None)
    lambda_: float
        the true wavelength of the line

    Returns
    -------
    table : astropy.table:Table
        a modified version of the imput table. With
        the following columns z_realspace_true, the
        actual redshift, z_realspace, the realspace
        redshift assuming LAE wavelength and z, the
        redshift-space redshift assuming LAE wavelength

    """

    # must be unrotated coords (or v and x, y z all rotated same way)
    zz_rs = return_rsd_z(table['xcart'], table['ycart'], table['zcart'],
                         table['vx'], table['vy'], table['vz'], table['z'])

    # apply RT offsets to LAE line
    if config.has_section('LAEOffsets'):
        table['z_zspace_no_lae_off'] = zz_rs
        zz_rs = return_lae_offset_z(zz_rs, config)

    # Realspace stuff
    table['z_realspace_true'] = table['z']
    table['z_realspace'] = (table['z'] + 1.0)*(lambda_/config.getfloat("wavelengths", "LAE")) - 1.0

    # Redshift space stuff
    table['z_redshift_space_true'] = zz_rs
    table['zoii'] = (zz_rs + 1.0)*(lambda_/config.getfloat("wavelengths", "OII")) - 1.0
    table['z'] = (zz_rs + 1.0)*(lambda_/config.getfloat("wavelengths", "LAE")) - 1.0

    # Add "observed" redshift with wavelength errors -- not currently used here
    # XXX might not behave in overlaps (might give same error on each repeat)
    if not isinstance(wave_errs, type(None)):
        l_lae = (zz_rs + 1.) * config.getfloat("wavelengths", "LAE") + wave_errs
        l_oii = (zz_rs + 1.) * config.getfloat("wavelengths", "OII") + wave_errs
        table["z_obs"] = l_lae / config.getfloat("wavelengths", "LAE") - 1.0
        table["zoii_obs"] = l_oii / config.getfloat("wavelengths", "OII") - 1.0

