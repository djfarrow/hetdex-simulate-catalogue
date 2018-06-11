"""
Module to deal with adding redshifts

"""
from numpy import sqrt, einsum
from universe import wavelengths
import astropy.constants as const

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

def add_observed_redshift(table, lambda_=1215.67):
    """
    Add observed redshifts to a catalogue, for 
    line assumed to be an LAE with a true lambda
    give by lambda_

    Parameters
    ----------
    table : astropy.table:Table 
        data table
    lambda_ : float 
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
 
    # must be unrotated coords (or v and x, y z all rotaed same way)
    zz_rs = return_rsd_z(table['xcart'], table['ycart'], table['zcart'],
                         table['vx'], table['vy'], table['vz'], table['z'])

    # Realspace stuff
    table['z_realspace_true'] = table['z']
    table['z_realspace'] = (table['z'] + 1.0)*(lambda_/wavelengths["LAE"]) - 1.0

    # Redshift space stuff
    table['z_redshift_space_true'] = zz_rs
    table['zoii'] = (zz_rs + 1.0)*(lambda_/wavelengths["OII"]) - 1.0
    table['z'] = (zz_rs + 1.0)*(lambda_/wavelengths["LAE"]) - 1.0


