"""

Compute the projection 
factors directly, without assuming
the usual Alcock-Paczynski formula.
These factors transform the r, mu of
a galaxy pair assuming the galaxies
where misclassified and received
the wrong redshift.

AUTHOR: Daniel Farrow (MPE; 2020)


"""

from configparser import ConfigParser
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from numpy import (repeat, arccos, array, linspace, deg2rad, rad2deg, 
                   sin, cos, pi, abs, sqrt, float64, ones)
from scipy.interpolate import interp1d

import astropy.units as u
from astropy.cosmology import z_at_value

from line_classifier.misc.tools import generate_cosmology_from_config
from decon_lightcone.correlation_functions import plot_polar_xi2d
from decon_lightcone.projection import Projection
from simcat.rotate import rotation_matrix, xyztoradec

def return_xyz_from_rmu(rs, mu, distance):
    """
    Return the x, y, z coordinates 
    for a pair of a given r and mu.
    Uses fixed line-of-sight direction
    (0, 0, 1)

    Parameters
    ----------
    rs : array
        the desired separations
    mu : float
        the r and mu of
        the desired pair
    distance : float
        the distance to 
        the pair center

    Returns
    -------
    x1, x2 : array
        arrays of 3-vectors to
        to two galaxies in
        the pair for each
        separation passed
    """
    # LoS vector
    los = [0, 0, distance]

    # vector parallel to LoS
    rvechat = [0, 0, 1]

    # Rotate to desired mu aroung y-axis
    m = rotation_matrix(rad2deg(arccos(mu)), [0, 1, 0])
    rvechat = m.dot(rvechat) 

    # Compute either end of pair
    rsvecs = repeat(rs, 3).reshape(len(rs), 3)
    x1 = los + rsvecs*rvechat/2. 
    x2 = los - rsvecs*rvechat/2. 

    return x1, x2

def compute_rmu(ra1, dec1, d1, ra2, dec2, d2):
    """
    Compute the r and mu of pairs of galaxies,
    always return 0<mu<1
    """
    x1 = d1*sin(deg2rad(ra1))*cos(deg2rad(dec1)) 
    y1 = d1*cos(deg2rad(ra1))*cos(deg2rad(dec1))
    z1 = d1*sin(deg2rad(dec1))

    x2 = d2*sin(deg2rad(ra2))*cos(deg2rad(dec2)) 
    y2 = d2*cos(deg2rad(ra2))*cos(deg2rad(dec2))
    z2 = d2*sin(deg2rad(dec2))

    los = 0.5*array([x1 + x2, y1 + y2, z1 + z2])
    rvec = array([x2 - x1, y2 - y1, z2 - z1])

    rs = sqrt(rvec[0]*rvec[0] + rvec[1]*rvec[1] + rvec[2]*rvec[2])
    los_norm = sqrt(los[0]*los[0] + los[1]*los[1] + los[2]*los[2])
    rl = rvec[0]*los[0] + rvec[1]*los[1] + rvec[2]*los[2]

    mus = rl/abs(rs*los_norm)
    mus[mus < 0.0] = -1.0*mus[mus < 0.0]
 
    return rs, mus


def return_mapping(cosmo, mu, rs, z, wlratio, zinterp, ax=None):
    """
    Return the mapping between r 
    and mu from the true to
    projected coordinates. 

    Parameters
    ----------
    cosmo : astropy.cosmology
        cosmology object to
        compute distances
    mu : float
        mu separation
    rs : array
        radial separations
    wlratio : float
        ratio of assumed 
        divided by true
        rest wavelength
    zinterp : callable
       returns redshift
       from comoving distance

    Returns
    -------
    rproj, muproj : array
        projected r and 
        mu coordinates 
    """

    distance = cosmo.comoving_distance(z).value
    x1, x2 = return_xyz_from_rmu(rs, mu, distance)

    # Compute ra/dec/z of projected galaxies
    ra1, dec1 = xyztoradec(x1.T[0,:], x1.T[1, :], x1.T[2, :])
    ra2, dec2 = xyztoradec(x2.T[0,:], x2.T[1, :], x2.T[2, :])
    dist1 = sqrt(x1.T[0,:]*x1.T[0,:] + x1.T[1, :]*x1.T[1, :] + x1.T[2, :]*x1.T[2, :]) 
    dist2 = sqrt(x2.T[0,:]*x2.T[0,:] + x2.T[1, :]*x2.T[1, :] + x2.T[2, :]*x2.T[2, :])
    z1 = zinterp(dist1)    
    z2 = zinterp(dist2) 

    zproj1 = (1.0 + z1)*wlratio - 1.0 
    zproj2 = (1.0 + z2)*wlratio - 1.0
    d1 = cosmo.comoving_distance(zproj1).value 
    d2 = cosmo.comoving_distance(zproj2).value 

    # Compute the new rs and mus
    rproj, muproj = compute_rmu(ra1, dec1, d1, ra2, dec2, d2)
 
    if ax:
        ax.plot([x1[-1, 0], x2[-1, 0]], 
                [x1[-1, 1], x2[-1, 1]], 
                [x1[-1, 2], x2[-1, 2]], "-", 
                label="mu = {:3.2f}".format(mu))

    return rproj, muproj, zproj1, zproj2

def run_tests(cosmo, rs, zinterp):
    """
    Do tests where the wavelength
    ratio = 1 (i.e. source positions
    not projected)

    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for z in [2.3, 2.5, 3.5]:
        for mu in [0.000, cos(deg2rad(45.0)), 1.000]:

            r, m, z1, z2 = return_mapping(cosmo, mu, rs, z, 1.000, 
                                          zinterp, ax=ax)
 
            try:
                # 0.05% error in r allowed 
                assert all(abs(100.0*(r - rs)/rs) < 0.05)
                assert all(abs(m - mu) < 5e-5)  
 
            except AssertionError as e:
                print(r)
                print(r - rs)
                print(m)
                print(m - mu)
                raise(e)
 
    plt.tight_layout()
    plt.legend()
    plt.show()
 
if __name__ == "__main__":

    # read config file 
    config = ConfigParser()
    config.read("common_configuration_stuff/lae_universe_spring.cfg")
    cosmo = generate_cosmology_from_config(config)

    rs = linspace(0.01, 190, 400)
    mus = linspace(0.0, 1.0, 400)

    # Produce interpolator for distance -> redshift 
    zs_for_interp = linspace(0.0, 1.0, 5000)
    rs_for_interp = cosmo.comoving_distance(zs_for_interp).value
    zinterp = interp1d(rs_for_interp, zs_for_interp)

    # run some basic tests
    test_plots = False
    if test_plots:
        run_tests(cosmo, rs, zinterp)

    # generate the r,mu -> r', mu' mapping
    #wl_ratio = config.getfloat("wavelengths", "LAE")/config.getfloat("wavelengths", "OII")
    wl_ratio = 3354.705/config.getfloat("wavelengths", "OII")
    zs_out = linspace((1.0/wl_ratio) - 1.0, 0.7, 3)
    r_out = -999*ones((len(zs_out), len(rs), len(mus)))
    mu_out = -999*ones((len(zs_out), len(rs), len(mus)))
    z1_out = -999*ones((len(zs_out), len(rs), len(mus)))
    z2_out = -999*ones((len(zs_out), len(rs), len(mus)))

    for i, z in enumerate(zs_out):
        for j, mu in enumerate(mus):
            r_out[i, :, j], mu_out[i, :, j], z1_out[i, :, j], z2_out[i, :, j] = return_mapping(cosmo, mu, rs, z, 
                                                                                               wl_ratio, zinterp)

    # save the projection to a file
    proj = Projection(zs_out, rs, mus, r_out, mu_out, 
                      z1_out, z2_out, wl_ratio)

    #proj.write("projection_table_nz200_smlalpha.fits")

    plot_transform = True
    if plot_transform:

        fig = plt.figure()
        ax = fig.add_subplot(121, polar=True) 
        plot_polar_xi2d(ax, rs, mus, r_out[2, :, :], s2=False)

        ax = fig.add_subplot(122, polar=True) 
        plot_polar_xi2d(ax, rs, mus, mu_out[2, :, :], s2=False)

        fig = plt.figure(figsize=(9,4))

        ax = fig.add_subplot(131, polar=True) 
        r, im, cb = plot_polar_xi2d(ax, rs, mus, z1_out[0, :, :] - z2_out[0, :, :], s2=False)
        cb.set_label("z1 - z2")

        ax = fig.add_subplot(132, polar=True) 
        r, im, cb = plot_polar_xi2d(ax, rs, mus, z1_out[1, :, :] - z2_out[1, :, :], s2=False) 
        cb.set_label("z1 - z2")

        ax = fig.add_subplot(133, polar=True) 
        r, im, cb = plot_polar_xi2d(ax, rs, mus, z1_out[2, :, :] - z2_out[2, :, :], s2=False)
        cb.set_label("z1 - z2")

        #ax = fig.add_subplot(324, polar=True) 
        #r, im, cb = plot_polar_xi2d(ax, rs, mus, z2_out[1, :, :], s2=False) 
        #cb.set_label("z2")

        #ax = fig.add_subplot(325, polar=True) 
        #r, im, cb = plot_polar_xi2d(ax, rs, mus, z1_out[2, :, :], s2=False)
        #cb.set_label("z1")

        #ax = fig.add_subplot(326, polar=True) 
        #r, im, cb = plot_polar_xi2d(ax, rs, mus, z2_out[2, :, :], s2=False) 
        #cb.set_label("z2")

        plt.tight_layout()
        plt.show()





