"""

Module to deal with ra, dec rotation

"""
from numpy import rad2deg, deg2rad, cos, sin, dot, arctan2, arcsin, sqrt, array

def rotation_matrix(angle, axis):
    """
    Produce a 3D rotation matrix for a rotation of
    angle about unit vector axis

    Uses Euler-Rodrigues Formula

    """
    angle_rad = deg2rad(angle)
    a = cos(angle_rad/2.0)
    sina = sin(angle_rad/2.0)
    b = axis[0]*sina
    c = axis[1]*sina
    d = axis[2]*sina

    mat = [[a*a + b*b - c*c - d*d, 2.0*(b*c - a*d), 2.0*(b*d + a*c)],
           [2.0*(b*c + a*d), a*a + c*c - b*b - d*d, 2.0*(c*d - a*b)],
           [2.0*(b*d - a*c), 2.0*(c*d + a*b), a*a + d*d - b*b - c*c]]

    return array(mat)

def xyztoradec(x, y, z):

    R = sqrt(x*x + y*y + z*z) 
   
    ra = rad2deg(arctan2(y, x)) % 360.0
    dec = rad2deg(arcsin(z/R))

    return ra, dec


def generate_rotation_matrix(racen, deccen):
    """
    Assume input file has 0,0 as center. Return matrix to change 
    it to racen, dec cen

    TODO: Test for wider range of ra (possible dec flips)

    Parameters
    ----------
    racen, deccen : float 
        Central ra, dec of rotated system

    Returns
    -------
    mat : matrix
        rotation matrix to racen deccen

    """
    mat1 = rotation_matrix(racen, [0, 0, 1]) # ra
    mat2 = rotation_matrix(-1.0*deccen, dot(mat1, [0, 1, 0])) # dec

    return dot(mat2, mat1)


def do_rotation(table, racen, deccen):
    """
    Rotate the coordinates in table to
    new racen, deccen
    """
    mat = generate_rotation_matrix(racen, deccen)
    pos = [table["xcart"], table["ycart"], table["zcart"]]
    rpos = dot(mat, pos)
    table["ra"], table["dec"] = xyztoradec(rpos[0], rpos[1], rpos[2])

    #table["ra_unrot"], table["dec_unrot"] = xyztoradec(pos[0], pos[1], pos[2]) 
    #table["ra_unrot"][table["ra_unrot"] > 180.0] -= 360.0

