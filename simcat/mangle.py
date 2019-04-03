"""

Wrapper to apply a Mangle mask
to the catalogue

"""
import os
import subprocess
from astropy.table import Table

def apply_mangle_mask(ra, dec, mask_fname, mangle_bin, tmpname="tmp.txt"):
    """
    Apply a Mangle mask to a catalogue. Return
    a list of indices that are in the mask as well as the
    ids corresponding to those indices. 

    Parameters
    ----------
    ra, dec : array
        arrays of right ascension and   
        declination
    mask_fname : str
        filename of the Mangle mask
    mangle_bin : str
        the location of the Mangle binaries
    tmpname: str
        a temporary name for the catalouge
        to feed to Mangle

    Return
    ------
    indices : array
       an array of indices that are in the mask,
       if in two polygons return the index twice
    polyids : array
       the polygon ids from the mask, corresponds to the 
       indices array
    """

    # Produce the text file of ra, dec
    table = Table([ra, dec])
    table.write(tmpname, format="ascii.no_header")
    
    # Run Mangle binary
    ployid_name = tmpname + ".polyid"
    args = [os.path.join(mangle_bin,"polyid"),  mask_fname, tmpname, ployid_name]

    if subprocess.call(args) is not 0:
        raise Exception("Attempt to run Mangle failed!")

    # Now load the polyid file and see which objects in mask
    indices = []
    polyids = []
    with open(ployid_name) as fp:
        fp.readline() # skip header line
        for i, line in enumerate(fp):
            els = line.split()
            # if has polyid
            if len(els) > 2:
                for el in els[2:]:
                    indices.append(i) # object index
                    polyids.append(el) # polygon id
    
    # remove temporary files
    os.remove(ployid_name)
    os.remove(tmpname)
        
    return indices, polyids 


if __name__ == "__main__":
    indices, polyids = apply_mangle_mask([180.0, 190.0, 214.7975, 214.935], [-10.0, 20.0, 52.789, 52.927], "mask_ps.ply", "/afs/ipp-garching.mpg.de/home/d/dfarrow/mangle2.2/bin")
 
    print(indices)
    print(polyids)




