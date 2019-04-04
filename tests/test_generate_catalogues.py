"""

Test the generate catalogues module

AUTHOR: Daniel Farrow (MPE)

"""
from os.path import isfile
from numpy import array
import pytest

from astropy.table import Table
from line_classifier.lfs_ews.equivalent_width import EquivalentWidthAssigner
from simcat.generate_catalogues import setup_l_con_ew_assigners, generate_catalogue



def test_setup_l_con_ew_assigners(config):
    """ Just test this runs """

    addl_el_names = ["NeIII", "H_beta", "OIII4959", "OIII5007"] 
    #l, con, ew = setup_l_con_ew_assigners(config, addl_el_names)


@pytest.mark.parametrize('input_, flags', [
                                           #("lognorm_in_test.fits", None),
                                           #("test_randoms.fits", ["--mode", "ransack"]),
                                           ("test_scube_hdf.h5", ["--mode", "sencubes"])
                                          ])

def test_generate_catalogue(config_fn, input_, datadir, flags, tmpdir):
    """ Test this runs and produces output """

    infile = datadir.join(input_).strpath

    ofile = tmpdir.join("tmp.fits").strpath
    args = ["--skip_plae", config_fn, infile, ofile]

    if flags:
        for f in flags:
            args.append(f)

    generate_catalogue(args = args)

    assert isfile(ofile)



