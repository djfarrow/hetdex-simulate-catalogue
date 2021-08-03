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
                                           ("lognorm_in_test.fits", None),
                                           ("lognorm_in_test.fits", ["--input-mode", "lognorm", "--compl-model", "sncut"]),
                                           ("lognorm_in_test.fits", ["--input-mode", "lognorm", "--compl-model", "sencubes",
                                                                     "--hdf5compl", "test_scube_hdf.h5"]),
                                           ("lognorm_in_test.fits", ["--input-mode", "lognorm", "--compl-model", "on-the-fly",
                                                                     "--datevobs", "20200617v017"]),  
                                           ("test_scube_hdf.h5", ["--input-mode", "sencubes","--compl-model", "sencubes"]), 
                                           ("test_randoms.fits", ["--input-mode", "ransack", "--compl-model", "sncut"]),
                                           ("test_randoms.fits", ["--input-mode", "ransack", "--compl-model", "sencubes",
                                                                  "--hdf5compl", "test_scube_hdf.h5"]),
                                           ("test_randoms.fits", ["--input-mode", "ransack", "--compl-model", "on-the-fly",
                                                                  "--datevobs", "20181204v028"])
                                         ])
def test_generate_catalogue(config_fn, input_, datadir, flags, tmpdir):
    """ 
    Test this runs and produces output for different 
    completeness models and inputs
    """

    infile = datadir.join(input_).strpath

    if type(flags) != type(None):
        if ".h5" in flags[-1]:
            flags[-1] = datadir.join(flags[-1]).strpath

    ofile = tmpdir.join("tmp.fits").strpath
    args = ["--skip_plae", config_fn, infile, ofile]

    if flags:
        for f in flags:
            print(f)
            args.append(f)

    generate_catalogue(args = args)

    assert isfile(ofile)

