"""

Test the observational effects module

AUTHOR: Daniel Farrow (MPE)

"""


import pytest
from numpy.random import normal

from hetdex_api.flux_limits.hdf5_sensitivity_cubes import SensitivityCubeHDF5Container

from simcat.observational_effects import SNRCUTCompleteness, SensitivityCubeCompleteness, SensitivityHDF5Completeness



@pytest.fixture
def snr_cut_completeness(datadir):
    """
    SNRCUTCompleteness class object

    """
    nsigma_curve_file = datadir.join("Line_flux_limit_5_sigma_baseline.dat").strpath
    return SNRCUTCompleteness(nsigma_curve_file, 5.0, 1215.67)

@pytest.fixture
def sencubes_completeness(datadir):

    return SensitivityHDF5Completeness(datadir.join("test_scube_hdf.h5").strpath, 6.0)

@pytest.fixture
def scube_completeness(datadir):

    hdfcont = SensitivityCubeHDF5Container(datadir.join("test_scube_hdf.h5").strpath)
    scube = hdfcont.extract_ifu_sensitivity_cube("ifuslot_033") 

    return SensitivityCubeCompleteness(scube, 6.0)

@pytest.mark.parametrize("ra, dec, lambda_, cname, inrange", 
                         [
                          (0.0, 0.0, 4500.0, "snr_cut", True),
                          (0.0, 0.0, 42.0, "snr_cut", False),
                          (194.2284497, 51.2067188, 4500.0, "scube", True),
                          (194.2284497, 51.2067188, 3001.0, "scube", False),
                          (120.0, -30.0, 4500.0, "scube", False),
                          (194.2284497, 51.2067188, 4500.0, "hdf", True),
                          (194.2284497, 51.2067188, 3001.0, "hdf", False),
                          (120.0, -30.0, 4500.0, "hdf", False)
                         ]
                        )                           
def test_completeness_class(ra, dec, lambda_, cname, snr_cut_completeness, scube_completeness,
                            sencubes_completeness, inrange):

    if cname == "snr_cut":
        completeness = snr_cut_completeness
        sig = 5.0
    elif cname == "scube":
        completeness = scube_completeness
        sig= 6.0
    elif cname == "hdf":
        completeness = sencubes_completeness
        sig = 6.0

    NSRC = 100
    fluxes = 5.0e-17 + 5.0e-18*normal(size=NSRC)

    flux_noisey, std, det, compl, ifus, ifuall, norm = completeness.mock_detection_run([ra]*NSRC, 
                                                                                       [dec]*NSRC, 
                                                                                       [lambda_]*NSRC, 
                                                                                       fluxes)

    print(det)

    if inrange:
        assert any((flux_noisey - fluxes) > 0.0)
    else:
        # If out of range, ensure -99.0 and undetected
        assert not any(det[sig])
        assert all(flux_noisey < -98)

