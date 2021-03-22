"""
Read in a 5-sigma flux limit curve and, by rescaling it,
add SNR values and a noisy flux estimate to a catalogue

AUTHOR
Daniel Farrow (MPE) 2017

"""
from argparse import ArgumentParser
from astropy.table import Table
from scipy.interpolate import interp1d
from numpy import ones, array, errstate, isfinite
import numpy.random as nr

def read_flim_file(filename, random_flim_noise=None):
    """
    Read a file containing the flux limit, in the
    format of the Wiki flux limit predictions
    (from the Yorick code)

    Parameters
    ----------
    filename : str
        the filename of the flux limit file

    Returns
    -------
    flux_limits : callable
        a function that returns a flux limit
        when passed a redshift
    """

    # just apply the sensitivity estimates
    table_limit = Table.read(filename, 
                       names=['redshift',  'vertex', 'centered1', 'centered7'],
                       format='ascii') 
  
    flux_limits = interp1d(table_limit["redshift"], table_limit["centered1"], bounds_error=False, fill_value=0.0)
 
    #flux_limits = lambda x : 4e-17*ones(len(x))

    return flux_limits


def generate_snr_values(flux_limits, z, flux, seed=None, limits_rescale=None):
    """
    Generate SNR values and return them

    Parameters
    ----------
    flux_limits : callable
        function that returns a flux limit when passed 
        a redshift
    z : array
        redshifts
    flux : array
        fluxes (in erg/s/cm2)
    flux_err : array
        error on fluxes (stddev)

    Returns
    -------
    SNR, SNR_OBS : array
        predicted true and "observed" SNR.
        The latter is just a noisy version
        of the first
    """

    nr.seed(seed=seed)    

    if limits_rescale is None:
        limits_rescale = ones(len(z))

    flims = flux_limits(array(z))

    # do a simple rescaling
    # test for malmquist stuff  
    # XXX Hard-coded SNR value expected!
    flux_err = (limits_rescale*flims)/5.0
    flux_obs = flux + flux_err*nr.normal(size=len(flims))

    # avoid divide by zero errors. If noise is zero set SNR = 0
    with errstate(divide="ignore"):
        snr = flux/flux_err
        snr_obs = flux_obs/flux_err

        snr[~ isfinite(snr)] = -99
        snr_obs[~ isfinite(snr_obs)] = -99

    # Also need to not add this!
    # flux_err = flux_err*0.0
    
    return snr, snr_obs, flux_obs, flux_err


if __name__ == '__main__':

    # parse user arguments
    parser = ArgumentParser(description="Add SNR values to a catalogue, by rescaling an input flux limit curve")
    parser.add_argument('flimfile', type=str, help="""Filename containing a list of shots, and
                                                      the flux limit file corresponding to them.""")
    parser.add_argument('--flimdirect', action="store_true", help="""If passed, instead of passing a list
                                                                     of shots and flux limit files, pass
                                                                     the flux limit file directly""")
    parser.add_argument('--random-flim-noise', type=float, 
                        default=None, help="Specify the fractional random noise to add to the flux limit curve. %(default)s")

    parser.add_argument('catin', type=str, help="Input catalogue")
    parser.add_argument('catout', type=str, help="Output catalogue")
    
    opts = parser.parse_args()
    
    # add SNRs and output
    table = Table.read(opts.catin)
    
    #shot_names = table["SHOT_NAME"]
    
    
    snrs = 999*ones(len(table))
    snr_obs = 999*ones(len(table))
    flux_obs = 999*ones(len(table))
    
    # loop over list of shots names and flux limit files
    if not opts.flimdirect:
        with open(opts.flimfile, 'r') as fp:
            for line in fp:
                els = line.strip().split()
                if els[0] == "#":
                    continue
        
                # add flux limits for this shot
                sel = (shot_names == els[0])
                flux_limits = read_flim_file(els[1], random_flim_noise=opts.random_flim_noise)
                snrs[sel], snr_obs[sel], flux_obs[sel] = generate_snr_values(flux_limits, table[sel]['z'], table[sel]['flux'], 
                                                                             limits_rescale=table[sel]['KARL_SHOT_DEPTH_RESCALE'])
    else:
        flux_limits = read_flim_file(opts.flimfile, random_flim_noise=opts.random_flim_noise)
        snrs, snr_obs, flux_obs = generate_snr_values(flux_limits, table['z'], table['flux'])#, 
    #                                                  limits_rescale=table['KARL_SHOT_DEPTH_RESCALE'])
    
    table["SNR"] = snrs
    table["SNR_OBS"] = snr_obs
    table["FLUX_OBS"] = flux_obs
  
    table.write(opts.catout)















