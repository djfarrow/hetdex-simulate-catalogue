"""

Compute the fraction detection as a function of z, 
from a simcat output catalogue

"""
from __future__ import print_function
from sys import stdout
import argparse
from numpy import linspace, histogram, savetxt, transpose, mean, std, sqrt
from numpy.random import normal
from astropy.table import Table

class ProgressBar(object):

    def __init__(self, max_, info_string="Progress: "):
        """ Put out the limits for the bar """
     
        self.bar_length = max_ + 1 + len(info_string)   
        print(('{:>' + str(self.bar_length) + '}').format('|'), end="\r")  
        print('{:s}|'.format(info_string), end="")

    def progress(self):
        """ Mark progress on the bar """
        print("-", end="")
        stdout.flush()

       
parser = argparse.ArgumentParser(description="""Compute and save histograms 
                                                 of n versus z, and save catalogue size.""")
parser.add_argument('--snr_cut', default=4.5, type=float)
parser.add_argument('--ncats', default=2000, type=int)
parser.add_argument('--snr-rescale', default=None, type=float)
parser.add_argument('file_template', type=str)
opts = parser.parse_args()


bins = linspace(1.5, 3.5, 800)
bcens = 0.5*(bins[1:] + bins[0:-1])

fp = open("number_in_mock_file_snr_rescale.txt", 'w')
n = 0
detfrac = []
det = []
max_ = opts.ncats
bar = ProgressBar(max_)

for i in range(1,max_ + 1):
    table = Table.read(opts.file_template.format(i))
    if opts.snr_rescale:
        snr_new = (table["SNR"]*opts.snr_rescale + normal(size=len(table["SNR"])))
        print(snr_new)
        sel = snr_new > opts.snr_cut
    else:
        sel = table["SNR_OBS"] > opts.snr_cut

    fp.write("{:s} {:d} {:d}\n".format(opts.file_template.format(i), len(table), len(table[sel])))
    hist_sel = histogram(table[sel]["z"], bins=bins)[0]
    hist = histogram(table["z"], bins=bins)[0]

    detfrac.append(1.0*hist_sel/hist)
    det.append(hist_sel)

    bar.progress()
    n += 1

print()
fp.close()

# Save number and standard error
savetxt("det_frac_f6e-18_100_snrrescale.txt", 
         transpose([bcens, mean(det, axis=0), std(det, axis=0)/sqrt(n), 
                    mean(detfrac, axis=0), std(detfrac, axis=0)/sqrt(n)]),
                    header="# redshift ndet ndet_err fracdet fracdet_err")

