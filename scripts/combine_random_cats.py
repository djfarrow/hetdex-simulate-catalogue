"""

Combine multiple random catalogues into one. Assumes order 
of randoms is not important

"""

from __future__ import print_function
from argparse import ArgumentParser, SUPPRESS

# Parse command line arguments
parser = ArgumentParser(description="""Combine multiple random 
                                       catalogues in Ariel format""")

parser.add_argument('--output', help="Name of output file", default="combined.txt")
parser.add_argument('cats', nargs='+', help="Files to combine", metavar='cats')
opts = parser.parse_args()

# Read header from every randoms - to work out total number 
# of randoms
nrands = 0
fps = []
for fn in opts.cats:
    fp = open(fn, 'r')
    nrands += int(fp.readline())
    fps.append(fp)

print("Combining catalogues into one with {:d} randoms".format(nrands))
with open(opts.output, 'w') as fout:
    fout.write("{:d}\n".format(nrands)) 
    for fp in fps:
        for line in fp:
            fout.write(line)
        fp.close()







