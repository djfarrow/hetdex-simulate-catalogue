"""

Generate the rtoz.txt file

"""

from numpy import linspace, savetxt, transpose
from configparser import ConfigParser
from line_classifier.misc.tools import generate_cosmology_from_config


conf = ConfigParser()
zs = linspace(0.0, 10.0, 100000)

with open("common_configuration_stuff/lae_universe_spring.cfg", 'r') as fp:
    conf.read_file(fp)

cosmo = generate_cosmology_from_config(conf)
xs = cosmo.comoving_distance(zs)
savetxt("rtoz.txt", transpose([zs, xs]))
