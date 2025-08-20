import sys
try:
    import setuptools
except ImportError:
    from ez_setup import use_setuptools
    use_setuptools()

from setuptools import setup, find_packages


install_requires = ['numpy', 'astropy>=1.2, !=1.3.3', 'dustmaps', 'extinction' ]
if sys.version_info < (3, 2):  # add backported configparser module if py < 3.2
    install_requires.append('configparser')


extra_requires=['tox']

setup(
    # package description and version
    name="simcat",
    version="0.1.0",
    author="Daniel Farrow",
    author_email="dfarrow@mpe.mpg.de",
    description="Tools to produce simulated LAE/OII catalogues for HETDEX",

    # list of packages and data
    packages=find_packages(),
    include_package_data=True,
    # don't zip when installing
    zip_safe=False,

    # dependences
    setup_requires=['pytest-runner', ],
    install_requires=install_requires,
    extra_requires=extra_requires,

    entry_points = {'console_scripts':
                    ['hetdex_mock_catalogue = simcat.generate_catalogues:generate_catalogue',
                    ]
                   },

    classifiers=["Development Status :: 3 - Alpha",
                 "Environment :: Console",
                 "Intended Audience :: Developers",
                 "Intended Audience :: Science/Research",
                 "License :: OSI Approved :: GNU General Public License (GPL)",
                 "Operating System :: Unix",
                 "Programming Language :: Python :: 3.4",
                 "Programming Language :: Python :: 3.5",
                 "Topic :: Scientific/Engineering :: Astronomy",
                 "Topic :: Utilities",
                 ]
)
