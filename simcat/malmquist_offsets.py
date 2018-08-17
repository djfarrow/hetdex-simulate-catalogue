"""

Module to deal with modelling the Malmquist bias
that affects the predictions for fluxes of 
other emission lines from OII flux, when the 
OII sample is incomplete


AUTHOR: Daniel Farrow (MPE)

"""
import sys
from six import iteritems, viewitems
from numpy import (array, ones, linspace, random, histogram, digitize, sum, pi, sqrt, mean, 
                  transpose, isnan, copy)
from scipy.interpolate import RegularGridInterpolator
from astropy.io.fits import PrimaryHDU, ImageHDU, BinTableHDU, Column, HDUList
from astropy.io.fits import open as fitsopen

class MalmquistOffsetCube(object):
     """
     A class to store the offsets in the observed flux distribution
     of other (not-OII) emission lines in an OII spectra
     due to Malmquist bias from the OII line

     Parameters
     ----------
     offsets_dict : dictionary
         dictionary containing data
         cubes of offsets, stored under the
         name of the other emission line
         in consideration
     redshift_bins : array
         redshift bins of the datacubes
     sigma_oii_bins, sigma_other_bins : array
         sigma (error) bins of the data 
         cube
     oii_flux_bins : array
         bins centers of observed OII
         flux
     """ 

     def __init__(self, offsets_dict, redshift_bins, sigma_oii_bins, sigma_other_bins, oii_flux_bins):

         self.offsets_dict = offsets_dict
         self.redshift_bins = redshift_bins
         self.sigma_oii_bins = sigma_oii_bins
         self.sigma_other_bins = sigma_other_bins
         self.oii_flux_bins = oii_flux_bins
         self.interp_dict = {}

         print("Generating Malquist offset object with the following bins:")
         print(self.redshift_bins)
         print(self.sigma_oii_bins)
         print(self.sigma_other_bins)
         print(self.oii_flux_bins)

         for line_name, cube in iteritems(self.offsets_dict):
             self.interp_dict[line_name.upper()] = RegularGridInterpolator((self.redshift_bins, self.sigma_oii_bins, self.sigma_other_bins, self.oii_flux_bins), cube, 
                                                                           method="nearest", bounds_error = True)

     @classmethod
     def from_file(cls, filename):
         """
         Generate a MalmquistOffsetCube object from
         a file

         Parameters
         ----------
         filename : str
             a file containing a MalmquistOffsetCube
             saved using the MalmquistOffsetCube.save_cube
             method 
         """
         hdulist = fitsopen(filename)         
         bins_table = hdulist[1].data

         offsets_dict = {}

         # Loop over the other HDUs
         for image_hdu in hdulist[2:]:
             cube = image_hdu.data
             line_name = image_hdu.header["EXTNAME"]
             offsets_dict[line_name] = cube

         malmquist = cls(offsets_dict, bins_table.field("redshift_bins"), bins_table.field("sigma_oii_bins"), bins_table.field("sigma_other_bins"),
                         bins_table.field("oii_flux_bins"))

         hdulist.close()
         return malmquist

            
     def save_cube(self, filename): 
        """
        Save the cube to a fits file

        Parameters
        ----------
        filename : str
            filename of fits file to save to

        """
        hdulist = HDUList()

        # Create table with axis info
        c1 = Column(name="redshift_bins", array=self.redshift_bins, format="D")
        c2 = Column(name="sigma_oii_bins", array=self.sigma_oii_bins, format="D")
        c3 = Column(name="sigma_other_bins", array=self.sigma_other_bins, format="D")
        c4 = Column(name="oii_flux_bins", array=self.oii_flux_bins, format="D")
        table_hdu = BinTableHDU.from_columns([c1, c2, c3, c4])       
        hdulist.append(table_hdu)


        # Now loop over the emission lines saving the cubes
        for name, cube in iteritems(self.offsets_dict):
            image = ImageHDU(data=cube, name=name)
            hdulist.append(image)

        hdulist.writeto(filename)
       

     def return_offsets(self, line_name, redshifts, oii_sigmas, other_el_sigmas, oii_fluxes):
         """
         Return the Malmquist bias on the OII flux predicted flux
         of another emission line, and the observed distribution. Offset in
         sense of central value of a Gaussian of [Measured - Predicted] that
         has the Malmquist bias
 
         line_name : str
             name of emission line to consider
             (must be one of the simcat.universe defined 
              lines)

         """
         try:
             interpolater = self.interp_dict[line_name.upper()]
         except ValueError as e:
             print("Invalid line choice! Please choose from {:s}".format(viewkeys(self.offsets_dict)))

         # Set bright OII flux to 0.0 offset
         oii_fluxes = copy(oii_fluxes)
         over = oii_fluxes > self.oii_flux_bins[-1]
         oii_fluxes[over] = self.oii_flux_bins[-1]

         # Truncate fluxes under limit at limit
         under = oii_fluxes < self.oii_flux_bins[0]
         oii_fluxes[under] = self.oii_flux_bins[0]

         pts = transpose([redshifts, oii_sigmas, other_el_sigmas, oii_fluxes])
    
         try:
             offs =  array(interpolater(pts))
         except ValueError as e:
             print("Points outside interpolation range!")
             print(min(redshifts), max(redshifts))
             print(min(oii_sigmas), max(oii_sigmas))
             print(min(other_el_sigmas), max(other_el_sigmas))
             print(min(oii_fluxes), max(oii_fluxes))
             raise(e)


         if any(offs < -1):
             print("""Warning! {:d} Malmquist bias offsets in regimes 
                      without good offset measurements""".format(sum(offs < -98)))
             print(pts[offs < -1])
             offs[offs < -1] = 0.0

         return offs









 
