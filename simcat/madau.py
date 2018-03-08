'''
   Last updated: 4 Sep 2014

   (Original)
   Andrew Leung
   Rutgers University
   
   (Update)
   Daniel Farrow (MPE) - Wrote mktaueff_array

   mktaueff() adapted from Fortran subroutine Madau provided by Viviana Acquaviva
   realizetau() based on Madau (1995)
   
'''

import time
import numpy as np
from pylab import *
from scipy import special as sp

def mktaueff_array(lambdas_obs, zs):
    """
    Return the taueff of eq. 14
    of Madau 1995, expects array
    inputs. A rewrite of Andrew Leung's
    function to make it faster/more confusing
 
    Parameters
    ----------
    lambdas_obs : array
        array of wavelengths
    zs : array
        array of redshifts

    Returns
    -------
    taueff_matrix : 2D -array
        rows are the taueff as
        a function of lambda along
        the column, each row corresponds
        to a specific redshift 

    """

    ys = 1.0 + zs

    # Lyman alpha line blanketing parameters         
    aj = [3.6e-3, 1.7e-3, 1.2e-3, 9.3e-4]
    lambda_j = [1215.66, 1025.71, 972.53, 949.73]

    # Ranges between the transisitions
    ranges = [(1025.71, 1215.66), (972.53, 1025.71), (949.73, 972.53), (911.74, 949.73)]

    # Make big matrix of obs frame lambdas for each galaxy (every row a galaxy)
    lambda_obs_matrix = np.tile(lambdas_obs, (len(ys), 1))
   
    # Make matrix of 1+z, every row should be the same 1+z for the galaxy 
    ys_matrix = transpose(np.tile(ys, (len(lambdas_obs), 1)))

    # Make matrix of galaxy frame lambda (lambda_obs/(1+z))
    lambda_gal_matrix = np.divide(lambda_obs_matrix, ys_matrix) # element-wise division
        
    # Flatten matrices and assign correct tau for each source
    taueff_matrix = zeros(len(zs)*len(lambdas_obs))
    lambda_gal_matrix = lambda_gal_matrix.flatten()
    lambda_obs_matrix = lambda_obs_matrix.flatten()
    ys_matrix = ys_matrix.flatten()

    # Apply absorption lines
    for i, range_ in enumerate(ranges):

        sel = (lambda_gal_matrix >= range_[0]) & (lambda_gal_matrix <= range_[1])
        taueff_matrix[sel] = 0.
 
        # Generate tau for these ranges
        for taj, tlambda_j in zip(aj[:i+1], lambda_j[:i+1]):
            taueff_matrix[sel] += taj*np.power(lambda_obs_matrix[sel]/tlambda_j, 3.46)

    # Weird bonus bit, normal lines then the odd polynomial
    sel = (911.740 <= lambda_obs_matrix) & (lambda_gal_matrix < 911.74)
    taueff_matrix[sel] = 0.
    for taj, tlambda_j in zip(aj, lambda_j):
        taueff_matrix[sel] += taj*np.power(lambda_obs_matrix[sel]/tlambda_j, 3.46)

    x = lambda_obs_matrix[sel]/911.74
    y = ys_matrix[sel]
    taueff_matrix[sel] += 0.25*x**3.*(y**0.46-x**0.46) +9.4*x**1.5*(y**0.18-x**0.18) +0.7*x**3.*(y**(-1.32)-x**(-1.32)) -0.023*(y**1.68-x**1.68)
  
 
    # As in Leung, assume galaxies obscure all lambda_ < 912A
    sel = (lambda_gal_matrix <= 911.740)

    taueff_matrix[sel] = 1e32

    # Turn back into cube and return 
    return taueff_matrix.reshape(len(zs), len(lambdas_obs))



def mktaueff(lambdaobsframe,z):         ### make taueff for equation (14) in Madau (1995)

   y = 1.+z

   thfluxes = 1.
   taueff = 0.

   if ( (1025.71*y<=lambdaobsframe) and (lambdaobsframe<=1215.66*y) ):
      taueff = 0.0036*(lambdaobsframe/1215.66)**3.46

   if ( (972.53*y<=lambdaobsframe) and (lambdaobsframe<=1025.71*y) ):
      taueff = 0.0036*(lambdaobsframe/1215.66)**3.46 +0.0017*(lambdaobsframe/1025.71)**3.46

   if ( (949.73*y<=lambdaobsframe) and (lambdaobsframe<=972.53*y) ):
      taueff = 0.0036*(lambdaobsframe/1215.66)**3.46 +0.0017*(lambdaobsframe/1025.71)**3.46 +0.0012*(lambdaobsframe/972.53)**3.46

   if ( (911.74*y<=lambdaobsframe) and (lambdaobsframe<=949.73*y) ):
      taueff = 0.0036*(lambdaobsframe/1215.66)**3.46 +0.0017*(lambdaobsframe/1025.71)**3.46 +0.0012*(lambdaobsframe/972.53)**3.46 +0.00093*(lambdaobsframe/949.73)**3.46            ### 5n -> 1n

   if ( (911.740<=lambdaobsframe) and (lambdaobsframe<=911.74*y) ):
      x = lambdaobsframe/911.74
      taueff = 0.0036*(lambdaobsframe/1215.66)**3.46 +0.0017*(lambdaobsframe/1025.71)**3.46 +0.0012*(lambdaobsframe/972.53)**3.46 +0.00093*(lambdaobsframe/949.73)**3.46 +0.25*x**3.*(y**0.46-x**0.46) +9.4*x**1.5*(y**0.18-x**0.18) +0.7*x**3.*(y**(-1.32)-x**(-1.32)) -0.023*(y**1.68-x**1.68)

   ### we have assumed no photons with lambda_rest < 912 A can exist in galaxies (galaxies are their own Lyman limit)

   # photoelectric absportion by intervening systems (section 2.5) - I think
   if (lambdaobsframe<=911.740*y):
      taueff = 1e32

   thfluxes = thfluxes*np.exp(-taueff)
   lambdarestframe = lambdaobsframe/y

   return taueff



def realizetau(lambdaobsframe,z):         ### cumulative probability of p(tau) is P(>tau) = erf(0.5*taueff/tau**0.5)
   t0 = time.time()
   
   thislist = []
   r = rand(len(z))

   for i in range(len(z)):                           ### Monte Carlo simulation of optical depth tau realized from cumulative distribution
      taueff = mktaueff(lambdaobsframe,z[i])
      arg = sp.erfinv(r[i])
      tau = (0.5*taueff/arg)**2
      thislist.append(tau)
   
      if i%100000==0: print('madau.realizetau(), '+str(i+1)+'st loop to realize optical depth tau at lambda_EL: %.2f seconds' % (time.time()-t0))

   return thislist





'''
   subroutine Madau(Th,z,writeout)
   ! does not include effect of dimming by distance!
   implicit none
   Type(TheoryFluxes) Th
   
   real z, x, y
   real, dimension(:), allocatable :: negtaueff
   integer i
   logical writeout
   
   allocate(negtaueff(Th%nofluxes))
   
   y = (1.0+z)
   if (writeout) then
   open(20,file='IGMdustcorrectedfluxes.dat')
   end if
   do i = 1, Th%nofluxes
   
   negtaueff(i) = 0. !this is - taueff
   
   if ((1026.0*y.le.(Th%lambdaobsframe(i))).and.((Th%lambdaobsframe(i)).le.1216.0*y)) then
   negtaueff(i) = -0.0036*(Th%lambdaobsframe(i)/1216.0)**3.46
   end if
   
   if (973.0*y.le.(Th%lambdaobsframe(i)).and.((Th%lambdaobsframe(i)).le.1026.0*y)) then
   negtaueff(i) = -0.0036*(Th%lambdaobsframe(i)/1216.0)**3.46 -0.0017*(Th%lambdaobsframe(i)/1026.0)**3.46
   end if
   
   if (950.0*y.le.(Th%lambdaobsframe(i)).and.((Th%lambdaobsframe(i)).le.973.0*y)) then
   negtaueff(i) = -0.0036*(Th%lambdaobsframe(i)/1216.0)**3.46 -0.0017*(Th%lambdaobsframe(i)/1026.0)**3.46 -0.0012*(Th%lambdaobsframe(i)/973.0)**3.46
   end if
   
   if (912.0*y.le.(Th%lambdaobsframe(i)).and.((Th%lambdaobsframe(i)).le.950.0*y)) then
   negtaueff(i) = -0.0036*(Th%lambdaobsframe(i)/1216.0)**3.46 -0.0017*(Th%lambdaobsframe(i)/1026.0)**3.46 -0.0012*(Th%lambdaobsframe(i)/973.0)**3.46 -0.00093*(Th%lambdaobsframe(i)/950.0)**3.46 !5n -> 1n
   end if
   
   if (912.0.le.(Th%lambdaobsframe(i)).and.((Th%lambdaobsframe(i)).le.912.0*y)) then
   x = Th%lambdaobsframe(i)/912.0
   negtaueff(i) = -0.0036*(Th%lambdaobsframe(i)/1216.0)**3.46 -0.0017*(Th%lambdaobsframe(i)/1026.0)**3.46 -0.0012*(Th%lambdaobsframe(i)/973.0)**3.46 -0.00093*(Th%lambdaobsframe(i)/950.0)**3.46 -0.25*x**3.*(y**0.46 - x**0.46) - 9.4*x**1.5*(y**0.18-x**0.18) &
   - 0.7*x**3.*(y**(-1.32) -x**(-1.32)) + 0.023*(y**1.68 - x**1.68)
   end if
   
   !We actually assume that no photons with lambda(rest frame) < 912 A can exist in galaxies (galaxies are their own Lyman limit)
   
   if (Th%lambdaobsframe(i).le.912.0*y) then
   negtaueff(i) = -1e32
   end if
   
   Th%thfluxes(i) = Th%thfluxes(i)*exp(negtaueff(i))
   
   if (writeout) then
   write(20,*), Th%lambda(i), Th%lambdaobsframe(i), Th%thfluxes(i), exp(negtaueff(i))
   end if
   
   end do
   
   if (writeout) then
   close(20)
   end if
   end subroutine Madau

'''
