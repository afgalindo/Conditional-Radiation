#------------------------------------------------------------------------------------------------------------------------------
# Solve the Stochastic transport equation using the Stochastic-Galerkin method.
# Coefficients in the expansion

#-----------------------------------------------------------------------------------------------------------------------------
import numpy as np #import libraries that will be used
import math 
#############
#  Plotting #
#############
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.tri as mtri
##################
# File maging    #
##################
import os #Package to handle output 
import glob
#############
from Basis import Basis
from Mesh import Mesh 
from Quadrature import Quadrature
from Kinetic import Kinetic

#Parameters
eps=1.0         #epsilon
sigma=10.0      #opacity
cv=0.1          #heat capacity
#Define cross sectiom sigma
#def sigma(x):
#     return 1.0 #This data corresponds to periodic problem. See reference 
#Initial conditions
def init_T(x): #Initial temperature
     return (3.0+np.sin(np.pi*x))/4.0

def init_Er(x): #Initial radiation energy
     return 2.0*init_T(x)**4

def init_F(x): #Initial radiation flux
     return 0.0

def init_rho(x,mu): #This probably has to be precomputed
     return 0.5

initial_datum=[init_rho,init_Er,init_F,init_T]


#Physical space data x:
x_left=0.0 		#Left limit interval [x_left,x_right]. 
x_right=2.0 	#Right limit interval [x_left,x_right].



# Define discretization parameters. 
# Discontinuous Galerkin method will be used to compute the coefficients(via solving a transport equation) of the chaos expansion. 
# For phyisical 
N_x=16  #Number of elements in the Galerkin discretization.
dgr=1   #Degree of the piecewise polynomial basis. 

# For the angle part:
N=4	#Number of Gauss-Legendre quadrature points.  


#----------------------------------------------------------------------------------------------------------------------------

def main():
     Time=0.0 #Final time of the simulation.
     basis=Basis(dgr)
     mesh=Mesh(N_x,x_left,x_right)
     quadrature=Quadrature(N)
     kinetic=Kinetic(quadrature,basis,mesh,sigma,eps,cv,initial_datum)

if __name__ == "__main__":
    main()