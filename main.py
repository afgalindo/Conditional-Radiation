#------------------------------------------------------------------------------------------------------------------------------
# Solve the Stochastic transport equation using the Stochastic-Galerkin method.
# Coefficients in the expansion

#-----------------------------------------------------------------------------------------------------------------------------
import numpy as np #import libraries that will be used
from scipy.sparse import coo_matrix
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
from Basis      import Basis
from Mesh       import Mesh 
from Quadrature import Quadrature
from Residual   import Residual
from Kinetic    import Kinetic
from Output     import Output

#Parameters
eps=1.0         #epsilon
sigma=0.0       #opacity
cv=0.1          #heat capacity
#Define cross sectiom sigma
#def sigma(x):
#     return 1.0 #This data corresponds to periodic problem. See reference 
#Initial conditions
#def init_T(x): #Initial temperature
 #    return (3.0+np.sin(np.pi*x))/4.0
def exact_rho(z,t): #exact rho, placeholder for now
     return 0.0

def exact_Er(z,t): #Exact Er for testing purposes.
     #return 2.0*np.cos(z)*np.sin(np.pi/6-t/np.sqrt(3.0))
     return np.cos(t)*np.cos(z)-np.sin(t)*np.sin(z)
def exact_F(z,t): #Exact F for testing purposes.
     #return (2.0/np.sqrt(3.0))*np.sin(z)*np.cos(t/np.sqrt(3.0)-np.pi/6)
     return np.cos(z)*np.sin(t)+np.cos(t)*np.sin(z)
def init_Er(z): #Initial radiation energy
     return exact_Er(z,0.0)

def init_F(z): #Initial radiation flux
     return exact_F(z,0.0)

def init_rho(z,mu): #This probably has to be precomputed
     return 0.5

def test_v(z): #Test function
     return z

def test_w(z): #Test function
     return (z+1.0)**2
#initial_datum=[init_rho,init_Er,init_F,init_T] # To be used when we implement the full system.
initial_datum=[init_rho,init_Er,init_F] #Free streaming regime
exact_datum  =[exact_rho,exact_Er,exact_F]


#Physical space data x:
x_left= 0.0 		#Left limit interval [x_left,x_right]. 
x_right=2.0*np.pi 	#Right limit interval [x_left,x_right].



# Define discretization parameters. 
# Discontinuous Galerkin method will be used to compute the coefficients(via solving a transport equation) of the chaos expansion. 
# For phyisical 
N_x=100  #Number of elements in the Galerkin discretization.
dgr=2   #Degree of the piecewise polynomial basis. 
N_g=1   #Number of ghost cells.
# For the angle part:
N=5	#Number of Gauss-Legendre quadrature points.  
N_mu=10; #Number of angles in the discretization of the angle part.

#----------------------------------------------------------------------------------------------------------------------------

def main():
     Final_Time=0.0 #Final time of the simulation.
     mesh=Mesh(N_x,N_g,x_left,x_right)
     basis=Basis(dgr) #Create the basis object.
     quadrature=Quadrature(3)
     kinetic=Kinetic(quadrature,mesh,basis,sigma,eps,cv,initial_datum,Final_Time)
     kinetic.Evolve_Kinetic()
     output=Output(kinetic,basis,mesh,exact_datum,Final_Time)
     #output.output_solution()
     residual =Residual(mesh,basis,quadrature,sigma,cv,eps)
     #Testing the discrete gradient function.
     v_test = residual.L2_projection(test_v)
     w_test = residual.L2_projection(test_w)
     #dg_test   = residual.L2_projection_quotient(v_test,w_test)
     dg_test = residual.discrete_gradient_quotient(v_test,w_test)
     output.output_file(dg_test,'dg_test.txt',lim_x=10)
     output.plot_from_files('dg_test.txt','dg_test.txt')
if __name__ == "__main__":
    main()