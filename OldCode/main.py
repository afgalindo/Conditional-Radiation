#------------------------------------------------------------------------------------------------------------------------------
# Solve the Conditional radiation transport system.

#-----------------------------------------------------------------------------------------------------------------------------
import numpy as np #import libraries that will be used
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
from GLobatto_Quadrature import GLobatto_Quadrature
from GLegendre_Quadrature import GLegendre_Quadrature
#from Residual  import Residual
from Kinetic    import Kinetic
from Output     import Output
#Parameters
eps=1.0         #epsilon
cv=0.1          #heat capacity
#Define cross sectiom sigma
#def sigma(x):
#     return 1.0 #This data corresponds to periodic problem. See reference 
#Initial conditions
#def init_T(x): #Initial temperature
 #    return (3.0+np.sin(np.pi*x))/4.0

def exact_Er(z,t): #Exact Er for testing purposes.
     z=np.array(z) #Transform z to an array.
     if t==0.0:
          value = 2.0+0.4*np.sin(z)
     else:
          value = 2.0+0.4*np.sin(z)*np.sin(t)/t
     #return 2.0*np.cos(z)*np.sin(np.pi/6.0-t/np.sqrt(3.0))
     #return np.cos(t/np.sqrt(3.0))*np.cos(z)
     return np.cos(z+t) 
def grad_Er(z,t): #Gradient of Er for testing purposes.
     return -np.sin(z+t) #Gradient of Er for testing purposes.
def exact_F(z,t): #Exact F for testing purposes.
     z=np.array(z) #Transform z to an array.
     # if t==0.0:
     #      value = np.zeros_like(z)
     # else:
     #      value = 0.4*np.cos(z)*(t*np.cos(t)-np.sin(t))/t**2
     #return 2.0*np.sin(z)*np.cos(t/np.sqrt(3.0)-np.pi/6.0)/np.sqrt(3.0)
     #return np.sin(t/np.sqrt(3.0))*np.sin(z)/np.sqrt(3.0)
     return np.sin(z+t) #Exact F for testing purposes.
def init_Er(z): #Initial radiation energy
     return exact_Er(z,0.0) #Initial radiation energy

def init_F(z): #Initial radiation flux
     return exact_F(z,0.0) #Initial radiation flux

def exact_rho(z,mu,t): #exact rho, 
     return np.sin(z-mu*t) #Initial density
     #return 1.0#(exact_I(z,mu,t)-1.5*mu*exact_F(z,t))/exact_Er(z,t)

def init_rho(z,mu): #This probably has to be precomputed
     #z=np.array(z) #Transform z to an array.
     #Initial density
     #return 0.5
     return exact_rho(z,mu,0.0) #Initial density

def exact_I(z,mu,t): #Exact Intensity
     return 1.0+0.2*np.sin(z-mu*t)

def test_Er(z,t):
     return np.sin(z-0.7745966692414834*t)


#initial_datum=[init_rho,init_Er,init_F,init_T] # To be used when we implement the full system.
initial_datum=[init_rho,init_Er,init_F] #Free streaming regime
exact_datum  =[exact_rho,exact_Er,exact_F]


#Physical space data x:
x_left= 0.0 		#Left limit interval [x_left,x_right]. 
x_right=2.0*np.pi 	#Right limit interval [x_left,x_right].



# Define discretization parameters. 
# Discontinuous Galerkin method will be used to compute the coefficients(via solving a transport equation) of the chaos expansion. 
# For phyisical 
N_x=40  #Number of elements in the Galerkin discretization for physical space x.
nBas=3   #Number of interpolating points in the Nodal DG basis. 
N_g=1   #Number of ghost cells.
# For the angle part:
N_mu=2 #Number of angles in the discretization of the angle part.

#----------------------------------------------------------------------------------------------------------------------------

def main():
     Final_Time=0.1#Final time of the simulation.
     quadrature_x  = GLobatto_Quadrature(nBas) #Create the quadrature object for the physical space.
     quadrature_mu = GLegendre_Quadrature(N_mu)
     mesh=Mesh(N_x,N_g,x_left,x_right)
     basis=Basis(quadrature_x) #Create the Nodal basis object using the Gauss Lobatto points as nodes.
     kinetic=Kinetic(mesh,quadrature_x,basis,quadrature_mu,initial_datum,Final_Time) #Create the Kinetic object.
     kinetic.Evolve_Kinetic()
     b=1; #This is the gauss point in the phase space where we are evaluating the solution.
     print("gauss point b: ",quadrature_mu.return_quadrature()[0][b]) #Print the gauss point in the phase space.
     output= Output(kinetic,basis,mesh,quadrature_x,quadrature_mu,b,exact_datum,Final_Time) #Create the output object.
     output.output_solution()
     #---Print_error---#
     #Compute the exact solution at the gauss point b.
     L2_error=kinetic.residual.Compute_L2_error(kinetic.rho[b],test_Er,Final_Time)
     print("L2 error in Er: ",L2_error)
if __name__ == "__main__":
    main()