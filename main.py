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
from Residual  import Residual
#from Kinetic    import Kinetic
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

def exact_Er(z,t): #Exact Er for testing purposes.
     z=np.array(z) #Transform z to an array.
     if t==0.0:
          value = 2.0+0.4*np.sin(z)
     else:
          value = 2.0+0.4*np.sin(z)*np.sin(t)/t
     return 0.5*np.exp(-z*z) #value
def exact_F(z,t): #Exact F for testing purposes.
     z=np.array(z) #Transform z to an array.
     # if t==0.0:
     #      value = np.zeros_like(z)
     # else:
     #      value = 0.4*np.cos(z)*(t*np.cos(t)-np.sin(t))/t**2
     value=np.zeros_like(z)
     return -z*np.exp(-z*z) #value
def init_Er(z): #Initial radiation energy
     return exact_Er(z,0.0) #Initial radiation energy

def init_F(z): #Initial radiation flux
     return exact_F(z,0.0) #Initial radiation flux

def exact_rho(z,mu,t): #exact rho, 
     #return np.sin(z-mu*t) #Initial density
     return 1.0#(exact_I(z,mu,t)-1.5*mu*exact_F(z,t))/exact_Er(z,t)

def init_rho(z,mu): #This probably has to be precomputed
     z=np.array(z) #Transform z to an array.
     #Initial density
     return 0.5
     #return exact_rho(z,mu,0.0) #Initial density

def exact_I(z,mu,t): #Exact Intensity
     return 1.0+0.2*np.sin(z-mu*t)




#initial_datum=[init_rho,init_Er,init_F,init_T] # To be used when we implement the full system.
initial_datum=[init_rho,init_Er,init_F] #Free streaming regime
exact_datum  =[exact_rho,exact_Er,exact_F]


#Physical space data x:
x_left= 0.0 		#Left limit interval [x_left,x_right]. 
x_right=2.0*np.pi 	#Right limit interval [x_left,x_right].



# Define discretization parameters. 
# Discontinuous Galerkin method will be used to compute the coefficients(via solving a transport equation) of the chaos expansion. 
# For phyisical 
N_x=10  #Number of elements in the Galerkin discretization for physical space x.
nBas=5   #Number of interpolating points in the Nodal DG basis. 
N_g=1   #Number of ghost cells.
# For the angle part:
N_mu=3 #Number of angles in the discretization of the angle part.

#----------------------------------------------------------------------------------------------------------------------------

def main():
     Final_Time=0.0 #Final time of the simulation.
     quadrature_x  = GLobatto_Quadrature(nBas) #Create the quadrature object for the physical space.
     quadrature_mu = GLegendre_Quadrature(N_mu)
     mesh=Mesh(N_x,N_g,x_left,x_right)
     basis=Basis(quadrature_x) #Create the Nodal basis object using the Gauss Lobatto points as nodes.
     residual = Residual(mesh,quadrature_x,basis,quadrature_mu,sigma,cv,eps) #Create the residual object.
     Project_Er = residual.L2_projection(init_Er) #Project the initial condition for Er.
     grad_Er    = residual.discrete_gradient(Project_Er) #Compute the discrete gradient of Er.
     output  = Output(basis,mesh,quadrature_x,0,exact_datum,Final_Time) #Create the output object.
     filename = 'output.txt' #Output file name.
     output.output_file(grad_Er,filename,10) #Output the projected initial condition for Er.
     output.plot_from_file(filename,exact_F) #Plot the projected initial condition for Er.

     #kinetic=Kinetic(quadrature_mu,mesh,N_quadrature_in_x,basis,sigma,eps,cv,initial_datum,Final_Time)
     #kinetic.Evolve_Kinetic()
     #kinetic.Compute_Moments()
     #b=0; #This is the gauss point in the phase space where we are evaluating the solution.
     #print(quadrature_mu.g[b])
     #output.output_solution()
     
     
if __name__ == "__main__":
    main()