import numpy as np
from math import *
from Quadrature import Quadrature
from Mesh import Mesh 
from Kinetic import Kinetic
from Output import Output
# Datum for solving the problem 
# initial intensity
def initial_I(z, mu):
    return np.where((z >= 0) & (z <= 0.5), (1.0**4), (0.1**4))*0.5
# Temperature data
def initial_T(z):
    return np.ones_like(z)*(1.6667*10**(-4)) # Initial temperature is 1.6667e-3 everywhere.
    #return np.where((z >= 0) & (z <= 0.5),  1.0, 0.1)

def initial_Er(z):
    return initial_T(z)**4 # Initial energy is 7.771611e-5 everywhere.
    #return np.where((z >= 0) & (z <= 0.5), 1.0**4, 0.1**4)
   
# Flux data
def initial_F(z):
    return np.zeros_like(z) # Initial flux is zero everywhere.
    #return exact_F(z,0.0)


def initial_rho(z,mu):
    return 0.5
# Physics parameters
def sigma(z,T):
    #value= np.ones_like(z) # Uniform opacity for Marshak wave problem.
    value = np.where((z >= 0) & (z <= 0.1), 1e-9, 1.0) # Opacity for Multi-Material Marshak wave problem.
    return value/T**3 # Opacity for Marshak wave problem.
if __name__ == "__main__":
    # Final time of the simulation
    Final_Time = 5.0    # Physical parameters
    print(Final_Time)
    epsilon    = 0.001#
    Cv         = 100
    T_incoming = 1.0
    # Phase space parametersç
    N_mu       = 10       # Nuber of discrete ordinates.
    # Mesh parameters
    z_min      = 0.0       #Left boundary interval
    z_max      = 1.0#2.0*np.pi    #Right boundary interval
    Nz         = 40      #Number of cells
    # QUadrature class
    quadrature = Quadrature(N_mu)
    # Construct the mesh class
    mesh       = Mesh(z_min, z_max, Nz)
    # Construct the kinetic class which solves the problem.
    kinetic    = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming,sigma, initial_rho, initial_Er, initial_F, initial_T, Final_Time)
    # Solve the problem
    kinetic.solve()
    #kinetic.save_results() # Save the results to a text file.
    output     = Output(kinetic)
    output.plot_data()
    
