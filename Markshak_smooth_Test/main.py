# import numpy as np
# from math import *
# from Quadrature import Quadrature
# from Mesh import Mesh 
# from Kinetic import Kinetic
# from Output import Output
# # Datum for solving the problem 

# # Exact energy data
# def initial_Er(z):
#     return 2.0+0.4*np.sin(z)
    
# # Flux data
# def initial_F(z):
#     return np.zeros_like(z) # Initial flux is zero everywhere.
#     #return exact_F(z,0.0)

# # Temperature data
# def initial_T(z):
#     return np.ones_like(z)*0.1#*1.6667*10**(-4) # Initial temperature is 1 everywhere.
# # initial intensity
# def initial_I(z,mu):
#     return 0.5*initial_T(z)**4
# def initial_rho(z,mu):
#     return 0.5
# # Physics parameters
# def sigma(T):
#     #return np.ones_like(T)
#     return np.zeros_like(T) # Opacity is zero for testing purposes.
#     #return 1.0/T**3 # Opacity for Marshak wave problem.
# if __name__ == "__main__":
#     # Final time of the simulation
#     Final_Time = 1.0    # Physical parameters
#     print(Final_Time)
#     epsilon    = 1.0#
#     Cv         = 296.30
#     T_incoming = 1.0
#     # Phase space parametersç
#     N_mu       = 5       # Nuber of discrete ordinates.
#     # Mesh parameters
#     z_min      = 0.0       #Left boundary interval
#     z_max      = 2.0*np.pi    #Right boundary interval
#     Nz         = 100      #Number of cells
#     # QUadrature class
#     quadrature = Quadrature(N_mu)
#     # Construct the mesh class
#     mesh       = Mesh(z_min, z_max, Nz)
#     # Construct the kinetic class which solves the problem.
#     kinetic    = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming,sigma, initial_rho, initial_Er, initial_F, initial_T, Final_Time)
#     # Solve the problem
#     kinetic.solve()
#     #kinetic.save_results() # Save the results to a text file.
#     output     = Output(kinetic)
#     output.plot_data()

import numpy as np
from math import *
from Quadrature import Quadrature
from Mesh import Mesh 
from Kinetic import Kinetic
from Output import Output
# Datum for solving the problem 
# initial intensity
def initial_I(z, mu):
    return np.where((z >= 0) & (z <= 0.5), (1.0**4) * 0.5, (0.1**4) * 0.5)

def initial_Er(z):
    return np.ones_like(z)
    #return np.where((z >= 0) & (z <= 0.5), 1.0**4, 0.5**4)
    
# Flux data
def initial_F(z):
    return np.zeros_like(z) # Initial flux is zero everywhere.
    #return exact_F(z,0.0)

# Temperature data
def initial_T(z):
    return np.ones_like(z)#*0.1#*1.6667*10**(-4) # Initial temperature is 1 everywhere.

def initial_rho(z,mu):
    return 0.5
# Physics parameters
def sigma(T):
    #return np.ones_like(T)
    return np.zeros_like(T) # Opacity is zero for testing purposes.
    #return 1.0/T**3 # Opacity for Marshak wave problem.
if __name__ == "__main__":
    # Final time of the simulation
    Final_Time = 0.01    # Physical parameters
    print(Final_Time)
    epsilon    = 1.0#
    Cv         = 296.30
    T_incoming = 1.0
    # Phase space parametersç
    N_mu       = 5       # Nuber of discrete ordinates.
    # Mesh parameters
    z_min      = 0.0       #Left boundary interval
    z_max      = 1.0#2.0*np.pi    #Right boundary interval
    Nz         = 100      #Number of cells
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
    