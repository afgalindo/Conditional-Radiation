import numpy as np
from math import *
from Quadrature import Quadrature
from Mesh import Mesh 
from Kinetic import Kinetic
from Output import Output
# Datum for solving the problem 

# Exact energy data
def initial_Er(z):
    return np.ones_like(z)*7.716111*10**(-16)
    
# Flux data
def initial_F(z):
    return np.zeros_like(z) # Initial flux is zero everywhere.
    #return exact_F(z,0.0)

# Temperature data
def initial_T(z):
    return np.ones_like(z)*1.6667*10**(-4) # Initial temperature is 1 everywhere.
# initial intensity
def initial_I(z,mu):
    return 0.5*initial_T(z)**4
def initial_rho(z,mu):
    return 0.5
# Physics parameters
def sigma(T):
    #return np.ones_like(T)
    #return np.zeros_like(t) # Opacity is zero for testing purposes.
    return 1.0/T**3 # Opacity for Marshak wave problem.
if __name__ == "__main__":
    # Final time of the simulation
    Final_Time = 10.0
    # Physical parameters
    epsilon    = 1.6785#
    Cv         = 296.30
    T_incoming = 1.0
    # Phase space parameters
    N_mu       = 5       # Number of discrete ordinates.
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
    #output     = Output(kinetic)
    #output.temperature_plot_test()
   # output.plot_rho_subplots()
    #output.plot_data()
    #output.plot_error_rho()
    #output.plot_moments_rho()
    #Calculate errors
    #error_rho, error_Er, error_F = output.compute_errors()

    #print(f"Error Er: {error_Er:.16e}")
    #print(f"Error F: {error_F:.16e}")
    #print("\nErrors for rho across mu directions:")
    # print("-" * 45)
    # for m, err in enumerate(error_rho):
    #     mu_val = quadrature.mu[m]
    #     print(f"mu = {mu_val:10.6f} | Error: {err:.16e}")
    # print("-" * 45)