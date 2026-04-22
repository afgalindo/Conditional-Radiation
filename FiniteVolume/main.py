import numpy as np
from math import *
from Mesh import Mesh 
from Kinetic import Kinetic
from Output import Output

# Datum for solving the problem 
# Initial data and exact solutions (For testing only we have the exact solutions)

# Energy density data
def exact_Er(z, t):
    return np.cos(t/np.sqrt(3)) * np.cos(z) # Only for tests.

def initial_Er(z):
    return np.ones_like(z)*7.716111*10**(-16)
    #return 1+0.2*np.sin(2*np.pi*z)
    #return exact_Er(z, 0.0)

# Flux data

def exact_F(z,t):    
    return np.sin(t/np.sqrt(3))*np.sin(z)/np.sqrt(3) # Only for tests.

def initial_F(z):
    return np.zeros_like(z) # Initial flux is zero everywhere.
    #return exact_F(z,0.0)

# Temperature data
def initial_T(z):
    return np.ones_like(z)*1.6667*10**(-1) # Initial temperature is 1 everywhere.
# Physics parameters
def sigma(t):
    return 1.0/t**3 # Opacity .
if __name__ == "__main__":
    # Final time of the simulation
    Final_Time = 15.0
    # Physical parameters
    epsilon    = 1.6875
    Cv         = 29.630/10.0
    T_incoming = 1.0
    # Mesh parameters
    z_min      = 0.0       #Left boundary interval
    z_max      = 1.0       #Right boundary interval
    Nx         = 100       #Number of cells
    Ng         = 1         # Number of ghost cells on each side of the domain
    # Construct the mesh class
    mesh       = Mesh(z_min, z_max, Nx, Ng)
    # Construct the kinetic class which solves the problem.
    kinetic    = Kinetic(mesh, epsilon, Cv, T_incoming,sigma, initial_Er, initial_F, initial_T, Final_Time)
    # Solve the problem
    kinetic.solve()
    #kinetic.save_results() # Save the results to a text file.
    output     = Output(kinetic, exact_Er, exact_F)
    #output.temperature_plot_test()
    output.plot_data()