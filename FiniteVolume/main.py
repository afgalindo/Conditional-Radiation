import numpy as np
from math import *
from Quadrature import Quadrature
from Mesh import Mesh 
from Kinetic import Kinetic
from Output import Output
# Datum for solving the problem 
# Initial data and exact solutions (For testing only we have the exact solutions)
# Exact intensity data
def exact_I(z,mu,t):
    return 1+0.2*np.sin(z-mu*t)
# Energy density data
def exact_Er(z, t):
    #value = np.cos(t/np.sqrt(3))*np.cos(z)
    value=0.0
    if t==0:
        value=2.0+0.4*np.sin(z)
    else:
        value=2.0+0.4*np.sin(z)*np.sin(t)/t
    return value
def initial_Er(z):
    #return exact_Er(z,0)
    #return np.ones_like(z)*7.716111*10**(-16)
    return (1+0.2*np.sin(2*np.pi*z))**4
    #return exact_Er(z, 0.0)
# Flux data
def exact_F(z,t):   
    #value = 0.0 
    if t==0:
        value=np.zeros_like(z)
    else:
        value=0.4*np.cos(z)*(t*np.cos(t)-np.sin(t))/t**2  
    return value
    #return np.sin(t/np.sqrt(3))*np.sin(z)/np.sqrt(3) # Only for tests.
def initial_F(z):
    return np.zeros_like(z) # Initial flux is zero everywhere.
    #return exact_F(z,0.0)
# Conditional distribution data
def exact_rho(z, mu, t):
    #return exact_I(z,mu,t)
    return (exact_I(z, mu, t)-1.5*mu*exact_F(z,t))/exact_Er(z,t)

def initial_rho(z,mu):
    return 0.5
    #return exact_rho(z, mu, 0.0)

# Temperature data
def initial_T(z):
    return 1.0+0.2*np.sin(2.0*pi*z)#np.ones_like(z)#*1.6667*10**(-1) # Initial temperature is 1 everywhere.
# Physics parameters
def sigma(T):
    return np.ones_like(T)*1.0
    #return np.zeros_like(t) # Opacity is zero for testing purposes.
    #return 1.0/t**3 # Opacity for Marshak wave problem.
if __name__ == "__main__":
    # Final time of the simulation
    Final_Time = 10.0
    # Physical parameters
    epsilon    = 0.00001#/10.0
    Cv         = 1.0
    T_incoming = 1.0
    # Phase space parameters
    N_mu       = 100       # Number of discrete ordinates.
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
    output     = Output(kinetic, exact_rho,exact_Er, exact_F)
    output.plot_data_moments()
    #output.temperature_plot_test()
    #output.plot_rho_subplots()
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