from operator import itemgetter
from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import matplotlib.pyplot as plt
from math import pi
from time import ctime
import os

from TransportSolver import TransportSolver

# rho information.
def exact_I(x, mu, t):
    return 1.0 + 0.2*sin(x - mu * t)
    #return 1+(x-mu*t)**2
    #return 1.0+(x+(1.0-t)*mu)**2
    #return 1.0 + 0.2*cos(x-(1.0-t)*mu)
def initial_I(x, mu):
    return exact_I(x, mu, 0.0)
# Er information.
def exact_Er(x, t):
    if t == 0.0:
        valEr=2.0+0.4*sin(x)
    else:
        valEr=2.0+0.4*sin(x)*sin(t)/t
    return valEr

def initial_Er(x):
    return 1.0+0.2*sin(2.0*pi*x)
    #return 7.716111*10.0**(-16.0)

def initial_F(x):
    return 0.0

# def initial_Er(x):
#     #return 1.0+0.2*sin(2.0*pi*x)
#     #return exact_Er(x, 0.0) #for sigma =0. test
#     value =0.0
#     if x<=0.0:
#         value = 1.0
#     else:
#         value = 0.5
#     return value

def exact_F(x,t):
    if t == 0.0:
        valF = 0.0
    else:
        valF = 0.4*cos(x)*(t*cos(t)-sin(t))/t**2
    
    return valF
# def initial_F(x):
#     #return 0.0
#     #return exact_F(x, 0.0) #for sigma =0. test
#     value = 0.0
#     if x<=0.0:
#         value = 0.9999
#     else:
#         value = 0.0
#     return value

def exact_rho(x, mu, t):
    #return sin(2.0*pi*(x-mu*t))
    if t == 0.0:
        val_rho = 0.5
    else:
        val_rho=(exact_I(x, mu,t)- 1.5*mu*exact_F(x,t))/exact_Er(x,t)
    return val_rho

def initial_rho(x, mu):
    return exact_rho(x, mu, 0.0)

def initial_T(x):
    return 1.0
    #return 1.6667*10.0**(-4.0)
if __name__ == "__main__":
  

    mesh_params = {"left": 0.0, "right": 1.0, "Nx": 100}
    fem_params = {"degree":0, "variant": "GLL"}
    h = (mesh_params["right"] - mesh_params["left"])/ mesh_params["Nx"]
    quad_params = {"N": 2}
    time_params = {"Tmax": 0.27, "CFL":1.0/(2.0*(fem_params["degree"]+1)+1) } 
    problem_params = {"epsilon": 1.0}

    #print(f"Delta t: {delta_t:.12f}")
    solver = TransportSolver(mesh_params, fem_params, quad_params, time_params, problem_params,
                             initial_rho=initial_rho, exact_rho=exact_rho, initial_Er=initial_Er,
                             exact_Er=exact_Er, initial_F=initial_F, exact_F=exact_F, initial_T=initial_T)
    solver.run()
    solver.plot()

    #solver.save_reference_solution("reference_solutions/fine_mesh.txt")
    #L2_error_rho = solver.compute_error_vs_reference_space("reference_solutions/fine_mesh.txt")
    #for i in range(solver.N):
    #    print(f"  L2 error for rho_{i}: {L2_error_rho[i]:.10e}")
