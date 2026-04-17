from operator import itemgetter
from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import matplotlib.pyplot as plt
from math import pi
from time import ctime
import os

from MomentSolver import MomentSolver


# Er information.
def exact_Er(x, t):
    return cos(x +t)

def initial_Er(x):
    return exact_Er(x, 0.0) #for sigma =0. test

def exact_F(x,t):
    return cos(x+t)
def initial_F(x):
    return exact_F(x, 0.0) #for sigma =0. test
    
if __name__ == "__main__":
  

    mesh_params = {"left": 0.0, "right": 2.0*pi, "Nx":10}
    fem_params = {"degree":1, "variant": "GLL"}
    h = (mesh_params["right"] - mesh_params["left"])/ mesh_params["Nx"]
    time_params = {"Tmax": 0.0,"CFL":1/(2.0*(fem_params["degree"]+1)+1) } 
    problem_params = {"epsilon": 1.0}

    #print(f"Delta t: {delta_t:.12f}")
    solver = MomentSolver(mesh_params, fem_params, time_params, problem_params,
                             initial_Er=initial_Er,exact_Er=exact_Er, 
                             initial_F=initial_F, exact_F=exact_F)
    solver.run()
    solver.plot()


    #plot_dir = "Plots"
    #os.makedirs(plot_dir, exist_ok=True)
    #solver.save_reference_solution("reference_solutions/fine_mesh.txt")
    # Compute error against reference
    #L2_Er, L2_F = solver.compute_error_vs_reference_space("reference_solutions/fine_mesh.txt")

    #print(f"L2 Error in Er against reference: {L2_Er:.10e}")
    #print(f"L2 Error in F  against reference: {L2_F:.10e}")