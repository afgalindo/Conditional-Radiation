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

def initial_I(x, mu):
    return exact_I(x, mu, 0.0)
# Er information.
def exact_Er(x, t):
    valEr =0.0 
    if t == 0.0:
        valEr=2.0+0.4*sin(x)
    else:
        valEr=2.0+0.4*sin(x)*sin(t)/t
    return valEr

def initial_Er(x):
    #return exact_Er(x, 0.0) #for sigma =0. test
    return 1.0+0.2*sin(2.0*pi*x)
    #return 2.0

def exact_F(x,t):
    valF = 0.0
    # if t == 0.0:
    #     valF = 0.0
    # else:
    #     valF = 0.4*cos(x)*(t*cos(t)-sin(t))/t**2
    return valF

def initial_F(x):
    #return exact_F(x, 0.0) #for sigma =0. test
    return 0.0

def exact_rho(x, mu, t):
    val_rho = 0.0
    if t == 0.0:
         val_rho = 0.5
    else:
         val_rho=(exact_I(x, mu,t)- 1.5*mu*exact_F(x,t))/exact_Er(x,t)
    return val_rho
    #return exact_I(x,mu,t)
def initial_rho(x, mu):
    return 0.5
    #return exact_I(x,mu,0.0)

def initial_T(x):
    return 1.0
if __name__ == "__main__":
  

    mesh_params = {"left": 0.0, "right": 1.0, "Nx":20}
    fem_params = {"degree": 0, "variant": "GLL"}
    h = (mesh_params["right"] - mesh_params["left"])/ mesh_params["Nx"]
    quad_params = {"N": 5}
    time_params = {"Tmax": 20.0, "CFL":1.0/(2.0*(fem_params["degree"]+1)+1) } 
    problem_params = {"epsilon": 1.0}

    #print(f"Delta t: {delta_t:.12f}")
    solver = TransportSolver(mesh_params, fem_params, quad_params, time_params, problem_params, exact_I,
                             initial_rho_fn=initial_rho, exact_rho_fn=exact_rho, initial_Er=initial_Er,
                             exact_Er=exact_Er, initial_F=initial_F, exact_F=exact_F, initial_T=initial_T)
    solver.run()
    solver.plot()


    plot_dir = "Plots"
    os.makedirs(plot_dir, exist_ok=True)

    # # Plot exact rho for each mu at final time
    # x_vals = np.linspace(mesh_params["left"], mesh_params["right"], 200)
    # for i, mu in enumerate(solver.mu_vals):
    #     rho_vals = [exact_rho(x, mu, time_params["Tmax"]) for x in x_vals]
    #     plt.figure(figsize=(8, 5))
    #     plt.plot(x_vals, rho_vals, label=rf"Exact $\rho(x, \mu = {mu:.3f})$", color='blue', linewidth=2)
    #     plt.xlabel("x")
    #     plt.ylabel(r"$\rho(x, \mu)$")
    #     plt.title(rf"Exact $\rho$ at $\mu = {mu:.3f}$, t = {time_params['Tmax']:.3f}")
    #     plt.grid(True)
    #     plt.legend()
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(plot_dir, f"exact_rho_mu_{i}_t_{time_params['Tmax']:.3f}.png"))
    #     plt.close()
