########################################################################
# This code is a Firedrake implementation of a transport solver
# using a Nodal discontinuous Galerkin (DG) method for solving the
# transport equation in a periodic interval. 
########################################################################
from operator import itemgetter
from time import ctime
from firedrake import * 
from firedrake.petsc import PETSc
from math import pi
import matplotlib.pyplot as plt
import numpy as np

##################################################################
# PROBLEM PARAMETERS
##################################################################
mesh_params    = {"left": 0.0,"right": 2.0 * pi,"Nx": 20} # Mesh parameters
fem_params     = {"degree": 1,"variant": "GLL"}            # Nodal DG with GLL nodes
quad_params    = {"N": 5}                                 # Phase space quadrature parameters
time_params    = {"Tmax": 10.0,"CFL": 0.1}                 # Time-stepping parameters
problem_params = {"epsilon": 1.0}                      # Problem parameters, not used in this example      
##################################################################
# Exact solution and initial datum
###################################################################
def exact_rho(x, mu, t):
    """Exact solution for the conditional density rho"""
    return 1.0 + 0.2 * cos(x-mu*t)
def initial_rho(x,mu):
    """Initial condition for the conditional density rho"""
    return exact_rho(x, mu, 0.0)
def main():
    print_ = PETSc.Sys.Print
    verbosefreq = 10
    ##################################################################
    # Unpack parameters from dictionaries
    left, right, Nx = itemgetter("left", "right", "Nx")(mesh_params) # Mesh parameters
    degree, DGtype  = itemgetter("degree", "variant")(fem_params)    # Finite element parameters
    N               = itemgetter("N")(quad_params)                   # Phase space quadrature parameters
    Tmax, CFL       = itemgetter("Tmax", "CFL")(time_params)         # Time-stepping parameters
    epsilon         = itemgetter("epsilon")(problem_params)          # Problem parameters, not used in this example
    # Construct the mesh and function spaces
    Lx     = right - left                 # Length of the interval
    h      = Lx / Nx                      # Mesh element size 
    mesh_  = PeriodicIntervalMesh(Nx, Lx) # Periodic mesh for the interval [left, right]
    x_     = SpatialCoordinate(mesh_)     # Spatial coordinate 
    n_     = FacetNormal(mesh_)           # Normal vector on the mesh facets
    # Create the function space Using a Nodal DG space with GLL nodes
    fe = FiniteElement("DG", "interval", degree, variant=DGtype)
    V  = FunctionSpace(mesh_, fe)  # Nodal Discontinuous Galerkin space
    # Gauss-Legendre quadrature for the phase space mu
    mu_pre, w_pre = np.polynomial.legendre.leggauss(N)  # Legendre-Gauss quadrature points and weights
    mu = [Constant(mu_pre[i]) for i in range(N)] # Wrapping it up as a constant for each phase space point mu[i]
    w = [Constant(w_pre[i]) for i in range(N)] #  Wrapping it up as a constant for each phase space point omega[i]
    # Inverse knudsen number.
    eps_inv   = Constant(1.0 / epsilon)  # Inverse of the Knudsen number, not used in this example 
    # Create time stepping parameters 
    dt  = CFL * h / (2.0 * (degree + 1) + 1)
    dtc = Constant(dt)

    ################################################################
    # Set up for rho
    ####################################################################################################################
    # Set up initial conditions for rho
    rho       = [Function(V).project(initial_rho(x_[0],mu[i])) for i in range(N)] # Create a list of functions for the density rho in each phase space point mu[i] 
    # Trial functions for the time derivative of rho
    rho_trial = [TrialFunction(V) for i in range(N)] # Trial functions for the DG space drho/dt
    # Auxiliary functions for time-stepping
    rho_np1   = [Function(V) for i in range(N)] # Functions to hold the solution at the next time step.
    rho_prev  = [Function(V) for i in range(N)] # Functions to hold the solution at the previous time step.
    dLrho     = [Function(V) for i in range(N)] # Functions to hold the residual.  
    # Test functions for the DG space.
    phi       = [TestFunction(V) for i in range(N)] # Test functions for the DG space rho
    ######################################################################################################################
    # Set up the Right hand side and linear variational problems for each phase space point mu[i]
    ##########################################################################################
    mu_n       = [0.5*(dot(mu[i], n_[0]) + abs(dot(mu[i], n_[0]))) for i in range(N)]   # This helps us define the numerical flux for the advection term.
    RHS_rho = [
         eps_inv * (
             (mu[i]*rho[i]*grad(phi[i])[0])*dx
             - ((phi[i]('+') - phi[i]('-')) *(mu_n[i]('+')*rho[i]('+') - mu_n[i]('-')*rho[i]('-'))) * dS) 
             for i in range(N)] #Right Hand Side for each phase space point 
    L_rho      = [LinearVariationalProblem(phi[i]*rho_trial[i]*dx, RHS_rho[i], dLrho[i]) for i in range(N)] # Linear variational problem for each phase space point
    rho_solver = [ LinearVariationalSolver(L_rho[i]) for i in range(N)] # Create a solver for the linear variational problem for each phase space point
    
    
    t = 0
    count = 0
    rk_order = 3
    if rk_order == 3:
        rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
    elif rk_order == 4:
        rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]

    while t < Tmax:
        if (count % verbosefreq) == 0:
            print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

        if t + dt > Tmax:
            dtc.assign(Tmax - t)

        for i in range(N):
            rho_np1[i].assign(rho[i])
            rho_prev[i].assign(rho[i])

        for k in range(len(rk_coeff[0])):
            for i in range(N):
                rho[i].assign(rho_prev[i])

            if k > 0:
                for i in range(N):
                    rho[i] += rk_coeff[1][k] * dt * dLrho[i]

            for i in range(N):
                rho_solver[i].solve()
                rho_np1[i] += rk_coeff[0][k]*dt*dLrho[i]

        for i in range(N):
            rho[i].assign(rho_np1[i])
        # Update time
        t += float(dtc)
        count += 1

    print_(f"Finished at t = {t:.4f}")
    # Post-processing: plot for each mu_i comparing numerical and exact solution
    num_plot_points = 100
    x_vals = np.linspace(left, right, num_plot_points)

    for i in range(N):
        # Compute exact solution values at the quadrature point mu[i]
        exact_vals = np.array([exact_rho(x, mu_pre[i], Tmax) for x in x_vals])
        # Compute numerical DG solution values at the plot points
        numerical_vals = np.array([rho[i].at(xi) for xi in x_vals])

        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, numerical_vals, label=f"DG solution (mu={mu_pre[i]:.3f})", linewidth=2)
        plt.plot(x_vals, exact_vals, label="Exact solution", linestyle='--', linewidth=2)
        plt.xlabel("x")
        plt.ylabel(r"$\rho(x, \mu)$")
        plt.title(f"Numerical vs Exact solution at mu = {mu_pre[i]:.3f}, t = {Tmax:.2f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"rho_vs_exact_mu_{i}_t_{Tmax:.2f}.png")
        plt.close()  # Close figure to avoid display overlap


if __name__ == "__main__":
    main()
