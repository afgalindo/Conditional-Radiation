from time import ctime
from firedrake import * 
from firedrake.petsc import PETSc

from math import pi
import matplotlib.pyplot as plt
import numpy as np

#pylint: disable=invalid-name, unnecessary-lambda-assignment
print_ = PETSc.Sys.Print
# Mesh parameters
left   = 0.0     # Left endpoint of the interval
right  = 2.0*pi 
Lx     = right - left # Length of the interval
Nx     = 40 # Number of elements in the mesh
h      = Lx/Nx  # Mesh size
mesh_  = PeriodicIntervalMesh(Nx, Lx)  # Periodic mesh for the interval [left, right]
x_     = SpatialCoordinate(mesh_)        # Spatial coordinate   
        
#Finite element space parameters 
degree = 1 # Polynomial degree of the finite element space
fe = FiniteElement("DG","interval", degree, variant="GLL")  # Nodal DG using Gauss Lobatto-Legendre (GLL) nodes
# Create the function space
V = FunctionSpace(mesh_, fe) # Discontinuous Galerkin.
# Time-stepping parameters
Tmax = 0.5 # Final time of the simulation
CFL = 0.01  # Courant-Friedrichs-Lewy condition for stability
dt  = CFL*h/(2.0*(degree+1)+1)  # Time step size as a constant for Firedrake
dtc = Constant(dt)  # Time step size as a constant for Firedrake


u = Function(V) # Function to hold the solution
u.project(sin(x_[0]))  # Initial condition

u_np1, u_prev, dLu = Function(V), Function(V),  Function(V)
du_trial  = TrialFunction(V) # Trial function for the DG space du/dt
phi = TestFunction(V)  # Test function for the DG space

# Equation
n_ = FacetNormal(mesh_)
mu = 1.0 # Advection speed
mu_n = 0.5*(dot(mu, n_[0]) + abs(dot(mu, n_[0])))

RHS = (u*grad(phi)[0]*dx 
        -(phi('+')-phi('-'))*(mu_n('+')*u('+')-mu_n('-')*u('-'))*dS) #Right Hand Side
L = LinearVariationalProblem(phi*du_trial*dx, RHS, dLu)
u_solver = LinearVariationalSolver(L)


# Time loop
t = 0

rk_order = 4
if rk_order == 3:
    rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
elif rk_order == 4:
    rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]

while t < Tmax:
    # Update time step size if necessary
    if t + dt > Tmax:  # Adjust the time step to not exceed T
            dtc.assign(Tmax - t)
    # RK loop
    u_np1.assign(u)  # u^{n+1} = u^n.
    u_prev.assign(u) # Save u^n for the other stages.
    for i in range(len(rk_coeff[0])):
        u.assign(u_prev) # Reset u to u^n for each stage
        if i > 0:
            u += rk_coeff[1][i]*dt*dLu
        u_solver.solve()
        u_np1 += rk_coeff[0][i]*dt*dLu
    u.assign(u_np1)

    t += float(dtc)


print_(f"Finished at time t = {t}")

#########################################################
# Output and plotting
#########################################################
# Create a grid for plotting
num_plot_points = 100
x_vals = np.linspace(0, Lx, num_plot_points)

# Evaluate both functions on the grid
u_exact = Function(V).interpolate(sin(x_[0]-Tmax))  # Exact solution
# Print L2 errror
l2_error = sqrt(assemble((u-u_exact)*(u-u_exact)*dx))
print_(f"L2 error is {l2_error:.10f}")
u_vals = np.array([u.at(xi,) for xi in x_vals])
u_exact_vals = np.array([u_exact.at(xi,) for xi in x_vals])
# Plot
plt.figure(figsize=(8, 5))
plt.plot(x_vals, u_vals, label="DG solution", linewidth=2)
plt.plot(x_vals, u_exact_vals, label="Exact solution", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title(f"DG vs Exact at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"solution_at_t_{t:.2f}.png")
#plt.show()