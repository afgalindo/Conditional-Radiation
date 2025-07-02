from time import ctime
from firedrake import * 
from firedrake.petsc import PETSc

from math import pi
import matplotlib.pyplot as plt
import numpy as np

#pylint: disable=invalid-name, unnecessary-lambda-assignment
print_ = PETSc.Sys.Print
verbosefreq = 10
# Mesh parameters
left   = 0.0     # Left endpoint of the interval
right  = 2.0*pi 
Lx     = right - left # Length of the interval
Nx     = 10 # Number of elements in the mesh
h      = Lx/Nx  # Mesh size
mesh_  = PeriodicIntervalMesh(Nx, Lx)  # Periodic mesh for the interval [left, right]
x_     = SpatialCoordinate(mesh_)        # Spatial coordinate   
n_ = FacetNormal(mesh_)
n   = n_[0]

#Finite element space parameters 
degree = 1 # Polynomial degree of the finite element space
#fe = FiniteElement("DG","interval", degree, variant="GLL")  # Nodal DG using Gauss Lobatto-Legendre (GLL) nodes
# Create the function space
#V = FunctionSpace(mesh_, fe) # Discontinuous Galerkin.
V = FunctionSpace(mesh_,"DG",degree)
# Time-stepping parameters
Tmax = 0.1 # Final time of the simulation
CFL = 0.1  # Courant-Friedrichs-Lewy condition for stability
dt  = CFL*h/(2.0*(degree+1)+1)  # Time step size as a constant for Firedrake#
dtc = Constant(dt)  # Time step size as a constant for Firedrake

# Defining functions and equations.
U   = Function(V)
W   = Function(V)
Er  = Function(V, name="energy") # Function to hold the solution Er. Energy is a function of time.
F   = Function(V, name="flux")   # Function to hold the flux F. Flux is a function of time.  
Edd = Function(V, name="Eddington factor") # Function to hold the Eddington factor
# Initial condition.
U.project(0.5*cos(x_[0]))  # Initial condition for Er
W.interpolate(0.5*cos(x_[0]))   # Initial condition for F
Edd.interpolate(1.0/3.0)        # Initial condition for Eddington factor
#max_sqrt_Edd = sqrt(1.0/3.0)
# Variables 
U_np1, U_prev, dLU = Function(V), Function(V),  Function(V)
W_np1, W_prev, dLW = Function(V), Function(V),  Function(V)
dU_trial, dW_trial  = TrialFunction(V), TrialFunction(V) # Trial function for the DG space dEr/dt, dF/dt
phi = TestFunction(V)  # Test function for the DG space. U
theta = TestFunction(V) # Test function for the DG space V.

print_("Done")


un_U = 0.5*(dot(-sqrt(Edd), n_[0]) + abs(dot(-sqrt(Edd), n_[0])))
un_W = 0.5*(dot(sqrt(Edd), n_[0]) + abs(dot(sqrt(Edd), n_[0])))

RHS_U = (-sqrt(Edd)*U*grad(phi)[0]*dx 
        -(phi('+')-phi('-'))*(un_U('+')*U('+')-un_U('-')*U('-'))*dS) #Right Hand Side

RHS_W = (sqrt(Edd)*W*grad(theta)[0]*dx 
        -(theta('+')-theta('-'))*(un_W('+')*W('+')-un_W('-')*W('-'))*dS) #Right Hand Side

print_("Done")
L_U = LinearVariationalProblem(phi*dU_trial*dx, RHS_U, dLU)

L_W = LinearVariationalProblem(theta*dW_trial*dx, RHS_W, dLW)
print("Done F")
U_solver = LinearVariationalSolver(L_U)
W_solver  = LinearVariationalSolver(L_W)


# Time loop
# t = 0
# count= 0
# rk_order = 4
# if rk_order == 3:
#     rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
# elif rk_order == 4:
#     rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]

# while t < Tmax:
#     if (count % verbosefreq) == 0:
#         print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")
#     # Update time step size if necessary
#     if t + dt > Tmax:  # Adjust the time step to not exceed T
#             dtc.assign(Tmax - t)
#     # RK loop
#     Er_np1.assign(Er)  # Er^{n+1} = Er^n.
#     F_np1.assign(F)  # F^{n+1} = F^n.
#     Er_prev.assign(Er) # Save Er^n for the other stages.
#     F_prev.assign(F)  # Save F^n for the other stages.
#     for i in range(len(rk_coeff[0])):
#         Er.assign(Er_prev) # Reset Er to Er^n for each stage
#         F.assign(F_prev)  # Reset F to F^n for each stage

#         if i > 0:
#             Er += rk_coeff[1][i]*dt*dLEr  # Er^{n+1} = Er^n + rk_coeff[1][i]*dt*dLEr
#             F += rk_coeff[1][i]*dt*dLF  # F^{n+1} = F^n + rk_coeff[1][i]*dt*dLF


#         Er_solver.solve()
#         F_solver.solve()

#         Er_np1 += rk_coeff[0][i]*dt*dLEr  # Er^{n+1} += rk_coeff[0][i]*dt*dLEr
#         F_np1 += rk_coeff[0][i]*dt*dLF  # F^{n+1} += rk_coeff[0][i]*dt*dLF

#     Er.assign(Er_np1)
#     F.assign(F_np1)

#     t += float(dtc)
#     count += 1
# Time loop
t = 0.0
count = 0
while t < Tmax:
    if t + dt > Tmax:
        dt = Tmax - t

    U_solver.solve()
    W_solver.solve()

    U_np1.assign(U + dt * dLU)
    W_np1.assign(W + dt * dLW)

    t += dt
    U.assign(U_np1)
    W.assign(W_np1)
    count += 1
    if count % 10 == 0:
        print_(f"Step {count} at time {t:.4f}")

print_(f"Finished at t = {t:.4f}")
#print_(f"Finished at time t = {t}")
# Reconstruct functions.
Er.assign(U+W)
F.assign(sqrt(1.0/3.0)*(W-U))

#########################################################
# Output and plotting
#########################################################

# Create a grid for plotting
num_plot_points = 100
x_vals = np.linspace(0, Lx, num_plot_points)

# Evaluate both functions on the grid
Er_exact = Function(V).interpolate(cos(Tmax/sqrt(3))*cos(x_[0]))  # Exact solution Er
F_exact  = Function(V).interpolate(sin(Tmax/sqrt(3))*sin(x_[0])/sqrt(3))  # Exact solution F
# Print L2 errror
l2_error_Er = sqrt(assemble((Er-Er_exact)*(Er-Er_exact)*dx))
l2_error_F  = sqrt(assemble((F-F_exact)*(F-F_exact)*dx))

print_(f"L2 error Er is {l2_error_Er:.12f}")
print_(f"L2 error F  is {l2_error_F:.12f}")

# Plot Er
Er_vals = np.array([Er.at(xi,) for xi in x_vals])
Er_exact_vals = np.array([Er_exact.at(xi,) for xi in x_vals])

plt.figure(figsize=(8, 5))
plt.plot(x_vals, Er_vals, label="DG solution", linewidth=2)
plt.plot(x_vals, Er_exact_vals, label="Exact solution", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("Er(x)")
plt.title(f"DG vs Exact at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"UV_Er_solution_at_t_{t:.2f}.png")

# Plot F
F_vals = np.array([F.at(xi,) for xi in x_vals])
F_exact_vals = np.array([F_exact.at(xi,) for xi in x_vals])

plt.figure(figsize=(8, 5))
plt.plot(x_vals, F_vals, label="DG solution for F", linewidth=2)
plt.plot(x_vals, F_exact_vals, label="Exact solution for F", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("F(x)")
plt.title(f"Flux F: DG vs Exact at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"UV_F_solution_at_t_{t:.2f}.png")
