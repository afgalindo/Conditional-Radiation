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
Nx     = 20 # Number of elements in the mesh
h      = Lx/Nx  # Mesh size
mesh_  = PeriodicIntervalMesh(Nx, Lx)  # Periodic mesh for the interval [left, right]
x_     = SpatialCoordinate(mesh_)        # Spatial coordinate   
        
#Finite element space parameters 
degree = 1 # Polynomial degree of the finite element space
fe = FiniteElement("DG","interval", degree, variant="GLL")  # Nodal DG using Gauss Lobatto-Legendre (GLL) nodes
# Create the function space
V = FunctionSpace(mesh_, fe) # Discontinuous Galerkin.
# Time-stepping parameters
Tmax = 0.001 # Final time of the simulation
CFL = 0.1  # Courant-Friedrichs-Lewy condition for stability
dt  = CFL*h**((degree+1.0))/(2.0*(degree+1)+1)  # Time step size as a constant for Firedrake
print_(dt)
dtc = Constant(dt)  # Time step size as a constant for Firedrake

Er = Function(V, name="energy")
F  = Function(V, name="flux")

Er_exact =Function(V).project(cos(x_[0])*cos(Tmax/sqrt(3)))
F_exact =Function(V).interpolate(sin(x_[0])*sin(Tmax/sqrt(3))/sqrt(3))

u = Function(V) # Function to hold the solution u.
u.project(0.5*cos(x_[0]))  # Initial condition.

v = Function(V) #Function to hold the solution v.
v.project(0.5*cos(x_[0]))  # Initial condition.

u_np1, u_prev, dLu = Function(V), Function(V),  Function(V)
du_trial  = TrialFunction(V) # Trial function for the DG space du/dt
phi = TestFunction(V)  # Test function for the DG space

v_np1, v_prev, dLv = Function(V), Function(V),  Function(V)
dv_trial  = TrialFunction(V) # Trial function for the DG space du/dt
theta = TestFunction(V)  # Test function for the DG space
# Equation
n_ = FacetNormal(mesh_)
nu = -sqrt(1.0/3.0) # Advection speed negative
pu = sqrt(1.0/3.0)  # Advection speed positive
nu_n = 0.5*(dot(nu, n_[0]) + abs(dot(nu, n_[0])))
pu_n = 0.5*(dot(pu, n_[0]) + abs(dot(pu, n_[0])))

RHS_u = (nu*u*grad(phi)[0]*dx 
        -(phi('+')-phi('-'))*(nu_n('+')*u('+')-nu_n('-')*u('-'))*dS) #Right Hand Side
L_u = LinearVariationalProblem(phi*du_trial*dx, RHS_u, dLu)
u_solver = LinearVariationalSolver(L_u)

RHS_v = (pu*v*grad(theta)[0]*dx 
        -(theta('+')-theta('-'))*(pu_n('+')*v('+')-pu_n('-')*v('-'))*dS) #Right Hand Side
L_v = LinearVariationalProblem(theta*dv_trial*dx, RHS_v, dLv)
v_solver = LinearVariationalSolver(L_v)
# Time loop
t = 0

rk_order = 3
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

    v_np1.assign(v)  # u^{n+1} = u^n.
    v_prev.assign(v) # Save u^n for the other stages.
    for i in range(len(rk_coeff[0])):
        u.assign(u_prev) # Reset u to u^n for each stage
        v.assign(v_prev) 
        if i > 0:
            u += rk_coeff[1][i]*dt*dLu
            v += rk_coeff[1][i]*dt*dLv
        u_solver.solve()
        v_solver.solve()
        u_np1 += rk_coeff[0][i]*dt*dLu
        v_np1 += rk_coeff[0][i]*dt*dLv
    u.assign(u_np1)
    v.assign(v_np1)
    t += float(dtc)

#Reconstruct Er and F
Er.assign(u+v)
F.assign(sqrt(1.0/3.0)*(v-u))
print_(f"Finished at time t = {t}")

#########################################################
# Output and plotting
#########################################################
# Create a grid for plotting
num_plot_points = 100
x_vals = np.linspace(0, Lx, num_plot_points)

# Evaluate both functions on the grid
u_exact = Function(V).interpolate(0.5*cos(x_[0]-nu*Tmax))  # Exact solution
# Print L2 errror
l2_error_u = sqrt(assemble((u-u_exact)*(u-u_exact)*dx))
print_(f"L2 error u is {l2_error_u:.10f}")
u_vals = np.array([u.at(xi,) for xi in x_vals])
u_exact_vals = np.array([u_exact.at(xi,) for xi in x_vals])
# Plot
plt.figure(figsize=(8, 5))
plt.plot(x_vals, u_vals, label="DG solution", linewidth=2)
plt.plot(x_vals, u_exact_vals, label="Exact solution", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title(f"DG vs Exact u at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"solution_u_at_t_{t:.2f}.png")
#plt.show()

# Evaluate both functions on the grid
v_exact = Function(V).interpolate(0.5*cos(x_[0]-pu*Tmax))  # Exact solution
# Print L2 errror
l2_error_v = sqrt(assemble((v-v_exact)*(v-v_exact)*dx))
print_(f"L2 error v is {l2_error_v:.10f}")
v_vals = np.array([v.at(xi,) for xi in x_vals])
v_exact_vals = np.array([v_exact.at(xi,) for xi in x_vals])
# Plot
plt.figure(figsize=(8, 5))
plt.plot(x_vals, v_vals, label="DG solution", linewidth=2)
plt.plot(x_vals, v_exact_vals, label="Exact solution", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title(f"DG vs Exact v at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"solution_v_at_t_{t:.2f}.png")

# Print L2 errror
l2_error_Er = sqrt(assemble((Er-Er_exact)*(Er-Er_exact)*dx))
print_(f"L2 error Er is {l2_error_Er:.10f}")
Er_vals = np.array([Er.at(xi,) for xi in x_vals])
Er_exact_vals = np.array([Er_exact.at(xi,) for xi in x_vals])
# Plot
plt.figure(figsize=(8, 5))
plt.plot(x_vals, Er_vals, label="DG solution", linewidth=2)
plt.plot(x_vals, Er_exact_vals, label="Exact solution", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title(f"DG vs Exact Er at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"solution_Er_at_t_{t:.2f}.png")
#plt.show()
# 
# # Print L2 errror
l2_error_F = sqrt(assemble((F-F_exact)*(F-F_exact)*dx))
print_(f"L2 error F is {l2_error_F:.10f}")
F_vals = np.array([F.at(xi,) for xi in x_vals])
F_exact_vals = np.array([F_exact.at(xi,) for xi in x_vals])
# Plot
plt.figure(figsize=(8, 5))
plt.plot(x_vals, F_vals, label="DG solution", linewidth=2)
plt.plot(x_vals, F_exact_vals, label="Exact solution", linestyle='--', linewidth=2)
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title(f"DG vs Exact F at t = {Tmax:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"solution_F_at_t_{t:.2f}.png")
#plt.show()