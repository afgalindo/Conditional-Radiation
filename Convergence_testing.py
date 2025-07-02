from firedrake import * 
from firedrake.petsc import PETSc
from math import pi
import numpy as np

print_ = PETSc.Sys.Print

# Parameters for convergence study
degrees = [2]
Nx_values = [10, 20, 40, 80]
Tmax = 0.1
CFL = 0.1

errors_Er = []
errors_F = []
errors_U = []
errors_W = []
hs = []

for degree in degrees:
    for Nx in Nx_values:
        left = 0.0
        right = 2.0*pi
        Lx = right - left
        h = Lx / Nx
        hs.append(h)
        mesh_ = PeriodicIntervalMesh(Nx, Lx)
        x_ = SpatialCoordinate(mesh_)
        n_ = FacetNormal(mesh_)
        n = n_[0]

        # Function space
        V = FunctionSpace(mesh_, "DG", degree)

        # Time step
        dt = CFL * h**((degree+1.0)) / (2.0*(degree+1) + 1)
        dtc = Constant(dt)

        # Define functions
        U = Function(V)
        W = Function(V)
        Er = Function(V, name="energy")
        F = Function(V, name="flux")
        Edd = Function(V, name="Eddington factor")

        # Initial condition
        U.project(0.5*cos(x_[0]))
        W.interpolate(0.5*cos(x_[0]))
        Edd.interpolate(1.0/3.0)

        # Time stepping variables
        U_np1, U_prev, dLU = Function(V), Function(V), Function(V)
        W_np1, W_prev, dLW = Function(V), Function(V), Function(V)
        dU_trial = TrialFunction(V)
        dW_trial = TrialFunction(V)
        phi = TestFunction(V)
        theta = TestFunction(V)

        # Upwind fluxes
        un_U = 0.5*((-sqrt(Edd)*n) + abs(-sqrt(Edd)*n))
        un_W = 0.5*((sqrt(Edd)*n) + abs(sqrt(Edd)*n))

        # RHS
        RHS_U = (-sqrt(Edd)*U*grad(phi)[0]*dx 
                 - (phi('+') - phi('-')) * (un_U('+')*U('+') - un_U('-')*U('-')) * dS)
        RHS_W = (sqrt(Edd)*W*grad(theta)[0]*dx 
                 - (theta('+') - theta('-')) * (un_W('+')*W('+') - un_W('-')*W('-')) * dS)

        # Problems and solvers
        L_U = LinearVariationalProblem(phi*dU_trial*dx, RHS_U, dLU)
        L_W = LinearVariationalProblem(theta*dW_trial*dx, RHS_W, dLW)
        U_solver = LinearVariationalSolver(L_U)
        W_solver = LinearVariationalSolver(L_W)

        # Time stepping loop
        t=0.0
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
            U_np1.assign(U)  # u^{n+1} = u^n.
            U_prev.assign(U) # Save u^n for the other stages.
            W_np1.assign(W)  # u^{n+1} = u^n.
            W_prev.assign(W) # Save u^n for the other stages.
            for i in range(len(rk_coeff[0])):
                U.assign(U_prev) # Reset u to u^n for each stage
                W.assign(W_prev) # Reset u to u^n for each stage
                if i > 0:
                    U += rk_coeff[1][i]*dt*dLU
                    W += rk_coeff[1][i]*dt*dLW
                U_solver.solve()    
                W_solver.solve()
                U_np1 += rk_coeff[0][i]*dt*dLU
                W_np1 += rk_coeff[0][i]*dt*dLW
            U.assign(U_np1)
            W.assign(W_np1)
            t += float(dtc)

        # Reconstruction
        Er.assign(U + W)
        F.assign(sqrt(1.0/3.0)*(W - U))

        # Exact solutions
        U_exact  = Function(V).interpolate(0.5*cos(x_[0]+sqrt(1.0/3.0)*Tmax))
        W_exact  = Function(V).interpolate(0.5*cos(x_[0]-sqrt(1.0/3.0)*Tmax))
        Er_exact = Function(V).interpolate(cos(Tmax/sqrt(3))*cos(x_[0]))
        F_exact  = Function(V).interpolate(sin(Tmax/sqrt(3))*sin(x_[0])/sqrt(3))

        # Compute errors
        l2_error_U  = sqrt(assemble((U - U_exact)**2 * dx))
        l2_error_W  = sqrt(assemble((W - W_exact)**2 * dx))
        l2_error_Er = sqrt(assemble((Er - Er_exact)**2 * dx))
        l2_error_F  = sqrt(assemble((F - F_exact)**2 * dx))

        errors_U.append(l2_error_U)
        errors_W.append(l2_error_W)
        errors_Er.append(l2_error_Er)
        errors_F.append(l2_error_F)

        print_(f"Degree {degree}, Nx {Nx}, h={h:.4e}: L2 error Er = {l2_error_Er:.4e}, F = {l2_error_F:.4e}")

# Output convergence table (compact format)
print_("\nConvergence Table:")
print_(f"{'Nx':>3} {'h':>8} {'||Er-Er||':>12} {'Rate':>6} {'||F-F||':>12} {'Rate':>6} {'||U-U||':>12} {'Rate':>6} {'||W-W||':>12} {'Rate':>6}")

for i in range(len(hs)):
    h_val = hs[i]
    e_Er = errors_Er[i]
    e_F  = errors_F[i]
    e_U  = errors_U[i]
    e_W  = errors_W[i]

    if i == 0:
        print_(f"{Nx_values[i]:>3} {h_val:8.2e} {e_Er:12.2e} {'-':>6} {e_F:12.2e} {'-':>6} {e_U:12.2e} {'-':>6} {e_W:12.2e} {'-':>6}")
    else:
        rate_Er = np.log(errors_Er[i] / errors_Er[i - 1]) / np.log(hs[i] / hs[i - 1])
        rate_F  = np.log(errors_F[i] / errors_F[i - 1]) / np.log(hs[i] / hs[i - 1])
        rate_U  = np.log(errors_U[i] / errors_U[i - 1]) / np.log(hs[i] / hs[i - 1])
        rate_W  = np.log(errors_W[i] / errors_W[i - 1]) / np.log(hs[i] / hs[i - 1])

        print_(f"{Nx_values[i]:>3} {h_val:8.2e} {e_Er:12.2e} {rate_Er:6.2f} {e_F:12.2e} {rate_F:6.2f} {e_U:12.2e} {rate_U:6.2f} {e_W:12.2e} {rate_W:6.2f}")
