from firedrake import * 
from firedrake.petsc import PETSc
from math import pi
import numpy as np
import matplotlib.pyplot as plt
from time import ctime

print_ = PETSc.Sys.Print

# Parameters for convergence study
degrees = [0]  # You can add other degrees if desired, e.g., [1,2,3]
print_(degrees)
Nx_values = [10, 20, 40, 80,160,320]  # Mesh refinements
Tmax = 0.001
CFL = 0.1
verbosefreq = 10

errors_Er = []
errors_F = []
hs = []

for degree in degrees:
    for Nx in Nx_values:
        Lx = 2.0 * pi
        h = Lx / Nx
        mesh = PeriodicIntervalMesh(Nx, Lx)
        x = SpatialCoordinate(mesh)
        V = FunctionSpace(mesh, "DG", degree)
        n = FacetNormal(mesh)[0]

        dt = CFL * h**(degree+1.0) / (2.0*(degree+1)+1)/sqrt(1.0/3.0)
        dtc = Constant(dt)

        Er = Function(V, name="energy")
        F = Function(V, name="flux")
        Edd = Function(V, name="Eddington factor")

        Er.project(cos(x[0]) + sin(x[0]))
        F.project(sqrt(1.0/3.0)*(sin(x[0]) - cos(x[0])))
        Edd.interpolate(1.0 / 3.0)

        max_sqrt_Edd = conditional(Edd('+') > Edd('-'), sqrt(Edd('+')), sqrt(Edd('-')))

        dEr = Function(V)
        dF = Function(V)
        dEr_trial = TrialFunction(V)
        dF_trial = TrialFunction(V)
        phi = TestFunction(V)
        theta = TestFunction(V)

        RHS_Er = (F * grad(phi)[0] * dx +
                  ((0.5 * (F('+') + F('-')) - 0.5 * max_sqrt_Edd * n('-') * (Er('+') - Er('-'))) * n('-') * (phi('+') - phi('-'))) * dS)
        RHS_F = (Edd * Er * grad(theta)[0] * dx +
                 ((0.5 * (Edd('+') * Er('+') + Edd('-') * Er('-')) - 0.5 * max_sqrt_Edd * n('-') * (F('+') - F('-'))) * n('-') * (theta('+') - theta('-'))) * dS)

        L_Er = LinearVariationalProblem(phi * dEr_trial * dx, RHS_Er, dEr)
        L_F = LinearVariationalProblem(theta * dF_trial * dx, RHS_F, dF)

        Er_solver = LinearVariationalSolver(L_Er)
        F_solver = LinearVariationalSolver(L_F)

        # Time loop
        t = 0
        count = 0
        rk_order = 4
        if rk_order == 3:
            rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
        elif rk_order == 4:
            rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]

        Er_np1 = Function(V)
        Er_prev = Function(V)
        F_np1 = Function(V)
        F_prev = Function(V)
        dLEr = dEr
        dLF = dF

        while t < Tmax:
            if (count % verbosefreq) == 0:
                print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")
            if t + dt > Tmax:
                dtc.assign(Tmax - t)

            Er_np1.assign(Er)
            F_np1.assign(F)
            Er_prev.assign(Er)
            F_prev.assign(F)

            for i in range(len(rk_coeff[0])):
                Er.assign(Er_prev)
                F.assign(F_prev)

                if i > 0:
                    Er += rk_coeff[1][i] * dt * dLEr
                    F += rk_coeff[1][i] * dt * dLF

                Er_solver.solve()
                F_solver.solve()

                Er_np1 += rk_coeff[0][i] * dt * dLEr
                F_np1 += rk_coeff[0][i] * dt * dLF

            Er.assign(Er_np1)
            F.assign(F_np1)

            t += float(dtc)
            count += 1

        # Compute errors
        Er_exact = Function(V).project(cos(x[0] + sqrt(1.0/3.0) * Tmax) + sin(x[0] - sqrt(1.0/3.0) * Tmax))
        F_exact = Function(V).interpolate(sqrt(1.0/3.0)*(-cos(x[0] + sqrt(1.0/3.0)*Tmax) + sin(x[0] - sqrt(1.0/3.0)*Tmax)))

        l2_error_Er = sqrt(assemble((Er - Er_exact) * (Er - Er_exact) * dx))
        l2_error_F = sqrt(assemble((F - F_exact) * (F - F_exact) * dx))

        print_(f"Degree {degree}, Nx {Nx}, h={h:.4e}: L2 error Er = {l2_error_Er:.4e}, F = {l2_error_F:.4e}")

        errors_Er.append(l2_error_Er)
        errors_F.append(l2_error_F)
        hs.append(h)

# Output table for convergence 
print_("\nConvergence Table:")
print_(f"{'Nx':>5} {'h':>12} {'||Er - Er_exact||':>22} {'Rate_Er':>10} {'||F - F_exact||':>22} {'Rate_F':>10}")

for i in range(len(hs)):
    h_val = hs[i]
    e_Er = errors_Er[i]
    e_F = errors_F[i]

    if i == 0:
        print_(f"{Nx_values[i]:>5} {h_val:12.4e} {e_Er:22.4e} {'-':>10} {e_F:22.4e} {'-':>10}")
    else:
        rate_Er = np.log(errors_Er[i] / errors_Er[i - 1]) / np.log(hs[i] / hs[i - 1])
        rate_F = np.log(errors_F[i] / errors_F[i - 1]) / np.log(hs[i] / hs[i - 1])
        print_(f"{Nx_values[i]:>5} {h_val:12.4e} {e_Er:22.4e} {rate_Er:10.2f} {e_F:22.4e} {rate_F:10.2f}")
