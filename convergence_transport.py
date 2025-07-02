from firedrake import *
from firedrake.petsc import PETSc
from math import pi, sqrt
import numpy as np

print_ = PETSc.Sys.Print

# Parameters
degrees = [1]
Nx_values = [10, 20, 40,80,160]
Tmax = 0.001
CFL = 0.1

# Storage
errors_u, errors_v, errors_Er, errors_F, hs = [], [], [], [], []

for degree in degrees:
    for Nx in Nx_values:
        Lx = 2.0 * pi
        h = Lx / Nx
        hs.append(h)
        mesh = PeriodicIntervalMesh(Nx, Lx)
        x = SpatialCoordinate(mesh)
        n = FacetNormal(mesh)[0]

        V = FunctionSpace(mesh, FiniteElement("DG", "interval", degree, variant="GLL"))

        dt = CFL * h**((degree+1.0)) / (2 * (degree + 1) + 1)
        dtc = Constant(dt)

        u = Function(V).project(0.5 * cos(x[0]))
        v = Function(V).project(0.5 * cos(x[0]))
        Er, F = Function(V), Function(V)

        u_np1, u_prev, dLu = Function(V), Function(V), Function(V)
        v_np1, v_prev, dLv = Function(V), Function(V), Function(V)
        du_trial, dv_trial = TrialFunction(V), TrialFunction(V)
        phi, theta = TestFunction(V), TestFunction(V)

        c = sqrt(1.0 / 3.0)
        nu_n = 0.5 * ((-c * n) + abs(-c * n))
        pu_n = 0.5 * ((c * n) + abs(c * n))

        RHS_u = (-c * u * grad(phi)[0] * dx -
                 (phi('+') - phi('-')) * (nu_n('+') * u('+') - nu_n('-') * u('-')) * dS)
        RHS_v = (c * v * grad(theta)[0] * dx -
                 (theta('+') - theta('-')) * (pu_n('+') * v('+') - pu_n('-') * v('-')) * dS)

        Lu = LinearVariationalProblem(phi * du_trial * dx, RHS_u, dLu)
        Lv = LinearVariationalProblem(theta * dv_trial * dx, RHS_v, dLv)
        u_solver = LinearVariationalSolver(Lu)
        v_solver = LinearVariationalSolver(Lv)

        rk_order = 3
        if rk_order == 3:
            rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
        elif rk_order == 4:
            rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]

        t = 0.0
        while t < Tmax:
            if t + dt > Tmax:
                dtc.assign(Tmax - t)

            u_np1.assign(u)
            v_np1.assign(v)
            u_prev.assign(u)
            v_prev.assign(v)

            for i in range(len(rk_coeff[0])):
                u.assign(u_prev)
                v.assign(v_prev)
                if i > 0:
                    u += rk_coeff[1][i] * dt * dLu
                    v += rk_coeff[1][i] * dt * dLv
                u_solver.solve()
                v_solver.solve()
                u_np1 += rk_coeff[0][i] * dt * dLu
                v_np1 += rk_coeff[0][i] * dt * dLv

            u.assign(u_np1)
            v.assign(v_np1)
            t += float(dtc)

        # Reconstruct Er and F
        Er.assign(u + v)
        F.assign(c * (u - v))

        # Exact
        u_ex = Function(V).interpolate(0.5 * cos(x[0] + c * Tmax))
        v_ex = Function(V).interpolate(0.5 * cos(x[0] - c * Tmax))
        Er_ex = Function(V).interpolate(cos(x[0]) * cos(Tmax / sqrt(3)))
        F_ex = Function(V).interpolate(sin(x[0]) * sin(Tmax / sqrt(3)) / sqrt(3))

        # Errors
        e_u = sqrt(assemble((u - u_ex)**2 * dx))
        e_v = sqrt(assemble((v - v_ex)**2 * dx))
        e_Er = sqrt(assemble((Er - Er_ex)**2 * dx))
        e_F = sqrt(assemble((F - F_ex)**2 * dx))

        errors_u.append(e_u)
        errors_v.append(e_v)
        errors_Er.append(e_Er)
        errors_F.append(e_F)

# Print convergence table
print_("\nConvergence Table:")
print_(f"{'Nx':>4} {'h':>8} {'||u||':>10} {'R_u':>5} {'||v||':>10} {'R_v':>5} "
       f"{'||Er||':>10} {'R_Er':>5} {'||F||':>10} {'R_F':>5}")

for i in range(len(hs)):
    h = hs[i]
    eu, ev = errors_u[i], errors_v[i]
    eEr, eF = errors_Er[i], errors_F[i]
    if i == 0:
        print_(f"{Nx_values[i]:4} {h:8.2e} {eu:10.2e} {'-':>5} {ev:10.2e} {'-':>5} "
               f"{eEr:10.2e} {'-':>5} {eF:10.2e} {'-':>5}")
    else:
        ru = np.log(errors_u[i] / errors_u[i-1]) / np.log(hs[i] / hs[i-1])
        rv = np.log(errors_v[i] / errors_v[i-1]) / np.log(hs[i] / hs[i-1])
        rEr = np.log(errors_Er[i] / errors_Er[i-1]) / np.log(hs[i] / hs[i-1])
        rF = np.log(errors_F[i] / errors_F[i-1]) / np.log(hs[i] / hs[i-1])
        print_(f"{Nx_values[i]:4} {h:8.2e} {eu:10.2e} {ru:5.2f} {ev:10.2e} {rv:5.2f} "
               f"{eEr:10.2e} {rEr:5.2f} {eF:10.2e} {rF:5.2f}")
