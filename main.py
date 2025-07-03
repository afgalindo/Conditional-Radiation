from operator import itemgetter
from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import matplotlib.pyplot as plt
from math import pi
from time import ctime


class TransportSolver:
    def __init__(self, mesh_params, fem_params, quad_params, time_params, problem_params,
                 initial_rho_fn, exact_rho_fn):
        self.mesh_params = mesh_params
        self.fem_params = fem_params
        self.quad_params = quad_params
        self.time_params = time_params
        self.problem_params = problem_params
        self.initial_rho_fn = initial_rho_fn
        self.exact_rho_fn = exact_rho_fn

        self.setup_problem()

    def setup_problem(self):
        self.left, self.right, self.Nx = itemgetter("left", "right", "Nx")(self.mesh_params)
        self.degree, self.DGtype = itemgetter("degree", "variant")(self.fem_params)
        self.N = self.quad_params["N"]
        self.Tmax, self.CFL = itemgetter("Tmax", "CFL")(self.time_params)
        self.epsilon = self.problem_params["epsilon"]

        self.Lx = self.right - self.left
        self.h = self.Lx / self.Nx

        self.mesh = PeriodicIntervalMesh(self.Nx, self.Lx)
        self.x = SpatialCoordinate(self.mesh)
        self.n = FacetNormal(self.mesh)

        fe = FiniteElement("DG", "interval", self.degree, variant=self.DGtype)
        self.V = FunctionSpace(self.mesh, fe)

        self.mu_vals, w_vals = np.polynomial.legendre.leggauss(self.N)
        self.mu = [Constant(mui) for mui in self.mu_vals]
        self.w = [Constant(wi) for wi in w_vals]
        self.eps_inv = Constant(1.0 / self.epsilon)

        self.dt = self.CFL * self.h / (2.0 * (self.degree + 1) + 1)
        self.dtc = Constant(self.dt)

        # Initialize fields
        self.rho = [Function(self.V).project(self.initial_rho_fn(self.x[0], self.mu[i])) for i in range(self.N)]
        self.rho_trial = [TrialFunction(self.V) for _ in range(self.N)]
        self.rho_np1 = [Function(self.V) for _ in range(self.N)]
        self.rho_prev = [Function(self.V) for _ in range(self.N)]
        self.dLrho = [Function(self.V) for _ in range(self.N)]
        self.phi = [TestFunction(self.V) for _ in range(self.N)]

        self.mu_n = [0.5 * (dot(self.mu[i], self.n[0]) + abs(dot(self.mu[i], self.n[0]))) for i in range(self.N)]
        self.RHS_rho = [
            self.eps_inv * (
                (self.mu[i] * self.rho[i] * grad(self.phi[i])[0]) * dx
                - ((self.phi[i]("+") - self.phi[i]("-")) *
                   (self.mu_n[i]("+") * self.rho[i]("+") - self.mu_n[i]("-") * self.rho[i]("-"))) * dS
            )
            for i in range(self.N)]

        self.L_rho = [LinearVariationalProblem(self.phi[i] * self.rho_trial[i] * dx,
                                               self.RHS_rho[i], self.dLrho[i]) for i in range(self.N)]
        self.rho_solver = [LinearVariationalSolver(self.L_rho[i]) for i in range(self.N)]

    def run(self, rk_order=3):
        t = 0
        count = 0
        verbosefreq = 10
        print_ = PETSc.Sys.Print

        if rk_order == 3:
            rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
        elif rk_order == 4:
            rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]
        else:
            raise ValueError("Unsupported RK order")

        while t < self.Tmax:
            if (count % verbosefreq) == 0:
                print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

            if t + self.dt > self.Tmax:
                self.dtc.assign(self.Tmax - t)

            for i in range(self.N):
                self.rho_np1[i].assign(self.rho[i])
                self.rho_prev[i].assign(self.rho[i])

            for k in range(len(rk_coeff[0])):
                for i in range(self.N):
                    self.rho[i].assign(self.rho_prev[i])

                if k > 0:
                    for i in range(self.N):
                        self.rho[i] += rk_coeff[1][k] * float(self.dtc) * self.dLrho[i]

                for i in range(self.N):
                    self.rho_solver[i].solve()
                    self.rho_np1[i] += rk_coeff[0][k] * float(self.dtc) * self.dLrho[i]

            for i in range(self.N):
                self.rho[i].assign(self.rho_np1[i])

            t += float(self.dtc)
            count += 1

        print_(f"Finished at t = {t:.4f}")

    def plot(self, num_plot_points=100):
        x_vals = np.linspace(self.left, self.right, num_plot_points)

        for i in range(self.N):
            exact_vals = np.array([self.exact_rho_fn(x, self.mu_vals[i], self.Tmax) for x in x_vals])
            numerical_vals = np.array([self.rho[i].at(xi) for xi in x_vals])

            plt.figure(figsize=(8, 5))
            plt.plot(x_vals, numerical_vals, label=f"DG (mu={self.mu_vals[i]:.3f})", linewidth=2)
            plt.plot(x_vals, exact_vals, label="Exact", linestyle='--', linewidth=2)
            plt.xlabel("x")
            plt.ylabel(r"$\rho(x, \mu)$")
            plt.title(f"mu = {self.mu_vals[i]:.3f}, t = {self.Tmax:.2f}")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(f"rho_vs_exact_mu_{i}_t_{self.Tmax:.2f}.png")
            plt.close()


# Example usage:
def exact_rho(x, mu, t):
    return 1.0 + 0.2 * cos(x - mu * t)

def initial_rho(x, mu):
    return exact_rho(x, mu, 0.0)

if __name__ == "__main__":
    mesh_params = {"left": 0.0, "right": 2.0 * pi, "Nx": 20}
    fem_params = {"degree": 1, "variant": "GLL"}
    quad_params = {"N": 5}
    time_params = {"Tmax": 10.0, "CFL": 0.1}
    problem_params = {"epsilon": 1.0}

    solver = TransportSolver(mesh_params, fem_params, quad_params, time_params, problem_params,
                             initial_rho_fn=initial_rho, exact_rho_fn=exact_rho)
    solver.run()
    solver.plot()
