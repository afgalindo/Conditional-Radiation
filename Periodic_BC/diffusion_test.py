"""
Compares the transport solution's Temperature T(z) against the nonlinear
diffusion-limit equation's solution, at a FIXED Final_Time, across several
decreasing epsilon values -- to directly check the asymptotic-convergence
claim (transport -> diffusion as epsilon -> 0, at fixed macroscopic t) for
the PERIODIC-BC case in this codebase.

The diffusion equation solved (periodic, no boundary terms):

    d(T^4)/dt + Cv*dT/dt - d/dz[ 1/(3*sigma(T)) * d(T^4)/dz ] = 0

discretized with the same periodic wraparound finite-volume differencing
convention as StaggeredFV.py and harmonic face averaging of the opacity, as
in TimeIntegration_Implicit.construct_sparse_M_D.  The diffusion equation has
NO epsilon dependence -- it is solved once and reused for every epsilon.

Also measures the L2 distance of the Eddington factor from its diffusion-
limit value 1/3, ||Edd - 1/3||_2, for every epsilon.

USAGE
    python compare_epsilon_diffusion.py

OUTPUT (all PDF)
    epsilon_convergence_T.pdf     L2 error of T vs diffusion, log-log in epsilon, slope-1 and slope-2 guides
    epsilon_convergence_Edd.pdf   ||Edd - 1/3||_2 vs epsilon, log-log, slope-1 and slope-2 guides
    eddington_factor.pdf          Edd(z) for every epsilon (qualitative), with the line 1/3

Edit the CONFIGURATION block below to change Nz, N_mu, Final_Time, the list
of epsilon values, Cv, or sigma(T).
"""
import time

import numpy as np

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# CONFIGURATION -- edit these
# ----------------------------------------------------------------------
Nz          = 100
N_mu        = 10
Final_Time  = 0.1      # must be > 0
epsilon_list = [1.0, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001]
Cv          = 1.0
T_incoming  = 1.0      # unused by the periodic solver, kept for the constructor signature
z_min, z_max = 0.0, 2.0 * np.pi

def sigma(T):
    return np.ones_like(T)

def initial_T(z):
    return 1.0 + 0.2 * np.sin(z)

def initial_Er(z):
    return initial_T(z) ** 4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5   # locally isotropic start, consistent with initial F=0


# ----------------------------------------------------------------------
# Periodic nonlinear diffusion solver
# ----------------------------------------------------------------------
class PeriodicNonlinearDiffusion:
    """
    Solves d(T^4)/dt + Cv*dT/dt = d/dz[D(T) d(T^4)/dz] on a periodic
    domain, D(T) = 1/(3*sigma(T)), fully implicit (backward Euler) in time,
    Newton's method for the nonlinear system at each step.
    """
    def __init__(self, Nz, z_min, z_max, Cv, sigma_func):
        self.Nz = Nz
        self.dz = (z_max - z_min) / Nz
        self.z_cell = z_min + (np.arange(Nz) + 0.5) * self.dz
        self.Cv = Cv
        self.sigma = sigma_func

    def _face_diffusivity(self, T):
        """Harmonic average of neighbouring cells' D = 1/(3 sigma(T)), periodic."""
        sigma_T = self.sigma(T)
        D = 1.0 / (3.0 * sigma_T)
        D_next = np.roll(D, -1)   # D[i+1], periodic
        return 2.0 * D * D_next / (D + D_next)   # face i+1/2

    def _residual_and_jacobian(self, T_new, T_old, dt):
        Nz, dz = self.Nz, self.dz
        D_face = self._face_diffusivity(T_new)
        D_face_prev = np.roll(D_face, 1)

        T4 = T_new ** 4
        T4_next = np.roll(T4, -1)
        T4_prev = np.roll(T4, 1)

        flux_div = (D_face * (T4_next - T4) - D_face_prev * (T4 - T4_prev)) / dz ** 2
        residual = (T4 - T_old ** 4) / dt + self.Cv * (T_new - T_old) / dt - flux_div

        # Dense numerical Jacobian (Nz is small in this study)
        J = np.zeros((Nz, Nz))
        eps_fd = 1e-6
        for j in range(Nz):
            T_pert = T_new.copy()
            T_pert[j] += eps_fd * max(abs(T_new[j]), 1.0)
            h = T_pert[j] - T_new[j]
            D_face_p = self._face_diffusivity(T_pert)
            D_face_prev_p = np.roll(D_face_p, 1)
            T4_p = T_pert ** 4
            T4_next_p = np.roll(T4_p, -1)
            T4_prev_p = np.roll(T4_p, 1)
            flux_div_p = (D_face_p * (T4_next_p - T4_p) - D_face_prev_p * (T4_p - T4_prev_p)) / dz ** 2
            residual_p = (T4_p - T_old ** 4) / dt + self.Cv * (T_pert - T_old) / dt - flux_div_p
            J[:, j] = (residual_p - residual) / h

        return residual, J

    def step(self, T_old, dt, tol=1e-10, max_iter=50):
        T_new = T_old.copy()
        for _ in range(max_iter):
            residual, J = self._residual_and_jacobian(T_new, T_old, dt)
            if np.max(np.abs(residual)) < tol:
                break
            delta = np.linalg.solve(J, -residual)
            T_new = T_new + delta
        return T_new

    def solve(self, T0, Final_Time, dt):
        T = T0.copy()
        t = 0.0
        while t < Final_Time:
            step_dt = min(dt, Final_Time - t)
            T = self.step(T, step_dt)
            t += step_dt
        return T


# ----------------------------------------------------------------------
def l2_norm(V, dz):
    return np.sqrt(np.sum(V ** 2) * dz)


def observed_orders(eps_arr, err_arr):
    """Observed order between consecutive epsilons: log(e_prev/e)/log(eps_prev/eps)."""
    return [np.nan] + [np.log(err_arr[i - 1] / err_arr[i]) / np.log(eps_arr[i - 1] / eps_arr[i])
                       for i in range(1, len(eps_arr))]


def run_transport(epsilon):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                      initial_rho, initial_Er, initial_F, initial_T, Final_Time)
    t0 = time.time()
    kinetic.solve()
    elapsed = time.time() - t0
    # Eddington factor from the FINAL rho (same computation the solver uses internally)
    Edd = quadrature.Eddington_Factor(kinetic.rho)
    return mesh.z_cell, kinetic.T, Edd, elapsed


def run_diffusion():
    diff = PeriodicNonlinearDiffusion(Nz, z_min, z_max, Cv, sigma)
    T0 = initial_T(diff.z_cell)
    dt_diff = 0.1 * diff.dz ** 2     # SAME dt as the transport solver (TimeIntegration_Implicit.compute_dt),
                                     # so both have the same backward-Euler time error
    t0 = time.time()
    T_final = diff.solve(T0, Final_Time, dt_diff)
    elapsed = time.time() - t0
    return diff.z_cell, T_final, elapsed


def slope_guide(ax, eps_arr, err_arr, slope, style, label):
    """Reference line C*eps^slope through the data point at the geometric middle of the epsilon range."""
    k = len(eps_arr) // 2
    C = err_arr[k] / eps_arr[k] ** slope
    e = np.array([eps_arr.min(), eps_arr.max()])
    ax.loglog(e, C * e ** slope, style, color="gray", lw=1.2, label=label)


def convergence_plot(eps_arr, err_arr, ylabel, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(eps_arr, err_arr, "o-", color="royalblue", label="measured $L^2$ error")
    slope_guide(ax, eps_arr, err_arr, 1, "--", r"slope 1, $O(\varepsilon)$")
    slope_guide(ax, eps_arr, err_arr, 2, ":", r"slope 2, $O(\varepsilon^2)$")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname)
    plt.close(fig)
    print(f"Plot saved to: {fname}")


def main():
    print(f"Fixed Final_Time={Final_Time}, Nz={Nz}, N_mu={N_mu}, Cv={Cv}")
    print("Solving the diffusion-limit reference (epsilon-independent)...")
    z_diff, T_diff, t_diff = run_diffusion()
    print(f"  done in {t_diff:.2f}s\n")

    assert np.allclose(z_diff, Mesh(z_min, z_max, Nz).z_cell), \
        "diffusion and transport grids differ -- interpolation would be needed"

    results = []
    for epsilon in epsilon_list:
        print(f"Running transport at epsilon={epsilon}...")
        z_cell, T_transport, Edd, elapsed = run_transport(epsilon)
        dz = z_cell[1] - z_cell[0]
        err_T = l2_norm(T_transport - T_diff, dz)
        err_Edd = l2_norm(Edd - 1.0 / 3.0, dz)
        results.append(dict(epsilon=epsilon, err=err_T, err_Edd=err_Edd, elapsed=elapsed,
                            z_cell=z_cell, Edd=Edd))
        print(f"  done in {elapsed:.2f}s -- L2 error T vs diffusion: {err_T:.6e}, "
              f"||Edd - 1/3||_2: {err_Edd:.6e}\n")

    eps_arr = np.array([r["epsilon"] for r in results])
    err_arr = np.array([r["err"] for r in results])
    edd_arr = np.array([r["err_Edd"] for r in results])
    ord_T = observed_orders(eps_arr, err_arr)
    ord_E = observed_orders(eps_arr, edd_arr)

    print("\n--- Summary ---")
    print(f"{'epsilon':>10} {'||T - T_diff||_2':>18} {'order':>7} {'||Edd - 1/3||_2':>18} {'order':>7} {'elapsed(s)':>11}")
    for i, r in enumerate(results):
        print(f"{r['epsilon']:>10} {r['err']:>18.6e} {ord_T[i]:>7.2f} {r['err_Edd']:>18.6e} {ord_E[i]:>7.2f} {r['elapsed']:>11.2f}")
    print("(order = log(err_prev/err)/log(eps_prev/eps) between consecutive epsilons)")

    # global power-law fits err ~ C eps^p
    p_T, _ = np.polyfit(np.log(eps_arr), np.log(err_arr), 1)
    p_E, _ = np.polyfit(np.log(eps_arr), np.log(edd_arr), 1)
    print(f"\nLeast-squares slope over all epsilons:  T: p = {p_T:.3f}   Edd: p = {p_E:.3f}")

    # --- plots (all PDF) ---
    convergence_plot(eps_arr, err_arr, r"$\|T - T_{\mathrm{diff}}\|_{L^2}$", "epsilon_convergence_T.pdf")
    convergence_plot(eps_arr, edd_arr, r"$\|\mathrm{Edd} - 1/3\|_{L^2}$", "epsilon_convergence_Edd.pdf")

    # qualitative: Eddington factor Edd(z) for each epsilon, showing Edd -> 1/3
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.viridis
    for i, r in enumerate(results):
        color = cmap(i / max(len(results) - 1, 1))
        ax2.plot(r["z_cell"], r["Edd"], "-", color=color, label=fr"$\varepsilon={r['epsilon']}$")
    ax2.axhline(1.0 / 3.0, color="black", linestyle="--", linewidth=1.5, label=r"$1/3$ (diffusion limit)")
    ax2.set_xlabel("z")
    ax2.set_ylabel("Eddington factor")
    ax2.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("eddington_factor.pdf", bbox_inches="tight")
    plt.close(fig2)
    print("Plot saved to: eddington_factor.pdf")


if __name__ == "__main__":
    main()