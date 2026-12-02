"""
Compares the transport solution's Temperature T(z) against the nonlinear
diffusion-limit equation's solution, at a FIXED Final_Time, across several
decreasing epsilon values -- to directly check the asymptotic-convergence
claim (transport -> diffusion as epsilon -> 0, at fixed macroscopic t) for
the DIRICHLET-BC (Marshak-wave-style) case in this codebase, using the SAME
physical data as main.py.

The diffusion equation solved (matches the theorem derived for this exact
transport discretization):

    d(T^4)/dt + Cv*dT/dt - d/dz[ 1/(3*sigma(T)) * d(T^4)/dz ] = 0

on [z_min, z_max], with DIRICHLET boundary conditions

    T(z_min, t) = T_incoming        (hot wall, same T_incoming as main.py)
    T(z_max, t) = T_initial(z_max)  (the initial condition's own boundary
                                      value -- i.e. the domain simply starts
                                      and stays cold at the right wall)

This exactly mirrors the boundary data Kinetic.Initialize_Data builds for
the transport solver: bc = make_BC(rho_L, rho_R, T_incoming**4,
T_0_boundary**4, ...), where T_0_boundary = T_0(mesh.right_boundary). So
both solvers are being driven by the same physical boundary conditions,
not just the same interior physics.

Boundary treatment for the diffusion FV discretization mirrors
StaggeredFV.grad_int: the Dirichlet value is imposed exactly AT the domain
boundary, which is only HALF a cell width from the first/last cell center
(not a full ghost-cell width away). So the boundary one-sided derivative
uses a factor of 2 relative to the interior spacing (2*(T4[0]-T4_L)/dz
instead of (T4[1]-T4[0])/dz), exactly as grad_int does for Er/F. Boundary
face diffusivity is the harmonic mean of the first/last cell's D=1/(3*
sigma(T)) and D evaluated at the prescribed boundary temperature itself --
the same harmonic-mean-of-opacity idea used at interior faces (and in
TimeIntegration_Implicit.construct_sparse_M_D), just extended out to the
wall.

The diffusion equation has NO epsilon dependence -- it's solved once and
reused as the fixed reference every transport run is compared against.

Uses PLAIN L2 error (not relative/normalized) -- since the diffusion
reference T_diff is identical across every run in this script (no epsilon
dependence, fixed Nz and Final_Time), dividing by a fixed norm would only
shift every point on the log-log plot by the same constant amount and
cannot change the fitted slope. Relative error would only matter if
comparing quantities on genuinely different scales; here it added an
unnecessary step.

USAGE
    python diffusion_test.py                   # run everything, save the data, make the plots
    python diffusion_test.py --plot_only       # no runs: reload the saved data and redraw the plots
    python diffusion_test.py --data my.npz     # choose the data file (default diffusion_test_data.npz)

SAVED DATA (diffusion_test_data.npz, numpy .npz)
    z, T_diff                     grid (cell centres) and diffusion-limit temperature
    epsilon, in_conv, err, elapsed  one entry per transport run (in_conv: part of the L2 study)
    T, Er, Edd                    transport temperature, radiation energy, Eddington factor,
                                  shape (n_runs, Nz)
    Final_Time, Nz, N_mu, Cv, T_incoming, z_min, z_max   run parameters

Edit the CONFIGURATION block below to change Nz, N_mu, Final_Time, the list
of epsilon values, Cv, sigma(T), or the initial/boundary temperature data.

DATA: sigma(T), Cv, T_incoming, initial_T, z_min, z_max and Nz below are
copied straight from main.py's Marshak-wave setup (main.py's own
sigma(T) = 0, "opacity zero for testing purposes", is NOT used -- with
zero opacity the diffusion coefficient 1/(3*sigma) is infinite and there
is no diffusion limit at all; main.py's actual production sigma(T) =
1/T**3 is what's used here). epsilon_list and Final_Time are still chosen
independently of main.py (which runs a single epsilon=0.01 to
Final_Time=10.0): this script instead sweeps several epsilon values at a
fixed Final_Time so it can check the convergence RATE in epsilon -- see the
COST NOTE below.

OUTPUT (both PDF)
    epsilon_convergence_dirichlet.pdf   ||T - T_diff||_2 vs epsilon (all of epsilon_list),
                                        log-log, with a slope-1 (O(epsilon)) guide line
    temperature_profiles.pdf            T(z) at Final_Time: diffusion limit and the
                                        transport solution for each epsilon in epsilons_to_plot

COST NOTE: this codebase's compute_dt (TimeIntegration_Implicit.compute_dt)
uses dt = dz**2 for the TRANSPORT solve (quadratic in dz, no extra
prefactor -- not quartic, correcting an earlier version of this comment).
With Nz=40 and z in [0,1], dz=0.025 so dt~6.25e-4, i.e. a modest few
hundred transport steps per Final_Time=0.1 run. The diffusion reference's
own dt_diff = 0.01*dz**2 is unrelated (it's fully implicit and unconditionally
stable; that factor is only for accuracy, not a stability restriction).
Because sigma(T)=1/T**3 and the initial/right-wall temperature is tiny
(1.6667e-4, as in main.py), sigma is enormous and D=1/(3*sigma) is tiny at
that state -- the Marshak wave driven in from the hot left wall may only
have moved a short distance into the domain by Final_Time=0.1. Increase
Final_Time if you want to see more of the wave, keeping in mind cost still
scales with Nz through the number of steps.
"""
import time

import numpy as np

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# CONFIGURATION -- edit these (physical data matches main.py's Marshak
# wave problem; epsilon_list/Final_Time are independent, see COST NOTE)
# ----------------------------------------------------------------------
Nz          = 100        # same as main.py
N_mu        = 10
Final_Time  = 10.0      # matches main.py -- NOTE: must be > 0, both solve loops are
                        # `while t < Final_Time`, so Final_Time=0.0 would
                        # make every run return its initial condition
                        # unchanged, silently testing nothing at all.
epsilon_list = [1.0, 0.1, 0.01, 0.001]
epsilons_to_plot = [1.0, 0.1, 0.01, 0.001]    # epsilons shown in the T(z) profile-comparison
                                       # plot at the fixed Final_Time -- need not be
                                       # a subset of epsilon_list, see plot_profiles()
Cv          = 100          # same as main.py
T_incoming  = 1.0          # same as main.py -- also the LEFT Dirichlet value
z_min, z_max = 0.0, 1.0    # same as main.py

def sigma(z,T):
    return 1.0 / T ** 3     # same as main.py's production sigma (Marshak opacity)

def initial_T(z):
    return np.ones_like(z) * (1.6667e-4)   # same as main.py

def initial_Er(z):
    return initial_T(z) ** 4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5   # same as main.py


# ----------------------------------------------------------------------
# Dirichlet nonlinear diffusion solver
# ----------------------------------------------------------------------
class DirichletNonlinearDiffusion:
    """
    Solves d(T^4)/dt + Cv*dT/dt = d/dz[D(T) d(T^4)/dz] on [z_min, z_max]
    with Dirichlet BCs T(z_min,t)=T_L, T(z_max,t)=T_R, D(T)=1/(3*sigma(T)),
    fully implicit (backward Euler) in time, Newton's method for the
    nonlinear system at each step.

    T_L and T_R are ACTUAL temperatures imposed exactly at the domain
    boundary (half a cell width from the nearest cell center) -- see the
    module docstring for how this matches StaggeredFV.grad_int's boundary
    convention.
    """
    def __init__(self, Nz, z_min, z_max, Cv, sigma_func, T_L, T_R):
        self.Nz = Nz
        self.dz = (z_max - z_min) / Nz
        self.z_cell = z_min + (np.arange(Nz) + 0.5) * self.dz
        self.Cv = Cv
        self.sigma = sigma_func
        self.T_L = T_L
        self.T_R = T_R

    def _face_diffusivity(self, T):
        """D_face = 1/(3*sigma_tilde) at all Nz+1 faces (face 0 = left
        boundary, face Nz = right boundary, faces 1..Nz-1 interior), where
        sigma_tilde is the HARMONIC MEAN of the two neighboring cells'
        sigma(T) -- matching the eps->0 asymptotic theorem's discrete
        equation exactly. Because D=1/(3*sigma), 1/(3*HM(sigma_a,sigma_b))
        is algebraically the ARITHMETIC mean of D_a=1/(3*sigma_a) and
        D_b=1/(3*sigma_b) (NOT the harmonic mean of D -- an earlier version
        of this code used HM(D) here, which is a different, incorrect
        quantity: it silently underestimates the flux by many orders of
        magnitude whenever the two sides' opacities are very different,
        e.g. a hot low-opacity wall next to a cold high-opacity cell)."""
        sigma_T = self.sigma(self.z_cell, T)
        D = 1.0 / (3.0 * sigma_T)
        D_L = 1.0 / (3.0 * self.sigma(self.z_cell[0], np.asarray(self.T_L)))
        D_R = 1.0 / (3.0 * self.sigma(self.z_cell[-1], np.asarray(self.T_R)))
        D_face = np.empty(self.Nz + 1)
        D_face[0]    = 0.5 * (D_L + D[0])
        D_face[1:-1] = 0.5 * (D[:-1] + D[1:])
        D_face[-1]   = 0.5 * (D[-1] + D_R)
        return D_face

    def _flux_div(self, T):
        """d/dz[D d(T^4)/dz] at the Nz cell centers, for the given cell
        temperatures T (length Nz), using the Dirichlet boundary values
        stored on self."""
        dz = self.dz
        D_face = self._face_diffusivity(T)          # length Nz+1
        T4 = T ** 4
        T4_L = self.T_L ** 4
        T4_R = self.T_R ** 4

        grad = np.empty(self.Nz + 1)
        grad[1:-1] = (T4[1:] - T4[:-1]) / dz          # interior faces: full dz spacing
        grad[0]    = 2.0 * (T4[0] - T4_L) / dz        # left boundary: half-cell spacing
        grad[-1]   = 2.0 * (T4_R - T4[-1]) / dz       # right boundary: half-cell spacing

        flux = D_face * grad                          # length Nz+1
        return (flux[1:] - flux[:-1]) / dz             # length Nz

    def _residual_and_jacobian(self, T_new, T_old, dt):
        Nz = self.Nz
        flux_div = self._flux_div(T_new)
        residual = (T_new ** 4 - T_old ** 4) / dt + self.Cv * (T_new - T_old) / dt - flux_div

        # Dense numerical Jacobian (Nz is small in this study; robust over
        # exploiting the tridiagonal structure by hand)
        J = np.zeros((Nz, Nz))
        eps_fd = 1e-6
        for j in range(Nz):
            T_pert = T_new.copy()
            T_pert[j] += eps_fd * max(abs(T_new[j]), 1.0)
            h = T_pert[j] - T_new[j]
            flux_div_p = self._flux_div(T_pert)
            residual_p = (T_pert ** 4 - T_old ** 4) / dt + self.Cv * (T_pert - T_old) / dt - flux_div_p
            J[:, j] = (residual_p - residual) / h

        return residual, J

    def step(self, T_old, dt, tol=1e-8, max_iter=50):
        # tol=1e-8, not 1e-10: the Jacobian is built by forward finite
        # differences (eps_fd=1e-6 below), whose own noise floor sits
        # around 1e-10 -- a tighter tol never triggers once the residual
        # reaches that floor, silently burning all max_iter iterations on
        # every subsequent step (25x the cost) without buying any more
        # accuracy.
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


def run_transport(epsilon):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                       initial_rho, initial_Er, initial_F, initial_T, Final_Time)
    t0 = time.time()
    kinetic.solve()
    elapsed = time.time() - t0
    # Eddington factor from the FINAL rho, same computation
    # Full_Iterative_Bacward_Euler itself uses internally (Edd_old =
    # quadrature.Eddington_Factor(rho_old)) -- one value per cell.
    Edd = quadrature.Eddington_Factor(kinetic.rho)
    return mesh.z_cell, kinetic.T, Edd, elapsed, kinetic.Er


def run_diffusion():
    mesh = Mesh(z_min, z_max, Nz)
    # Same Dirichlet data Kinetic.Initialize_Data builds for the transport
    # solver: T_incoming on the left, the initial condition's own right-
    # boundary value on the right.
    T_L = T_incoming
    T_R = float(initial_T(np.array([mesh.right_boundary]))[0])
    diff = DirichletNonlinearDiffusion(Nz, z_min, z_max, Cv, sigma, T_L, T_R)
    T0 = initial_T(diff.z_cell)
    # Fully implicit (backward Euler) -- unconditionally stable, so dt is
    # chosen for ACCURACY only, not stability. dt=0.01 was checked directly
    # against dt=0.001 (profiles agree to ~3 significant figures at t=1);
    # dt~dz**2 (the previous choice) was needed only when the face-diffusivity
    # bug above made the flux ~11 orders of magnitude too small, requiring
    # a correspondingly tiny dt just to make any visible progress at all.
    dt_diff = 0.01
    t0 = time.time()
    T_final = diff.solve(T0, Final_Time, dt_diff)
    elapsed = time.time() - t0
    return diff.z_cell, T_final, elapsed


def plot_profiles(z_diff, T_diff, epsilons_to_plot, results=None,
                  filename='temperature_profiles.pdf'):
    """
    Plots T(z) at the fixed Final_Time: the diffusion-limit reference
    against the transport solution at each epsilon in epsilons_to_plot.

    `results` (optional) is the list of dicts main() already built while
    sweeping epsilon_list -- any epsilon in epsilons_to_plot found there is
    reused as-is; any epsilon NOT found there is run on demand. So
    epsilons_to_plot need not be a subset of epsilon_list.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = results or []
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(z_diff, T_diff, '-', color='black', linewidth=2.0, label=r'$T_{\mathrm{diff}}$ (diffusion limit)')

    cmap = plt.cm.viridis
    n = len(epsilons_to_plot)
    for i, eps in enumerate(epsilons_to_plot):
        color = cmap(0.85 * i / max(n - 1, 1))      # stop before the pale yellow end of viridis
        match = next((r for r in results if r["epsilon"] == eps), None)
        if match is not None:
            z_cell, T_transport = match["z_cell"], match["T"]
        else:
            print(f"epsilon={eps} not already computed -- running transport for the profile plot...")
            z_cell, T_transport, _, _, _ = run_transport(eps)
        ax.plot(z_cell, T_transport, '--', linewidth=1.8, color=color,
                label=fr'Conditional, $\varepsilon={eps:g}$')

    ax.set_xlabel('z')
    ax.set_ylabel('T')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to: {filename}")


def slope_guide(ax, eps_arr, err_arr, slope, style, label):
    """Reference line C*eps^slope through the data point at the geometric middle of the epsilon range."""
    k = len(eps_arr) // 2
    C = err_arr[k] / eps_arr[k] ** slope
    e = np.array([eps_arr.min(), eps_arr.max()])
    ax.loglog(e, C * e ** slope, style, color="gray", lw=1.2, label=label)


def plot_convergence(eps_arr, err_arr, filename='epsilon_convergence_dirichlet.pdf'):
    """||T - T_diff||_2 vs epsilon, log-log, with an O(eps) guide line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(eps_arr, err_arr, "o-", color="royalblue", label="measured $L^2$ error")
    slope_guide(ax, eps_arr, err_arr, 1, "--", r"slope 1, $O(\varepsilon)$")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(r"$\|T - T_{\mathrm{diff}}\|_{L^2}$")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close(fig)
    print(f"Plot saved to: {filename}")


DATA_FILE = "diffusion_test_data.npz"   # all computed data are saved here (see --plot_only)


def compute():
    """Run the diffusion reference and every transport run; return everything in one dict."""
    print(f"Fixed Final_Time={Final_Time}, Nz={Nz}, N_mu={N_mu}, Cv={Cv}")
    print(f"Dirichlet BCs: T(z_min)={T_incoming}, T(z_max)={float(initial_T(np.array([z_max]))[0]):.6e}")
    print("Solving the diffusion-limit reference (epsilon-independent)...")
    z_diff, T_diff, t_diff = run_diffusion()
    print(f"  done in {t_diff:.2f}s\n")

    # transport and diffusion use the SAME grid -- no interpolation needed
    assert np.allclose(z_diff, Mesh(z_min, z_max, Nz).z_cell), \
        "diffusion and transport grids differ -- interpolation would be needed"

    runs = []                                     # convergence runs + any extra profile-only runs
    for epsilon in list(epsilon_list) + [e for e in epsilons_to_plot if e not in epsilon_list]:
        in_conv = epsilon in epsilon_list
        print(f"Running transport at epsilon={epsilon}" + ("" if in_conv else " (profile plot only)") + "...")
        z_cell, T_transport, Edd, elapsed, Er = run_transport(epsilon)
        err = l2_norm(T_transport - T_diff, z_cell[1] - z_cell[0])
        runs.append(dict(epsilon=epsilon, err=err, elapsed=elapsed, in_conv=in_conv,
                         z_cell=z_cell, T=T_transport, Er=Er, Edd=Edd))
        print(f"  done in {elapsed:.2f}s -- L2 error vs diffusion: {err:.6e}\n")
    return dict(z=z_diff, T_diff=T_diff, runs=runs)


def save_data(data, path=DATA_FILE):
    runs = data["runs"]
    np.savez(path,
             z=data["z"], T_diff=data["T_diff"],
             epsilon=np.array([r["epsilon"] for r in runs]),
             in_conv=np.array([r["in_conv"] for r in runs]),
             err=np.array([r["err"] for r in runs]),
             elapsed=np.array([r["elapsed"] for r in runs]),
             T=np.array([r["T"] for r in runs]),        # shape (n_runs, Nz), cell centres
             Er=np.array([r["Er"] for r in runs]),
             Edd=np.array([r["Edd"] for r in runs]),
             Final_Time=Final_Time, Nz=Nz, N_mu=N_mu, Cv=Cv, T_incoming=T_incoming,
             z_min=z_min, z_max=z_max)
    print(f"Data saved to: {path}")


def load_data(path=DATA_FILE):
    d = np.load(path)
    runs = [dict(epsilon=float(d["epsilon"][i]), in_conv=bool(d["in_conv"][i]), err=float(d["err"][i]),
                 elapsed=float(d["elapsed"][i]), z_cell=d["z"], T=d["T"][i], Er=d["Er"][i], Edd=d["Edd"][i])
            for i in range(len(d["epsilon"]))]
    print(f"Data loaded from: {path}  (Final_Time={float(d['Final_Time']):g}, Nz={int(d['Nz'])}, "
          f"N_mu={int(d['N_mu'])}, Cv={float(d['Cv']):g})")
    return dict(z=d["z"], T_diff=d["T_diff"], runs=runs)


def report_and_plot(data):
    z_diff, T_diff = data["z"], data["T_diff"]
    results = [r for r in data["runs"] if r["in_conv"]]

    print("\n--- Summary: does the gap shrink as epsilon decreases? ---")
    print(f"{'epsilon':>10} {'L2 error vs diffusion':>28} {'elapsed(s)':>12}")
    for r in results:
        print(f"{r['epsilon']:>10} {r['err']:>28.6e} {r['elapsed']:>12.2f}")

    eps_arr = np.array([r["epsilon"] for r in results])
    err_arr = np.array([r["err"] for r in results])

    # observed order between each CONSECUTIVE pair of epsilons
    print("\nConsecutive-pair observed order (log(err_prev/err)/log(eps_prev/eps)):")
    for i in range(1, len(results)):
        prev, cur = results[i - 1], results[i]
        order = np.log(prev["err"] / cur["err"]) / np.log(prev["epsilon"] / cur["epsilon"])
        print(f"  {prev['epsilon']} -> {cur['epsilon']}: order = {order:.2f}")
    if len(results) >= 2:
        p_global, _ = np.polyfit(np.log(eps_arr), np.log(err_arr), 1)
        print(f"Least-squares slope over all epsilons: p = {p_global:.3f}")

    # --- plot 1: convergence to the diffusion limit (all of epsilon_list) ---
    plot_convergence(eps_arr, err_arr)

    # --- plot 2: T(z) profiles at Final_Time for epsilons_to_plot vs T_diff ---
    available = [r["epsilon"] for r in data["runs"]]
    missing = [e for e in epsilons_to_plot if e not in available]
    if missing:
        print(f"Note: epsilon {missing} not in the saved data -- left out of the profile plot "
              f"(rerun without --plot_only to compute them).")
    plot_profiles(z_diff, T_diff, [e for e in epsilons_to_plot if e in available], results=data["runs"])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot_only", action="store_true",
                    help="do not run anything: load the saved data and redraw the plots")
    ap.add_argument("--data", default=DATA_FILE, help=f"data file to save to / load from (default {DATA_FILE})")
    args = ap.parse_args()
    if args.plot_only:
        data = load_data(args.data)
    else:
        data = compute()
        save_data(data, args.data)
    report_and_plot(data)


if __name__ == "__main__":
    main()
