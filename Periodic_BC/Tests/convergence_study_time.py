"""
Convergence study: L2 error vs. dt (time-step refinement), at FIXED Nz and
N_mu (spatial and angular resolution held constant).

Runs main.py's problem at a sequence of time-step sizes, computes the L2
error of Er, F, and rho against main.py's own exact_Er/exact_F/exact_rho at
the final time, and prints a table with observed convergence rates.

USAGE
    python convergence_study_dt.py

Edit the CONFIGURATION block below to change Nz, N_mu, Final_Time, the list
of dt values, or the physical parameters (epsilon, Cv, T_incoming, sigma).
All exact/initial-condition functions are copied verbatim from main.py.

IMPORTANT: N_mu must be EVEN (Quadrature's double-Gauss construction
requires it and raises a ValueError otherwise).

HOW dt IS CONTROLLED: Kinetic.solve() calls
self.time_integration.compute_dt(...) internally every step, and that
method's default hard-codes dt = dz**2, ignoring any dt you might want to
test explicitly. This script works around that by monkey-patching
compute_dt on the instantiated TimeIntegration_Implicit object with a
closure that always returns the requested fixed dt (still truncating the
last step so it lands exactly on Final_Time, same as the original). This
does NOT modify any of your files -- it only overrides the method on that
one Python object, for the duration of that one run.

NOTE ON THE "RATE" COLUMN: Kinetic.solve() uses
Full_Iterative_Bacward_Euler, i.e. backward Euler in time, which is
formally FIRST-order accurate. Expect the observed rate to settle near 1,
not 2 (that "2" was specific to the spatial study, which benefits from the
centered finite-volume differencing being second-order in dz). A rate near
1 here is the correct, expected result for this time integrator, not a
sign that something is wrong -- if you want second-order-in-time
convergence, you'd need to switch to Full_Iterative_Midpoint (already
present in TimeIntegration_Implicit, just commented out in Kinetic.solve).

COST NOTE: for a FIXED Final_Time, halving dt roughly doubles the number of
time steps (and therefore roughly doubles cost) -- much gentler scaling
than the Nz study (which costs ~8x per doubling) or even the N_mu study.
Still, very small dt values in the list will add up; the defaults below are
chosen to run in a reasonable time.
"""
import time

import numpy as np
from math import pi

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# Exact solution and initial conditions -- copied verbatim from main.py
# ----------------------------------------------------------------------
def exact_I(z, mu, t):
    return 1 + 0.2 * np.sin(z - mu * t)

def exact_Er(z, t):
    if t == 0:
        return 2.0 + 0.4 * np.sin(z)
    return 2.0 + 0.4 * np.sin(z) * np.sin(t) / t

def initial_Er(z):
    return exact_Er(z, 0.0)

def exact_F(z, t):
    if t == 0:
        return np.zeros_like(z)
    return 0.4 * np.cos(z) * (t * np.cos(t) - np.sin(t)) / t ** 2

def initial_F(z):
    return exact_F(z, 0.0)

def exact_rho(z, mu, t):
    return (exact_I(z, mu, t) - 1.5 * mu * exact_F(z, t)) / exact_Er(z, t)

def initial_rho(z, mu):
    return exact_rho(z, mu, 0.0)

def initial_T(z):
    return np.ones_like(z)

def sigma(T):
    return np.zeros_like(T)

# ----------------------------------------------------------------------
# CONFIGURATION -- edit these
# ----------------------------------------------------------------------
Nz         = 100            # FIXED across the whole study
N_mu       = 20             # FIXED across the whole study; MUST be even
dt_list    = [0.1*0.5, 0.1*(0.5)**2, 0.1*(0.5)**3, 0.1*(0.5)**4]  # time-step sizes to test
Final_Time = 0.05
epsilon    = 1.0
Cv         = 1.0
T_incoming = 1.0
z_min, z_max = 0.0, 2.0 * pi

# ----------------------------------------------------------------------
def l2_norm(V, dz):
    """Same normalization convention as StaggeredFV.L2_norm_center:
    sqrt(sum(V^2) * dz)."""
    return np.sqrt(np.sum(V ** 2) * dz)


def run_one(dt_fixed):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                       initial_rho, initial_Er, initial_F, initial_T, Final_Time)

    # Override compute_dt on this instance only -- see module docstring.
    def fixed_compute_dt(T, current_time, Time, _dt=dt_fixed):
        dt = _dt
        if current_time + dt > Time:
            dt = Time - current_time
        return dt
    kinetic.time_integration.compute_dt = fixed_compute_dt

    t0 = time.time()
    kinetic.solve()
    elapsed = time.time() - t0

    z_cell = mesh.z_cell
    z_face = mesh.z_face
    mu = quadrature.mu
    dz = mesh.dz

    # --- Er error ---
    Er_exact = exact_Er(z_cell, Final_Time)
    err_Er = l2_norm(kinetic.Er - Er_exact, dz)

    # --- F error ---
    F_exact = exact_F(z_face, Final_Time)
    err_F = l2_norm(kinetic.F - F_exact, dz)

    # --- rho error, combined across all N_mu ordinates via the angular
    #     quadrature ---
    per_mu_sq = np.empty(N_mu)
    for m in range(N_mu):
        rho_exact_m = exact_rho(z_cell, mu[m] / epsilon, Final_Time)
        per_mu_sq[m] = np.sum((kinetic.rho[m, :] - rho_exact_m) ** 2) * dz
    err_rho = np.sqrt(quadrature.integrate_angle(per_mu_sq))

    return dict(dt=dt_fixed, err_Er=err_Er, err_F=err_F, err_rho=err_rho,
                elapsed=elapsed)


def format_sci_latex(x, sig=3):
    """Format a float as LaTeX scientific notation."""
    if not np.isfinite(x):
        return "---"
    if x == 0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(x))))
    mantissa = x / (10 ** exponent)
    return f"${mantissa:.{sig-1}f} E{{{exponent}}}$"


def format_rate_latex(x):
    if not np.isfinite(x):
        return "---"
    return f"{x:.2f}"


def write_latex_table(results, path="convergence_table_dt.txt"):
    lines = []
    lines.append("% Requires \\usepackage{booktabs} in the preamble.")
    lines.append("% Compile as-is with pdflatex, or copy just the")
    lines.append("% tabular environment into an existing document.")
    lines.append("\\begin{table}[htbp]")
    lines.append("  \\centering")
    lines.append("  \\begin{tabular}{c c c c c c c}")
    lines.append("    \\toprule")
    lines.append("    $\\Delta t$ & $L^2\\text{ error }E_r$ & order "
                  "& $L^2 \\text{ error }F$ & order "
                  "& $L^2 \\text{ error }\\rho$& order \\\\")
    lines.append("    \\midrule")
    for i, r in enumerate(results):
        if i == 0:
            rate_Er = rate_F = rate_rho = float("nan")
        else:
            prev = results[i - 1]
            ratio = np.log(prev["dt"] / r["dt"])
            rate_Er = np.log(prev["err_Er"] / r["err_Er"]) / ratio if r["err_Er"] > 0 else float("nan")
            rate_F = np.log(prev["err_F"] / r["err_F"]) / ratio if r["err_F"] > 0 else float("nan")
            rate_rho = np.log(prev["err_rho"] / r["err_rho"]) / ratio if r["err_rho"] > 0 else float("nan")
        lines.append(
            f"    {r['dt']:.2e}  & "
            f"{r['err_Er']:.2e} & {format_rate_latex(rate_Er)} & "
            f"{r['err_F']:.2e} & {format_rate_latex(rate_F)} & "
            f"{r['err_rho']:.2e} & {format_rate_latex(rate_rho)} \\\\"
        )
    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append(f"  \\caption{{Convergence study: $N_z={Nz}$, $N_\\mu={N_mu}$ "
                  f"(both fixed), $\\epsilon={epsilon}$, $C_v={Cv}$, "
                  f"$T_{{final}}={Final_Time}$. Rate is the observed order "
                  "of convergence between consecutive time-step sizes; "
                  "expect this to settle near 1 (backward Euler is "
                  "first-order accurate in time), not 2.}")
    lines.append("  \\label{tab:convergence_dt}")
    lines.append("\\end{table}")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nLaTeX table written to: {path}")


def main():
    if N_mu % 2 != 0:
        raise ValueError(f"N_mu must be even, got {N_mu}")

    results = []
    print(f"Convergence study: Nz={Nz}, N_mu={N_mu} (both fixed), "
          f"epsilon={epsilon}, Cv={Cv}, Final_Time={Final_Time}")
    print(f"{'dt':>10}  {'elapsed(s)':>10}")
    for dt in dt_list:
        r = run_one(dt)
        results.append(r)
        print(f"{dt:>10.2e}  {r['elapsed']:>10.2f}   (done)")

    print()
    header = f"{'dt':>10} {'||Er err||_2':>14} {'rate':>6} " \
             f"{'||F err||_2':>14} {'rate':>6} {'||rho err||_2':>14} {'rate':>6}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(results):
        if i == 0:
            rate_Er = rate_F = rate_rho = float("nan")
        else:
            prev = results[i - 1]
            ratio = np.log(prev["dt"] / r["dt"])
            rate_Er = np.log(prev["err_Er"] / r["err_Er"]) / ratio if r["err_Er"] > 0 else float("nan")
            rate_F = np.log(prev["err_F"] / r["err_F"]) / ratio if r["err_F"] > 0 else float("nan")
            rate_rho = np.log(prev["err_rho"] / r["err_rho"]) / ratio if r["err_rho"] > 0 else float("nan")
        print(f"{r['dt']:>10.2e} "
              f"{r['err_Er']:>14.6e} {rate_Er:>6.2f} "
              f"{r['err_F']:>14.6e} {rate_F:>6.2f} "
              f"{r['err_rho']:>14.6e} {rate_rho:>6.2f}")

    print("\n(rate = observed order of convergence between consecutive dt "
          "values; NaN on the first row since there's no previous "
          "resolution to compare against. Expect this to settle near 1, "
          "not 2 -- see the backward-Euler note at the top of this file.)")

    write_latex_table(results)


if __name__ == "__main__":
    main()