"""
Convergence study: L2 error vs. Nz (spatial resolution), at FIXED N_mu.

Runs main.py's problem at a sequence of spatial resolutions, computes the
L2 error of Er, F, and rho against main.py's own exact_Er/exact_F/exact_rho
at the final time, and prints a table with observed convergence rates.

USAGE
    python convergence_study.py

Edit the CONFIGURATION block below to change N_mu, the list of Nz values,
Final_Time, or the physical parameters (epsilon, Cv, T_incoming, sigma).
All exact/initial-condition functions are copied verbatim from main.py.

COST NOTE: dt is fixed internally by TimeIntegration_Implicit.compute_dt as
dt ~ dz^2, so for a FIXED Final_Time, halving dz (doubling Nz) requires ~4x
more time steps on top of 2x more cells per step -- total cost scales
roughly as Nz^3. The default Nz list and Final_Time below are chosen to run
in a reasonable time; extend Nz or increase Final_Time for a more thorough
study, but expect cost to grow quickly.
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
# Exact intensity data
def exact_I(z,mu,t):
    return 1+0.2*np.sin(z-mu*t)
# Energy density data
def exact_Er(z, t):
    #value = np.cos(t/np.sqrt(3))*np.cos(z)
    value=0.0
    if t==0:
        value=2.0+0.4*np.sin(z)
    else:
        value=2.0+0.4*np.sin(z)*np.sin(t)/t
    return value
def initial_Er(z):
    return exact_Er(z,0.0)
  #Flux data
def exact_F(z,t):   
    #value = 0.0 
    if t==0:
        value=np.zeros_like(z)
    else:
        value=0.4*np.cos(z)*(t*np.cos(t)-np.sin(t))/t**2  
    return value
    #return np.sin(t/np.sqrt(3))*np.sin(z)/np.sqrt(3) # Only for tests.
def initial_F(z):
    return exact_F(z,0.0) # Initial flux is zero everywhere.
    #return exact_F(z,0.0)
# Conditional distribution data
def exact_rho(z, mu, t):
    return (exact_I(z, mu, t)-1.5*mu*exact_F(z,t))/exact_Er(z,t)

def initial_rho(z,mu):
    return exact_rho(z, mu, 0.0)

# Temperature data
def initial_T(z):
    return np.ones_like(z)#*1.6667*10**(-1) # Initial temperature is 1 everywhere.
# Physics parameters
def sigma(T):
    #return np.ones_like(T)*1.0
    return np.zeros_like(T) # Opacity is zero for testing purposes.

# ----------------------------------------------------------------------
# CONFIGURATION -- edit these
# ----------------------------------------------------------------------
N_mu       = 20          # FIXED across the whole study, per request
                          # (main.py itself uses N_mu=100 -- lowered here
                          # by default for a faster study; raise it back
                          # to 100 to match main.py exactly)
Nz_list    = [20, 30, 40, 50, 60]
Final_Time = 0.05        # main.py itself uses 10.0 -- lowered here by
                          # default for a fast study; raise it to rerun
                          # main.py's exact case (much slower, see cost
                          # note above)
epsilon    = 1.0
Cv         = 1.0
T_incoming = 1.0
z_min, z_max = 0.0, 2.0*pi  # main.py itself uses 0.0, 1.0 -- changed here to match the

# ----------------------------------------------------------------------
def l2_norm(V, dz):
    """Same normalization convention as StaggeredFV.L2_norm_center:
    sqrt(sum(V^2) * dz). Works for either cell- or face-sampled arrays;
    only the values and dz matter."""
    return np.sqrt(np.sum(V ** 2) * dz)


def run_one(Nz):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                       initial_rho, initial_Er, initial_F, initial_T, Final_Time)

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

    # --- rho error, combined across all mu via the angular quadrature ---
    per_mu_sq = np.empty(N_mu)
    for m in range(N_mu):
        rho_exact_m = exact_rho(z_cell, mu[m] / epsilon, Final_Time)
        per_mu_sq[m] = np.sum((kinetic.rho[m, :] - rho_exact_m) ** 2) * dz
    err_rho = np.sqrt(quadrature.integrate_angle(per_mu_sq))

    return dict(Nz=Nz, dz=dz, err_Er=err_Er, err_F=err_F, err_rho=err_rho,
                elapsed=elapsed)


def format_sci_latex(x, sig=3):
    """Format a float as LaTeX scientific notation, e.g. 1.234e-05 ->
    '$1.23 \\times 10^{-5}$'. Handles 0, negative, and non-finite values."""
    if not np.isfinite(x):
        return "---"
    if x == 0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(x))))
    mantissa = x / (10 ** exponent)
    return f"${mantissa:.{sig-1}f} E{{{exponent}}}$"


def format_rate_latex(x):
    """Format a convergence rate; NaN (first row) becomes an em-dash."""
    if not np.isfinite(x):
        return "---"
    return f"{x:.2f}"


def write_latex_table(results, path="convergence_table.txt"):
    """Writes a standalone-compilable LaTeX table (booktabs style) with the
    same content as the console table, to a text file."""
    lines = []
    lines.append("% Requires \\usepackage{booktabs} in the preamble.")
    lines.append("% Compile as-is with pdflatex, or copy just the")
    lines.append("% tabular environment into an existing document.")
    lines.append("\\begin{table}[htbp]")
    lines.append("  \\centering")
    lines.append("  \\begin{tabular}{c c c c c c c c}")
    lines.append("    \\toprule")
    lines.append("    $N_z$ & $L^2\\text{ error }E_r$ & order "
                  "& $L^2 \\text{ error }F$ & order "
                  "& $L^2 \\text{ error }\\rho$& order \\\\")
    lines.append("    \\midrule")
    for i, r in enumerate(results):
        if i == 0:
            rate_Er = rate_F = rate_rho = float("nan")
        else:
            prev = results[i - 1]
            ratio_dz = np.log(prev["dz"] / r["dz"])
            rate_Er = np.log(prev["err_Er"] / r["err_Er"]) / ratio_dz if r["err_Er"] > 0 else float("nan")
            rate_F = np.log(prev["err_F"] / r["err_F"]) / ratio_dz if r["err_F"] > 0 else float("nan")
            rate_rho = np.log(prev["err_rho"] / r["err_rho"]) / ratio_dz if r["err_rho"] > 0 else float("nan")
        lines.append(
            f"    {r['Nz']}  & "
            f"{r['err_Er']:.2e} & {format_rate_latex(rate_Er)} & "
            f"{r['err_F']:.2e} & {format_rate_latex(rate_F)} & "
            f"{r['err_rho']:.2e} & {format_rate_latex(rate_rho)} \\\\"
        )
    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append(f"  \\caption{{Convergence study: $N_\\mu={N_mu}$ (fixed), "
                  f"$\\epsilon={epsilon}$, $C_v={Cv}$, $T_{{final}}={Final_Time}$. "
                  "Rate is the observed order of convergence between "
                  "consecutive resolutions.}")
    lines.append("  \\label{tab:convergence}")
    lines.append("\\end{table}")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nLaTeX table written to: {path}")


def main():
    results = []
    print(f"Convergence study: N_mu={N_mu} (fixed), epsilon={epsilon}, "
          f"Cv={Cv}, Final_Time={Final_Time}")
    print(f"{'Nz':>6}  {'elapsed(s)':>10}")
    for Nz in Nz_list:
        r = run_one(Nz)
        results.append(r)
        print(f"{Nz:>6}  {r['elapsed']:>10.2f}   (done)")

    # --- print the error table with observed convergence rates ---
    print()
    header = f"{'Nz':>6} {'||Er err||_2':>14} {'rate':>6} " \
             f"{'||F err||_2':>14} {'rate':>6} {'||rho err||_2':>14} {'rate':>6}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(results):
        if i == 0:
            rate_Er = rate_F = rate_rho = float("nan")
        else:
            prev = results[i - 1]
            # observed order p: err ~ C*dz^p  =>  p = log(err_prev/err)/log(dz_prev/dz)
            ratio_dz = np.log(prev["dz"] / r["dz"])
            rate_Er = np.log(prev["err_Er"] / r["err_Er"]) / ratio_dz if r["err_Er"] > 0 else float("nan")
            rate_F = np.log(prev["err_F"] / r["err_F"]) / ratio_dz if r["err_F"] > 0 else float("nan")
            rate_rho = np.log(prev["err_rho"] / r["err_rho"]) / ratio_dz if r["err_rho"] > 0 else float("nan")
        print(f"{r['Nz']:>6} {r['dz']:>12.6f} "
              f"{r['err_Er']:>14.6e} {rate_Er:>6.2f} "
              f"{r['err_F']:>14.6e} {rate_F:>6.2f} "
              f"{r['err_rho']:>14.6e} {rate_rho:>6.2f}")

    print("\n(rate = observed order of convergence between consecutive "
          "resolutions; NaN on the first row since there's no previous "
          "resolution to compare against)")

    write_latex_table(results)


if __name__ == "__main__":
    main()