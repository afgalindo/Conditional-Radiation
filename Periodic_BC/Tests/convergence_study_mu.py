"""
Convergence study: L2 error vs. N_mu (angular resolution), at FIXED Nz
(and therefore fixed dt, since dt = dz^2 depends only on dz here).

Runs main.py's problem at a sequence of angular resolutions, computes the
L2 error of Er, F, and rho against main.py's own exact_Er/exact_F/exact_rho
at the final time, and prints a table with observed convergence rates.

USAGE
    python convergence_study_mu.py

Edit the CONFIGURATION block below to change Nz, the list of N_mu values,
Final_Time, or the physical parameters (epsilon, Cv, T_incoming, sigma).
All exact/initial-condition functions are copied verbatim from main.py.

IMPORTANT: N_mu must always be EVEN -- Quadrature's double-Gauss
construction splits N_mu/2 nodes into each of the positive/negative
half-ranges and raises a ValueError otherwise. N_mu_list is validated
below before any run starts.

NOTE ON THE "RATE" COLUMN: unlike the Nz study (algebraic, typically order
2), refining a Gauss quadrature for a SMOOTH integrand (which exact_I is,
being a plain sine in mu) generally gives SPECTRAL convergence -- error
shrinking faster than any fixed power of 1/N_mu. So don't expect the rate
column to settle near a constant the way it did for Nz; watching it climb
as N_mu increases is itself evidence of spectral (not just algebraic)
convergence, not a sign of a bug. The rate is still reported using the same
log-ratio formula (treating 1/N_mu as the small parameter, analogous to dz
in the spatial study) so the two studies are easy to compare side by side.

COST NOTE: dt does NOT change as N_mu increases (Nz is fixed), so cost
grows only linearly-ish in N_mu (one extra ordinate's worth of work per
Picard iteration, per step) -- much gentler scaling than the Nz study.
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
Nz         = 100           # FIXED across the whole study, per request
                           # (also fixes dt, since dt = 0.1*dz^2 depends only
                           # on dz, not on N_mu)
N_mu_list  = [2,4,6,8,10]
Final_Time = 20.0
epsilon    = 1.0
Cv         = 1.0
T_incoming = 1.0
z_min, z_max = 0.0, 2.0 * pi

# ----------------------------------------------------------------------
def l2_norm(V, dz):
    """Same normalization convention as StaggeredFV.L2_norm_center:
    sqrt(sum(V^2) * dz)."""
    return np.sqrt(np.sum(V ** 2) * dz)


def run_one(N_mu):
    quadrature = Quadrature(N_mu)      # raises ValueError itself if N_mu is odd
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                       initial_rho, initial_Er, initial_F, initial_T, Final_Time)

    # Override compute_dt on this instance -- the default formula is
    # dt = 0.1*dz^2*sig_min, and sig_min = min(sigma(T)) = 0 for this
    # problem's sigma (sigma(T) = zeros_like(T)), which makes dt EXACTLY
    # zero and the solve loop spin forever without advancing current_time.
    # Using a fixed dt = 0.1*dz^2 (dropping the sig_min factor) avoids this.
    dt_fixed = 0.1 * mesh.dz ** 2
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
    #     quadrature itself (a proper quadrature approximation of the
    #     continuous L2-in-mu integral, so it's meaningful to compare this
    #     single scalar across different N_mu) ---
    per_mu_sq = np.empty(N_mu)
    for m in range(N_mu):
        rho_exact_m = exact_rho(z_cell, mu[m] / epsilon, Final_Time)
        per_mu_sq[m] = np.sum((kinetic.rho[m, :] - rho_exact_m) ** 2) * dz
    err_rho = np.sqrt(quadrature.integrate_angle(per_mu_sq))

    return dict(N_mu=N_mu, err_Er=err_Er, err_F=err_F, err_rho=err_rho,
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


def write_latex_table(results, path="convergence_table_mu.txt"):
    lines = []
    lines.append("% Requires \\usepackage{booktabs} in the preamble.")
    lines.append("% Compile as-is with pdflatex, or copy just the")
    lines.append("% tabular environment into an existing document.")
    lines.append("\\begin{table}[htbp]")
    lines.append("  \\centering")
    lines.append("  \\begin{tabular}{c c c c c c c}")
    lines.append("    \\toprule")
    lines.append("    $N_\\mu$ & $L^2\\text{ error }E_r$ & order "
                  "& $L^2 \\text{ error }F$ & order "
                  "& $L^2 \\text{ error }\\rho$& order \\\\")
    lines.append("    \\midrule")
    for i, r in enumerate(results):
        if i == 0:
            rate_Er = rate_F = rate_rho = float("nan")
        else:
            prev = results[i - 1]
            # 1/N_mu plays the role dz played in the spatial study, so the
            # ratio must be log(N_mu / N_mu_prev) here (N_mu increasing is
            # "improving resolution", the opposite direction from dz
            # decreasing) -- using log(N_mu_prev/N_mu) instead would flip
            # every rate's sign relative to what "positive = improving" means.
            ratio = np.log(r["N_mu"] / prev["N_mu"])
            rate_Er = np.log(prev["err_Er"] / r["err_Er"]) / ratio if r["err_Er"] > 0 else float("nan")
            rate_F = np.log(prev["err_F"] / r["err_F"]) / ratio if r["err_F"] > 0 else float("nan")
            rate_rho = np.log(prev["err_rho"] / r["err_rho"]) / ratio if r["err_rho"] > 0 else float("nan")
        lines.append(
            f"    {r['N_mu']}  & "
            f"{r['err_Er']:.2e} & {format_rate_latex(rate_Er)} & "
            f"{r['err_F']:.2e} & {format_rate_latex(rate_F)} & "
            f"{r['err_rho']:.2e} & {format_rate_latex(rate_rho)} \\\\"
        )
    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append(f"  \\caption{{Convergence study: $N_z={Nz}$ (fixed), "
                  f"$\\epsilon={epsilon}$, $C_v={Cv}$, $T_{{final}}={Final_Time}$. "
                  "Rate is the observed order of convergence between "
                  "consecutive angular resolutions -- expect this to climb "
                  "rather than settle, since Gauss quadrature converges "
                  "spectrally for a smooth integrand.}")
    lines.append("  \\label{tab:convergence_mu}")
    lines.append("\\end{table}")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nLaTeX table written to: {path}")


def main():
    if any(n % 2 != 0 for n in N_mu_list):
        raise ValueError(f"N_mu_list must contain only even values, got {N_mu_list}")

    results = []
    print(f"Convergence study: Nz={Nz} (fixed, so dt is also fixed), "
          f"epsilon={epsilon}, Cv={Cv}, Final_Time={Final_Time}")
    print(f"{'N_mu':>6}  {'elapsed(s)':>10}")
    for N_mu in N_mu_list:
        r = run_one(N_mu)
        results.append(r)
        print(f"{N_mu:>6}  {r['elapsed']:>10.2f}   (done)")

    print()
    header = f"{'N_mu':>6} {'||Er err||_2':>14} {'rate':>6} " \
             f"{'||F err||_2':>14} {'rate':>6} {'||rho err||_2':>14} {'rate':>6}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(results):
        if i == 0:
            rate_Er = rate_F = rate_rho = float("nan")
        else:
            prev = results[i - 1]
            ratio = np.log(r["N_mu"] / prev["N_mu"])
            rate_Er = np.log(prev["err_Er"] / r["err_Er"]) / ratio if r["err_Er"] > 0 else float("nan")
            rate_F = np.log(prev["err_F"] / r["err_F"]) / ratio if r["err_F"] > 0 else float("nan")
            rate_rho = np.log(prev["err_rho"] / r["err_rho"]) / ratio if r["err_rho"] > 0 else float("nan")
        print(f"{r['N_mu']:>6} "
              f"{r['err_Er']:>14.6e} {rate_Er:>6.2f} "
              f"{r['err_F']:>14.6e} {rate_F:>6.2f} "
              f"{r['err_rho']:>14.6e} {rate_rho:>6.2f}")

    print("\n(rate = observed order of convergence between consecutive "
          "N_mu, treating 1/N_mu as the small parameter; NaN on the first "
          "row since there's no previous resolution to compare against. "
          "Expect this to climb with N_mu -- see the spectral-convergence "
          "note at the top of this file -- not settle near a constant.)")

    write_latex_table(results)


if __name__ == "__main__":
    main()