"""
Spatial order of convergence (in z) of the conditional-formulation solver, for several epsilon.

Problem (periodic on [0, 2*pi]):
    sigma = 1,   Cv = 1,
    rho(z, mu, 0) = 1/2,
    T(z, 0)       = 1 + 0.2 sin(z),
    E_r(z, 0)     = T(z, 0)^4,
    F(z, 0)       = 0.

There is no exact solution, so for every epsilon a REFERENCE solution is computed with the same N_mu
and the same final time, on a much finer grid (NZ_REF cells).  The error of each
coarse run is measured against the reference at the coarse points:
    * F (faces):            the coarse faces are reference faces (NZ_REF is a multiple of every Nz);
    * E_r, T, rho (cells):  the reference is interpolated to the coarse cell centres with a periodic
                            cubic spline (interpolation error ~ (2 pi/NZ_REF)^4, negligible).
Every run (reference included) uses the time step defined by its own time integrator,
TimeIntegration_Implicit.compute_dt (dt = 0.1 dz^2), so dt is refined together with dz.  The measured
error is therefore the combined space-time error, which for backward Euler with dt ~ dz^2 is O(dz^2).
N_mu is identical in all runs, so the angular error cancels.

Errors are L2 norms, sqrt(sum e^2 dz) (rho: also integrated over mu with the quadrature weights).
Observed order between consecutive grids: p = log(e_coarse/e_fine) / log(dz_coarse/dz_fine).

usage:  python convergence_study_z_eps.py
Output: printed tables, convergence_z_eps.txt (LaTeX tables), convergence_z_eps.pdf (all variables) and
        convergence_z_eps_<Er|F|T|rho>.pdf (one per variable).
Reference solutions are cached in reference_eps_<eps>.npz (delete them after changing the setup).
"""
import os, io, time, contextlib
import numpy as np
from math import pi
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------------- configuration
EPS_LIST   = [1.0, 0.1, 0.01]           # epsilon values to test
N_MU       = 10                         # fixed for every run, reference included
NZ_LIST    = [20, 40, 80, 160]          # coarse grids
NZ_REF     = 1280                       # reference grid (a multiple of every Nz in NZ_LIST; 8x the finest)
FINAL_TIME = 0.1
Cv, T_INCOMING = 1.0, 1.0
Z_MIN, Z_MAX   = 0.0, 2.0 * pi

assert all(NZ_REF % nz == 0 for nz in NZ_LIST), "NZ_REF must be a multiple of every Nz"

# ----------------------------------------------------------------------------- data
def sigma(T):
    return np.ones_like(T)

def initial_T(z):
    return 1.0 + 0.2 * np.sin(z)

def initial_Er(z):
    return initial_T(z) ** 4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5 * np.ones_like(z)

# ----------------------------------------------------------------------------- one run
def run(Nz, eps):
    """Solve up to FINAL_TIME with the integrator's own time step; return the final state."""
    quadrature = Quadrature(N_MU)
    mesh = Mesh(Z_MIN, Z_MAX, Nz)
    k = Kinetic(quadrature, mesh, eps, Cv, T_INCOMING, sigma,
                initial_rho, initial_Er, initial_F, initial_T, FINAL_TIME)
    ti = k.time_integration
    rho, Er, F, T = k.rho, k.Er, k.F, k.T
    t, n_steps, t0 = 0.0, 0, time.time()
    while t < FINAL_TIME - 1e-14:
        with contextlib.redirect_stdout(io.StringIO()):      # compute_dt prints every call
            dt = ti.compute_dt(T, t, FINAL_TIME)
        rho, Er, F, T = ti.Full_Iterative_Bacward_Euler(rho, Er, F, T, dt)
        t += dt; n_steps += 1
    return dict(Nz=Nz, dz=mesh.dz, n_steps=n_steps, z_cell=mesh.z_cell, rho=rho, Er=Er, F=F, T=T,
                w=quadrature.w, elapsed=time.time() - t0)

def reference(eps):
    path = f"reference_eps_{eps:g}.npz"
    setup = np.array([N_MU, NZ_REF, FINAL_TIME])
    if os.path.exists(path):
        c = np.load(path)
        if np.array_equal(c["setup"], setup):
            return {key: c[key] for key in c.files}
    print(f"  reference: Nz = {NZ_REF} ...", flush=True)
    r = run(NZ_REF, eps)
    print(f"  reference done ({r['elapsed']:.0f} s)", flush=True)
    np.savez(path, setup=setup, **{key: r[key] for key in ("dz", "z_cell", "rho", "Er", "F", "T", "w")})
    return r

# ----------------------------------------------------------------------------- errors
def to_coarse_cells(ref, values, z_coarse):
    """Periodic cubic spline of reference cell values, evaluated at the coarse cell centres."""
    zr = ref["z_cell"]
    cs = CubicSpline(np.append(zr, zr[0] + (Z_MAX - Z_MIN)), np.append(values, values[0]), bc_type="periodic")
    return cs(z_coarse)

def errors(r, ref):
    dz, zc = r["dz"], r["z_cell"]
    l2 = lambda e: np.sqrt(np.sum(e ** 2) * dz)
    step = NZ_REF // r["Nz"]
    e_Er = l2(r["Er"] - to_coarse_cells(ref, ref["Er"], zc))
    e_T  = l2(r["T"] - to_coarse_cells(ref, ref["T"], zc))
    e_F  = l2(r["F"][:-1] - ref["F"][:-1][::step])           # faces 0..Nz-1 (face Nz = face 0, periodic)
    per_mu = [np.sum((r["rho"][m] - to_coarse_cells(ref, ref["rho"][m], zc)) ** 2) * dz for m in range(N_MU)]
    e_rho = np.sqrt(r["w"] @ np.array(per_mu))
    return dict(Er=e_Er, F=e_F, T=e_T, rho=e_rho)

def rates(res, key):
    out = [np.nan]
    for a, b in zip(res[:-1], res[1:]):
        out.append(np.log(a["err"][key] / b["err"][key]) / np.log(a["dz"] / b["dz"]))
    return out

# ----------------------------------------------------------------------------- main
KEYS = ("Er", "F", "T", "rho")
NAMES = {"Er": "E_r", "F": "F", "T": "T", "rho": r"\rho"}

def main():
    print(f"Spatial convergence: N_mu = {N_MU}, dt = compute_dt (0.1 dz^2), final time = {FINAL_TIME}, "
          f"reference Nz = {NZ_REF}")
    all_results = {}
    for eps in EPS_LIST:
        print(f"\nepsilon = {eps:g}")
        ref = reference(eps)
        res = []
        for Nz in NZ_LIST:
            r = run(Nz, eps); r["err"] = errors(r, ref); res.append(r)
            print(f"  Nz = {Nz:5d} done ({r['n_steps']} steps, {r['elapsed']:.1f} s)", flush=True)
        all_results[eps] = res
        R = {key: rates(res, key) for key in KEYS}
        head = f"  {'Nz':>5} {'dz':>9}" + "".join(f" {'err '+k:>12} {'order':>6}" for k in KEYS)
        print(head); print("  " + "-" * (len(head) - 2))
        for i, r in enumerate(res):
            print(f"  {r['Nz']:5d} {r['dz']:9.5f}" +
                  "".join(f" {r['err'][k]:12.4e} {R[k][i]:6.2f}" for k in KEYS))

    # LaTeX tables
    lines = ["% Requires \\usepackage{booktabs}."]
    for eps, res in all_results.items():
        R = {key: rates(res, key) for key in KEYS}
        lines += [r"\begin{table}[htbp]", r"  \centering", r"  \begin{tabular}{r" + "cc" * len(KEYS) + "}",
                  r"    \toprule",
                  "    $N_z$" + "".join(f" & $L^2$ error ${NAMES[k]}$ & order" for k in KEYS) + r" \\",
                  r"    \midrule"]
        for i, r in enumerate(res):
            lines.append(f"    {r['Nz']}" + "".join(
                f" & {r['err'][k]:.2e} & " + ("---" if np.isnan(R[k][i]) else f"{R[k][i]:.2f}") for k in KEYS) + r" \\")
        lines += [r"    \bottomrule", r"  \end{tabular}",
                  rf"  \caption{{Spatial convergence, $\epsilon={eps:g}$, $\sigma=1$, $N_\mu={N_MU}$ (fixed), "
                  rf"$\Delta t=0.1\,\Delta z^2$, $t={FINAL_TIME:g}$; reference solution with $N_z={NZ_REF}$.}}",
                  rf"  \label{{tab:conv_z_eps_{eps:g}}}".replace(".", "p"), r"\end{table}", ""]
    open("convergence_z_eps.txt", "w").write("\n".join(lines))
    print("\nLaTeX tables written to convergence_z_eps.txt")

    # figure: error vs dz, one panel per variable
    fig, axs = plt.subplots(1, len(KEYS), figsize=(4.2 * len(KEYS), 4))
    for a, key in zip(axs, KEYS):
        for eps, res in all_results.items():
            dz = np.array([r["dz"] for r in res]); e = np.array([r["err"][key] for r in res])
            a.loglog(dz, e, "o-", label=fr"$\epsilon$ = {eps:g}")
        dz = np.array([r["dz"] for r in res]); e0 = max(r["err"][key] for res in all_results.values() for r in res)
        a.loglog(dz, e0 * (dz / dz[0]) ** 2, "k--", lw=1, label="slope 2")
        a.loglog(dz, e0 * (dz / dz[0]) ** 1, "k:", lw=1, label="slope 1")
        a.set_xlabel(r"$\Delta z$"); a.set_title(f"$L^2$ error ${NAMES[key]}$")
        a.grid(True, which="both", alpha=0.3)
    axs[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("convergence_z_eps.pdf"); plt.close(fig)
    print("Figure written to convergence_z_eps.pdf")

    # one PDF per variable
    for key in KEYS:
        fig, a = plt.subplots(figsize=(5, 4))
        for eps, res in all_results.items():
            dz = np.array([r["dz"] for r in res]); e = np.array([r["err"][key] for r in res])
            a.loglog(dz, e, "o-", label=fr"$\epsilon$ = {eps:g}")
        e0 = max(r["err"][key] for res in all_results.values() for r in res)
        a.loglog(dz, e0 * (dz / dz[0]) ** 2, "k--", lw=1, label="slope 2")
        a.loglog(dz, e0 * (dz / dz[0]) ** 1, "k:", lw=1, label="slope 1")
        a.set_xlabel(r"$\Delta z$"); a.set_ylabel(f"$L^2$ error ${NAMES[key]}$")
        a.grid(True, which="both", alpha=0.3); a.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(f"convergence_z_eps_{key}.pdf"); plt.close(fig)
        print(f"Figure written to convergence_z_eps_{key}.pdf")

if __name__ == "__main__":
    main()