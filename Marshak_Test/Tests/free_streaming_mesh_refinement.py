"""
Spatial mesh refinement for the free-streaming test.

Same problem as free_streaming_test.py (sigma=0, epsilon=1, Marshak initial
data, T_L=1, exact solution by the method of characteristics), but now N_mu is
fixed and the spatial mesh is refined, Nz = 25, 50, 100, 200, 400.

The time step is tied to the mesh, dt = DT_FACTOR*dz, so that the Courant
number mu*dt/dz is the same on every mesh (this overrides compute_dt in
TimeIntegration_Implicit for this script only).

If the deviation from the exact solution near the front is discretization
error, it should shrink and move towards the front as Nz increases.

USAGE
    python free_streaming_mesh_refinement.py

Outputs (folder Results_mesh_refinement/):
    profiles_Er_F_Edd.png      E_r, F and Eddington factor for every Nz vs exact
    pointwise_error.png        |E_r - exact| and |F - exact| vs z for every Nz
    convergence_in_space.png   L2 errors vs dz (log-log) with reference slopes
    convergence_table.txt      errors and observed rates
    solution_Nz<N>.npz         raw data for every run
"""
import os
import time
import contextlib

import numpy as np

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic
import TimeIntegration_Implicit as TI

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
Nz_list    = [1000]   # spatial meshes
N_mu       = 80                        # fixed angular resolution (angular error negligible)
Final_Time = 1.0                       # front at z = t (inside the domain)
DT_FACTOR  = 0.1                       # dt = DT_FACTOR*dz on every mesh
epsilon    = 1.0
Cv         = 100
T_incoming = 1.0
z_min, z_max = 0.0, 1.0
T_0        = 1.6667*10**(-4)
OUTPUT_DIR = "Results_mesh_refinement"
QUIET      = True                     # hide the solver's per-step printing


def sigma(z, T):
    return np.zeros_like(T)

def initial_T(z):
    return np.ones_like(z)*T_0

def initial_Er(z):
    return initial_T(z)**4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5


# ----------------------------------------------------------------------
# Exact free-streaming solution
# ----------------------------------------------------------------------
def Er_exact(z, t):
    xi = z / t
    return np.where(xi < 1.0, 0.5*(T_0**4 + T_incoming**4) + xi*0.5*(T_0**4 - T_incoming**4), T_0**4)

def F_exact(z, t):
    xi = z / t
    return np.where(xi < 1.0, 0.25*(T_incoming**4 - T_0**4)*(1.0 - xi**2), 0.0)

def Edd_exact(z, t):
    xi = z / t
    A = T_incoming**4 - T_0**4
    return np.where(xi < 1.0,
                    (T_0**4/3 + A*(1 - xi**3)/6) / (T_0**4 + A*(1 - xi)/2),
                    1.0/3.0)


# ----------------------------------------------------------------------
def compute_dt_mesh(self, T, current_time, Time):
    """dt proportional to dz (same Courant number on every mesh)."""
    dt = DT_FACTOR*self.dz
    if current_time + dt > Time:
        dt = Time - current_time
    return dt

TI.TimeIntegration_Implicit.compute_dt = compute_dt_mesh


def run_transport(Nz):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                      initial_rho, initial_Er, initial_F, initial_T, Final_Time)
    t0 = time.time()
    if QUIET:
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            kinetic.solve()
    else:
        kinetic.solve()
    elapsed = time.time() - t0
    return dict(Nz=Nz, dz=mesh.dz, z_cell=mesh.z_cell, z_face=mesh.z_face,
                Er=kinetic.Er, F=kinetic.F, rho=kinetic.rho,
                Edd=quadrature.Eddington_Factor(kinetic.rho), elapsed=elapsed)


def l2(v, dz):
    return np.sqrt(dz*np.sum(v**2))


def rates(err, dz):
    out = [np.nan]
    for k in range(1, len(err)):
        out.append(np.log(err[k-1]/err[k]) / np.log(dz[k-1]/dz[k]))
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t = Final_Time
    print(f"Mesh refinement: N_mu={N_mu}, t={t}, dt={DT_FACTOR}*dz, Nz={Nz_list}", flush=True)

    results = []
    for Nz in Nz_list:
        r = run_transport(Nz)
        dz = r["dz"]
        r["eE"] = l2(r["Er"]  - Er_exact(r["z_cell"], t), dz)
        r["eF"] = l2(r["F"]   - F_exact(r["z_face"], t), dz)
        r["eD"] = l2(r["Edd"] - Edd_exact(r["z_cell"], t), dz)
        # maximum deviation of E_r and where it sits, in xi = z/t
        dev = r["Er"] - Er_exact(r["z_cell"], t)
        r["maxdev"], r["xi_maxdev"] = dev.max(), r["z_cell"][np.argmax(dev)]/t
        results.append(r)
        print(f"  Nz={Nz:4d} done in {r['elapsed']:7.1f}s: L2 err E_r={r['eE']:.3e}, "
              f"F={r['eF']:.3e}, Edd={r['eD']:.3e}, max(E_r-exact)={r['maxdev']:.3e} "
              f"at z/t={r['xi_maxdev']:.3f}", flush=True)
        np.savez(os.path.join(OUTPUT_DIR, f"solution_Nz{Nz}.npz"),
                 z_cell=r["z_cell"], z_face=r["z_face"], Er=r["Er"], F=r["F"],
                 Edd=r["Edd"], rho=r["rho"], t=t, N_mu=N_mu, dt_factor=DT_FACTOR)

    dz = np.array([r["dz"] for r in results])
    eE = np.array([r["eE"] for r in results])
    eF = np.array([r["eF"] for r in results])
    eD = np.array([r["eD"] for r in results])
    rE, rF, rD = rates(eE, dz), rates(eF, dz), rates(eD, dz)

    # --- table --------------------------------------------------------
    fmt = lambda x: "   ---" if np.isnan(x) else f"{x:6.2f}"
    lines = [f"Free-streaming mesh refinement: N_mu={N_mu}, t={t}, dt={DT_FACTOR}*dz, "
             f"epsilon={epsilon}, T_L={T_incoming}, T_0={T_0}",
             f"{'Nz':>5} | {'L2 err E_r':>11} {'rate':>6} | {'L2 err F':>11} {'rate':>6} | "
             f"{'L2 err Edd':>11} {'rate':>6} | {'max(E-ex)':>10} {'at z/t':>7}"]
    for k, r in enumerate(results):
        lines.append(f"{r['Nz']:5d} | {eE[k]:11.3e} {fmt(rE[k])} | {eF[k]:11.3e} {fmt(rF[k])} | "
                     f"{eD[k]:11.3e} {fmt(rD[k])} | {r['maxdev']:10.3e} {r['xi_maxdev']:7.3f}")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUTPUT_DIR, "convergence_table.txt"), "w") as fh:
        fh.write(report + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.cm.viridis
    color = lambda i: cmap(i / max(len(results) - 1, 1))

    # --- profiles -------------------------------------------------------
    z_fine = np.linspace(z_min, z_max, 2001)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    panels = [(axes[0], "Er", "$E_r$", Er_exact),
              (axes[1], "F", "$F$", F_exact),
              (axes[2], "Edd", r"Eddington factor $\mathcal{E}$", Edd_exact)]
    for ax, key, label, exact in panels:
        for i, r in enumerate(results):
            ax.plot(r["z_face"] if key == "F" else r["z_cell"], r[key], '-',
                    color=color(i), label=f"Nz={r['Nz']}")
        ax.plot(z_fine, exact(z_fine, t), 'k--', linewidth=2, label='exact')
        ax.axvline(t, color='gray', linestyle=':', linewidth=1)
        ax.set_xlabel('z'); ax.set_ylabel(label)
        ax.set_title(f'{label} at t={t}, N_mu={N_mu}')
        ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "profiles_Er_F_Edd.png")
    plt.savefig(path, dpi=150); plt.close(fig)
    print(f"Plot saved to: {path}")

    # --- pointwise errors ----------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, r in enumerate(results):
        axes[0].semilogy(r["z_cell"], np.abs(r["Er"] - Er_exact(r["z_cell"], t)) + 1e-16,
                         color=color(i), label=f"Nz={r['Nz']}")
        axes[1].semilogy(r["z_face"], np.abs(r["F"] - F_exact(r["z_face"], t)) + 1e-16,
                         color=color(i), label=f"Nz={r['Nz']}")
    for ax, lab in zip(axes, ["$|E_r-E_r^{exact}|$", "$|F-F^{exact}|$"]):
        ax.axvline(t, color='k', linestyle=':', linewidth=1, label='front z=t')
        ax.set_xlabel('z'); ax.set_ylabel(lab); ax.set_ylim(1e-8, 1)
        ax.set_title(f'Pointwise error at t={t}, N_mu={N_mu}')
        ax.legend(); ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "pointwise_error.png")
    plt.savefig(path, dpi=150); plt.close(fig)
    print(f"Plot saved to: {path}")

    # --- error vs dz ---------------------------------------------------
    fig = plt.figure(figsize=(8, 6))
    plt.loglog(dz, eE, 'o-', label='$E_r$')
    plt.loglog(dz, eF, 's-', label='$F$')
    plt.loglog(dz, eD, '^-', label=r'$\mathcal{E}$')
    plt.loglog(dz, eE[0]*(dz/dz[0])**0.5, 'k:', label=r'$O(\Delta z^{1/2})$')
    plt.loglog(dz, eE[0]*(dz/dz[0]), 'k--', label=r'$O(\Delta z)$')
    plt.xlabel(r'$\Delta z$'); plt.ylabel('$L^2$ error')
    plt.title(f'Free streaming: convergence in space (N_mu={N_mu}, t={t}, dt={DT_FACTOR}dz)')
    plt.legend(); plt.grid(True, alpha=0.3, which='both')
    path = os.path.join(OUTPUT_DIR, "convergence_in_space.png")
    plt.savefig(path, dpi=150); plt.close(fig)
    print(f"Plot saved to: {path}")


if __name__ == "__main__":
    main()
