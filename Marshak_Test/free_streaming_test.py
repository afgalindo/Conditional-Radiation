"""
Compares the EXACT free-streaming solution for E_r(z,t), F(z,t) and the
Eddington factor (derived by hand, method of characteristics on
I_t + mu*I_z = 0) against the transport code's numerical solution, with
sigma=0 (pure free streaming -- no absorption/emission at all) and epsilon=1
(so the code's characteristic speed mu/epsilon reduces exactly to mu,
matching the unscaled equation the exact solution was derived for).

EXACT SOLUTION: with T_0 = background/initial temperature, T_L = incoming
(left boundary) temperature, and xi = z/t,

    E_r(z,t) = (T_0^4+T_L^4)/2 + xi*(T_0^4-T_L^4)/2,   0 <= z < t
             = T_0^4,                                   z >= t

    F(z,t)   = (T_L^4-T_0^4)/4 * (1 - xi^2),            0 <= z < t
             = 0,                                        z >= t

    Edd(z,t) = [T_0^4/3 + A(1-xi^3)/6] / [T_0^4 + A(1-xi)/2],   A = T_L^4 - T_0^4,
               0 <= z < t;   1/3 for z >= t

USAGE
    python free_streaming_test.py

Outputs (folder Results_free_streaming/):
    freestream_Er.pdf         E_r vs exact (no title)
    freestream_F.pdf          F vs exact (no title)
    freestream_Edd.pdf        Eddington factor vs exact (no title)
    eddington_error.pdf       pointwise error of the Eddington factor (no title)
    errors.txt                L2 errors of E_r, F and Edd
    solution_Nmu<N>.npz       raw numerical and exact data
"""
import os
import time

import numpy as np

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
Nz = 1000               # number of cells
N_mu_list = [10,20,40,80]       # same angular resolution as the Marshak run in main.py
Final_Time = 1.0       # front at z = t
epsilon = 1.0          # matches the exact solution's unscaled I_t+mu*I_z=0
Cv = 100               # same as the Marshak run (no effect when sigma=0: T decouples)
T_incoming = 1.0       # T_L in the exact solution
z_min, z_max = 0.0, 1.0
T_0 = 1.6667*10**(-4)  # Marshak initial temperature (same as main.py)
OUTPUT_DIR = "Results_free_streaming"


def sigma(z, T):
    # The code calls sigma(z, T); sigma = 0 gives pure free streaming.
    return np.zeros_like(T)

# Initial data: identical to the Marshak wave test in main.py
def initial_T(z):
    return np.ones_like(z)*(1.6667*10**(-4))

def initial_Er(z):
    return initial_T(z)**4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5


# ----------------------------------------------------------------------
# Exact free-streaming solution
# ----------------------------------------------------------------------
def Er_exact(z, t, T_0, T_L):
    if t == 0.0:
        return np.ones_like(z) * T_0**4
    xi = z / t
    return np.where(xi < 1.0,
                    0.5*(T_0**4 + T_L**4) + xi*0.5*(T_0**4 - T_L**4),
                    T_0**4)

def F_exact(z, t, T_0, T_L):
    if t == 0.0:
        return np.zeros_like(z)
    xi = z / t
    return np.where(xi < 1.0, 0.25*(T_L**4 - T_0**4)*(1.0 - xi**2), 0.0)

def Edd_exact(z, t, T_0, T_L):
    if t == 0.0:
        return np.ones_like(z) / 3.0
    xi = z / t
    A = T_L**4 - T_0**4
    return np.where(xi < 1.0,
                    (T_0**4/3 + A*(1 - xi**3)/6) / (T_0**4 + A*(1 - xi)/2),
                    1.0/3.0)


# ----------------------------------------------------------------------
def run_transport(N_mu, Nz=Nz, Final_Time=Final_Time):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    kinetic = Kinetic(quadrature, mesh, epsilon, Cv, T_incoming, sigma,
                      initial_rho, initial_Er, initial_F, initial_T, Final_Time)
    t0 = time.time()
    kinetic.solve()
    elapsed = time.time() - t0
    Edd = quadrature.Eddington_Factor(kinetic.rho)
    return dict(N_mu=N_mu, z_cell=mesh.z_cell, z_face=mesh.z_face,
                Er=kinetic.Er, F=kinetic.F, rho=kinetic.rho, Edd=Edd,
                elapsed=elapsed)


def l2_errors(r, t):
    """Discrete L2 errors of E_r (cells), F (faces) and Edd (cells)."""
    dz = r["z_cell"][1] - r["z_cell"][0]
    eE = np.sqrt(dz*np.sum((r["Er"]  - Er_exact(r["z_cell"], t, T_0, T_incoming))**2))
    eF = np.sqrt(dz*np.sum((r["F"]   - F_exact(r["z_face"], t, T_0, T_incoming))**2))
    eD = np.sqrt(dz*np.sum((r["Edd"] - Edd_exact(r["z_cell"], t, T_0, T_incoming))**2))
    return eE, eF, eD


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Nz={Nz}, Final_Time={Final_Time}, epsilon={epsilon}, "
          f"T_L={T_incoming}, T_0={T_0}")

    results = []
    for N_mu in N_mu_list:
        print(f"Running transport at N_mu={N_mu}...")
        r = run_transport(N_mu)
        results.append(r)
        print(f"  done in {r['elapsed']:.1f}s")

    z_c, z_f = results[0]["z_cell"], results[0]["z_face"]
    Er_ex  = Er_exact(z_c, Final_Time, T_0, T_incoming)
    F_ex   = F_exact(z_f, Final_Time, T_0, T_incoming)
    Edd_ex = Edd_exact(z_c, Final_Time, T_0, T_incoming)

    # --- errors -------------------------------------------------------
    lines = [f"Nz={Nz}, t={Final_Time}, epsilon={epsilon}, T_L={T_incoming}, T_0={T_0}",
             f"{'N_mu':>6} {'L2 err E_r':>12} {'L2 err F':>12} {'L2 err Edd':>12} "
             f"{'max Edd':>9} {'min Edd':>9}"]
    for r in results:
        eE, eF, eD = l2_errors(r, Final_Time)
        lines.append(f"{r['N_mu']:6d} {eE:12.3e} {eF:12.3e} {eD:12.3e} "
                     f"{r['Edd'].max():9.4f} {r['Edd'].min():9.4f}")
        np.savez(os.path.join(OUTPUT_DIR, f"solution_Nmu{r['N_mu']}.npz"),
                 z_cell=r["z_cell"], z_face=r["z_face"], Er=r["Er"], F=r["F"],
                 Edd=r["Edd"], rho=r["rho"], Er_exact=Er_ex, F_exact=F_ex,
                 Edd_exact=Edd_ex, t=Final_Time)
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUTPUT_DIR, "errors.txt"), "w") as fh:
        fh.write(report + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- E_r and F vs exact: one PDF each, no titles ----------------------
    cmap = plt.cm.viridis
    panels = [(z_c, Er_ex, "Er", "$E_r$", "freestream_Er.pdf"),
              (z_f, F_ex, "F", "$F$", "freestream_F.pdf"),
              (z_c, Edd_ex, "Edd", r"$\mathcal{E}$", "freestream_Edd.pdf")]
    for z, exact, key, label, fname in panels:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(z, exact, 'k--', linewidth=2, label='exact')
        for i, r in enumerate(results):
            color = cmap(i / max(len(results) - 1, 1))
            ax.plot(r["z_face"] if key == "F" else r["z_cell"], r[key], '-',
                    color=color, label=f"$2N_\\mu={r['N_mu']}$")
        ax.set_xlabel('$z$'); ax.set_ylabel(label)
        ax.legend(); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, fname)
        fig.savefig(path)
        plt.close(fig)
        print(f"Plot saved to: {path}")

    # --- pointwise error of the Eddington factor -------------------------
    fig = plt.figure(figsize=(8, 5))
    for i, r in enumerate(results):
        color = cmap(i / max(len(results) - 1, 1))
        plt.semilogy(r["z_cell"], np.abs(r["Edd"] - Edd_ex) + 1e-16, '-',
                     color=color, label=f"N_mu={r['N_mu']}")
    plt.axvline(Final_Time, color='k', linestyle=':', linewidth=1, label='front z=t')
    plt.xlabel('$z$'); plt.ylabel(r'$|\mathcal{E}_{num}-\mathcal{E}_{exact}|$')
    plt.legend(); plt.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'eddington_error.pdf')
    plt.savefig(path)
    plt.close(fig)
    print(f"Plot saved to: {path}")


if __name__ == "__main__":
    main()