"""
Energy conservation test (periodic domain).

Adding the radiation energy equation and the material equation,
    dE_r/dt + (1/eps) dF/dz = (sigma/eps^2)(T^4 - E_r),
    Cv dT/dt                = (sigma/eps^2)(E_r - T^4),
gives  d(E_r + Cv T)/dt + (1/eps) dF/dz = 0,  so on a periodic domain the total energy
    U(t) = int (E_r + Cv T) dz
is conserved.  This script evolves the solver up to FINAL_TIME and records, after every time step,
the discrete total energy  U^n = Mesh.Integral_Space(E_r^n + Cv T^n),  and compares it with the
discrete initial value U^0 = Mesh.Integral_Space(E_r^0 + Cv T^0) computed from the initial data on
the same grid.

Setup: sigma = 1, Cv = 1, rho(z,mu,0) = 1/2, T(z,0) = 1 + 0.2 sin z, E_r(z,0) = T(z,0)^4, F(z,0) = 0,
periodic on [0, 2 pi].  The time step is the solver's own compute_dt.

usage:   python energy_conservation_test.py
output:  energy_total.pdf  (U^n and U^0 vs time)
         energy_error.pdf  (absolute error |U^n - U^0| vs time, log scale)
"""
import io, time, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------------- configuration
EPS_LIST   = [1.0, 0.1, 0.01]     # one curve per epsilon
N_MU       = 10
NZ         = 100
FINAL_TIME = 0.1
Cv, T_INCOMING = 1.0, 1.0
Z_MIN, Z_MAX   = 0.0, 2.0 * np.pi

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

# ----------------------------------------------------------------------------- run
def run(eps):
    quadrature = Quadrature(N_MU)
    mesh = Mesh(Z_MIN, Z_MAX, NZ)
    k = Kinetic(quadrature, mesh, eps, Cv, T_INCOMING, sigma,
                initial_rho, initial_Er, initial_F, initial_T, FINAL_TIME)
    ti = k.time_integration
    rho, Er, F, T = k.rho, k.Er, k.F, k.T
    U0 = mesh.Integral_Space(Er + Cv * T)                 # discrete initial energy
    times, U = [0.0], [U0]
    t, t0 = 0.0, time.time()
    while t < FINAL_TIME - 1e-14:
        with contextlib.redirect_stdout(io.StringIO()):     # compute_dt prints every call
            dt = ti.compute_dt(T, t, FINAL_TIME)
        rho, Er, F, T = ti.Full_Iterative_Bacward_Euler(rho, Er, F, T, dt)
        t += dt
        times.append(t); U.append(mesh.Integral_Space(Er + Cv * T))
    return np.array(times), np.array(U), U0, time.time() - t0

def main():
    print(f"Energy conservation: Nz = {NZ}, N_mu = {N_MU}, final time = {FINAL_TIME}, sigma = 1, Cv = {Cv}")
    fig1, a1 = plt.subplots(figsize=(7, 4.5))      # plot 1: total energy U^n vs time
    fig2, a2 = plt.subplots(figsize=(7, 4.5))      # plot 2: absolute error |U^n - U^0| vs time
    for eps in EPS_LIST:
        times, U, U0, el = run(eps)
        err = np.abs(U - U0)                              # absolute error |U^n - U^0|
        print(f"  eps = {eps:<6g} steps = {len(times)-1:6d}  U0 = {U0:.15e}  U(final) = {U[-1]:.15e}  "
              f"max |U - U0| = {err.max():.3e}  ({el:.1f} s)")
        line, = a1.plot(times, U, "-", lw=1.5, label=fr"$U^n$, $\varepsilon$ = {eps:g}")
        # steps where U^n equals U^0 to the last bit (difference exactly 0) cannot be drawn on a log
        # axis: they are left as gaps in the curve
        a2.semilogy(times, np.where(err > 0, err, np.nan), ".-", lw=1, ms=2, color=line.get_color(),
                    label=fr"$\varepsilon$ = {eps:g}")
    a1.axhline(U0, color="black", ls="--", lw=1, label=r"$U^0$ (initial data)")
    a1.set_xlabel("t"); a1.set_ylabel(r"$U^n = \int (E_r + C_v T)\,dz$")
    a1.legend(fontsize=8); a1.grid(True, alpha=0.3)
    a1.ticklabel_format(axis="y", useOffset=False)
    fig1.tight_layout(); fig1.savefig("energy_total.pdf"); plt.close(fig1)
    print("Plot saved to: energy_total.pdf")
    #a2.axhline(np.finfo(float).eps * abs(U0), color="black", ls=":", lw=1, label=r"machine epsilon $\times |U^0|$")
    a2.set_xlabel("t"); a2.set_ylabel(r"$|U^n - U^0|$")
    a2.legend(fontsize=8); a2.grid(True, which="both", alpha=0.3)
    fig2.tight_layout(); fig2.savefig("energy_error.pdf"); plt.close(fig2)
    print("Plot saved to: energy_error.pdf")

if __name__ == "__main__":
    main()