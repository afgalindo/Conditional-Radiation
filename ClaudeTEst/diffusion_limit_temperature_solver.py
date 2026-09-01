"""
1D Nonlinear Equilibrium-Diffusion Solver -- the eps -> 0 asymptotic limit
of the P1/TRT system in Kinetic.py / TimeIntegration_Implicit.py.

Governing PDE (periodic domain z in [0, L)):

    (4 T^3 + Cv) dT/dt = d/dz( D(T) dT/dz ),      D(T) = 4 T^3 / (3 sigma(T))

Derivation sketch
-----------------
The TRT system solved by Kinetic.py is (in the same eps-scaling convention):

    eps^2 dEr/dt + eps dF/dz          = sigma(T)*(T^4 - Er)
    eps^2 dF/dt  + eps d(Edd*Er)/dz   = -sigma(T)*F
    eps^2 Cv dT/dt                    = sigma(T)*(Er - T^4)

As eps -> 0: Er0 = T0^4 (LTE), Edd0 = 1/3 (isotropic), and the O(eps) flux term
gives Fick's law F = -eps*(4 T0^3/(3 sigma(T0))) dT0/dz. Substituting into the
zeroth moment of the energy + material equations (which conserve Er+Cv*T, so
the sigma-source terms cancel) gives the single nonlinear diffusion equation
above for T0 -- independent of eps, and independent of the kinetic/angular
variable rho entirely.

This solver lets you check: as you run Kinetic.py with progressively smaller
eps (same T_init, same sigma(T), same Cv, same domain/mesh), T(z,t) from the
transport code should converge to the T(z,t) produced here.

Discretization: conservative (finite-volume) finite differences, periodic
wrap, implicit backward Euler, Picard-linearized (heat capacity and
diffusivity frozen at the current Picard guess each iteration -- mirrors the
iteration style already used in TimeIntegration_Implicit.py).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def diffusion_coeff(T, sigma_func):
    """D(T) = 4 T^3 / (3 sigma(T)).  sigma_func must accept/return arrays."""
    return 4.0 * T**3 / (3.0 * sigma_func(T))


def heat_capacity(T, Cv):
    return 4.0 * T**3 + Cv


def solve_step(T_old, dz, dt, Cv, sigma_func, picard_tol=1e-12, picard_maxiter=50):
    """One implicit backward-Euler step, periodic BC, Picard-linearized."""
    Nz = len(T_old)
    T_guess = T_old.copy()

    for it in range(picard_maxiter):
        C = heat_capacity(T_guess, Cv)                 # cell-centered heat capacity
        D = diffusion_coeff(T_guess, sigma_func)        # cell-centered diffusivity
        D_ip = 0.5 * (D + np.roll(D, -1))                # D_{i+1/2}
        D_im = np.roll(D_ip, 1)                          # D_{i-1/2}

        main  = C / dt + (D_ip + D_im) / dz**2
        upper = -D_ip / dz**2   # multiplies T_{i+1}
        lower = -D_im / dz**2   # multiplies T_{i-1}

        rows = np.arange(Nz)
        ii = np.concatenate([rows, rows, rows])
        jj = np.concatenate([rows, (rows + 1) % Nz, (rows - 1) % Nz])
        vv = np.concatenate([main, upper, lower])
        A = sp.coo_matrix((vv, (ii, jj)), shape=(Nz, Nz)).tocsr()

        rhs = C / dt * T_old
        T_new = spla.spsolve(A, rhs)

        change = np.max(np.abs(T_new - T_guess)) / max(np.max(np.abs(T_guess)), 1e-300)
        T_guess = T_new
        if change < picard_tol:
            break

    return T_guess, it + 1


def run_diffusion(Nz=100, L=1.0, Cv=1.0, sigma_func=lambda T: np.ones_like(T),
                   dt=1e-3, n_steps=100, T_init=None, verbose=True):
    z = (np.arange(Nz) + 0.5) * (L / Nz)
    dz = L / Nz
    T = np.full(Nz, 1.0) if T_init is None else T_init(z).copy()

    T_hist = [T.copy()]
    t_hist = [0.0]
    t = 0.0

    for step in range(n_steps):
        T, n_iter = solve_step(T, dz, dt, Cv, sigma_func)
        t += dt
        T_hist.append(T.copy())
        t_hist.append(t)
        if verbose and (step % max(1, n_steps // 10) == 0 or step == n_steps - 1):
            print(f"step {step+1:5d}/{n_steps}  t={t:.4e}  picard_iters={n_iter:3d}  "
                  f"T range [{T.min():.5f},{T.max():.5f}]")

    return {"z": z, "t": np.array(t_hist), "T": np.array(T_hist)}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Same setup as main.py: domain [0,1], sigma(T)=1, Cv=1, T_init sinusoidal.
    L = 1.0
    Cv = 1.0

    def sigma(T):
        return np.ones_like(T) * 1.0

    def T_init(z):
        return 1.0 + 0.2 * np.sin(2.0 * np.pi * z / L)

    result = run_diffusion(Nz=100, L=L, Cv=Cv, sigma_func=sigma,
                            dt=1e-4, n_steps=500, T_init=T_init)  # t_final = 0.05

    z, t, T = result["z"], result["t"], result["T"]

    fig, ax = plt.subplots(figsize=(7, 5))
    snap_idx = np.linspace(0, len(t) - 1, 6).astype(int)
    for i in snap_idx:
        ax.plot(z, T[i], label=f"t={t[i]:.3f}")
    ax.set_xlabel("z")
    ax.set_ylabel("T(z,t)")
    ax.set_title(f"Diffusion limit (eps->0): Cv={Cv}, sigma=1")
    ax.legend()
    fig.tight_layout()
    fig.savefig("/home/claude/diffusion_limit_demo.png", dpi=150)

    # Save the T(z,t) history for direct numerical comparison against the
    # Kinetic.py transport-code output.
    np.savez("/home/claude/diffusion_limit_Tzt.npz", z=z, t=t, T=T)
    print("saved plot and T(z,t) history (diffusion_limit_Tzt.npz)")
