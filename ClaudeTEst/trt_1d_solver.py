"""
1D Gray Thermal Radiative Transfer (TRT) solver
================================================

Solves the Larsen-scaled slab-geometry system

    eps^2 dI/dt + eps*mu dI/dz = sigma*( T^4/2 - I )                 (transport)
    eps^2 Cv dT/dt            = sigma*( phi - T^4 ),  phi = int I dmu (material energy)

on a periodic domain z in [0, L).

Discretization
--------------
- Angle:  discrete ordinates (S_N), Gauss-Legendre quadrature {mu_m, w_m} on [-1,1].
- Space:  first-order upwind finite differences, periodic wrap-around.
- Time:   fully implicit backward Euler (unconditionally stable, required since
          the problem becomes arbitrarily stiff as sigma/eps grows -- this is what
          lets the scheme survive the diffusion limit without resolving the mean
          free path eps/sigma with the mesh).
- Nonlinearity (T^4 coupling): outer Picard iteration between the (linear-in-I)
  transport solve and a pointwise Newton solve for T, iterated to convergence
  each time step.

Conservation check
-------------------
Summing the angular moment of the transport equation with the material equation
and integrating over the periodic domain gives

    eps^2 d/dt  Integral( phi + Cv*T ) dz = 0

i.e. total energy is exactly conserved. The solver reports the relative drift in
this quantity as a correctness diagnostic.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------------
# Angular quadrature
# ----------------------------------------------------------------------
def gauss_legendre_mu(n_mu):
    """Gauss-Legendre nodes/weights on [-1,1], normalized so sum(w) = 2."""
    mu, w = np.polynomial.legendre.leggauss(n_mu)
    return mu, w


# ----------------------------------------------------------------------
# Build & solve the linear (in I) transport equation for one direction mu,
# given the current guess for T^4 (source) and the previous time level I_old.
# Backward Euler, upwind in space, periodic BC.
# ----------------------------------------------------------------------
def solve_direction(mu, dz, dt, eps, sigma, I_old, T4):
    """
    Solve for I_new (shape (Nz,)) satisfying, at every cell i:

        eps^2/dt * I_i + eps*mu * (dI/dz)_i + sigma_i * I_i
            = eps^2/dt * I_old_i + sigma_i * T4_i / 2

    with periodic upwind differencing:
        mu > 0:  (dI/dz)_i ~ (I_i - I_{i-1})/dz
        mu < 0:  (dI/dz)_i ~ (I_{i+1} - I_i)/dz
    """
    Nz = len(I_old)
    a_diag = eps**2 / dt + sigma
    adv = eps * mu / dz

    main = a_diag + abs(adv)
    off = -adv if mu > 0 else adv  # coefficient multiplying the upwind neighbor

    rows = np.arange(Nz)
    cols_self = rows
    if mu > 0:
        cols_nb = (rows - 1) % Nz
    elif mu < 0:
        cols_nb = (rows + 1) % Nz
    else:
        cols_nb = None  # mu = 0 direction (not used by Gauss-Legendre, but safe)

    data = [main]
    ii = [rows]
    jj = [cols_self]
    if cols_nb is not None:
        data.append(np.full(Nz, off))
        ii.append(rows)
        jj.append(cols_nb)

    A = sp.coo_matrix(
        (np.concatenate(data), (np.concatenate(ii), np.concatenate(jj))),
        shape=(Nz, Nz),
    ).tocsr()

    rhs = eps**2 / dt * I_old + sigma * T4 / 2.0
    return spla.spsolve(A, rhs)


# ----------------------------------------------------------------------
# Pointwise Newton solve for T given phi (vectorized over z)
# ----------------------------------------------------------------------
def solve_temperature(T_old, phi, eps, Cv, dt, sigma, n_newton=15, tol=1e-12):
    """
    Solve, at every cell independently:
        eps^2 Cv (T - T_old)/dt = sigma*(phi - T^4)
    """
    T = T_old.copy()
    coef = eps**2 * Cv / dt
    for _ in range(n_newton):
        f = coef * (T - T_old) - sigma * (phi - T**4)
        fp = coef + 4.0 * sigma * T**3
        dT = f / fp
        T = T - dT
        if np.max(np.abs(dT)) < tol:
            break
    return T


# ----------------------------------------------------------------------
# Main time-stepping driver
# ----------------------------------------------------------------------
def run_trt(
    Nz=200,
    L=1.0,
    Nmu=8,
    eps=1.0,
    Cv=1.0,
    sigma=1.0,
    dt=1e-3,
    n_steps=800,
    T_init=None,
    I_init=None,
    picard_tol=1e-10,
    picard_maxiter=50,
    verbose=True,
):
    """
    Returns dict with time history of z, t, T(z,t), phi(z,t), and an energy
    conservation diagnostic.

    sigma may be a scalar or an array of shape (Nz,) (spatially varying opacity).
    """
    z = (np.arange(Nz) + 0.5) * (L / Nz)
    dz = L / Nz
    mu, w = gauss_legendre_mu(Nmu)

    sigma_arr = np.full(Nz, sigma) if np.isscalar(sigma) else np.asarray(sigma)

    T = np.full(Nz, 1.0) if T_init is None else T_init(z).copy()
    if I_init is None:
        I = np.tile((T**4 / 2.0)[:, None], (1, Nmu))  # start in LTE
    else:
        I = I_init(z, mu)

    T_hist = [T.copy()]
    phi_hist = [np.sum(I * w, axis=1)]
    t_hist = [0.0]

    E0 = np.sum(phi_hist[0] + Cv * T) * dz  # total energy at t=0

    t = 0.0
    for step in range(n_steps):
        T_old, I_old = T.copy(), I.copy()
        T_guess = T.copy()

        for it in range(picard_maxiter):
            T4 = T_guess**4
            I_new = np.empty_like(I)
            for m in range(Nmu):
                I_new[:, m] = solve_direction(mu[m], dz, dt, eps, sigma_arr, I_old[:, m], T4)

            phi = np.sum(I_new * w, axis=1)
            T_new = solve_temperature(T_old, phi, eps, Cv, dt, sigma_arr)

            change = np.max(np.abs(T_new - T_guess)) / max(np.max(np.abs(T_guess)), 1e-300)
            T_guess = T_new
            if change < picard_tol:
                break

        I, T = I_new, T_guess
        t += dt

        T_hist.append(T.copy())
        phi_hist.append(phi.copy())
        t_hist.append(t)

        if verbose and (step % max(1, n_steps // 10) == 0 or step == n_steps - 1):
            E = np.sum(phi + Cv * T) * dz
            print(
                f"step {step+1:5d}/{n_steps}  t={t:.4e}  "
                f"picard_iters={it+1:3d}  "
                f"|energy drift|={abs(E - E0)/abs(E0):.3e}"
            )

    return {
        "z": z,
        "t": np.array(t_hist),
        "T": np.array(T_hist),      # shape (n_steps+1, Nz)
        "phi": np.array(phi_hist),  # shape (n_steps+1, Nz)
        "mu": mu,
        "w": w,
        "E0": E0,
    }


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = 1.0

    def T_init(z):
        return 1.0 + 2.0 * np.sin(2.0*np.pi*z)

    # A moderately diffusive regime: eps small-ish, sigma O(1) => mean free path
    # eps/sigma is small compared to the domain, so the pulse should relax
    # diffusively and be well predicted by the equilibrium diffusion limit
    # (4 T0^3 + Cv) dT0/dt = d/dz( (4 T0^3 / 3 sigma) dT0/dz ).
    result = run_trt(
        Nz=200,
        L=L,
        Nmu=8,
        eps=0.3,
        Cv=1.0,
        sigma=1.0,
        dt=2e-4,
        n_steps=300,
        T_init=T_init,
    )

    z = result["z"]
    t = result["t"]
    T = result["T"]

    fig, ax = plt.subplots(figsize=(7, 5))
    snap_idx = np.linspace(0, len(t) - 1, 6).astype(int)
    for i in snap_idx:
        ax.plot(z, T[i], label=f"t={t[i]:.3f}")
    ax.set_xlabel("z")
    ax.set_ylabel("T(z,t)")
    ax.set_title("1D TRT solver: temperature relaxation (periodic BC)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("trt_demo.png", dpi=150)
    print("Saved plot to /home/claude/trt_demo.png")
