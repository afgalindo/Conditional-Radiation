"""
Free-streaming test with a SMOOTHED initial layer (sigma = 0, eps = 1).

    I(z,mu,0) = T0^4/2 + (T_L^4 - T0^4)/2 * exp(-(z/w)^2),   F(z,0)=0, rho(z,0)=1/2
    inflow at z=0: T_L^4/2 (mu>0), outflow at z=1, background T0^4/2 on the right.

Exact solution by characteristics: I(z,mu,t) = I0(z - mu t) if that ray starts inside
the domain (z - mu t >= 0), else T_L^4/2. Moments are integrated in mu numerically,
splitting at mu = z/t where I is discontinuous. w -> 0 recovers the sharp solution.

Needs the patched StaggeredFV.py / TimeIntegration_Implicit.py in the same folder.
USAGE:  python smooth_free_streaming_test.py [w] [Nz] [N_mu]     (defaults 0.1 40 10)
"""
import sys, io, contextlib
import numpy as np
from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

w    = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
Nz   = int(sys.argv[2])   if len(sys.argv) > 2 else 40
N_mu = int(sys.argv[3])   if len(sys.argv) > 3 else 10
T0, TL, t_final = 1.6667e-4, 1.0, 1.0

I0 = lambda x: 0.5*T0**4 + 0.5*(TL**4 - T0**4)*np.exp(-(x/w)**2)

# ---- problem data passed to Kinetic --------------------------------------
sigma      = lambda T: np.zeros_like(T)
initial_Er = lambda z: 2.0*I0(z)
initial_F  = lambda z: np.zeros_like(z)
initial_T  = lambda z: T0*np.ones_like(z)
initial_rho= lambda z, mu: 0.5

# ---- exact moments -------------------------------------------------------
def exact_moments(z, t, ng=400):
    """Returns E_r, F, Eddington factor at the points z."""
    x, wt = np.polynomial.legendre.leggauss(ng)
    Er = np.zeros_like(z); F = np.zeros_like(z); P = np.zeros_like(z)
    for i, zi in enumerate(z):
        xi = min(zi/t, 1.0)
        for a, b, kind in [(-1, 0, 'init'), (0, xi, 'init'), (xi, 1, 'bdry')]:
            if b <= a: continue
            mu = 0.5*(b-a)*x + 0.5*(b+a); ww = 0.5*(b-a)*wt
            Iv = I0(zi - mu*t) if kind == 'init' else np.full_like(mu, 0.5*TL**4)
            Er[i] += ww @ Iv; F[i] += ww @ (mu*Iv); P[i] += ww @ (mu**2*Iv)
    return Er, F, P/Er

if __name__ == "__main__":
    quad = Quadrature(N_mu); mesh = Mesh(0.0, 1.0, Nz)
    kin = Kinetic(quad, mesh, 1.0, 1.0, TL, sigma, initial_rho, initial_Er,
                  initial_F, initial_T, t_final)
    with contextlib.redirect_stdout(io.StringIO()):
        kin.solve()
    Edd = quad.Eddington_Factor(kin.rho)

    Er_ex, _, Edd_ex = exact_moments(mesh.z_cell, t_final)
    _, F_ex, _       = exact_moments(mesh.z_face, t_final)
    rel = lambda a, b: np.linalg.norm(a-b)/np.linalg.norm(b)
    print(f"w={w} Nz={Nz} N_mu={N_mu}:  rel L2 err  Er {rel(kin.Er, Er_ex):.4f}  "
          f"F {rel(kin.F, F_ex):.4f}   max|Edd-Edd_ex| {np.abs(Edd-Edd_ex).max():.3f}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    zz = np.linspace(5e-4, 1-5e-4, 500)
    Er_f, F_f, Edd_f = exact_moments(zz, t_final)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ax[0].plot(zz, Er_f, 'k--', lw=2, label='exact');  ax[0].plot(mesh.z_cell, kin.Er, 'C0-o', ms=3, label='numerical'); ax[0].set_title('$E_r$')
    ax[1].plot(zz, F_f, 'k--', lw=2, label='exact');   ax[1].plot(mesh.z_face, kin.F, 'C1-o', ms=3, label='numerical'); ax[1].set_title('$F$')
    ax[2].plot(zz, Edd_f, 'k--', lw=2, label='exact'); ax[2].plot(mesh.z_cell, Edd, 'C2-o', ms=3, label='numerical'); ax[2].set_title('Eddington factor')
    for a in ax: a.set_xlabel('z'); a.grid(alpha=.3); a.legend()
    fig.suptitle(f'Smoothed free streaming, w={w}, Nz={Nz}, $N_\\mu$={N_mu}, t={t_final}')
    plt.tight_layout(); plt.savefig(f'smooth_free_streaming_w{w}.png', dpi=130)
