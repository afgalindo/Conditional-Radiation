import numpy as np
from math import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Quadrature import Quadrature
from Mesh import Mesh
from StaggeredFV import StaggeredFV
from TimeIntegration_Implicit_signfix import TimeIntegration_Implicit  # the SIGN-FIXED solver
from diffusion_limit_temperature_solver import run_diffusion

def sigma(T):
    return np.ones_like(T)*1.0
def T_init(z):
    return 1.0+0.2*np.sin(2.0*pi*z)
def Er_init(z):
    return T_init(z)**4

Cv = 1.0
Final_Time = 0.05
Nz = 100
N_mu = 60
mesh = Mesh(0.0, 1.0, Nz)
quadrature = Quadrature(N_mu)
staggered_fv = StaggeredFV(quadrature, mesh)

# --- diffusion-limit (eps -> 0) reference solution ---
diff_res = run_diffusion(Nz=Nz, L=1.0, Cv=Cv, sigma_func=sigma,
                          dt=1e-4, n_steps=500, T_init=T_init, verbose=False)

fig, ax = plt.subplots(figsize=(8,6))
ax.plot(diff_res["z"], diff_res["T"][-1], 'k-', lw=3, label="diffusion limit (eps->0)")

# --- run the (sign-fixed) transport code at decreasing eps ---
for eps in [1.0, 0.1, 0.01]:
    ti = TimeIntegration_Implicit(quadrature, mesh, staggered_fv, eps, Cv, 1.0, sigma)
    mu = quadrature.mu
    rho = np.full((N_mu, Nz), 0.5)
    Er = staggered_fv.Interpolate_In_Cell(Er_init)
    F  = np.zeros(mesh.N_faces)
    T  = staggered_fv.Interpolate_In_Cell(T_init)

    t = 0.0
    while t < Final_Time:
        dt = ti.compute_dt(T, t, Final_Time)
        rho, Er, F, T = ti.Full_Iterative_Bacward_Euler(rho, Er, F, T, dt)
        t += dt
    ax.plot(mesh.z_cell, T, '--', label=f"TRT code, eps={eps}")
    print(f"eps={eps}: done, T range [{T.min():.5f},{T.max():.5f}]")

ax.set_xlabel("z"); ax.set_ylabel(f"T(z, t={Final_Time})")
ax.set_title("Kinetic.py transport solver vs. eps->0 diffusion limit")
ax.legend()
fig.tight_layout()
fig.savefig("/home/claude/eps_limit_comparison.png", dpi=150)
print("saved comparison plot")
