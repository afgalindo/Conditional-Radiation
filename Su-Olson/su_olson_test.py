"""
Su-Olson test: reproduces Figures 1 and 2 of Su & Olson (1997) with the present code.

  Fig. 1: radiation energy density W(x, tau), linear axes, tau = 1, 3.16, 10, 100
  Fig. 2: material energy density V(x, tau), log-log axes, tau = 0.1, 1, 10, 100

Case: eps = 1, c_a = 1 (purely absorbing), source Q = 1/(2 x0) on |x| < x0 = 0.5 for tau <= tau0 = 10,
nearly cold initial state: uniform equilibrium E_r = V = DELTA (tiny), F = 0, rho = 1/2.
The problem is linear, so the computed solution is exactly the Su-Olson solution + DELTA, provided the
incoming radiation at the right boundary is the same background (T_0 = DELTA^(1/4)).  Lines: present code.  Symbols: Su & Olson transport
solution (Tables 1-2).

usage:  python su_olson_test.py        -> su_olson_fig1.pdf/.png, su_olson_fig2.pdf/.png (axes as in the paper)

Needs TimeIntegration_Implicit.py, Quadrature.py, Mesh.py, StaggeredFV.py.  Runtime ~10 min (two runs:
[0, 12] with dz = 0.01, dt = 0.001 up to tau = 10, and [0, 102] with dz = 0.05, dt = 0.01 for tau = 100).
The profiles are cached in su_olson_test_profiles.npz; delete it to recompute.
"""
import os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from TimeIntegration_Implicit import TimeIntegration_Implicit
from Quadrature import Quadrature
from Mesh import Mesh
from StaggeredFV import StaggeredFV

X0, TAU0, N_MU = 0.5, 10.0, 10
DELTA = 1e-10        # initial E_r = V (the conditional formulation needs E_r > 0)

# ---------------------------------------------------------------- Su & Olson (1997), transport solution
X = np.array([0.01, 0.1, 0.17783, 0.31623, 0.45, 0.5, 0.56234, 0.75, 1.0,
              1.33352, 1.77828, 3.16228, 5.62341, 10.0, 17.78279])
_ = np.nan
W_TABLE = {   # Table 1, lower section (transport)
    1.0:     [0.64308, 0.63585, 0.61958, 0.56187, 0.44711, 0.35801, 0.25374, 0.11430, 0.03648, 0.00291, _, _, _, _, _],
    3.16228: [1.20052, 1.18869, 1.16190, 1.07175, 0.90951, 0.79902, 0.66678, 0.44675, 0.27540, 0.14531, 0.05968, 0.00123, _, _, _],
    10.0:    [2.23575, 2.21944, 2.18344, 2.06448, 1.86072, 1.73178, 1.57496, 1.27398, 0.98782, 0.70822, 0.45016, 0.09673, 0.00375, _, _],
    100.0:   [0.35720, 0.35714, 0.35702, 0.35664, 0.35599, 0.35574, 0.35538, 0.35393, 0.35141, 0.34697, 0.33924, 0.30346, 0.21382, 0.07200, 0.00272],
}
V_TABLE = {   # Table 2, lower section (transport)
    0.1:     [0.00468, 0.00468, 0.00468, 0.00468, 0.00455, 0.00234, 0.00005, _, _, _, _, _, _, _, _],
    1.0:     [0.27126, 0.26839, 0.26261, 0.23978, 0.18826, 0.14187, 0.08838, 0.03014, 0.00625, 0.00017, _, _, _, _, _],
    10.0:    [2.11186, 2.09585, 2.06052, 1.94365, 1.74291, 1.61536, 1.46027, 1.16591, 0.88992, 0.62521, 0.38688, 0.07642, 0.00253, _, _],
    100.0:   [0.35914, 0.35908, 0.35895, 0.35854, 0.35793, 0.35766, 0.35728, 0.35581, 0.35326, 0.34875, 0.34086, 0.30517, 0.21377, 0.07122, 0.00261],
}

# ---------------------------------------------------------------- solver
def run(L, dz, dt_max, out_times):
    """Run the Su-Olson problem on [0, L]; return {tau: (z, E_r, V)} at the requested times."""
    assert L > X0 + max(out_times), "the right boundary must stay outside the light cone"
    mesh = Mesh(0.0, L, int(round(L / dz)))
    print(int(round(L / dz)), "cells, dz =", dz, "dt_max =", dt_max)
    assert abs(round(X0 / dz) * dz - X0) < 1e-12, "a cell face must sit at x0 = 0.5"
    q = Quadrature(N_MU); fv = StaggeredFV(q, mesh)
    source = lambda z, t: np.where((z < X0) & (t <= TAU0 + 1e-12), 1.0 / (2 * X0), 0.0)
    sigma = lambda z, V: np.ones_like(z)
    ti = TimeIntegration_Implicit(q, mesh, fv, 1.0, 1.0, 0.0, DELTA**0.25, sigma, source=source)   # T_0^4 = DELTA
    ti.nonlinear_solver_tol, ti.abs_tol = 1e-10, 1e-9
    rho = 0.5 * np.ones((N_MU, mesh.Nz)); Er = DELTA*np.ones(mesh.Nz); F = np.zeros(mesh.N_faces); V = DELTA*np.ones(mesh.Nz)
    bc = ti.Compute_Su_Olson_BC(rho, Er)
    out, t, t0 = {}, 0.0, time.time()
    for stop in sorted(out_times):
        while t < stop - 1e-12:
            dt = min(dt_max, stop - t)
            ti.set_time(t + dt)
            rho, Er, F, V, bc = ti.Full_Iterative_Bacward_Euler(rho, Er, F, V, bc, dt)
            t += dt
        out[stop] = (mesh.z_cell.copy(), Er.copy(), V.copy())
        print(f"  tau = {stop:<8g} done ({time.time() - t0:.0f} s)", flush=True)
    return out

CACHE = "su_olson_test_profiles.npz"
if os.path.exists(CACHE):
    c = np.load(CACHE); assert float(c["delta"]) == DELTA, "cache made with another DELTA: delete it"
    P = {float(t): (c[f"z_{t:g}"], c[f"W_{t:g}"], c[f"V_{t:g}"]) for t in c["times"]}
else:
    print("run 1: [0, 12], dz = 0.01, dt = 0.001")
    P = run(12.0, 0.01, 0.001, [0.1, 1.0, 3.16228, 10.0])
    print("run 2: [0, 102], dz = 0.05, dt = 0.01")
    P.update(run(102.0, 0.05, 0.01, [100.0]))
    np.savez(CACHE, delta=DELTA, times=np.array(sorted(P)), **{f"{k}_{t:g}": v for t in P for k, v in zip("zWV", P[t])})

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
MARK = {0.1: "o", 1.0: "s", 3.16228: "o", 10.0: "X", 100.0: "D"}
LABEL = {0.1: r"$t_{final}$ = 0.1", 1.0: r"$t_{final}$ = 1.0", 3.16228: r"$t_{final}$ = 3.16", 10.0: r"$t_{final}$ = 10", 100.0: r"$t_{final}$ = 100"}

def figure(key, table, logscale, xlim, ylim, label_pos, fname):
    fig, a = plt.subplots(figsize=(7, 5.5))
    for t, vals in table.items():
        z, W, V = P[t]; Y = W if key == "W" else V
        a.plot(z, Y, color="blue", lw=1.8)
        vals = np.array(vals); m = ~np.isnan(vals)
        a.plot(X[m], vals[m], MARK[t], color="black", ms=7, ls="")
        a.text(*label_pos[t], LABEL[t], fontsize=12)
    if logscale:
        a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(*xlim); a.set_ylim(*ylim)
    a.set_xlabel(r"$z$")
    a.set_ylabel("Radiation Energy Density $E_r$" if key == "W" else "Material Energy Density $V$")
    a.plot([], [], color="blue", lw=1.8, label="conditional solver")
    a.plot([], [], "X", color="black", ls="", label="symbols – analytic solution")
    a.legend(frameon=False, loc="upper right")
    plt.tight_layout(); plt.savefig(fname + ".pdf"); plt.savefig(fname + ".png", dpi=200); plt.close(fig)
    print(f"wrote {fname}.pdf / .png")

figure("W", W_TABLE, False, (0, 4.5), (0, 2.35),
       {10.0: (0.75, 1.5), 3.16228: (1.3, 0.21), 1.0: (0.02, 0.05), 100.0: (3.0, 0.42)},
       "su_olson_fig1")
figure("V", V_TABLE, True, (0.1, 30), (1e-3, 3.2),
       {10.0: (1.45, 0.8), 1.0: (0.7, 0.07), 0.1: (0.16, 0.0065), 100.0: (8.0, 0.2)},
       "su_olson_fig2")