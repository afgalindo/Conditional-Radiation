"""
Self-contained Marshak-wave test at FIXED epsilon: compares the conditional solution with
the nonlinear diffusion limit at several increasing times, and measures the wave-front positions.

Diffusion limit solved here (Dirichlet BCs T(z_min) = T_incoming, T(z_max) = T_cold):

    d(T^4)/dt + Cv dT/dt - d/dz[ 1/(3 sigma(T)) d(T^4)/dz ] = 0

Both solvers are marched forward INCREMENTALLY through TIMES (no restart from t = 0):
  - Kinetic.solve() is called again after bumping Final_Time;
  - DirichletNonlinearDiffusion.solve() continues from the previous T.

USAGE
    python epsilon_fixed_time_test.py                       # parameters from the CONFIGURATION block
    python epsilon_fixed_time_test.py --eps 1e-3 --times 10 20 50 --Nz 40 --N_mu 10 \
           --Cv 100 --T_in 1.0 --T_cold 1.6667e-4 --z_max 1.0 --front_level 0.5 --dt_diff 0.01
Any option left out keeps the value from the CONFIGURATION block.  sigma(z, T) and the initial
data are functions in the CONFIGURATION block -- edit them there.

    python epsilon_fixed_time_test.py --eps 1e-3 --plot_only     # no runs: reload saved data, redraw plots

SAVED DATA (fixed_eps_<eps>_data.npz unless --data is given, numpy .npz)
    t, z                                   output times and grid (cell centres)
    T_conditional, Er_conditional, Edd_conditional, T_diffusion   shape (n_times, Nz)
    elapsed_conditional, elapsed_diffusion   wall time of each segment
    epsilon, Nz, N_mu, Cv, T_incoming, T_cold, z_min, z_max, dt_diff   run parameters

OUTPUT
    epsilon_fixed_time_comparison.pdf   T(z) at every time (solid black = diffusion, dashed blue =
                                        conditional), each pair tagged with its time t
    front_positions.pdf                 front position z_f(t) vs t, log-log, with a t^(1/2) guide

Front position: where T(z) drops through FRONT_LEVEL * T_incoming (linear interpolation between the
two cells on either side of the crossing), for the conditional and diffusion solutions at every time.  The script
prints z_f, z_f / sqrt(t) (constant for self-similar t^(1/2) propagation) and the least-squares
exponent p in z_f ~ C t^p.

Needs only the solver modules: Quadrature.py, Mesh.py, Kinetic.py (and what they import).
Cost: conditional-solver dt = dz^2, so cost scales linearly with the largest time in TIMES.
"""
import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# CONFIGURATION (defaults; numeric values can be overridden from the command line)
# ----------------------------------------------------------------------
EPSILON      = 0.001
TIMES        = [10, 20, 50, 100]     # increasing; e.g. [0.1, 0.2, 0.3] for a quick check
Nz           = 100
N_mu         = 10
Cv           = 100.0
T_incoming   = 1.0              # hot-wall temperature (left Dirichlet value)
T_cold       = 1.6667e-4        # initial temperature, also the right Dirichlet value
z_min, z_max = 0.0, 1.0
FRONT_LEVEL  = 0.5              # front = where T crosses FRONT_LEVEL * T_incoming
DT_DIFF      = 0.01             # time step of the (fully implicit) diffusion solver


def sigma(z, T):
    return 1.0 / T ** 3         # Marshak opacity

def initial_T(z):
    return np.ones_like(z) * T_cold

def initial_Er(z):
    return initial_T(z) ** 4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5


# ----------------------------------------------------------------------
# Dirichlet nonlinear diffusion solver (diffusion limit)
# ----------------------------------------------------------------------
class DirichletNonlinearDiffusion:
    """
    Solves d(T^4)/dt + Cv*dT/dt = d/dz[D(T) d(T^4)/dz] on [z_min, z_max]
    with Dirichlet BCs T(z_min,t)=T_L, T(z_max,t)=T_R, D(T)=1/(3*sigma(T)),
    fully implicit (backward Euler) in time, Newton's method for the
    nonlinear system at each step.

    T_L and T_R are ACTUAL temperatures imposed exactly at the domain
    boundary (half a cell width from the nearest cell center) -- see the
    module docstring for how this matches StaggeredFV.grad_int's boundary
    convention.
    """
    def __init__(self, Nz, z_min, z_max, Cv, sigma_func, T_L, T_R):
        self.Nz = Nz
        self.dz = (z_max - z_min) / Nz
        self.z_cell = z_min + (np.arange(Nz) + 0.5) * self.dz
        self.Cv = Cv
        self.sigma = sigma_func
        self.T_L = T_L
        self.T_R = T_R

    def _face_diffusivity(self, T):
        """D_face = 1/(3*sigma_tilde) at all Nz+1 faces (face 0 = left
        boundary, face Nz = right boundary, faces 1..Nz-1 interior), where
        sigma_tilde is the HARMONIC MEAN of the two neighboring cells'
        sigma(T) -- matching the eps->0 asymptotic theorem's discrete
        equation exactly. Because D=1/(3*sigma), 1/(3*HM(sigma_a,sigma_b))
        is algebraically the ARITHMETIC mean of D_a=1/(3*sigma_a) and
        D_b=1/(3*sigma_b) (NOT the harmonic mean of D -- an earlier version
        of this code used HM(D) here, which is a different, incorrect
        quantity: it silently underestimates the flux by many orders of
        magnitude whenever the two sides' opacities are very different,
        e.g. a hot low-opacity wall next to a cold high-opacity cell)."""
        sigma_T = self.sigma(self.z_cell, T)
        D = 1.0 / (3.0 * sigma_T)
        D_L = 1.0 / (3.0 * self.sigma(self.z_cell[0], np.asarray(self.T_L)))
        D_R = 1.0 / (3.0 * self.sigma(self.z_cell[-1], np.asarray(self.T_R)))
        D_face = np.empty(self.Nz + 1)
        D_face[0]    = 0.5 * (D_L + D[0])
        D_face[1:-1] = 0.5 * (D[:-1] + D[1:])
        D_face[-1]   = 0.5 * (D[-1] + D_R)
        return D_face

    def _flux_div(self, T):
        """d/dz[D d(T^4)/dz] at the Nz cell centers, for the given cell
        temperatures T (length Nz), using the Dirichlet boundary values
        stored on self."""
        dz = self.dz
        D_face = self._face_diffusivity(T)          # length Nz+1
        T4 = T ** 4
        T4_L = self.T_L ** 4
        T4_R = self.T_R ** 4

        grad = np.empty(self.Nz + 1)
        grad[1:-1] = (T4[1:] - T4[:-1]) / dz          # interior faces: full dz spacing
        grad[0]    = 2.0 * (T4[0] - T4_L) / dz        # left boundary: half-cell spacing
        grad[-1]   = 2.0 * (T4_R - T4[-1]) / dz       # right boundary: half-cell spacing

        flux = D_face * grad                          # length Nz+1
        return (flux[1:] - flux[:-1]) / dz             # length Nz

    def _residual_and_jacobian(self, T_new, T_old, dt):
        Nz = self.Nz
        flux_div = self._flux_div(T_new)
        residual = (T_new ** 4 - T_old ** 4) / dt + self.Cv * (T_new - T_old) / dt - flux_div

        # Dense numerical Jacobian (Nz is small in this study; robust over
        # exploiting the tridiagonal structure by hand)
        J = np.zeros((Nz, Nz))
        eps_fd = 1e-6
        for j in range(Nz):
            T_pert = T_new.copy()
            T_pert[j] += eps_fd * max(abs(T_new[j]), 1.0)
            h = T_pert[j] - T_new[j]
            flux_div_p = self._flux_div(T_pert)
            residual_p = (T_pert ** 4 - T_old ** 4) / dt + self.Cv * (T_pert - T_old) / dt - flux_div_p
            J[:, j] = (residual_p - residual) / h

        return residual, J

    def step(self, T_old, dt, tol=1e-8, max_iter=50):
        # tol=1e-8, not 1e-10: the Jacobian is built by forward finite
        # differences (eps_fd=1e-6 below), whose own noise floor sits
        # around 1e-10 -- a tighter tol never triggers once the residual
        # reaches that floor, silently burning all max_iter iterations on
        # every subsequent step (25x the cost) without buying any more
        # accuracy.
        T_new = T_old.copy()
        for _ in range(max_iter):
            residual, J = self._residual_and_jacobian(T_new, T_old, dt)
            if np.max(np.abs(residual)) < tol:
                break
            delta = np.linalg.solve(J, -residual)
            T_new = T_new + delta
        return T_new

    def solve(self, T0, Final_Time, dt):
        T = T0.copy()
        t = 0.0
        while t < Final_Time:
            step_dt = min(dt, Final_Time - t)
            T = self.step(T, step_dt)
            t += step_dt
        return T



# ----------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------
def run(times):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)

    # Conditional solver: build once, reuse across times by bumping Final_Time.
    kinetic = Kinetic(quadrature, mesh, EPSILON, Cv, T_incoming, sigma,
                      initial_rho, initial_Er, initial_F, initial_T, times[0])

    # Diffusion: build once, keep marching the same T forward.
    T_L = T_incoming
    T_R = float(initial_T(np.array([mesh.right_boundary]))[0])
    diff = DirichletNonlinearDiffusion(Nz, z_min, z_max, Cv, sigma, T_L, T_R)
    T_diff = initial_T(diff.z_cell)
    dt_diff = DT_DIFF
    t_diff_current = 0.0

    results = []
    for t_target in times:
        kinetic.Final_Time = t_target
        t0 = time.time()
        kinetic.solve()
        elapsed_t = time.time() - t0

        t0 = time.time()
        T_diff = diff.solve(T_diff, t_target - t_diff_current, dt_diff)
        t_diff_current = t_target
        elapsed_d = time.time() - t0

        results.append(dict(t=t_target,
                            z_t=mesh.z_cell.copy(), T_t=kinetic.T.copy(), Er_t=kinetic.Er.copy(),
                            Edd_t=quadrature.Eddington_Factor(kinetic.rho),
                            z_d=diff.z_cell.copy(), T_d=T_diff.copy(),
                            elapsed_t=elapsed_t, elapsed_d=elapsed_d))
        err = np.sqrt(np.sum((kinetic.T - T_diff) ** 2) * mesh.dz)
        print(f"t={t_target:g}: conditional {elapsed_t:.2f}s, diffusion {elapsed_d:.2f}s  "
              f"-- ||T - T_diff||_2 = {err:.4e}")

    return results


def _dense_display_points(ax, curves, step_px=1.5):
    """All plotted curves as densely sampled points in display (pixel) coordinates, so that even
    the near-vertical wave fronts are covered without gaps."""
    pts = []
    for z, T in curves:
        P = ax.transData.transform(np.column_stack([z, T]))
        for a, b in zip(P[:-1], P[1:]):
            n = max(int(np.ceil(np.hypot(*(b - a)) / step_px)), 1)
            s_ = np.linspace(0.0, 1.0, n + 1)[:, None]
            pts.append(a + s_ * (b - a))
    return np.vstack(pts)


def _place_tags(ax, fig, results, curves):
    """Put the final time t of each curve pair next to its wave front, at the free spot closest to
    the middle of the front: the tag box (plus a margin) must not touch any curve, any other tag,
    or the axes frame.  If no free spot exists near the front, the tag goes above the axes at the
    front's z position."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = _dense_display_points(ax, curves)
    axbox = ax.get_window_extent(renderer)
    T_max = max(np.max(T) for _, T in curves)
    placed = []
    for r in results:
        z, T = r["z_d"], r["T_d"]
        label = fr"$t={r['t']:g}$"
        # front position at mid height of the diffusion profile
        mid = 0.5 * T_max
        k = np.nonzero(T >= mid)[0]
        k = k[-1] if len(k) else 0
        x_f = z[k] if k + 1 >= len(z) else float(np.interp(mid, [T[k + 1], T[k]], [z[k + 1], z[k]]))
        # candidate anchors: to the right of the front, at several heights, closest first
        cands = [(dx, y) for y in T_max * np.linspace(0.05, 0.95, 19) for dx in (9, 14, 20, 28, 38, 50, 64)]
        cands.sort(key=lambda c: (c[0] / 10.0) ** 2 + ((c[1] - mid) / (0.1 * T_max)) ** 2)
        done = False
        for dx, y in cands:
            t = ax.annotate(label, (x_f, y), xytext=(dx, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=10)
            bb = t.get_window_extent(renderer).expanded(1.3, 1.6)           # margin around the tag
            inside_axes = (bb.x0 > axbox.x0 and bb.x1 < axbox.x1 and bb.y0 > axbox.y0 and bb.y1 < axbox.y1)
            hits_curve = ((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) &
                          (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).any()
            hits_tag = any(bb.overlaps(o) for o in placed)
            if inside_axes and not hits_curve and not hits_tag:
                placed.append(bb); done = True; break
            t.remove()
        if not done:                                  # fallback: above the axes, at the front position
            t = ax.annotate(label, (x_f, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", fontsize=10,
                            annotation_clip=False)
            placed.append(t.get_window_extent(renderer))


def plot(results, filename='epsilon_fixed_time_comparison.pdf'):
    """All times overlaid on one axes: solid black = diffusion limit, dashed blue = conditional.
    Each pair of curves is tagged with its time next to its wave front (no legend entry per time)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    curves = []
    for r in results:
        ax.plot(r["z_d"], r["T_d"], '-', color='black', linewidth=2.2)
        ax.plot(r["z_t"], r["T_t"], '--', color='blue', linewidth=1.8)
        curves += [(r["z_d"], r["T_d"]), (r["z_t"], r["T_t"])]

    legend_handles = [
        Line2D([0], [0], color='black', linestyle='-', linewidth=2.2, label='Limit (diffusion)'),
        Line2D([0], [0], color='blue', linestyle='--', linewidth=1.8, label='Conditional'),
    ]
    ax.legend(handles=legend_handles, loc='upper right', fontsize=10)
    ax.set_xlabel('z')
    ax.set_ylabel('T')
    #ax.set_title(fr'Radiation wave over time at fixed $\varepsilon={EPSILON:g}$')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _place_tags(ax, fig, results, curves)
    plt.savefig(filename)
    plt.close(fig)
    print(f"Plot saved to: {filename}")


def front_position(z, T, level):
    """Position where T(z) drops through `level`: last point with T >= level (the hot wall z_min,
    T = T_incoming, counts as the first point), then linear interpolation to the next cell."""
    z = np.r_[z_min, z]; T = np.r_[T_incoming, T]          # include the hot wall (Dirichlet value)
    k = np.nonzero(T >= level)[0]
    if len(k) == 0:
        return np.nan
    k = k[-1]
    if k + 1 == len(z):
        return z[-1]
    return float(np.interp(level, [T[k + 1], T[k]], [z[k + 1], z[k]]))


def plot_fronts(results, filename='front_positions.pdf'):
    """Front position vs time (log-log) for the conditional and diffusion solutions, with a t^(1/2) guide."""
    level = FRONT_LEVEL * T_incoming
    t = np.array([r["t"] for r in results], dtype=float)
    zf_t = np.array([front_position(r["z_t"], r["T_t"], level) for r in results])
    zf_d = np.array([front_position(r["z_d"], r["T_d"], level) for r in results])

    print(f"\nFront positions (T = {FRONT_LEVEL:g} * T_incoming = {level:g}):")
    print(f"{'t':>8} {'z_f conditional':>16} {'z_f diffusion':>14} {'z_f/sqrt(t) cond.':>18} {'z_f/sqrt(t) diff.':>18}")
    for ti, a, b in zip(t, zf_t, zf_d):
        print(f"{ti:>8g} {a:>16.4f} {b:>14.4f} {a/np.sqrt(ti):>18.5f} {b/np.sqrt(ti):>18.5f}")
    ok = np.isfinite(zf_t) & np.isfinite(zf_d) & (zf_t > 0) & (zf_d > 0)
    if ok.sum() >= 2:
        p_t = np.polyfit(np.log(t[ok]), np.log(zf_t[ok]), 1)[0]
        p_d = np.polyfit(np.log(t[ok]), np.log(zf_d[ok]), 1)[0]
        print(f"Least-squares exponent in z_f ~ C t^p:  conditional p = {p_t:.3f},  diffusion p = {p_d:.3f}  (self-similar: 0.5)")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(t, zf_d, 'o-', color='black', linewidth=2.2, label='Limit (diffusion)')
    ax.loglog(t, zf_t, 's--', color='blue', linewidth=1.8, markerfacecolor='none', label='Conditional')
    k = len(t) // 2                                       # t^(1/2) guide through the middle diffusion point
    tt = np.array([t.min(), t.max()])
    ax.loglog(tt, zf_d[k] * (tt / t[k]) ** 0.5, '--', color='gray', lw=1.2, label=r'slope 1/2, $t^{1/2}$')
    ax.set_xlabel('t')
    ax.set_ylabel(r'front position $z_f$')
    #ax.set_title(fr'Wave-front position at fixed $\varepsilon={EPSILON:g}$')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close(fig)
    print(f"Plot saved to: {filename}")


def save_data(results, path):
    np.savez(path,
             t=np.array([r["t"] for r in results], dtype=float),
             z=results[0]["z_t"],
             T_conditional=np.array([r["T_t"] for r in results]),     # shape (n_times, Nz)
             Er_conditional=np.array([r["Er_t"] for r in results]),
             Edd_conditional=np.array([r["Edd_t"] for r in results]),
             T_diffusion=np.array([r["T_d"] for r in results]),
             elapsed_conditional=np.array([r["elapsed_t"] for r in results]),
             elapsed_diffusion=np.array([r["elapsed_d"] for r in results]),
             epsilon=EPSILON, Nz=Nz, N_mu=N_mu, Cv=Cv, T_incoming=T_incoming, T_cold=T_cold,
             z_min=z_min, z_max=z_max, dt_diff=DT_DIFF)
    print(f"Data saved to: {path}")


def load_data(path):
    """Load saved runs; also restores the parameters the plots need (epsilon, T_incoming, z_min)."""
    global EPSILON, T_incoming, z_min
    d = np.load(path)
    EPSILON, T_incoming, z_min = float(d["epsilon"]), float(d["T_incoming"]), float(d["z_min"])
    z = d["z"]
    results = [dict(t=float(d["t"][i]), z_t=z, T_t=d["T_conditional"][i], Er_t=d["Er_conditional"][i],
                    Edd_t=d["Edd_conditional"][i], z_d=z, T_d=d["T_diffusion"][i],
                    elapsed_t=float(d["elapsed_conditional"][i]), elapsed_d=float(d["elapsed_diffusion"][i]))
               for i in range(len(d["t"]))]
    print(f"Data loaded from: {path}  (epsilon={EPSILON:g}, times={[r['t'] for r in results]}, "
          f"Nz={int(d['Nz'])}, N_mu={int(d['N_mu'])}, Cv={float(d['Cv']):g})")
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--eps", type=float, default=EPSILON, help="epsilon")
    p.add_argument("--times", type=float, nargs="+", default=TIMES, help="output times (increasing)")
    p.add_argument("--Nz", type=int, default=Nz)
    p.add_argument("--N_mu", type=int, default=N_mu)
    p.add_argument("--Cv", type=float, default=Cv)
    p.add_argument("--T_in", type=float, default=T_incoming, help="hot-wall temperature")
    p.add_argument("--T_cold", type=float, default=T_cold, help="initial / right-wall temperature")
    p.add_argument("--z_min", type=float, default=z_min)
    p.add_argument("--z_max", type=float, default=z_max)
    p.add_argument("--front_level", type=float, default=FRONT_LEVEL, help="front at T = level * T_in")
    p.add_argument("--dt_diff", type=float, default=DT_DIFF, help="diffusion solver time step")
    p.add_argument("--plot_only", action="store_true",
                   help="do not run anything: load the saved data and redraw the plots "
                        "(--front_level may still be changed)")
    p.add_argument("--data", default=None,
                   help="data file to save to / load from (default: fixed_eps_<eps>_data.npz)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    EPSILON, TIMES, Nz, N_mu, Cv = a.eps, sorted(a.times), a.Nz, a.N_mu, a.Cv
    T_incoming, T_cold, z_min, z_max = a.T_in, a.T_cold, a.z_min, a.z_max
    FRONT_LEVEL, DT_DIFF = a.front_level, a.dt_diff
    data_file = a.data or f"fixed_eps_{EPSILON:g}_data.npz"
    if a.plot_only:
        results = load_data(data_file)
    else:
        print(f"epsilon={EPSILON:g}, times={TIMES}, Nz={Nz}, N_mu={N_mu}, Cv={Cv:g}, "
              f"T_in={T_incoming:g}, T_cold={T_cold:g}, z=[{z_min:g},{z_max:g}], "
              f"front level={FRONT_LEVEL:g}*T_in, dt_diff={DT_DIFF:g}")
        results = run(TIMES)
        save_data(results, data_file)
    plot(results)
    plot_fronts(results)