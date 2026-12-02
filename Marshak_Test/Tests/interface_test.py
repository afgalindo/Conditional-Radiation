"""
Self-contained MULTI-MATERIAL Marshak-wave test at FIXED epsilon: evolution of the radiation wave
computed with the conditional solver, shown at several increasing times.

Opacity (two materials, interface at z = Z_INTERFACE):
    sigma(z, T) = SIGMA_THIN / T^3   for z_min <= z <= Z_INTERFACE
                = 1 / T^3            for z > Z_INTERFACE

The solver is marched forward INCREMENTALLY through TIMES (no restart from t = 0): Kinetic.solve()
is called again after bumping Final_Time.

USAGE
    python multimaterial_fixed_time_test.py                 # parameters from the CONFIGURATION block
    python multimaterial_fixed_time_test.py --eps 1e-3 --times 1 5 10 20 50 100 --Nz 100 --N_mu 10 \
           --Cv 100 --T_in 1.0 --T_cold 1.6667e-4 --z_max 1.0 --z_interface 0.1 --sigma_thin 1e-9
Any option left out keeps the value from the CONFIGURATION block.

    python multimaterial_fixed_time_test.py --eps 1e-3 --plot_only     # no runs: reload saved data, redraw

OUTPUT FOLDER
    Everything is written to Results/multimaterial_eps_<eps>/ (both folders are created if needed).
    Change with --root <folder> and/or --subdir <name>; --plot_only reads from the same folder.

SAVED DATA (multimaterial_eps_<eps>_data.npz unless --data is given, numpy .npz)
    t, z                                   output times and grid (cell centres)
    T_conditional, Er_conditional, Edd_conditional   shape (n_times, Nz)
    elapsed_conditional                    wall time of each segment
    epsilon, Nz, N_mu, Cv, T_incoming, T_cold, z_min, z_max, z_interface, sigma_thin

OUTPUT
    multimaterial_evolution.pdf   T(z) at every time (solid blue), each curve tagged with its time t;
                                  the material interface
                                  z = Z_INTERFACE is drawn as a thick dotted gray line

Needs only the solver modules: Quadrature.py, Mesh.py, Kinetic.py (and what they import).
"""
import argparse
import io
import os
import contextlib
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.spatial import cKDTree

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# CONFIGURATION (defaults; numeric values can be overridden from the command line)
# ----------------------------------------------------------------------
EPSILON      = 1.0
TIMES        = [1, 5, 10, 20, 50, 100]  # increasing; e.g. [0.05, 0.1] for a quick check
Nz           = 100
N_mu         = 10
Cv           = 100.0
T_incoming   = 1.0              # hot-wall temperature (left Dirichlet value)
T_cold       = 1.6667e-4        # initial temperature, also the right Dirichlet value
z_min, z_max = 0.0, 1.0
Z_INTERFACE  = 0.1              # material interface
SIGMA_THIN   = 1e-9           # opacity coefficient of the layer [z_min, Z_INTERFACE]

# Output location: RESULTS_ROOT/<subfolder>/, created if it does not exist.
# The subfolder defaults to multimaterial_eps_<eps> (override with --subdir).
RESULTS_ROOT = "Results"


def sigma(z, T):
    """Multi-material Marshak opacity."""
    value = np.where((z >= z_min) & (z <= Z_INTERFACE), SIGMA_THIN, 1.0)
    return value / T ** 3

def initial_T(z):
    return np.ones_like(z) * T_cold

def initial_Er(z):
    return initial_T(z) ** 4

def initial_F(z):
    return np.zeros_like(z)

def initial_rho(z, mu):
    return 0.5


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------
def run(times, quiet=True):
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)

    # Conditional solver: build once, reuse across times by bumping Final_Time.
    kinetic = Kinetic(quadrature, mesh, EPSILON, Cv, T_incoming, sigma,
                      initial_rho, initial_Er, initial_F, initial_T, times[0])

    results = []
    for t_target in times:
        kinetic.Final_Time = t_target
        t0 = time.time()
        if quiet:                                      # Kinetic.solve prints every time step
            with contextlib.redirect_stdout(io.StringIO()):
                kinetic.solve()
        else:
            kinetic.solve()
        elapsed = time.time() - t0
        results.append(dict(t=t_target, z=mesh.z_cell.copy(), T=kinetic.T.copy(), Er=kinetic.Er.copy(),
                            Edd=quadrature.Eddington_Factor(kinetic.rho), elapsed=elapsed))
        print(f"t={t_target:g}: {elapsed:.2f}s  (max T = {kinetic.T.max():.4f})", flush=True)
    return results


# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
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


def _place_tags(ax, fig, results, obstacles):
    """Put the time t of each curve beside its own wave front, at the free spot closest to the middle
    of the front.  The tag box (plus a small margin) must not touch any curve, the interface line,
    another tag, another leader line, or the axes frame.  A tag more than LEADER_MIN_PT from its
    front gets a thin gray leader line, which itself must not cross any curve or other leader.
    All tags use one font size: the largest of 10, 9, 8 at which every tag fits right of its front;
    only if that is impossible may a tag go left of its front (size 9)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = _dense_display_points(ax, obstacles)
    tree = cKDTree(pts)
    leaders = []                                   # accepted leader segments (display coordinates)

    def leader_is_clear(a, b, clear_px=3.0, skip_px=5.0):
        """The leader a -> b must stay clear_px away from every curve (except within skip_px of its
        own anchor a, where it touches its curve) and must not cross another leader."""
        L = np.hypot(*(b - a))
        if L <= skip_px:
            return True
        s_ = np.linspace(skip_px / L, 1.0, max(int(L / 1.5), 2))[:, None]
        seg = a + s_ * (b - a)
        if np.any(tree.query(seg)[0] < clear_px):
            return False
        for c, d in leaders:                       # proper segment intersection test
            o = lambda p, q, r: np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
            if o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0:
                return False
        return True

    axbox = ax.get_window_extent(renderer)
    placed = []
    PAD_PX = 4.0 * fig.dpi / 72.0        # every tag keeps at least 4 pt from curves, lines and other tags

    def front_x(z, T, level):
        """z where this profile drops through `level` (last crossing, linear interpolation)."""
        k = np.nonzero(T >= level)[0]
        k = k[-1] if len(k) else 0
        return z[k] if k + 1 >= len(z) else float(np.interp(level, [T[k + 1], T[k]], [z[k + 1], z[k]]))

    def try_spot(label, anchor_px, side, d_pt, fs):
        """Trial tag at distance d_pt (points) to the right (side=+1) or left (-1) of the anchor on its
        own front, at the anchor's height.  Returns (dx_pt, box, leader end) or None if it collides."""
        dx = side * d_pt
        t = ax.annotate(label, (0, 0), xycoords="figure pixels", xytext=(dx, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", fontsize=fs)
        t.xy = tuple(anchor_px)
        bb_text = t.get_window_extent(renderer)
        t.remove()
        bb = Bbox.from_extents(bb_text.x0 - PAD_PX, bb_text.y0 - PAD_PX,   # clearance around the tag
                               bb_text.x1 + PAD_PX, bb_text.y1 + PAD_PX)
        if not (bb.x0 > axbox.x0 and bb.x1 < axbox.x1 and bb.y0 > axbox.y0 and bb.y1 < axbox.y1):
            return None
        if ((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).any():
            return None
        if any(bb.overlaps(o) for o in placed):
            return None
        for c, d in leaders:                                             # an earlier leader through the tag
            seg = c + np.linspace(0, 1, 60)[:, None] * (d - c)
            if np.any((seg[:, 0] >= bb.x0) & (seg[:, 0] <= bb.x1) & (seg[:, 1] >= bb.y0) & (seg[:, 1] <= bb.y1)):
                return None
        end = np.array([bb_text.x0 if side > 0 else bb_text.x1, 0.5 * (bb_text.y0 + bb_text.y1)])
        if not leader_is_clear(anchor_px, end):
            return None
        return dx, bb, end

    LEADER_MIN_PT = 8                    # tags closer than this to their front get no leader line

    def candidates(z, T):
        """Points on this curve's front at several heights (mid height first) and distances d."""
        Tm = np.max(T)
        levels = Tm * np.linspace(0.1, 0.9, 17)
        c = [(abs(y - 0.5 * Tm) / Tm * 40 + d, y, d) for y in levels for d in (5, 8, 12, 18, 26, 36, 50)]
        return [(y, d) for _, y, d in sorted(c, key=lambda e: e[0])]

    def place_one(r, side, fs):
        """Place the tag of curve r on the given side at font size fs; return the artist or None."""
        z, T = r["z"], r["T"]
        label = fr"$t={r['t']:g}$"
        for y, d in candidates(z, T):
            xa = front_x(z, T, y)
            anchor_px = ax.transData.transform((xa, y))
            spot = try_spot(label, anchor_px, side, d, fs)
            if spot is None:
                continue
            dx, bb, end = spot
            arrow = dict(arrowstyle="-", color="gray", lw=0.6, shrinkA=1, shrinkB=0) if d >= LEADER_MIN_PT else None
            art = ax.annotate(label, (xa, y), xytext=(dx, 0), textcoords="offset points",
                              ha="left" if side > 0 else "right", va="center", fontsize=fs, arrowprops=arrow)
            placed.append(bb)
            if arrow is not None:
                leaders.append((anchor_px, end))
            return art
        return None

    # one font size for every tag: the largest at which ALL tags fit right of their fronts
    for fs in (10, 9, 8):
        arts = []
        for r in results:
            a = place_one(r, +1, fs)
            if a is None:
                break
            arts.append(a)
        if len(arts) == len(results):
            return
        for a in arts:                                   # did not fit: undo and try a smaller size
            a.remove()
        placed.clear(); leaders.clear()

    # some tag does not fit on the right even at size 8: allow the left side, at size 9
    for r in results:
        if place_one(r, +1, 9) is None and place_one(r, -1, 9) is None:
            z, T = r["z"], r["T"]
            Tm = np.max(T)
            xa = front_x(z, T, 0.5 * Tm)
            t = ax.annotate(fr"$t={r['t']:g}$", (xa, 0.5 * Tm), xytext=(3, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=9)
            placed.append(t.get_window_extent(renderer))
            print(f"  note: no collision-free spot for the tag t={r['t']:g}; placed beside its front")


def plot(results, filename="multimaterial_evolution.pdf"):
    """T(z) at every time on one axes (solid blue), each curve tagged with its time; the material interface is a thick dotted gray line."""
    fig, ax = plt.subplots(figsize=(8, 6))
    curves = []
    for r in results:
        ax.plot(r["z"], r["T"], "-", color="blue", linewidth=1.8)
        curves.append((r["z"], r["T"]))
    ax.axvline(Z_INTERFACE, color="gray", ls=":", lw=3.0, zorder=0)
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    legend_handles = [
        Line2D([0], [0], color="gray", linestyle=":", linewidth=3.0, label=fr"Interface $z={Z_INTERFACE:g}$"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=10)
    ax.set_xlabel("z")
    ax.set_ylabel("T")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    y0, y1 = ax.get_ylim()
    _place_tags(ax, fig, results, curves + [(np.array([Z_INTERFACE, Z_INTERFACE]), np.array([y0, y1]))])
    plt.savefig(filename)
    plt.close(fig)
    print(f"Plot saved to: {filename}")


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def save_data(results, path):
    np.savez(path,
             t=np.array([r["t"] for r in results], dtype=float),
             z=results[0]["z"],
             T_conditional=np.array([r["T"] for r in results]),          # shape (n_times, Nz)
             Er_conditional=np.array([r["Er"] for r in results]),
             Edd_conditional=np.array([r["Edd"] for r in results]),
             elapsed_conditional=np.array([r["elapsed"] for r in results]),
             epsilon=EPSILON, Nz=Nz, N_mu=N_mu, Cv=Cv, T_incoming=T_incoming, T_cold=T_cold,
             z_min=z_min, z_max=z_max, z_interface=Z_INTERFACE, sigma_thin=SIGMA_THIN)
    print(f"Data saved to: {path}")


def load_data(path):
    """Load saved runs; also restores the parameters the plot needs."""
    global EPSILON, Z_INTERFACE, SIGMA_THIN
    d = np.load(path)
    EPSILON, Z_INTERFACE, SIGMA_THIN = float(d["epsilon"]), float(d["z_interface"]), float(d["sigma_thin"])
    z = d["z"]
    results = [dict(t=float(d["t"][i]), z=z, T=d["T_conditional"][i], Er=d["Er_conditional"][i],
                    Edd=d["Edd_conditional"][i], elapsed=float(d["elapsed_conditional"][i]))
               for i in range(len(d["t"]))]
    print(f"Data loaded from: {path}  (epsilon={EPSILON:g}, times={[r['t'] for r in results]}, "
          f"Nz={int(d['Nz'])}, sigma_thin={SIGMA_THIN:g})")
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
    p.add_argument("--z_interface", type=float, default=Z_INTERFACE, help="material interface")
    p.add_argument("--sigma_thin", type=float, default=SIGMA_THIN, help="opacity coefficient of the first layer")
    p.add_argument("--verbose", action="store_true", help="show the solver's per-step output")
    p.add_argument("--plot_only", action="store_true", help="load the saved data and redraw the plot")
    p.add_argument("--data", default=None,
                   help="data file name inside the output folder (default: multimaterial_eps_<eps>_data.npz)")
    p.add_argument("--root", default=RESULTS_ROOT,
                   help="top-level results folder (default: Results)")
    p.add_argument("--subdir", default=None,
                   help="subfolder inside the root (default: multimaterial_eps_<eps>)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    EPSILON, TIMES, Nz, N_mu, Cv = a.eps, sorted(a.times), a.Nz, a.N_mu, a.Cv
    T_incoming, T_cold, z_min, z_max = a.T_in, a.T_cold, a.z_min, a.z_max
    Z_INTERFACE, SIGMA_THIN = a.z_interface, a.sigma_thin
    out_dir = os.path.join(a.root, a.subdir or f"multimaterial_eps_{EPSILON:g}")
    os.makedirs(out_dir, exist_ok=True)            # creates both levels if needed
    print(f"Results folder: {out_dir}")
    data_file = os.path.join(out_dir, a.data or f"multimaterial_eps_{EPSILON:g}_data.npz")
    if a.plot_only:
        results = load_data(data_file)
    else:
        print(f"epsilon={EPSILON:g}, times={TIMES}, Nz={Nz}, N_mu={N_mu}, Cv={Cv:g}, T_in={T_incoming:g}, "
              f"T_cold={T_cold:g}, z=[{z_min:g},{z_max:g}], interface z={Z_INTERFACE:g}, sigma_thin={SIGMA_THIN:g}")
        results = run(TIMES, quiet=not a.verbose)
        save_data(results, data_file)
    plot(results, filename=os.path.join(out_dir, "multimaterial_evolution.pdf"))