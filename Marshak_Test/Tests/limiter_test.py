"""
Is the limiter on d_z E_r essential?

In the semi-Lagrangian update of the conditional intensity
    rho^{n+1} = (rho~ + dt Sigma_2) / (1 - dt Sigma_1),
    Sigma_1   = ( (d_z F - mu d_z E_r) - sigma T^4/eps ) / (eps E_r),
the slope of E_r enters only through the quotient d_z E_r / E_r.  At a wave front E_r drops by many
orders of magnitude from one cell to the next; the central slope divided by the tiny local E_r is then
enormous and the denominator 1 - dt Sigma_1 can cross zero.  The solver limits the cell slope,
s_lim = minmod(s, 2 D^+, 2 D^-), which keeps |s_lim| dz / E_r <= 2 (4 in the two boundary cells).

This test runs the SAME Marshak-wave problem twice -- with the limiter (the solver's
grad_cell_limited) and without it (plain central cell slope, same one-sided differences) -- and
records after every time step (the slope quantities are those used by the semi-Lagrangian update in
the last outer iteration of the step):

    * slope                  max_z |d_z E_r|
    * quotient               max_z |d_z E_r| / E_r      (bound with the limiter: 2/dz, 4/dz at the boundary)
    * denominator            min over (mu, z) of 1 - dt Sigma_1   (must stay > 0)
    * positivity             min_z E_r,  min_z T
    * Eddington factor       min_z / max_z of int mu^2 rho dmu  (realizable range [0, 1]: for a symmetric
                             quadrature int mu^2 rho dmu = int mu^2 f dmu / E_r, which lies in [0, 1]
                             whenever f >= 0).  Checked for the accepted rho of every step AND for the
                             rho of every outer iterate, so a non-realizable closure inside a failing
                             step is also seen.
    * Picard iterations      outer iterations of Full_Iterative_Bacward_Euler needed in the step
    * inner iterations       largest number of moment-temperature iterations in the step
Profiles d_z E_r(z) and d_z E_r(z)/E_r(z) are stored for every step, and so is rho(mu, z): the accepted
rho of every step, the outer iterate in which the Eddington factor first left [0, 1], and the last outer
iterate of a failing step.

A run is stopped (and the reason recorded) as soon as
    - E_r or T becomes <= 0 or non-finite in an accepted (converged) step,
    - with --stop_on_negative_iterate: any iterate of the inner moment-temperature loop has E_r <= 0
      or T <= 0 in some cell (by default this is only RECORDED, not a stop),
    - the outer Picard iteration needs more than MAX_PICARD iterations, or the inner
      moment-temperature iteration more than MAX_INNER (the solver itself caps neither loop), or
    - the solver raises an exception.
The failure criterion is non-convergence (the iteration caps); the first negative iterate and the
first Eddington factor outside [0, 1] are diagnostics of why the iteration fails.

USAGE
    python limiter_test.py                            # parameters from the CONFIGURATION block
    python limiter_test.py --eps 1e-2 --t_final 0.1 --Nz 40 --max_picard 200
    python limiter_test.py --stop_on_negative_iterate # stop at the first negative E_r or T iterate
    python limiter_test.py --plot_only                # no runs: reload saved data and redraw plots

OUTPUT (PDF; black = with limiter, blue dashed = without; a cross marks where a run was stopped)
    limiter_slope.pdf            max_z |d_z E_r| vs t, both runs (log scale)
    limiter_quotient.pdf         max_z |d_z E_r| / E_r vs t, both runs (log scale), with the bound 2/dz
    limiter_profiles.pdf         |d_z E_r|(z) (left) and |d_z E_r|/E_r (z) (right), both runs, at the last
                                 time reached by both runs
    limiter_denominator.pdf      min (1 - dt Sigma_1) vs t, both runs (symmetric-log scale)
    limiter_eddington.pdf        min_z and max_z of the Eddington factor vs t, both runs, realizable
                                 range [0, 1] shaded; at a stopped run the last outer iterate is shown
    limiter_rho_minmax.pdf       max and min over (mu, z) of rho vs t, both runs (symmetric-log scale)
    limiter_rho_angular.pdf      rho(mu) in one cell, both runs, at (left) the outer iterate where the
                                 Eddington factor first left [0, 1] and (right) the last outer iterate
                                 of the failing step; isotropic rho = 1/2 for reference
    limiter_positivity.pdf       min E_r vs t, both runs (symmetric-log scale, so negative values show)
    limiter_positivity_T.pdf     min T vs t, both runs (same style)
    limiter_picard.pdf           Picard iterations per step vs t, both runs
TABLE (printed, and saved as limiter_stop_table.txt / limiter_stop_table.tex)
    for each run: what ended it, the step and time interval, outer and inner iterations, each loop's
    convergence indicator (first -> last) and behaviour, solve_T Newton failures, the first negative
    iterate, the Eddington factor ranges and the first value outside [0, 1], the largest slope,
    quotient and smallest denominator, and min E_r, min T of the last iterate.
DATA
    limiter_test_data.npz        all of the time series and profiles above, plus the stop information

Needs only the solver modules: Quadrature.py, Mesh.py, Kinetic.py (and what they import).
"""
import argparse
import re
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Quadrature import Quadrature
from Mesh import Mesh
from Kinetic import Kinetic

# ----------------------------------------------------------------------
# CONFIGURATION (defaults; numeric values can be overridden from the command line)
# ----------------------------------------------------------------------
EPSILON      = 1e-3
T_FINAL      = 0.0025
Nz           = 100
N_mu         = 10
Cv           = 100.0
T_incoming   = 1.0
T_cold       = 1.6667e-4
z_min, z_max = 0.0, 1.0
MAX_PICARD   = 200             # outer iterations allowed per step before the run is declared stuck
MAX_INNER    = 500             # inner moment-temperature iterations allowed per outer iteration
STOP_ON_NEG  = False           # stop at the first inner iterate with E_r <= 0 or T <= 0 (--stop_on_negative_iterate)
DATA_FILE    = "limiter_test_data.npz"
RUNS         = ("lim", "nolim")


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


class Stuck(Exception):
    """Raised when one of the two solver loops exceeds its iteration cap; `loop` says which."""
    def __init__(self, loop, msg):
        super().__init__(msg)
        self.loop = loop                     # "outer" (Picard), "inner" (moment-temperature) or "negative"


def trend(hist, window=50):
    """How a loop's convergence indicator behaved over its last `window` iterations."""
    h = np.asarray([x for x in hist if np.isfinite(x)], dtype=float)[-window:]
    if len(h) < 4:
        return "too few iterations to tell"
    if len(h) >= 6 and np.allclose(h[-1], h[-3], rtol=1e-3) and np.allclose(h[-2], h[-4], rtol=1e-3):
        return "stagnates" if np.isclose(h[-1], h[-2], rtol=1e-3) else "oscillates (period 2)"
    first, last, lo, hi = h[0], h[-1], h.min(), h.max()
    if last > 10 * first:
        return "diverging"
    if last < 0.1 * first and last <= 1.01 * lo:
        return "decreasing slowly"
    return f"not converging (fluctuates between {lo:.1e} and {hi:.1e})"


def central_cell_slope(dz):
    """Unlimited cell slope: same one-sided differences as grad_cell_limited, no minmod."""
    def slope(W, W_L, W_R, rel_tol=None):
        Dm = np.empty_like(W)
        Dp = np.empty_like(W)
        Dm[1:]  = (W[1:] - W[:-1]) / dz
        Dm[0]   = 2.0 * (W[0] - W_L) / dz
        Dp[:-1] = (W[1:] - W[:-1]) / dz
        Dp[-1]  = 2.0 * (W_R - W[-1]) / dz
        return 0.5 * (Dm + Dp)
    return slope


# ----------------------------------------------------------------------
def run(limit):
    """One Marshak run with (limit=True) or without (False) the limiter on d_z E_r."""
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    k = Kinetic(quadrature, mesh, EPSILON, Cv, T_incoming, sigma,
                initial_rho, initial_Er, initial_F, initial_T, T_FINAL)
    ti = k.time_integration
    fv = ti.staggered_fv
    if not limit:
        fv.grad_cell_limited = central_cell_slope(mesh.dz)          # limiter switched off

    cur = dict(step=0, t=0.0, dt=np.nan)               # the step being computed
    first_neg = {}

    # outer Picard loop: Compute_Indicator is called once per outer iteration; keep its values
    outer = dict(n=0, hist=[])
    indicator = ti.Compute_Indicator
    def counted_indicator(*args):
        outer["n"] += 1
        val = indicator(*args)
        outer["hist"].append(float(val))
        if outer["n"] > MAX_PICARD:
            raise Stuck("outer", f"outer (Picard) iteration did not converge in {MAX_PICARD} iterations")
        return val
    ti.Compute_Indicator = counted_indicator

    # semi-Lagrangian update: the slope actually used, the quotient and 1 - dt Sigma_1
    sl_diag = dict(s=None, Er=None, den=np.nan)
    sl = ti.Semi_Lagrangian_Implicit
    mu_col = quadrature.mu[:, None]
    def diagnosed_sl(rho, Edd, Er, F, T, T_old, dt, bc):
        s = fv.grad_cell_limited(Er, bc.E_L, bc.E_R)
        with np.errstate(all="ignore"):
            Sigma_1 = ((fv.grad_face(F) - mu_col * s) - ti.sigma(ti.z, T_old) * T ** 4 / EPSILON) / (EPSILON * Er)
            sl_diag.update(s=s.copy(), Er=Er.copy(), den=float(np.min(1.0 - dt * Sigma_1)))
        return sl(rho, Edd, Er, F, T, T_old, dt, bc)
    ti.Semi_Lagrangian_Implicit = diagnosed_sl

    # Eddington factor of every outer iterate: Invariance_Conservation is called once per outer
    # iteration with the new rho, so its output is the rho the next moment solve will use
    edd = dict(step_min=np.inf, step_max=-np.inf, last_min=np.nan, last_max=np.nan, first_out=None,
               last_rho=None, first_out_rho=None)
    inv_cons = ti.Invariance_Conservation
    def recorded_inv_cons(rho_new, rho_prev):
        out = inv_cons(rho_new, rho_prev)
        E = quadrature.Eddington_Factor(out)
        emin, emax = float(np.min(E)), float(np.max(E))
        edd.update(last_min=emin, last_max=emax, step_min=min(edd["step_min"], emin), step_max=max(edd["step_max"], emax),
                   last_rho=out.copy())
        if edd["first_out"] is None and (emin < 0.0 or emax > 1.0):
            i = int(np.argmin(E)) if emin < 0.0 else int(np.argmax(E))
            edd["first_out"] = dict(step=cur["step"], t=cur["t"], dt=cur["dt"], outer=outer["n"] + 1,
                                    value=float(E[i]), z=float(mesh.z_cell[i]), cell=i)
            edd["first_out_rho"] = out.copy()
        return out
    ti.Invariance_Conservation = recorded_inv_cons

    # inner moment-temperature loop: count iterations and record the solver's own indicator
    # sqrt(||E_new - E_old||^2 + ||T_new - T_old||^2) between successive iterates
    inner = dict(n=0, nmax_step=0, hist=[], prev=None, minE=np.nan, minE_z=np.nan, minT=np.nan, minT_z=np.nan,
                 newton_warn=0, newton_warn_step=0, neg_count=0)
    be_mt, mt_it = ti.Backward_Euler_moment_temperature, ti.moment_temp_iteration
    def counted_be_mt(*args):
        inner["n"] = 0; inner["hist"] = []; inner["prev"] = None
        out = be_mt(*args)
        inner["nmax_step"] = max(inner["nmax_step"], inner["n"])
        return out
    def counted_mt_it(*args):
        inner["n"] += 1
        with warnings.catch_warnings(record=True) as caught:      # solve_T's scalar Newton (scipy) only warns
            warnings.simplefilter("always")
            E_new, F_new, T_new = mt_it(*args)
        nw = sum("failed to converge" in str(c.message) for c in caught)
        inner["newton_warn"] += nw; inner["newton_warn_step"] += nw
        if inner["prev"] is not None:
            E_p, T_p = inner["prev"]
            inner["hist"].append(float(np.sqrt(fv.L2_norm_center(E_new - E_p) ** 2 +
                                               fv.L2_norm_center(T_new - T_p) ** 2)))
        inner["prev"] = (E_new, T_new)
        iE, iT = int(np.argmin(E_new)), int(np.argmin(T_new))
        inner.update(minE=float(E_new[iE]), minE_z=float(mesh.z_cell[iE]),
                     minT=float(T_new[iT]), minT_z=float(mesh.z_cell[iT]))
        if inner["minE"] <= 0.0 or inner["minT"] <= 0.0:
            inner["neg_count"] += 1
            if not first_neg:                                          # record the first one, always
                first_neg.update(step=cur["step"], t=cur["t"], dt=cur["dt"], outer=outer["n"] + 1, inner=inner["n"],
                                 minE=inner["minE"], minE_z=inner["minE_z"], minT=inner["minT"], minT_z=inner["minT_z"])
            if STOP_ON_NEG:
                raise Stuck("negative", f"first negative iterate: outer iteration {outer['n'] + 1}, "
                                        f"inner iteration {inner['n']} (min E_r = {inner['minE']:.3e} at z = {inner['minE_z']:.4f}, "
                                        f"min T = {inner['minT']:.3e} at z = {inner['minT_z']:.4f})")
        if inner["n"] > MAX_INNER:
            raise Stuck("inner", f"inner moment-temperature iteration did not converge in {MAX_INNER} iterations")
        return E_new, F_new, T_new
    ti.Backward_Euler_moment_temperature = counted_be_mt
    ti.moment_temp_iteration = counted_mt_it

    rho, Er, F, T, bc = k.rho, k.Er, k.F, k.T, k.bc
    keys = ("t", "slope", "quotient", "den", "minEr", "minT", "Eddmin", "Eddmax", "picard", "inner")
    rec = {key: [] for key in keys}
    prof_s, prof_E = [], []                            # d_z E_r(z) and E_r(z) used in the last outer iteration
    prof_rho = []                                      # rho(mu, z): accepted, or last outer iterate of a failing step
    t, n_step, t0 = 0.0, 0, time.time()
    stop = dict(kind="reached t_final", detail="", t=np.nan, step=np.nan, dt=np.nan)
    label = "with limiter" if limit else "WITHOUT limiter"

    def record_slope():
        s, E = sl_diag["s"], sl_diag["Er"]
        with np.errstate(all="ignore"):
            rec["slope"].append(float(np.max(np.abs(s))) if s is not None else np.nan)
            rec["quotient"].append(float(np.max(np.abs(s) / E)) if s is not None else np.nan)
        rec["den"].append(sl_diag["den"])
        prof_s.append(s if s is not None else np.full(Nz, np.nan))
        prof_E.append(E if E is not None else np.full(Nz, np.nan))

    while t < T_FINAL - 1e-14:
        dt = ti.compute_dt(T, t, T_FINAL)
        cur.update(step=n_step + 1, t=t, dt=dt)
        outer["n"] = 0; outer["hist"] = []; inner["nmax_step"] = 0; inner["newton_warn_step"] = 0
        edd.update(step_min=np.inf, step_max=-np.inf)
        try:
            with np.errstate(all="ignore"):
                rho, Er, F, T, bc = ti.Full_Iterative_Bacward_Euler(rho, Er, F, T, bc, dt)
        except Stuck as e:
            stop.update(kind={"outer": "outer iteration cap", "inner": "inner (moment-temperature) cap",
                              "negative": "negative iterate (E_r or T <= 0)"}[e.loop],
                        detail=str(e), t=t, step=n_step + 1, dt=dt)
            # record the last (non-converged) iterate of the failing step, so the plots show it
            rec["t"].append(t + dt); rec["minEr"].append(inner["minE"]); rec["minT"].append(inner["minT"])
            rec["Eddmin"].append(edd["last_min"]); rec["Eddmax"].append(edd["last_max"])
            record_slope()
            prof_rho.append(edd["last_rho"] if edd["last_rho"] is not None else np.full((N_mu, Nz), np.nan))
            rec["picard"].append(outer["n"]); rec["inner"].append(max(inner["nmax_step"], inner["n"]))
            break
        except Exception as e:
            stop.update(kind="solver error", detail=f"{type(e).__name__}: {e}", t=t, step=n_step + 1, dt=dt)
            break
        t += dt; n_step += 1
        Edd = quadrature.Eddington_Factor(rho)
        rec["t"].append(t)
        rec["minEr"].append(np.min(Er)); rec["minT"].append(np.min(T))
        rec["Eddmin"].append(np.min(Edd)); rec["Eddmax"].append(np.max(Edd))
        record_slope()
        prof_rho.append(rho.copy())
        rec["picard"].append(outer["n"]); rec["inner"].append(inner["nmax_step"])
        bad = None
        if not (np.all(np.isfinite(Er)) and np.all(np.isfinite(T))):
            bad = ("non-finite E_r or T", "")
        elif np.min(Er) <= 0.0:
            bad = ("E_r <= 0", f"min E_r = {np.min(Er):.3e} at z = {mesh.z_cell[np.argmin(Er)]:.4f}")
        elif np.min(T) <= 0.0:
            bad = ("T <= 0", f"min T = {np.min(T):.3e} at z = {mesh.z_cell[np.argmin(T)]:.4f}")
        if bad:
            stop.update(kind=bad[0], detail=bad[1], t=t - dt, step=n_step, dt=dt)
            break

    # state of both loops when the run ended (for a completed run: the last step)
    oh, ih = outer["hist"], inner["hist"]
    acc = slice(0, n_step)                              # accepted steps only
    stop.update(
        outer_its=outer["n"], outer_first=(oh[0] if oh else np.nan), outer_last=(oh[-1] if oh else np.nan),
        outer_trend=("converged" if stop["kind"] == "reached t_final" else
                     ("interrupted by the inner loop; " if stop["kind"].startswith(("inner", "negative")) else "") + trend(oh)),
        inner_its=inner["n"], inner_first=(ih[0] if ih else np.nan), inner_last=(ih[-1] if ih else np.nan),
        inner_trend=(trend(ih) if stop["kind"].startswith("inner") else
                     (f"stopped at its first negative iterate (iteration {inner['n']})" if stop["kind"].startswith("negative")
                      else "converged")),
        stop_on_neg=STOP_ON_NEG, neg_count=inner["neg_count"], first_neg_found=bool(first_neg),
        **{f"first_neg_{k_}": v for k_, v in first_neg.items()},
        newton_warnings=inner["newton_warn"], newton_warnings_last_step=inner["newton_warn_step"],
        inner_hist_tail=np.array(ih[-30:]), outer_hist=np.array(oh),
        iter_minE=inner["minE"], iter_minE_z=inner["minE_z"], iter_minT=inner["minT"], iter_minT_z=inner["minT_z"],
        steps=n_step, wall=time.time() - t0,
        edd_acc_min=(float(np.nanmin(rec["Eddmin"][acc])) if n_step else np.nan),
        edd_acc_max=(float(np.nanmax(rec["Eddmax"][acc])) if n_step else np.nan),
        edd_step_min=(edd["step_min"] if np.isfinite(edd["step_min"]) else np.nan),
        edd_step_max=(edd["step_max"] if np.isfinite(edd["step_max"]) else np.nan),
        edd_out_found=edd["first_out"] is not None,
        **({f"edd_out_{k_}": v for k_, v in edd["first_out"].items()} if edd["first_out"] else {}),
        max_slope=float(np.nanmax(rec["slope"])) if rec["slope"] else np.nan,
        max_quotient=float(np.nanmax(rec["quotient"])) if rec["quotient"] else np.nan,
        min_den=float(np.nanmin(rec["den"])) if rec["den"] else np.nan)
    neg = [i for i, d in enumerate(rec["den"]) if np.isfinite(d) and d <= 0.0]
    stop.update(den_neg_found=bool(neg), **({"den_neg_t": rec["t"][neg[0]], "den_neg_step": neg[0] + 1} if neg else {}))
    where = "" if stop["kind"] == "reached t_final" else f" in step {stop['step']} (t = {stop['t']:.5g} -> {stop['t'] + stop['dt']:.5g})"
    print(f"  {label:>20}: {stop['kind']}{where}  ({n_step} steps completed, {stop['wall']:.1f} s)")
    out = {key: np.array(v, dtype=float) for key, v in rec.items()}
    out["prof_s"] = np.array(prof_s); out["prof_E"] = np.array(prof_E); out["z"] = mesh.z_cell.copy()
    out["prof_rho"] = np.array(prof_rho); out["mu"] = quadrature.mu.copy()
    out["rho_max"] = np.array([np.nanmax(np.abs(r_)) for r_ in prof_rho]) if prof_rho else np.array([])
    out["first_out_rho"] = (edd["first_out_rho"] if edd["first_out_rho"] is not None else np.full((N_mu, Nz), np.nan))
    out["reason"] = stop["kind"] + (f": {stop['detail']}" if stop["detail"] else "")
    out["stop"] = stop
    return out


# ----------------------------------------------------------------------
def stop_table(runs):
    """Table (plain text and LaTeX) of what ended each run and the state of both solver loops."""
    rows = [("", "with limiter", "without limiter")]
    def cell(r, f):
        try:
            return f(r["stop"])
        except Exception:
            return "--"
    fields = [
        ("Outcome",                         lambda s: s["kind"]),
        ("Stopped in step (time interval)", lambda s: "--" if s["kind"] == "reached t_final"
                                                       else f"{int(s['step'])} ({s['t']:.4g} to {s['t'] + s['dt']:.4g})"),
        ("Steps completed",                 lambda s: f"{int(s['steps'])}"),
        ("Outer (Picard) iterations",       lambda s: f"{int(s['outer_its'])}" + (" (cap)" if s["kind"] == "outer iteration cap" else "")
                                                       + (f" converged + 1 interrupted (no. {int(s['outer_its']) + 1})"
                                                          if s["kind"].startswith(("negative", "inner")) else "")),
        ("Outer indicator first -> last",   lambda s: f"{s['outer_first']:.2e} -> {s['outer_last']:.2e}"),
        ("Outer loop behaviour",            lambda s: s["outer_trend"]),
        ("Inner (moment-T) iterations",     lambda s: f"{int(s['inner_its'])}" + (" (cap)" if s["kind"].startswith("inner") else "")),
        ("Inner indicator first -> last",   lambda s: ("-- (only one iterate)" if not np.isfinite(s["inner_first"])
                                                       else f"{s['inner_first']:.2e} -> {s['inner_last']:.2e}")),
        ("Inner loop behaviour",            lambda s: s["inner_trend"]),
        ("solve_T Newton failures (run / last step)",
                                            lambda s: f"{int(s['newton_warnings'])} / {int(s['newton_warnings_last_step'])}"),
        ("First negative iterate: step (time interval)",
                                            lambda s: ("none" if not s["first_neg_found"] else
                                                       f"{int(s['first_neg_step'])} ({s['first_neg_t']:.4g} to "
                                                       f"{s['first_neg_t'] + s['first_neg_dt']:.4g})")),
        ("First negative iterate: outer it., inner it.",
                                            lambda s: ("--" if not s["first_neg_found"] else
                                                       f"outer {int(s['first_neg_outer'])}, inner {int(s['first_neg_inner'])}")),
        ("First negative iterate: min E_r (z)",
                                            lambda s: ("--" if not s["first_neg_found"] else
                                                       f"{s['first_neg_minE']:.3e} ({s['first_neg_minE_z']:.3f})")),
        ("First negative iterate: min T (z)",
                                            lambda s: ("--" if not s["first_neg_found"] else
                                                       f"{s['first_neg_minT']:.3e} ({s['first_neg_minT_z']:.3f})")),
        ("Inner iterates with E_r or T <= 0", lambda s: f"{int(s['neg_count'])}"),
        ("Eddington factor range, accepted steps",
                                            lambda s: f"[{s['edd_acc_min']:.4f}, {s['edd_acc_max']:.4f}]"),
        ("Eddington factor range, outer iterates of the last step",
                                            lambda s: f"[{s['edd_step_min']:.4f}, {s['edd_step_max']:.4f}]"),
        ("First Eddington factor outside [0, 1]",
                                            lambda s: ("none" if not s["edd_out_found"] else
                                                       f"{s['edd_out_value']:.4f} at z = {s['edd_out_z']:.3f}; step "
                                                       f"{int(s['edd_out_step'])} ({s['edd_out_t']:.4g} to "
                                                       f"{s['edd_out_t'] + s['edd_out_dt']:.4g}), outer it. {int(s['edd_out_outer'])}")),
        ("max |d_z E_r|",                   lambda s: f"{s['max_slope']:.3e}"),
        ("max |d_z E_r| / E_r",             lambda s: f"{s['max_quotient']:.3e}"),
        ("min (1 - dt Sigma_1)",            lambda s: f"{s['min_den']:.3e}"),
        ("First step with 1 - dt Sigma_1 <= 0",
                                            lambda s: ("none" if not s["den_neg_found"] else
                                                       f"step {int(s['den_neg_step'])} (t = {s['den_neg_t']:.4g})")),
        ("Last iterate: min E_r (z)",       lambda s: f"{s['iter_minE']:.3e} ({s['iter_minE_z']:.3f})"),
        ("Last iterate: min T (z)",         lambda s: f"{s['iter_minT']:.3e} ({s['iter_minT_z']:.3f})"),
        ("Detail",                          lambda s: s["detail"] or "--"),
    ]
    for name, f in fields:
        rows.append((name, cell(runs["lim"], f), cell(runs["nolim"], f)))
    widths = [max(len(r[c]) for r in rows) for c in range(3)]
    text = "\n".join("  ".join(r[c].ljust(widths[c]) for c in range(3)) for r in rows)
    def esc(x):
        """Plain-text cell -> LaTeX (escape specials, typeset E_r, t_final, d_z, Sigma_1, arrows and <=)."""
        x = (x.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
              .replace("#", r"\#").replace("$", r"\$").replace("{", r"\{").replace("}", r"\}"))
        x = (x.replace("solve_T", "@ST@").replace("|d_z E_r| / E_r", "@QUO@").replace("|d_z E_r|", "@ADZE@")
              .replace("1 - dt Sigma_1", "@DEN@").replace("d_z E_r", "@DZE@").replace("dt Sigma_1", "@DTS@")
              .replace("E_r", "@ER@").replace("t_final", "@TF@").replace("_", r"\_"))
        x = x.replace("->", "@TO@").replace("<=", "@LE@").replace("+-", "@PM@")
        x = x.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
        # numbers like 2.84e-03 -> $2.84\times10^{-3}$
        x = re.sub(r"(-?\d+(?:\.\d+)?)e([+-]?)0*(\d+)",
                   lambda m: ("$" + m.group(1) + "$" if m.group(3) == "0" else
                              "$" + m.group(1) + r"\times10^{" + ("-" if m.group(2) == "-" else "") + m.group(3) + "}$"), x)
        # T, t and z as math symbols
        x = re.sub(r"(?<![A-Za-z$\\@])T(?![A-Za-z@])", "$T$", x)
        x = re.sub(r"(?<![A-Za-z$\\@])z(?![A-Za-z@])", "$z$", x)
        x = re.sub(r"(?<![A-Za-z$\\@])t(?= =)", "$t$", x)
        return (x.replace("@ST@", r"\texttt{solve\_T}").replace("@QUO@", r"$|\partial_z E_r|/E_r$")
                 .replace("@ADZE@", r"$|\partial_z E_r|$").replace("@DEN@", r"$1-\Delta t\,\Sigma_1$")
                 .replace("@DZE@", r"$\partial_z E_r$")
                 .replace("@DTS@", r"$\Delta t\,\Sigma_1$").replace("@ER@", r"$E_r$")
                 .replace("@TF@", r"$t_{\mathrm{final}}$")
                 .replace("@TO@", r"$\to$").replace("@LE@", r"$\le$").replace("@PM@", r"$\pm$"))
    tex = [r"% Requires in the preamble: \usepackage{booktabs} and \usepackage{array}",
           r"\begin{table}[htbp]", r"  \centering", r"  \small",
           r"  \renewcommand{\arraystretch}{1.15}",
           r"  \begin{tabular}{>{\raggedright\arraybackslash}p{0.28\textwidth}"
           r">{\raggedright\arraybackslash}p{0.27\textwidth}>{\raggedright\arraybackslash}p{0.33\textwidth}}",
           r"    \toprule",
           r"    & \textbf{with limiter} & \textbf{without limiter} \\", r"    \midrule"]
    tex += [f"    {esc(a)} & {esc(b)} & {esc(c)} \\\\" for a, b, c in rows[1:]]
    tex += [r"    \bottomrule", r"  \end{tabular}",
            rf"  \caption{{What ended each run, with and without the limiter on $\partial_z E_r$ "
            rf"(Marshak wave, $\varepsilon={EPSILON:g}$, $N_z={Nz}$, $N_\mu={N_mu}$). "
            rf"Caps: {MAX_PICARD} outer and {MAX_INNER} inner iterations per step"
            + (r"; runs stopped at the first negative $E_r$ or $T$ iterate" if STOP_ON_NEG else "") + ".}",
            r"  \label{tab:limiter_stop}", r"\end{table}"]
    return text, "\n".join(tex)


# ----------------------------------------------------------------------
def save_data(runs, path):
    data = {}
    for name, r in runs.items():
        for key, v in r.items():
            if key == "stop":
                for sk, sv in v.items():
                    data[f"{name}_stop_{sk}"] = np.array(sv)
            else:
                data[f"{name}_{key}"] = np.array(v)
    np.savez(path, epsilon=EPSILON, t_final=T_FINAL, Nz=Nz, N_mu=N_mu, Cv=Cv,
             T_incoming=T_incoming, T_cold=T_cold, max_picard=MAX_PICARD, max_inner=MAX_INNER,
             stop_on_negative_iterate=STOP_ON_NEG, **data)
    print(f"Data saved to: {path}")


def load_data(path):
    global EPSILON, Nz, N_mu, MAX_PICARD, MAX_INNER, STOP_ON_NEG, T_cold
    d = np.load(path)
    STOP_ON_NEG = bool(d["stop_on_negative_iterate"])
    EPSILON, Nz, N_mu, T_cold = float(d["epsilon"]), int(d["Nz"]), int(d["N_mu"]), float(d["T_cold"])
    MAX_PICARD, MAX_INNER = int(d["max_picard"]), int(d["max_inner"])
    runs = {}
    for name in RUNS:
        r, stop = {}, {}
        for key in d.files:
            if not key.startswith(name + "_"):
                continue
            sub = key[len(name) + 1:]
            v = d[key]
            if sub.startswith("stop_"):
                stop[sub[5:]] = v.item() if v.ndim == 0 else v
            else:
                r[sub] = str(v) if sub == "reason" else v
        r["stop"] = stop
        runs[name] = r
    print(f"Data loaded from: {path}  (epsilon={EPSILON:g}, t_final={float(d['t_final']):g}, Nz={int(d['Nz'])})")
    return runs


# ----------------------------------------------------------------------
STYLE = {"lim":   dict(color="black", ls="-",  lw=1.8, label="with limiter"),
         "nolim": dict(color="blue",  ls="--", lw=1.8, label="without limiter")}


def _mark_stop(ax, r, y, style):
    if r["stop"]["kind"] != "reached t_final" and len(r["t"]) and np.isfinite(y):
        ax.plot(r["t"][-1], y, "x", color=style["color"], ms=10, mew=2)


def _symlog_axis(ax, lo, hi, lin, tick_step):
    """symmetric-log y axis (linear within +-lin), a few decade ticks, room for the x marker."""
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_yscale("symlog", linthresh=lin, linscale=0.5)
    e_lin = int(np.floor(np.log10(lin)))
    dec_hi = int(np.ceil(np.log10(max(hi, 10 * lin))))
    pos = [10.0 ** e for e in range(e_lin + 1, dec_hi + 1, tick_step)]
    neg = [-(10.0 ** e) for e in range(int(np.ceil(np.log10(-lo))), e_lin, -tick_step)] if lo < -lin else []
    if len(pos) + len(neg) > 10:
        pos, neg = pos[::2], neg[::2]
    ax.set_yticks(neg + [0.0] + pos)
    ax.set_ylim(bottom=(3.0 * lo if lo < 0 else -lin), top=10.0 * max(hi, lin))


def _time_plot(runs, key, ylabel, filename, log=False, symlog=None, hline=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in runs.items():
        st = STYLE[name]
        (ax.semilogy if log else ax.plot)(r["t"], r[key], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        if len(r["t"]):
            _mark_stop(ax, r, r[key][-1], st)
    if hline is not None:
        ax.axhline(hline[0], color="gray", lw=1.0, ls=":", label=hline[1])
    if symlog is not None:
        v = np.concatenate([r[key][np.isfinite(r[key])] for r in runs.values() if len(r["t"])])
        if v.size:
            _symlog_axis(ax, v.min(), v.max(), *symlog)
    ax.set_xlabel("t"); ax.set_ylabel(ylabel)
    ax.legend(fontsize=9); ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout(); plt.savefig(filename); plt.close(fig)
    print(f"Plot saved to: {filename}")


def plot(runs):
    dz = (z_max - z_min) / Nz
    # 1) slope and quotient vs time
    _time_plot(runs, "slope", r"$\max_z\,|\partial_z E_r|$", "limiter_slope.pdf", log=True)
    _time_plot(runs, "quotient", r"$\max_z\,|\partial_z E_r|/E_r$", "limiter_quotient.pdf", log=True,
               hline=(2.0 / dz, r"bound with the limiter, $2/\Delta z$"))

    # 2) profiles at the last time reached by both runs
    n_common = min(len(r["t"]) for r in runs.values())
    # use the last ACCEPTED step common to both runs (a stopped run's last entry is a failed step)
    n_acc = min(int(r["stop"]["steps"]) for r in runs.values())
    k = min(n_common, n_acc) - 1
    if k >= 0:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        for name, r in runs.items():
            st = STYLE[name]
            z, s, E = r["z"], r["prof_s"][k], r["prof_E"][k]
            with np.errstate(all="ignore"):
                axs[0].semilogy(z, np.abs(s), color=st["color"], ls=st["ls"], lw=st["lw"], marker=".", ms=4, label=st["label"])
                axs[1].semilogy(z, np.abs(s) / E, color=st["color"], ls=st["ls"], lw=st["lw"], marker=".", ms=4, label=st["label"])
        axs[1].axhline(2.0 / dz, color="gray", lw=1.0, ls=":", label=r"$2/\Delta z$")
        # zoom on the front: cells (away from the right boundary) where either slope is non-negligible
        z = runs["lim"]["z"]
        big = np.zeros_like(z, dtype=bool)
        for r in runs.values():
            a_ = np.abs(r["prof_s"][k])
            big |= a_ > 1e-10 * np.nanmax(a_[:-2])
        big[-2:] = False
        zr = z[big].max() + 4 * dz if big.any() else z_max
        for ax in axs:
            ax.set_xlim(z_min, min(zr, z_max))
        axs[0].set_ylim(bottom=1e-16)
        tk = runs["lim"]["t"][k]
        axs[0].set_ylabel(r"$|\partial_z E_r|$"); axs[1].set_ylabel(r"$|\partial_z E_r|/E_r$")
        for ax in axs:
            ax.set_xlabel("z"); ax.grid(True, which="both", alpha=0.3)
        axs[0].legend(fontsize=9, title=fr"$t={tk:.4g}$", title_fontsize=9); axs[1].legend(fontsize=9)
        plt.tight_layout(); plt.savefig("limiter_profiles.pdf"); plt.close(fig)
        print("Plot saved to: limiter_profiles.pdf")

    # 3) denominator 1 - dt Sigma_1
    _time_plot(runs, "den", r"$\min\,(1-\Delta t\,\Sigma_1)$ (over $\mu$ and $z$)", "limiter_denominator.pdf",
               symlog=(1e-2, 3))

    # 4) Eddington factor: min and max over z, both runs, realizable range shaded
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in runs.items():
        st = STYLE[name]
        ax.plot(r["t"], r["Eddmax"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"] + r", $\max_z$")
        ax.plot(r["t"], r["Eddmin"], color=st["color"], ls=":", lw=1.4, label=st["label"] + r", $\min_z$")
        if len(r["t"]):
            _mark_stop(ax, r, r["Eddmax"][-1], st)
            _mark_stop(ax, r, r["Eddmin"][-1], st)
    ax.axhspan(0.0, 1.0, color="gray", alpha=0.12, lw=0, label="realizable range [0, 1]")
    ax.axhline(1.0 / 3.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("t"); ax.set_ylabel(r"Eddington factor $\int\mu^2\rho\,d\mu$")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("limiter_eddington.pdf"); plt.close(fig)
    print("Plot saved to: limiter_eddington.pdf")

    # 5) rho: max |rho| vs time, and the angular distribution in the cell where things go wrong
    fig, ax = plt.subplots(figsize=(7, 4.5))
    allv = []
    for name, r in runs.items():
        st = STYLE[name]
        R = r["prof_rho"].reshape(len(r["prof_rho"]), -1)
        rmax, rmin = np.nanmax(R, axis=1), np.nanmin(R, axis=1)
        allv += [rmax, rmin]
        ax.plot(r["t"], rmax, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"] + r", $\max_{\mu,z}\rho$")
        ax.plot(r["t"], rmin, color=st["color"], ls=":", lw=1.4, label=st["label"] + r", $\min_{\mu,z}\rho$")
        if len(r["t"]):
            _mark_stop(ax, r, rmax[-1], st); _mark_stop(ax, r, rmin[-1], st)
    ax.axhline(0.5, color="gray", lw=0.8, ls="--", label=r"isotropic $\rho=1/2$")
    v = np.concatenate(allv); v = v[np.isfinite(v)]
    _symlog_axis(ax, v.min(), v.max(), 1.0, 1)
    ax.set_xlabel("t"); ax.set_ylabel(r"$\rho$ (max and min over $\mu$ and $z$)")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout(); plt.savefig("limiter_rho_minmax.pdf"); plt.close(fig)
    print("Plot saved to: limiter_rho_minmax.pdf")
    nl, li = runs["nolim"], runs["lim"]
    so = nl["stop"]
    panels = []
    if so.get("edd_out_found"):
        kk = int(so["edd_out_step"]) - 1                       # step index of the first Eddington factor outside [0, 1]
        cell = int(so["edd_out_cell"])
        panels.append(dict(k=kk, cell=cell, rho_n=nl["first_out_rho"][:, cell],
                           title=fr"first $\int\mu^2\rho\,d\mu\notin[0,1]$: step {kk + 1}, outer it. {int(so['edd_out_outer'])}"))
    if so["kind"] != "reached t_final" and len(nl["prof_rho"]):
        kk = len(nl["prof_rho"]) - 1                           # failing step: its last outer iterate
        E_last = (nl["mu"] ** 2 * Quadrature(N_mu).w) @ nl["prof_rho"][kk]
        cell = int(np.nanargmax(np.abs(E_last - 1.0 / 3.0)))
        panels.append(dict(k=kk, cell=cell, rho_n=nl["prof_rho"][kk][:, cell],
                           title=fr"failing step {kk + 1}, last outer iterate"))
    if panels:
        fig, axs = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5), squeeze=False)
        order = np.argsort(nl["mu"])
        mu_s = nl["mu"][order]
        for ax, pnl in zip(axs[0], panels):
            k_, c_ = pnl["k"], pnl["cell"]
            if k_ < len(li["prof_rho"]):
                ax.plot(mu_s, li["prof_rho"][k_][:, c_][order], "o-", color=STYLE["lim"]["color"], lw=1.8,
                        label=STYLE["lim"]["label"])
            ax.plot(mu_s, pnl["rho_n"][order], "s--", color=STYLE["nolim"]["color"], lw=1.8, mfc="none",
                    label=STYLE["nolim"]["label"])
            ax.axhline(0.5, color="gray", lw=0.8, ls=":", label=r"isotropic $\rho=1/2$")
            ax.axhline(0.0, color="gray", lw=0.6)
            ax.set_xlabel(r"$\mu$"); ax.set_ylabel(r"$\rho(\mu)$")
            ax.set_title(pnl["title"] + fr", $z={nl['z'][c_]:.3g}$, $t={nl['t'][k_]:.4g}$", fontsize=9)
            ax.grid(True, alpha=0.3)
        axs[0][0].legend(fontsize=8)
        plt.tight_layout(); plt.savefig("limiter_rho_angular.pdf"); plt.close(fig)
        print("Plot saved to: limiter_rho_angular.pdf")

    # 6) positivity of E_r and of T, 7) Picard iterations
    _time_plot(runs, "minEr", r"$\min_z \, E_r$", "limiter_positivity.pdf", symlog=(T_cold ** 4, 4))
    _time_plot(runs, "minT", r"$\min_z \, T$", "limiter_positivity_T.pdf", symlog=(T_cold, 1))
    _time_plot(runs, "picard", "Outer iterations per step", "limiter_picard.pdf")


def summary(runs):
    text, tex = stop_table(runs)
    print("\n--- What ended each run ---")
    print(text)
    open("limiter_stop_table.txt", "w").write(text + "\n")
    open("limiter_stop_table.tex", "w").write(tex + "\n")
    print("Table saved to: limiter_stop_table.txt, limiter_stop_table.tex")


def parse_args():
    p = argparse.ArgumentParser(description="Effect of the limiter on d_z E_r (Marshak wave).")
    p.add_argument("--eps", type=float, default=EPSILON)
    p.add_argument("--t_final", type=float, default=T_FINAL)
    p.add_argument("--Nz", type=int, default=Nz)
    p.add_argument("--N_mu", type=int, default=N_mu)
    p.add_argument("--Cv", type=float, default=Cv)
    p.add_argument("--T_in", type=float, default=T_incoming)
    p.add_argument("--T_cold", type=float, default=T_cold)
    p.add_argument("--z_max", type=float, default=z_max)
    p.add_argument("--max_picard", type=int, default=MAX_PICARD)
    p.add_argument("--max_inner", type=int, default=MAX_INNER)
    p.add_argument("--stop_on_negative_iterate", action="store_true",
                   help="stop at the first inner iterate with E_r <= 0 or T <= 0")
    p.add_argument("--plot_only", action="store_true", help="load saved data and redraw the plots")
    p.add_argument("--data", default=DATA_FILE)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    EPSILON, T_FINAL, Nz, N_mu, Cv = a.eps, a.t_final, a.Nz, a.N_mu, a.Cv
    T_incoming, T_cold, z_max, MAX_PICARD, MAX_INNER = a.T_in, a.T_cold, a.z_max, a.max_picard, a.max_inner
    STOP_ON_NEG = a.stop_on_negative_iterate or STOP_ON_NEG
    if a.plot_only:
        runs = load_data(a.data)
    else:
        print(f"Marshak wave: epsilon={EPSILON:g}, t_final={T_FINAL:g}, Nz={Nz}, N_mu={N_mu}, Cv={Cv:g}, "
              f"T_in={T_incoming:g}, T_cold={T_cold:g}, max Picard={MAX_PICARD}, max inner={MAX_INNER}, "
              f"stop on negative iterate={STOP_ON_NEG}")
        runs = {"lim": run(limit=True), "nolim": run(limit=False)}
        save_data(runs, a.data)
    summary(runs)
    plot(runs)