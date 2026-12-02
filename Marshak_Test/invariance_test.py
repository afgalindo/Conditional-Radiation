"""
Is the invariant-preserving projection of rho essential?

The conditional radiation intensity must satisfy, in every cell,
    int rho dmu = 1        and        int mu rho dmu = 0,
so that f = E_r rho + (3/2) mu F has exactly the moments E_r and F computed by the moment solve.
The solver enforces this after every semi-Lagrangian update with Invariance_Conservation
(projection of the update onto the constraint set).  This test runs the SAME Marshak-wave problem
twice -- with the projection and with it switched off (rho_new is used as it comes out of the
semi-Lagrangian step) -- and records after every time step:

    * invariant drift        max_z |int rho dmu - 1|  and  max_z |int mu rho dmu|
    * positivity             min_z E_r,  min_z T
      (rho itself may legitimately be negative, since rho = (f - 3/2 mu F)/E_r, so its sign is not used)
    * Eddington factor       min_z / max_z of int mu^2 rho dmu  (realizable range [0, 1])
    * Picard iterations      outer iterations of Full_Iterative_Bacward_Euler needed in the step
    * inner iterations       largest number of moment-temperature iterations in the step

A run is stopped (and the reason recorded) as soon as
    - E_r or T becomes <= 0 or non-finite in an accepted (converged) step,
    - with --stop_on_negative_iterate: any iterate of the inner moment-temperature loop has E_r <= 0
      or T <= 0 in some cell (by default this is only RECORDED, not a stop: the solver itself never
      checks it and keeps iterating on negative values until it converges or reaches the cap),
    - the outer Picard iteration needs more than MAX_PICARD iterations, or the inner
      moment-temperature iteration more than MAX_INNER (the solver itself caps neither loop, which is
      why a run without the projection can appear to hang), or
    - the solver raises an exception.

USAGE
    python invariance_test.py                         # parameters from the CONFIGURATION block
    python invariance_test.py --eps 1e-2 --t_final 1 --Nz 40 --max_picard 200
    python invariance_test.py --stop_on_negative_iterate   # stop at the first negative E_r or T iterate
    python invariance_test.py --plot_only             # no runs: reload saved data and redraw plots

OUTPUT (PDF)
    invariance_drift.pdf        |int rho - 1| and |int mu rho| vs t, both runs (log scale)
    invariance_positivity.pdf   min E_r vs t, both runs (symmetric-log scale, so negative values show);
                                a cross marks where a run was stopped
    invariance_positivity_T.pdf min T vs t, both runs (same style)
    invariance_picard.pdf       Picard iterations per step vs t, both runs
TABLE (printed, and saved as invariance_stop_table.txt / invariance_stop_table.tex)
    for each run: what ended it (reached t_final / outer iteration cap / inner moment-temperature
    cap / E_r <= 0 / T <= 0 / non-finite / solver error), the step and time interval, the number
    of outer and inner iterations, each loop's convergence indicator (first -> last) and its
    behaviour (decreasing slowly / stagnates / oscillates with period 2 / diverging), and the
    minimum E_r and T (with position z) of the last iterate, and the FIRST iterate (inner or outer
    loop, any step) in which E_r <= 0 or T <= 0 appeared: step, time interval, outer and inner
    iteration, values and positions, plus how many inner iterates were negative in total.
    The failure criterion is non-convergence (the iteration caps); the first negative iterate is a
    diagnostic of why the iteration fails.
DATA
    invariance_test_data.npz    all of the time series above, for both runs, plus the stop information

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
T_FINAL      = 0.00125
Nz           = 100
N_mu         = 10
Cv           = 100.0
T_incoming   = 1.0
T_cold       = 1.6667e-4
z_min, z_max = 0.0, 1.0
MAX_PICARD   = 200             # outer iterations allowed per step before the run is declared stuck
MAX_INNER    = 500             # inner moment-temperature iterations allowed per outer iteration
STOP_ON_NEG  = False           # stop at the first inner iterate with E_r <= 0 or T <= 0 (--stop_on_negative_iterate)
DATA_FILE    = "invariance_test_data.npz"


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


# ----------------------------------------------------------------------
def run(project):
    """One Marshak run with (project=True) or without (False) the invariant projection."""
    quadrature = Quadrature(N_mu)
    mesh = Mesh(z_min, z_max, Nz)
    k = Kinetic(quadrature, mesh, EPSILON, Cv, T_incoming, sigma,
                initial_rho, initial_Er, initial_F, initial_T, T_FINAL)
    ti = k.time_integration
    fv = ti.staggered_fv
    if not project:
        ti.Invariance_Conservation = lambda rho, rho_prev: rho      # projection switched off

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

    # inner moment-temperature loop: count iterations and record the solver's own indicator
    # sqrt(||E_new - E_old||^2 + ||T_new - T_old||^2) between successive iterates
    inner = dict(n=0, nmax_step=0, hist=[], prev=None, minE=np.nan, minE_z=np.nan, minT=np.nan, minT_z=np.nan,
                 newton_warn=0, newton_warn_step=0, neg_at=(np.nan, np.nan), neg_count=0)
    cur = dict(step=0, t=0.0, dt=np.nan)               # the step being computed (for the first-negative record)
    first_neg = {}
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
        if STOP_ON_NEG and (inner["minE"] <= 0.0 or inner["minT"] <= 0.0):
            inner["neg_at"] = (outer["n"] + 1, inner["n"])            # (outer iteration, inner iteration)
            raise Stuck("negative", f"first negative iterate: outer iteration {outer['n'] + 1}, "
                                    f"inner iteration {inner['n']} (min E_r = {inner['minE']:.3e} at z = {inner['minE_z']:.4f}, "
                                    f"min T = {inner['minT']:.3e} at z = {inner['minT_z']:.4f})")
        if inner["n"] > MAX_INNER:
            raise Stuck("inner", f"inner moment-temperature iteration did not converge in {MAX_INNER} iterations")
        return E_new, F_new, T_new
    ti.Backward_Euler_moment_temperature = counted_be_mt
    ti.moment_temp_iteration = counted_mt_it

    w, mu = quadrature.w, quadrature.mu
    rho, Er, F, T, bc = k.rho, k.Er, k.F, k.T, k.bc
    rec = {key: [] for key in ("t", "drift0", "drift1", "minEr", "minT", "Eddmin", "Eddmax", "picard", "inner")}
    t, n_step, t0 = 0.0, 0, time.time()
    stop = dict(kind="reached t_final", detail="", t=np.nan, step=np.nan, dt=np.nan)
    label = "with inv. preservation" if project else "WITHOUT inv. preservation"
    while t < T_FINAL - 1e-14:
        dt = ti.compute_dt(T, t, T_FINAL)
        cur.update(step=n_step + 1, t=t, dt=dt)
        outer["n"] = 0; outer["hist"] = []; inner["nmax_step"] = 0; inner["newton_warn_step"] = 0
        try:
            rho, Er, F, T, bc = ti.Full_Iterative_Bacward_Euler(rho, Er, F, T, bc, dt)
        except Stuck as e:
            stop.update(kind={"outer": "outer iteration cap", "inner": "inner (moment-temperature) cap",
                              "negative": "negative iterate (E_r or T <= 0)"}[e.loop],
                        detail=str(e), t=t, step=n_step + 1, dt=dt)
            # record the last (non-converged) iterate of the failing step, so the plots show it
            rec["t"].append(t + dt); rec["minEr"].append(inner["minE"]); rec["minT"].append(inner["minT"])
            for key in ("drift0", "drift1", "Eddmin", "Eddmax"):
                rec[key].append(rec[key][-1] if rec[key] else np.nan)
            rec["picard"].append(outer["n"]); rec["inner"].append(max(inner["nmax_step"], inner["n"]))
            break
        except Exception as e:
            stop.update(kind="solver error", detail=f"{type(e).__name__}: {e}", t=t, step=n_step + 1, dt=dt)
            break
        t += dt; n_step += 1
        Edd = quadrature.Eddington_Factor(rho)
        rec["t"].append(t)
        rec["drift0"].append(np.max(np.abs(w @ rho - 1.0)))
        rec["drift1"].append(np.max(np.abs((w * mu) @ rho)))
        rec["minEr"].append(np.min(Er)); rec["minT"].append(np.min(T))
        rec["Eddmin"].append(np.min(Edd)); rec["Eddmax"].append(np.max(Edd))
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
    stop.update(
        outer_its=outer["n"], outer_first=(oh[0] if oh else np.nan), outer_last=(oh[-1] if oh else np.nan),
        outer_trend=("converged" if stop["kind"] == "reached t_final" else
                     ("interrupted by the inner loop; " if stop["kind"].startswith(("inner", "negative")) else "") + trend(oh)),
        inner_its=inner["n"], inner_first=(ih[0] if ih else np.nan), inner_last=(ih[-1] if ih else np.nan),
        inner_trend=(trend(ih) if stop["kind"].startswith("inner") else
                     (f"stopped at its first negative iterate (iteration {inner['n']})" if stop["kind"].startswith("negative")
                      else "converged")),
        neg_outer=inner["neg_at"][0], neg_inner=inner["neg_at"][1], stop_on_neg=STOP_ON_NEG,
        neg_count=inner["neg_count"], first_neg_found=bool(first_neg),
        **{f"first_neg_{k}": v for k, v in first_neg.items()},
        newton_warnings=inner["newton_warn"], newton_warnings_last_step=inner["newton_warn_step"],
        inner_hist_tail=np.array(ih[-30:]), outer_hist=np.array(oh),
        iter_minE=inner["minE"], iter_minE_z=inner["minE_z"], iter_minT=inner["minT"], iter_minT_z=inner["minT_z"],
        steps=n_step, wall=time.time() - t0)
    where = "" if stop["kind"] == "reached t_final" else f" in step {stop['step']} (t = {stop['t']:.5g} -> {stop['t'] + stop['dt']:.5g})"
    print(f"  {label:>20}: {stop['kind']}{where}  ({n_step} steps completed, {stop['wall']:.1f} s)")
    out = {key: np.array(v, dtype=float) for key, v in rec.items()}
    out["reason"] = stop["kind"] + (f": {stop['detail']}" if stop["detail"] else "")
    out["stop"] = stop
    return out


# ----------------------------------------------------------------------
def stop_table(runs):
    """Table (plain text and LaTeX) of what ended each run and the state of both solver loops."""
    rows = [("", "with inv. preservation", "without inv. preservation")]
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
        ("Last iterate: min E_r (z)",       lambda s: f"{s['iter_minE']:.3e} ({s['iter_minE_z']:.3f})"),
        ("Last iterate: min T (z)",         lambda s: f"{s['iter_minT']:.3e} ({s['iter_minT_z']:.3f})"),
        ("Detail",                          lambda s: s["detail"] or "--"),
    ]
    for name, f in fields:
        rows.append((name, cell(runs["proj"], f), cell(runs["noproj"], f)))
    widths = [max(len(r[c]) for r in rows) for c in range(3)]
    text = "\n".join("  ".join(r[c].ljust(widths[c]) for c in range(3)) for r in rows)
    def esc(x):
        """Plain-text cell -> LaTeX (escape specials, typeset E_r, t_final, arrows and <=)."""
        x = (x.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
              .replace("#", r"\#").replace("$", r"\$").replace("{", r"\{").replace("}", r"\}"))
        x = x.replace("solve_T", "@ST@").replace("E_r", "@ER@").replace("t_final", "@TF@").replace("_", r"\_")
        x = x.replace("->", "@TO@").replace("<=", "@LE@").replace("+-", "@PM@")
        x = x.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
        # numbers like 2.84e-03 -> $2.84\times10^{-3}$
        x = re.sub(r"(-?\d+(?:\.\d+)?)e([+-]?)0*(\d+)",
                   lambda m: ("$" + m.group(1) + "$" if m.group(3) == "0" else
                              "$" + m.group(1) + r"\times10^{" + ("-" if m.group(2) == "-" else "") + m.group(3) + "}$"), x)
        # T and z as math symbols
        x = re.sub(r"(?<![A-Za-z$\\])T(?![A-Za-z])", "$T$", x)
        x = re.sub(r"(?<![A-Za-z$\\])z(?![A-Za-z])", "$z$", x)
        return (x.replace("@ST@", r"\texttt{solve\_T}").replace("@ER@", r"$E_r$").replace("@TF@", r"$t_{\mathrm{final}}$")
                 .replace("@TO@", r"$\to$").replace("@LE@", r"$\le$").replace("@PM@", r"$\pm$"))
    tex = [r"% Requires in the preamble: \usepackage{booktabs} and \usepackage{array}",
           r"\begin{table}[htbp]", r"  \centering", r"  \small",
           r"  \renewcommand{\arraystretch}{1.15}",
           r"  \begin{tabular}{>{\raggedright\arraybackslash}p{0.28\textwidth}"
           r">{\raggedright\arraybackslash}p{0.27\textwidth}>{\raggedright\arraybackslash}p{0.33\textwidth}}",
           r"    \toprule",
           r"    & \textbf{with inv.\ preservation} & \textbf{without inv.\ preservation} \\", r"    \midrule"]
    tex += [f"    {esc(a)} & {esc(b)} & {esc(c)} \\\\" for a, b, c in rows[1:]]
    tex += [r"    \bottomrule", r"  \end{tabular}",
            rf"  \caption{{What ended each run, with and without the invariance preservation of $\rho$ "
            rf"(Marshak wave, $\varepsilon={EPSILON:g}$, $N_z={Nz}$, $N_\mu={N_mu}$). "
            rf"Caps: {MAX_PICARD} outer and {MAX_INNER} inner iterations per step"
            + (r"; runs stopped at the first negative $E_r$ or $T$ iterate" if STOP_ON_NEG else "") + ".}",
            r"  \label{tab:invariance_stop}", r"\end{table}"]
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
    global EPSILON, Nz, N_mu, MAX_PICARD, MAX_INNER, STOP_ON_NEG
    d = np.load(path)
    STOP_ON_NEG = bool(d["stop_on_negative_iterate"]) if "stop_on_negative_iterate" in d.files else False
    EPSILON, Nz, N_mu = float(d["epsilon"]), int(d["Nz"]), int(d["N_mu"])
    MAX_PICARD = int(d["max_picard"])
    MAX_INNER = int(d["max_inner"]) if "max_inner" in d.files else MAX_INNER
    runs = {}
    for name in ("proj", "noproj"):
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


STYLE = {"proj":   dict(color="black", ls="-",  lw=1.8, label="with inv. preservation"),
         "noproj": dict(color="blue",  ls="--", lw=1.8, label="without inv. preservation")}


def _mark_stop(ax, r, y, style):
    if r["reason"] != "reached t_final" and len(r["t"]):
        ax.plot(r["t"][-1], y, "x", color=style["color"], ms=10, mew=2)


def _positivity_plot(runs, key, lin, tick_step, ylabel, title, filename):
    """min over z of a quantity vs t, both runs, on a symmetric-log axis (linear within +-lin) so that
    negative values are visible; tick_step = decades between ticks."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in runs.items():
        st = STYLE[name]
        ax.plot(r["t"], r[key], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        if len(r["t"]):
            _mark_stop(ax, r, r[key][-1], st)
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_yscale("symlog", linthresh=lin, linscale=0.5)
    lo = min(np.nanmin(r[key]) for r in runs.values() if len(r["t"]))
    hi = max(np.nanmax(r[key]) for r in runs.values() if len(r["t"]))
    e_lin = int(np.floor(np.log10(lin)))
    dec_hi = int(np.ceil(np.log10(max(hi, 10 * lin))))
    pos = [10.0 ** e for e in range(e_lin + 1, dec_hi + 1, tick_step)]
    neg = [-(10.0 ** e) for e in range(int(np.ceil(np.log10(-lo))), e_lin, -tick_step)] if lo < 0 else []
    ax.set_yticks(neg + [0.0] + pos)                       # a few readable ticks on each side of 0
    ax.set_ylim(bottom=(3.0 * lo if lo < 0 else -lin),   # room below the lowest value for the x marker
                top=10.0 * max(hi, lin))                  # no empty band above the data
    ax.set_xlabel("t"); ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9); ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout(); plt.savefig(filename); plt.close(fig)
    print(f"Plot saved to: {filename}")


def plot(runs):
    # 1) invariant drift
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in runs.items():
        st = STYLE[name]
        floor = np.finfo(float).eps                              # exact zeros cannot be drawn on a log axis
        ax.semilogy(r["t"], np.maximum(r["drift0"], floor), color=st["color"], ls=st["ls"], lw=st["lw"],
                    label=st["label"] + r", $|\int\rho\,d\mu - 1|$")
        ax.semilogy(r["t"], np.maximum(r["drift1"], floor), color=st["color"], ls=":", lw=1.4,
                    label=st["label"] + r", $|\int\mu\rho\,d\mu|$")
        if len(r["t"]):
            _mark_stop(ax, r, max(r["drift0"][-1], floor), st)
    ax.set_xlabel("t"); ax.set_ylabel("max over z")
    #ax.set_title(fr"Invariants of $\rho$, $\varepsilon={EPSILON:g}$")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout(); plt.savefig("invariance_drift.pdf"); plt.close(fig)
    print("Plot saved to: invariance_drift.pdf")

    # 2) positivity of E_r and of T (symmetric log so negative values are visible)
    _positivity_plot(runs, "minEr", T_cold ** 4, 4, r"$\min_z \, E_r$","", "invariance_positivity.pdf")
    _positivity_plot(runs, "minT", T_cold, 1, r"$\min_z \, T$", "", "invariance_positivity_T.pdf")

    # 3) Picard iterations per step
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in runs.items():
        st = STYLE[name]
        ax.plot(r["t"], r["picard"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        if len(r["t"]):
            _mark_stop(ax, r, r["picard"][-1], st)
    ax.set_xlabel("t"); ax.set_ylabel("Outer iterations per step")
    #ax.set_title(fr"Outer iterations, $\varepsilon={EPSILON:g}$ (× = run stopped)")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("invariance_picard.pdf"); plt.close(fig)
    print("Plot saved to: invariance_picard.pdf")


def summary(runs):
    if all(r.get("stop") for r in runs.values()):
        text, tex = stop_table(runs)
        print("\n--- What ended each run ---")
        print(text)
        open("invariance_stop_table.txt", "w").write(text + "\n")
        open("invariance_stop_table.tex", "w").write(tex + "\n")
        print("Table saved to: invariance_stop_table.txt, invariance_stop_table.tex")
    print("\n--- Summary ---")
    for name, r in runs.items():
        st = STYLE[name]["label"]
        if len(r["t"]) == 0:
            print(f"{st:>20}: no step completed -- {r['reason']}"); continue
        print(f"{st:>20}: {r['reason']}")
        print(f"{'':>20}  max |int rho - 1| = {r['drift0'].max():.3e},  max |int mu rho| = {r['drift1'].max():.3e}")
        print(f"{'':>20}  min E_r = {r['minEr'].min():.3e},  min T = {r['minT'].min():.3e}")
        print(f"{'':>20}  Edd range [{r['Eddmin'].min():.4f}, {r['Eddmax'].max():.4f}],  "
              f"Picard its/step: mean {r['picard'].mean():.1f}, max {int(r['picard'].max())}"
              + (f",  inner its: max {int(r['inner'].max())}" if "inner" in r and len(r["inner"]) else ""))


def parse_args():
    p = argparse.ArgumentParser(description="Effect of the invariant projection of rho (Marshak wave).")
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
        runs = {"proj": run(project=True), "noproj": run(project=False)}
        save_data(runs, a.data)
    summary(runs)
    plot(runs)