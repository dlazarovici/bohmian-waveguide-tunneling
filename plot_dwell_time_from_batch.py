#!/usr/bin/env python3
"""
plot_dwell_time_from_batch.py -- version 2.10

Dwell-time figures from the VEL_*.json files written by DWtunneling.py >= 2.1
(e.g. via batch_sigx_sweep.py).  The single-panel output <out>_top is Fig. 3 of
"Tunneling Time, Dwell Time, and Bohmian Velocity in a Classically Forbidden
Region" ("the paper"); the two-panel output adds a zoom on the unconditional
dwell time.

  (a) Mean dwell time of the trajectories that enter x > 0, versus sigma_k, with
      the narrow-band prediction, paper Eq. (18),
          tau_B = sqrt(pi/2) m / (hbar k0 sigma_k).
      A C/sigma_k fit to the points is computed and printed (for the caption) but
      not drawn: it coincides with the prediction within the line width.
  (b) Unconditional dwell time (zoomed): mean over all trajectories (with SE),
      their average over the sweep, and the Buettiker dwell time at the central
      energy.  By default this is tau_d(k0) of the one-dimensional step, paper
      Eq. (12), with kappa^2 = 2 V0 - k0^2.  --tau_d dirichlet gives the value of
      the two-level reduction with A_s = A_a (the matching condition of the
      paper, Sec. 2); --tau_d indep the one for independent channel matching.
      --show_wf adds the exact wave-function value int dt P(x>0, t).

Conventions (paper)
-------------------
Delta = E_k - V0, with V0 the step from the left transverse ground state to the
doublet average (paper, Sec. 2); kappa_pm^2 = 2(V0 -+ hbar J0) - k^2 (code units
hbar = m = 1); sigma_k = 1/(2 sigma_x) is the std of |psi_hat(k)|^2.
One-dimensional step:  tau_1d(k) = 2k / (kappa (k^2 + kappa^2)),  kappa^2 = 2 V0 - k^2.
Two-mode stationary dwell time in x > 0 (incident current k):
    A_s = A_a = 2k / (sqrt(2) (k + i kappa_bar)):
        tau_D(k)     = 2k/(k^2 + kappa_bar^2) * [1/(2 kappa_+) + 1/(2 kappa_-)]
    independent channels:
        tau_ind(k)   = (1/2k) [g_+^2/(2 kappa_+) + g_-^2/(2 kappa_-)],
                       g_pm^2 = 4k^2/(k^2 + kappa_pm^2)
Packet average: int dk p(k) tau(k) with p Gaussian of std sigma_k.

Only results from DWtunneling >= 2.1 with VEL_INTERP = 'psi' are used by default:
earlier versions interpolated the gridded velocity field, which overestimated
trajectory penetration by ~5%.  Use --allow_old to include them anyway.

Usage
-----
    python plot_dwell_time_from_batch.py batch_out --delta -0.09
    python plot_dwell_time_from_batch.py              # folder dialog; single detuning auto
Output: <out>.pdf/.png (two panels) and <out>_top.pdf/.png (panel (a) only).
Options: --tol (meV), --out NAME, --tau_d 1d|dirichlet|indep, --show_wf, --allow_old,
         --allow_mixed, --no_show

Changelog
---------
2.10 The C/sigma_k fit is no longer drawn (still computed and printed).  Black
     solid line: narrow-band prediction; black dashed line: tau_d(k0).
2.9  The Buettiker reference line is by default tau_d(k0) of the one-dimensional
     step (paper Eq. (12)) instead of the two-level value (--tau_d 1d, new
     default; "dirichlet" and "indep" give the two-level values, "paper" is kept
     as an alias of "dirichlet").  New colour scheme that does not rely on hue:
     simulation in colour (blue circles, vermillion squares, thick light-blue
     fit), analytical predictions in black (dashed: narrow-band prediction,
     dash-dotted: tau_d), so that the fit and the prediction, which coincide,
     differ by width and lightness.  Data and fit unchanged.
2.8.1  Documentation only: references to the revised paper (Fig. 3, Eq. (18),
     Secs. 2 and 6).  Figures unchanged.
2.8  Single-panel figure: y-axis starts slightly below 0 so the markers of the
     all-trajectory points (~2.8 ps) are not clipped; finer headroom steps for
     the legend placement.
2.7  Single-panel figure: legend text 7 pt (axes stay 8 pt); upright micro sign
     in the axis label; default size 8.64 x 5.0 cm (selectable with
     --top_size W,H in cm); legend-overlap check padded by the marker size.
2.6  Legend entry of the narrow-band prediction shortened to "theory"
     (the caption gives the equation reference).
2.5  Short-paper styling of the single-panel figure (<out>_top): no title;
     legend labels "trajectories entering x>0", "narrow-band prediction",
     "bar-tau_d(k0)" (no long-paper equation numbers); one-column PRA size
     (3.40 in = 8.6 cm wide) with 8 pt text, saved at exactly that size; legend
     placed automatically where it covers no data; axis labels
     "sigma_k (um^-1)" and "mean dwell time (ps)".  Same labels in
     the two-panel figure.  The tau_d(k0) line is cross-checked against the stored
     tau_d2d_dirichlet / tau_d2d_theory.  Data, fits and plotted values unchanged.
2.4  Also writes <out>_top.pdf/.png: panel (a) alone, without the zoomed panel.
2.3  Panel (a) again also shows the all-trajectory dwell times and the
     tau_d(k0) line, as in v2.0.
2.2  Panel (b) restored to the v2.0 layout: all-trajectory dwell times
     (zoomed), their mean, and the two-mode Buettiker dwell time tau_d(k0) at
     the central energy (--tau_d paper|indep).  Wave-function integral
     optional (--show_wf); packet-averaged curves only in the console table.
2.1  Rewrite for DWtunneling 2.x JSON (stored units, wave-function dwell
     integral, packet-averaged theory); A_s = A_a two-mode theory as in the
     paper; detuning given on the command line (auto if unique); version /
     VEL_INTERP filter; consistency checks across runs; legacy
     Sharoglazova-convention and unit-guessing code removed.
2.0  Paper-convention version for DWfinal.py output.
"""

__version__ = "2.10"

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

MIN_VERSION = (2, 1)
HBAR_SI, M_SI, MEV_J = 1.055e-34, 6.95e-36, 1.602e-22

# Okabe-Ito colours (distinguishable under protan/deutan/tritan vision).
# Simulation in colour (and by marker shape), analytical predictions in black
# (solid: narrow-band prediction, dashed: tau_d).
COLORS = dict(entered="#0072B2", all="#D55E00", wf="#000000",
              theory="#000000", tau_D="#000000", tau_ind="#000000")


# ----------------------------------------------------------------------------
# loading and filtering
# ----------------------------------------------------------------------------
def pick_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        d = filedialog.askdirectory(title="Folder with VEL_*.json files")
        root.destroy()
        return d or None
    except Exception:
        return None


def version_of(run):
    try:
        return tuple(int(v) for v in str(run.get("version", "0.0")).split(".")[:2])
    except ValueError:
        return (0, 0)


def load_runs(folder):
    runs = []
    for fp in sorted(glob.glob(str(Path(folder) / "VEL_*.json"))):
        try:
            with open(fp, encoding="utf-8") as fh:
                d = json.load(fh)
            d["_file"] = Path(fp).name
            runs.append(d)
        except Exception as e:
            print(f"[WARNING] cannot read {fp}: {e}")
    print(f"[LOAD] {len(runs)} JSON files in {folder}")
    return runs


def describe(run):
    """Derived quantities in code units (None if the file is unusable)."""
    try:
        k0, V0, sigx = float(run["kx0"]), float(run["V_STEP"]), float(run["sigx"])
        J0 = float(run["J0_energy"])
        uc = run["unit_conversions"]
        T0_ps, um = float(uc["time_to_ps"]), float(uc["length_to_um"])
    except (KeyError, TypeError, ValueError):
        return None
    E0_meV = HBAR_SI**2 / (M_SI * (um * 1e-6)**2) / MEV_J
    return dict(k0=k0, V0=V0, J0=J0, sigx=sigx, sigk=1.0 / (2.0 * sigx),
                Delta_meV=(0.5 * k0**2 - V0) * E0_meV, T0_ps=T0_ps, um=um,
                E0_meV=E0_meV)


def select(runs, delta, tol, allow_old):
    good, rejected = [], []
    for r in runs:
        c = describe(r)
        ver = version_of(r)
        interp = r.get("params", {}).get("VEL_INTERP", "v")
        why = None
        if c is None:
            why = "missing fields (not a DWtunneling 2.x file?)"
        elif not allow_old and (ver < MIN_VERSION or interp != "psi"):
            why = f"version {ver[0]}.{ver[1]}, VEL_INTERP={interp}"
        elif not r.get("regime_flags", {}).get("evanescent", False):
            why = "not evanescent"
        elif delta is not None and abs(c["Delta_meV"] - delta) > tol:
            why = f"Delta = {c['Delta_meV']:+.4f} meV"
        if why:
            rejected.append((r["_file"], why))
            continue
        r["_c"] = c
        good.append(r)
    for f, why in rejected:
        print(f"[SKIP] {f}: {why}")
    return good


# ----------------------------------------------------------------------------
# theory (code units, hbar = m = 1)
# ----------------------------------------------------------------------------
def kappas(k, V0, J0):
    k = np.asarray(k, float)
    kp2 = 2 * (V0 - J0) - k**2
    km2 = 2 * (V0 + J0) - k**2
    ok = (kp2 > 0) & (km2 > 0)
    return np.sqrt(np.where(ok, kp2, np.nan)), np.sqrt(np.where(ok, km2, np.nan))


def tau_1d(k, V0, J0=None):
    """Buettiker dwell time of the one-dimensional step V0*Theta(x), paper Eq. (12)."""
    k = np.asarray(k, float)
    kap2 = 2 * V0 - k**2
    kap = np.sqrt(np.where(kap2 > 0, kap2, np.nan))
    return 2 * k / (kap * (k**2 + kap**2))


def tau_dirichlet(k, V0, J0):
    kp, km = kappas(k, V0, J0)
    kb = 0.5 * (kp + km)
    return 2 * k / (k**2 + kb**2) * (0.5 / kp + 0.5 / km)


def tau_independent(k, V0, J0):
    kp, km = kappas(k, V0, J0)
    return (0.5 / k) * (4 * k**2 / (k**2 + kp**2) / (2 * kp) +
                        4 * k**2 / (k**2 + km**2) / (2 * km))


def packet_average(fun, k0, sigk, V0, J0, n=801):
    kk = k0 + sigk * np.linspace(-7, 7, n)
    w = np.exp(-(kk - k0)**2 / (2 * sigk**2))
    t = fun(kk, V0, J0)
    ok = np.isfinite(t)
    return float(np.sum(w[ok] * t[ok]) / np.sum(w[ok]))


# ----------------------------------------------------------------------------
# main analysis and figure
# ----------------------------------------------------------------------------
def collect(runs):
    rows = []
    for r in runs:
        c, ts = r["_c"], r["tunneling_speed"]
        if ts.get("units", "code") != "code":
            print(f"[SKIP] {r['_file']}: dwell times not in code units")
            continue
        f = c["T0_ps"]
        rows.append(dict(
            file=r["_file"], sigx=c["sigx"], sigk_um=c["sigk"] / c["um"], sigk=c["sigk"],
            ent=ts["dwell_time_entered_mean"] * f, ent_se=ts["dwell_time_entered_se"] * f,
            all=ts["dwell_time_all_mean"] * f, all_se=ts["dwell_time_all_se"] * f,
            wf=(ts["dwell_wf_integral"] * f) if ts.get("dwell_wf_integral") else np.nan,
            th_D=packet_average(tau_dirichlet, c["k0"], c["sigk"], c["V0"], c["J0"]) * f,
            th_I=packet_average(tau_independent, c["k0"], c["sigk"], c["V0"], c["J0"]) * f,
            still=ts.get("n_still_inside", 0),
            born=r.get("diagnostics", {}).get("born_dev", np.nan)))
    rows.sort(key=lambda d: d["sigk_um"])
    return rows


def check_common(runs, allow_mixed):
    keys = ("k0", "V0", "J0", "T0_ps", "um")
    ref = runs[0]["_c"]
    bad = False
    for r in runs[1:]:
        for k in keys:
            if abs(r["_c"][k] - ref[k]) > 1e-6 * max(abs(ref[k]), 1e-12):
                print(f"[{'WARNING' if allow_mixed else 'ERROR'}] {r['_file']}: {k} = "
                      f"{r['_c'][k]:.8g} differs from {runs[0]['_file']} ({ref[k]:.8g})")
                bad = True
    if bad and not allow_mixed:
        sys.exit("[ERROR] runs with different parameters (e.g. V_STEP) in one folder; "
                 "separate them or pass --allow_mixed")
    return ref


def make_figure(rows, ref, out_base, show, tau_d_mode="1d", show_wf=False, stored=None,
                top_size_cm=(8.64, 5.0)):
    sk = np.array([d["sigk_um"] for d in rows])
    get = lambda key: np.array([d[key] for d in rows], float)
    ent, ent_se, al, al_se, wf = (get(k) for k in ("ent", "ent_se", "all", "all_se", "wf"))
    thD, thI = get("th_D"), get("th_I")

    def model(s, C):
        return C / s
    sig = ent_se if np.all(ent_se > 0) else None
    popt, pcov = curve_fit(model, sk, ent, sigma=sig, absolute_sigma=sig is not None)
    C_fit, C_err = popt[0], float(np.sqrt(pcov[0, 0]))
    # tau = sqrt(pi/2) m/(hbar k0 sigma_k); hbar/m = um^2/T0_ps in um^2/ps, k0 in code units
    C_th = np.sqrt(np.pi / 2) * ref["T0_ps"] / (ref["k0"] * ref["um"])

    funs = {"1d": tau_1d, "dirichlet": tau_dirichlet, "indep": tau_independent}
    names = {"1d": "1D step", "dirichlet": "two-level, A_s=A_a",
             "indep": "two-level, independent"}
    taus = {m: float(f(np.array(ref["k0"]), ref["V0"], ref["J0"])) * ref["T0_ps"]
            for m, f in funs.items()}
    tau_d0 = taus[tau_d_mode]
    tau_label = r"$\tau_d(k_0)$" if tau_d_mode == "1d" else r"$\bar{\tau}_d(k_0)$"
    mean_all = float(np.mean(al))
    if stored and tau_d_mode != "1d":
        key = "tau_d2d_dirichlet" if tau_d_mode == "dirichlet" else "tau_d2d_theory"
        vals = [v.get(key) for v in stored if v.get(key) is not None]
        if vals:
            dev = max(abs(v * ref["T0_ps"] - tau_d0) for v in vals) / tau_d0
            print(f"[CHECK] tau_d(k0) line vs stored {key}: max rel. deviation {dev:.1e}")
            if dev > 1e-6:
                print("[WARNING] plotted tau_d(k0) differs from the stored value!")
    print(f"\n[PARAMETERS] Delta = {ref['Delta_meV']:+.4f} meV, V0 = {ref['V0']*ref['E0_meV']:.4f} meV, "
          f"hbar*J0 = {ref['J0']*ref['E0_meV']*1e3:.2f} ueV, k0 = {ref['k0']/ref['um']:.4f} um^-1")
    print(f"[FIT] entered: C_fit = {C_fit:.4f} +- {C_err:.4f} ps um^-1,  Eq.(18): "
          f"C = {C_th:.4f}  (ratio {C_fit/C_th:.4f})")
    print("[tau_d(k0)] " + ";  ".join(
        f"{names[m]}: {taus[m]:.4f} ps" + (" (plotted)" if m == tau_d_mode else "")
        for m in funs))
    print(f"[ALL] mean over sweep = {mean_all:.4f} ps;  mean / tau_d(k0) = {mean_all/tau_d0:.4f}")
    print(f"\n  {'sigma_k':>9} {'entered':>9} {'Eq.18':>8} {'traj all':>14} {'wf':>8} "
          f"{'traj/wf':>8} {'wf/th_D':>8} {'wf/th_I':>8} {'Born':>8}")
    for d in rows:
        print(f"  {d['sigk_um']:9.5f} {d['ent']:9.3f} {C_th/d['sigk_um']:8.3f} "
              f"{d['all']:8.4f}+-{d['all_se']:.4f} {d['wf']:8.4f} {d['all']/d['wf']:8.4f} "
              f"{d['wf']/d['th_D']:8.4f} {d['wf']/d['th_I']:8.4f} {d['born']:8.1e}")
        if d["still"]:
            print(f"    [WARNING] {d['file']}: {d['still']} trajectories still inside at t_end")

    ss = np.linspace(sk.min() * 0.9, sk.max() * 1.05, 200)

    def legend_handles(lw, ms):
        return [
            Line2D([], [], color=COLORS["entered"], marker="o", ms=ms, ls="",
                   label=r"trajectories entering $x>0$"),
            Line2D([], [], color=COLORS["all"], marker="s", ms=ms, ls="",
                   label="all trajectories"),
            Line2D([], [], color=COLORS["theory"], lw=0.8 * lw,
                   label=rf"theory: {C_th:.3f}/$\sigma_k$ ps µm$^{{-1}}$"),
            Line2D([], [], color=COLORS["tau_D"], lw=0.8 * lw, ls="--",
                   label=rf"{tau_label}: {tau_d0:.2f} ps")]

    def draw_top(a, title, journal=False):
        lw, ms, cap, s_all = (1.2, 3.5, 1.5, 12) if journal else (2, 7, 3, 45)
        a.errorbar(sk, ent, yerr=ent_se, fmt="o", ms=ms, capsize=cap, elinewidth=0.8,
                   color=COLORS["entered"], zorder=5)
        a.scatter(sk, al, marker="s", s=s_all, color=COLORS["all"], zorder=4)
        a.axhline(tau_d0, color=COLORS["tau_D"], lw=0.8 * lw, ls="--", zorder=2)
        a.plot(ss, C_th / ss, color=COLORS["theory"], lw=0.8 * lw, zorder=3)
        a.set_ylabel("mean dwell time (ps)")
        if title:
            a.set_title(title)
        a.grid(alpha=0.25, lw=0.5 if journal else 0.8)
        return a.legend(handles=legend_handles(lw, ms), loc="upper right",
                        handlelength=1.8 if journal else 2.0,
                        borderaxespad=0.3 if journal else 0.5,
                        framealpha=0.95)

    def place_legend(fig, a, leg):
        """Choose a legend position (and, if needed, extra headroom) such that the
        legend box covers none of the plotted points, error bars or curves."""
        xs_curve = np.concatenate([ss, ss, a.get_xlim()])
        ys_curve = np.concatenate([C_th / ss, C_th / ss, [tau_d0, tau_d0]])
        px = np.concatenate([sk, sk, sk, xs_curve, np.linspace(*a.get_xlim(), 50)])
        py = np.concatenate([ent + ent_se, ent - ent_se, al, ys_curve,
                             np.full(50, tau_d0)])
        cands = ["upper right", "center right", "upper center", "center", "lower left"]
        ylo, yhi = a.get_ylim()
        for extra in np.arange(1.0, 1.81, 0.05):      # smallest headroom that works
            a.set_ylim(ylo, ylo + (yhi - ylo) * extra)
            for loc in cands:
                leg.set_loc(loc)
                fig.canvas.draw()
                # compare in display coordinates, legend box padded by the marker size
                bb = leg.get_window_extent()
                pad = 5.0 * fig.dpi / 72.0
                d = a.transData.transform(np.column_stack([px, py]))
                inside = ((d[:, 0] >= bb.x0 - pad) & (d[:, 0] <= bb.x1 + pad) &
                          (d[:, 1] >= bb.y0 - pad) & (d[:, 1] <= bb.y1 + pad))
                if not inside.any():
                    print(f"[LEGEND] loc='{loc}', y-range x{extra:.2f}: no overlap with data")
                    return
        print("[WARNING] could not place the legend without overlap; check the figure")

    def save(fig, base):
        for ext, kw in ((".pdf", {}), (".png", {"dpi": 300})):
            fig.savefig(str(base) + ext, bbox_inches="tight", **kw)
            print(f"[SAVED] {base}{ext}")

    # single-panel version for the short paper: one PRA column (8.6 cm), 8 pt text,
    # saved at exactly this size (no bbox trimming) so it is included 1:1.
    rc = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
          "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
          "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
          "legend.handletextpad": 0.5, "legend.labelspacing": 0.3,
          "legend.borderpad": 0.35, "pdf.fonttype": 42,   # TrueType, not Type 3
          "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}  # ships with matplotlib
    with plt.rc_context(rc):
        fig1, a1 = plt.subplots(figsize=(top_size_cm[0] / 2.54, top_size_cm[1] / 2.54),
                                layout="constrained")
        leg = draw_top(a1, None, journal=True)
        a1.set_xlabel(r"$\sigma_k$ (µm$^{-1}$)")      # upright micro sign (APS style)
        a1.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        y_top = a1.get_ylim()[1]
        a1.set_ylim(-0.04 * y_top, y_top)     # small offset: markers at ~2.8 ps not clipped
        place_legend(fig1, a1, leg)
        for ext, kw in ((".pdf", {}), (".png", {"dpi": 600})):
            fig1.savefig(str(out_base) + "_top" + ext, **kw)
            print(f"[SAVED] {out_base}_top{ext}  ({fig1.get_size_inches()[0]*2.54:.2f} cm wide)")

    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                               gridspec_kw={"hspace": 0.12})
    draw_top(a, r"(a) Dwell time vs $\sigma_k$")

    b.errorbar(sk, al, yerr=al_se, fmt="s", ms=7, capsize=3, color=COLORS["all"],
               label="all trajectories", zorder=5)
    b.axhline(mean_all, color="dimgray", lw=2, label=f"mean: {mean_all:.3f} ps")
    b.axhline(tau_d0, color=COLORS["tau_D"], lw=1.6, ls="--",
              label=rf"{tau_label}: {tau_d0:.3f} ps")
    yv = list(al - al_se) + list(al + al_se) + [tau_d0]
    if show_wf:
        b.plot(sk, wf, "x", ms=9, mew=2, color=COLORS["wf"],
               label=r"wave function $\int dt\,P(x>0,t)$", zorder=6)
        yv += list(wf)
    pad = 0.3 * (max(yv) - min(yv)) or 0.1
    b.set_ylim(min(yv) - pad, max(yv) + pad)
    b.set_xlabel(r"$\sigma_k$ (µm$^{-1}$)")
    b.set_ylabel("mean dwell time (ps)")
    b.set_title(r"(b) All trajectories (zoomed)")
    b.legend(loc="best")
    b.grid(alpha=0.25)
    save(fig, out_base)
    if show and "agg" not in matplotlib.get_backend().lower():
        plt.show()


def main():
    ap = argparse.ArgumentParser(description="Dwell-time plot, Fig. 3 of the paper (v" + __version__ + ")")
    ap.add_argument("folder", nargs="?", default=None)
    ap.add_argument("--delta", type=float, default=None,
                    help="detuning in meV (paper convention); default: the unique one present")
    ap.add_argument("--tol", type=float, default=0.002, help="detuning tolerance (meV)")
    ap.add_argument("--out", default="dwell_time_analysis")
    ap.add_argument("--allow_old", action="store_true",
                    help="include results from DWtunneling < 2.1 / VEL_INTERP='v'")
    ap.add_argument("--allow_mixed", action="store_true",
                    help="allow runs with different k0/V0/J0 (theory uses the first run)")
    ap.add_argument("--tau_d", choices=("1d", "dirichlet", "indep", "paper"), default="1d",
                    help="Buettiker reference: 1d = one-dimensional step, paper Eq. (12) "
                         "(default); dirichlet = two-level value with A_s=A_a "
                         "('paper' is an alias); indep = two-level, independent matching")
    ap.add_argument("--show_wf", action="store_true",
                    help="also plot the exact wave-function dwell integral in (b)")
    ap.add_argument("--top_size", default="8.64,5.0",
                    help="width,height in cm of the single-panel figure (default one PRA column)")
    ap.add_argument("--no_show", action="store_true")
    args = ap.parse_args()

    folder = args.folder or pick_folder() or "batch_out"
    if not Path(folder).is_dir():
        sys.exit(f"[ERROR] folder not found: {folder}")
    runs = select(load_runs(folder), args.delta, args.tol, args.allow_old)
    if args.delta is None and runs:
        dets = sorted({round(r["_c"]["Delta_meV"], 3) for r in runs})
        if len(dets) > 1:
            sys.exit(f"[ERROR] several detunings present {dets} meV; choose one with --delta")
    if len(runs) < 3:
        sys.exit(f"[ERROR] need at least 3 usable runs, found {len(runs)}")
    ref = check_common(runs, args.allow_mixed)
    rows = collect(runs)
    make_figure(rows, ref, Path(folder) / args.out, not args.no_show,
                tau_d_mode="dirichlet" if args.tau_d == "paper" else args.tau_d,
                show_wf=args.show_wf,
                stored=[r["tunneling_speed"] for r in runs],
                top_size_cm=tuple(float(v) for v in args.top_size.split(",")))


if __name__ == "__main__":
    main()
