"""
DWtunneling.py -- version 2.1.1

Split-step (GPU/CuPy, NumPy fallback) simulation of a Gaussian wave packet
impinging on a potential step in a coupled double-well waveguide, with Bohmian
trajectories, dwell-time statistics and transverse-mode diagnostics.

Accompanies
    C. Beck, S. Goldstein, D. Lazarovici, R. Tumulka, N. Zanghi,
    "Tunneling Time, Dwell Time, and Bohmian Velocity in a Classically
    Forbidden Region"
and its extended companion paper, arXiv:2607.00100 ("Velocity of a Quantum
Particle in a Classically Forbidden Region"), a response to Sharoglazova et
al., Nature 643, 67 (2025).  Equation and section numbers below refer to the
first of these papers ("the paper").

Repository: https://github.com/dlazarovici/bohmian-waveguide-tunneling

Model (paper, Eq. (1))
----------------------
x < 0 : harmonic guide 2*mu*y0^2*(y - y0)^2 centred at y = +y0 (the "main"
        waveguide).
x > 0 : step V_STEP plus quartic double well 0.5*mu*(y^2 - y0^2)^2.
The paper imposes the condition (1/2)*hbar*omega = E_bar (harmonic ground-state
energy = doublet average, Sec. 2) by tuning the harmonic coefficient.  The code
uses the same coefficient MU on both sides and instead adds the constant
delta_y (about 30 ueV) to the double well, which has the same effect on the
longitudinal dynamics and leaves J0 unchanged (paper, Appendix A).
Detuning Delta = E_k - V0 (the quantity called Delta in Sharoglazova et al.);
the evanescent regime is Delta < -hbar*J0, the propagating regime
Delta > +hbar*J0.  The internal regime label for the latter is "propagative".

Units and correspondence with the paper
---------------------------------------
Code units hbar = m = 1 with length unit L0 = y0_exp / Y0.  For the defaults
(Y0 = 5, y0_exp = 10 um, m = 6.95e-36 kg):
    L0 = 2 um,   E0 = hbar^2/(m L0^2) = 2.50 meV,   T0 = hbar/E0 = 0.264 ps.
    V_STEP = 0.2048        ->  V0 = 0.512 meV measured from the doublet average
                               (0.538 meV in the convention of Sharoglazova et al.)
    MU = 4.36e-4, Y0 = 5   ->  hbar*omega = 0.522 meV, hbar*J0 = 26.3 ueV
    SIGX                   ->  sigma_k = 1/(2 SIGX) (std of |psi_hat(k)|^2);
                               SIGX = 100 is sigma_k = 2.5e-3 / um
    kappa_s, kappa_a       ->  kappa_+, kappa_- of Eq. (6)
    prescription "dirichlet" (A_s = A_a) is the matching condition of Sec. 2;
    tau_d "dirichlet"      ->  the two-dimensional Buettiker dwell time
                               tau_bar_d(k0) of Sec. 6 and Fig. 3
    tau_ent_th             ->  tau_B of Eq. (18)

Numerical conventions
---------------------
* Step-aligned grid: x = 0 is a cell boundary.  Cells i >= i0 have x > 0, the
  potential step acts on exactly those cells, and the region "x > 0" is the
  same for the wave-function dwell integral, the trajectory dwell time and the
  theory.
* Initial state: Gaussian in k with std sigma_k = 1/(2 sigma_x), centred at x0,
  optionally pre-chirped by exp(+i (k-k0)^2 T/2), T = |x0|/k0, so that the free
  quadratic phase accumulated on the way to the step is cancelled.  The state is
  then (up to ~theta''(k0) sigma_k^2) real at the turning time t*, i.e. it is the
  paper's packet (real coefficients on real stationary states, Eq. (14)).
* Propagation: second-order (Strang) split-operator Fourier method.
* Trajectory integrator: midpoint rule with the velocity field linearly
  interpolated in time between t_n and t_{n+1} (second order in dt).
* Velocity: psi and grad psi (spectral derivatives) are interpolated to the
  particle and v = Im(psi* grad psi)/|psi|^2 is formed there (VEL_INTERP='psi').
  Optional regularisations (density cut, percentile clip, spectral low-pass)
  are switches and every use is counted per trajectory.
* Per-trajectory quantities (dwell, entry/exit/turnaround times, maximal depth,
  migration time, path length) are accumulated on the device every step;
  full paths are stored only for a small plotting subset.
* Absorbers sit far from all physical density.  In the evanescent regime the
  right absorber (default x > 110) only removes the small above-barrier
  grid-scale noise generated at the sharp step, which would otherwise wrap
  around the periodic domain; the evanescent tail there is ~e^-45.  The left
  absorber is a safety net.  Absorbed norm and boundary densities are reported.

Running
-------
Interactive (Spyder): edit PARAMS below and run.
Command line / batch worker:
    python DWtunneling.py --DETUNING_MEV -0.09 --SIGX 100 --N_TRAJ 1000000 \
        --OUTDIR batch_out --RUN_TAG sigx=100
  -> batch_out/VEL_sigx=100.json (read by plot_dwell_time_from_batch.py),
     batch_out/sigx=100/data.npz, summary.txt and figures.
Re-make figures from saved data:   python DWtunneling.py --REPLOT path/to/data.npz
Any PARAMS key can be given as --KEY value.  NX (NY) takes precedence over
DX (DY); pass --NX 0 (--NY 0) to set the grid by DX (DY).

Runs used in the paper (10^6 trajectories unless stated; SEED 42)
-----------------------------------------------------------------
Fig. 2(a), propagating:   --DETUNING_MEV 0.15  --SIGX 100 --NX 8192 --NY 1024
Fig. 2(b), evanescent:    --DETUNING_MEV -0.07 --SIGX 100 --NX 4096 --NY 512
    (figure F2_migration_histogram of each run)
Fig. 3, dwell-time sweep: --DETUNING_MEV -0.09 --NX 0 --DX 0.35 --NY 512
    --N_TRAJ 300000, one run per SIGX = 60, 70, ..., 140 (batch_sigx_sweep.py),
    plotted with plot_dwell_time_from_batch.py.
A million trajectories on these grids need a GPU; the NumPy backend is meant
for small test runs (reduce NX, NY, N_TRAJ).

Requires numpy >= 2.0, scipy, matplotlib; cupy for GPU (falls back to NumPy).

The code was written with the assistance of Claude Opus (Anthropic) and
validated by D. Lazarovici through the checks described in Appendix A of the
paper.

Changelog
---------
2.1.1  Documentation release accompanying the revised paper; no change to the
     simulation, the saved data or the figures.  Header and comments refer to
     the revised paper (title, equation numbers, units, runs used).  The
     summary and the batch JSON additionally give the penetration probability
     for the matching condition of the paper (A_s = A_a).  Removed two unused
     constants.
2.1  Trajectory velocities from bilinearly interpolated psi and grad psi
     (VEL_INTERP='psi', default) instead of the interpolated gridded j/rho.
     Interpolating j/rho, which is sharply peaked near the near-nodes of the
     standing wave in front of the step, broke equivariance: trajectories
     over-penetrated by ~5% (sigma_x=100, Delta=-0.09 meV, dx=0.36), independent
     of dt.  'v' reproduces the old behaviour.
2.0  Rewrite.  Removed: CN-ADI propagator, alternative velocity methods,
     adaptive substeps, plane-wave injection, video/live animation/web frames,
     T/R analytics, time-averaging windows, unused analysis blocks.  Added:
     step-aligned grid, pre-chirp, unclamped Born sampling and front-band
     seeding, second-order trajectory integrator, device-side per-trajectory
     accumulators, mode projections, P(x>0,t) and Born-check series, psi(t*)
     capture and realness defect, regularisation counters, boundary/absorber
     monitors, automatic domain and run length, Fourier transverse eigenmodes,
     Dirichlet-prescription dwell theory, packet-averaged theory, --REPLOT.
1.1  Web-frame export.
1.0  Build used for the figures of the first submitted manuscript.
"""

__version__ = "2.1.1"

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.fft import next_fast_len
from scipy.special import erfc

try:
    from tqdm import tqdm
except ImportError:                                   # pragma: no cover
    def tqdm(it, **kw):
        n = len(it)
        t0 = time.time()
        for i, v in enumerate(it):
            if i and i % max(1, n // 10) == 0:
                el = time.time() - t0
                print(f"  {100*i/n:3.0f}%  elapsed {el/60:.1f} min, "
                      f"remaining ~{el*(n-i)/i/60:.1f} min", flush=True)
            yield v


# =============================================================================
# PARAMETERS  (interactive defaults; every key can be overridden as --KEY value)
# =============================================================================
PARAMS = dict(
    # --- physics -------------------------------------------------------------
    DETUNING_MEV=-0.07,     # Delta = E_k - V0 in meV (ignored if KX0 is given)
    KX0=None,               # incident wave number (code units); overrides detuning
    V_STEP=0.2048,          # step height V0 (code units) = 0.512 meV above the doublet average
    MU=4.36e-4,             # quartic double-well coefficient
    Y0=5.0,                 # transverse well position (code units)
    SIGX=100.0,             # std of |psi(x)|^2 of the initial packet
    X0=None,                # initial centre; None -> -FRONT_MARGIN*SIGX
    FRONT_MARGIN=5.5,       # distance of x0 from the step in units of SIGX
    CHIRP=True,             # pre-chirp so that psi(t*) is real
    T_CHIRP=None,           # focusing time; None -> |x0|/kx0
    STEP_W=0.0,             # 0: sharp step; >0: tanh step of this fixed width
    # --- grid and time ---------------------------------------------------------
    DX=0.17,                # target dx (ignored if NX given)
    NX=8192,
    DY=0.08,                # target dy (ignored if NY given)
    NY=1024,
    Y_HALF=20.0,            # y in [-Y_HALF, Y_HALF]
    X_MIN=None,             # None -> automatic
    X_MAX=None,             # None -> 150 (evanescent) / 650 (otherwise)
    DT=0.01,
    T_END=None,             # None -> automatic
    T_AFTER_FACTOR=2.0,     # evanescent: T_END = T + factor * tau_entered
    # --- absorbers -------------------------------------------------------------
    ABS_LEFT=50.0,          # width of left absorber (0: none)
    ABS_RIGHT=None,         # None -> 40 (evanescent) / 75 (otherwise)
    ABS_DEPTH=20.0,         # amplitude e-folds for a packet crossing at speed kx0
    # --- velocity field --------------------------------------------------------
    VEL_CUT=1e-10,          # v = 0 where rho < VEL_CUT * rho_max (0: off)
    VEL_CLIP=0.0,           # >0: clip |v| at VEL_CLIP x 95th percentile (0: off)
    VEL_FILTER=0.0,         # >0: low-pass psi for the velocity at this fraction of Nyquist
    VEL_INTERP="psi",       # 'psi': interpolate psi and grad psi to the particle, then j/rho;
                            # 'v'  : interpolate the gridded velocity field (v1 behaviour)
    # --- trajectories ----------------------------------------------------------
    N_TRAJ=1000000,
    SEED=42,
    SEED_MODE="born",       # 'born' (full |psi|^2) or 'front' (|psi|^2 on the front tail)
    FRONT_FRAC=0.003,       # 'front': probability mass of the seeded tail
    N_HIST=10000,            # trajectories whose full paths are stored
    HIST_STRIDE=20,
    MIG_Y=0.0,              # migration / auxiliary-guide boundary in y
    # --- accumulation and output -----------------------------------------------
    MODE_STRIDE=5,          # stride for time-integrated density and mode weights
    MON_STRIDE=100,         # stride for boundary monitors
    X_ROI=None,             # right end of plotted region; None -> automatic
    OUTDIR="runs",
    RUN_TAG=None,
    SAVE_PSI_STAR=False,    # save psi(t*) (complex64) in the NPZ
    FIGS=True,
    CPU=False,              # force NumPy backend
    DEVICE=None,            # CUDA device index
    REPLOT=None,            # path to data.npz: only re-make figures
)

_TYPES = dict(KX0=float, X0=float, T_CHIRP=float, NX=int, NY=int, X_MIN=float,
              X_MAX=float, T_END=float, ABS_RIGHT=float, X_ROI=float,
              RUN_TAG=str, DEVICE=int, REPLOT=str)


def _str2bool(s):
    if isinstance(s, bool):
        return s
    if s.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if s.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"not a boolean: {s}")


def parse_params():
    p = dict(PARAMS)
    if __name__ == "__main__" and len(sys.argv) > 1:
        ap = argparse.ArgumentParser(description="DWtunneling v" + __version__)
        for k, v in PARAMS.items():
            if isinstance(v, bool):
                typ = _str2bool
            elif v is None:
                typ = _TYPES.get(k, float)
            else:
                typ = type(v)
            ap.add_argument("--" + k, type=typ, default=None)
        # accept the v1 lower-case flags (--sigx, --outdir, --run_tag, ...) and drop
        # v1 switches that no longer exist, so batch_sigx_sweep.py keeps working
        legacy = {"--traj", "--no_anim", "--no_video", "--web_frames", "--no_save_npz"}
        argv = []
        for tok in sys.argv[1:]:
            if tok in legacy:
                continue
            if tok.startswith("--"):
                key, eq, val = tok[2:].partition("=")
                tok = "--" + key.upper() + eq + val
            argv.append(tok)
        args, unknown = ap.parse_known_args(argv)
        if unknown:
            print(f"[WARN] ignoring unknown arguments: {unknown}")
        for k in PARAMS:
            val = getattr(args, k)
            if val is not None:
                p[k] = val
    return p


# =============================================================================
# UNITS
# =============================================================================
HBAR_SI = 1.055e-34
M_SI = 6.95e-36           # photon effective mass (kg)
Y0_EXP = 10e-6            # experimental transverse well position (m)
MEV = 1.602e-22           # J per meV


def unit_system(y0):
    L0 = Y0_EXP / y0
    E0 = HBAR_SI**2 / (M_SI * L0**2)
    T0 = HBAR_SI / E0
    return dict(L0=L0, E0=E0, T0=T0, um=L0 * 1e6, ps=T0 * 1e12,
                meV=E0 / MEV, ueV=E0 / (MEV * 1e-3),
                kms=(HBAR_SI / M_SI) / L0 * 1e-3)   # code velocity -> km/s


# =============================================================================
# BACKEND
# =============================================================================
def select_backend(force_cpu, device):
    if not force_cpu:
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            if device is not None:
                cp.cuda.Device(int(device)).use()
            return cp, True
        except Exception as e:                       # pragma: no cover
            print(f"[BACKEND] CuPy unavailable ({type(e).__name__}); using NumPy")
    return np, False


# =============================================================================
# TRANSVERSE MODES (Fourier Hamiltonian on the y-grid, consistent with the
# spectral kinetic propagator)
# =============================================================================
def transverse_modes(y, V, n_modes):
    Ny = y.size
    dy = y[1] - y[0]
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    c = np.real(np.fft.ifft(0.5 * ky**2))
    idx = (np.arange(Ny)[:, None] - np.arange(Ny)[None, :]) % Ny
    H = c[idx] + np.diag(V)
    E, U = eigh(H, subset_by_index=[0, n_modes - 1])
    U = U / np.sqrt(dy)                               # normalise: sum |u|^2 dy = 1
    for n in range(n_modes):                          # fix sign: positive at y0 side
        j = np.argmax(np.abs(U[:, n]) * (y > 0))
        if U[j, n] < 0:
            U[:, n] *= -1
    return E, U


# =============================================================================
# THEORY (two-mode reduction)
# =============================================================================
def kappas(k, th):
    """Decay constants of the symmetric (ground) and antisymmetric doublet modes
    at incident wave number k; NaN where a channel is open."""
    k = np.asarray(k, float)
    d0 = th["V"] + th["E0R"] - th["Ey"] - 0.5 * k**2
    d1 = th["V"] + th["E1R"] - th["Ey"] - 0.5 * k**2
    ks = np.where(d0 > 0, np.sqrt(np.abs(2 * d0)), np.nan)
    ka = np.where(d1 > 0, np.sqrt(np.abs(2 * d1)), np.nan)
    return ks, ka


def amplitudes(k, th, prescription):
    """Doublet amplitudes A_s, A_a for unit incident amplitude in the main guide.
    'dirichlet': the matching condition of the paper (Sec. 2): the auxiliary-
                 guide component vanishes at x = 0 (A_s = A_a) and only the
                 main-guide component is matched (decay constant kappa_bar).
    'indep'    : each doublet component matched separately; not used in the
                 paper, kept for comparison."""
    ks, ka = kappas(k, th)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _amps(k, ks, ka, prescription)


def _amps(k, ks, ka, prescription):
    if prescription == "indep":
        As = (1 / np.sqrt(2)) * 2 * k / (k + 1j * ks)
        Aa = (1 / np.sqrt(2)) * 2 * k / (k + 1j * ka)
    else:
        kb = 0.5 * (ks + ka)
        As = Aa = (1 / np.sqrt(2)) * 2 * k / (k + 1j * kb)
    return As, Aa, ks, ka


def tau_dwell(k, th, prescription):
    """Stationary dwell time in x > 0 (Buettiker), incident current hbar k/m."""
    As, Aa, ks, ka = amplitudes(k, th, prescription)
    return (np.abs(As)**2 / (2 * ks) + np.abs(Aa)**2 / (2 * ka)) / k


def tau_dwell_packet(k0, sigk, th, prescription, n=801):
    kk = k0 + sigk * np.linspace(-7, 7, n)
    w = np.exp(-(kk - k0)**2 / (2 * sigk**2))
    tau = tau_dwell(kk, th, prescription)
    ok = np.isfinite(tau)
    return float(np.sum(w[ok] * tau[ok]) / np.sum(w)), float(np.sum(w[~ok]) / np.sum(w))


def packet_profiles(x, k0, sigk, th, prescription, n=401):
    """Time-integrated weights int dt |<chi|psi(x,t)>|^2 for x > 0 predicted by the
    two-mode reduction for a packet with |psi_hat(k)|^2 Gaussian (std sigk), using
    int dt |psi|^2 = int dk p(k) |phi_k(x)|^2 / k (unit incident amplitude).
    Returns dict with symmetric/antisymmetric mode weights and lower/upper-guide
    weights (lower guide = (chi_s - chi_a)/sqrt 2)."""
    kk = k0 + sigk * np.linspace(-7, 7, n)
    p = np.exp(-(kk - k0)**2 / (2 * sigk**2))
    As, Aa, ks, ka = amplitudes(kk, th, prescription)
    ok = np.isfinite(ks) & np.isfinite(ka)
    p = p / p.sum()
    out = dict(s=0.0, a=0.0, low=0.0, up=0.0)
    for j in np.where(ok)[0]:
        es = As[j] * np.exp(-ks[j] * x)
        ea = Aa[j] * np.exp(-ka[j] * x)
        wk = p[j] / kk[j]
        out["s"] = out["s"] + wk * np.abs(es)**2
        out["a"] = out["a"] + wk * np.abs(ea)**2
        out["low"] = out["low"] + wk * 0.5 * np.abs(es - ea)**2
        out["up"] = out["up"] + wk * 0.5 * np.abs(es + ea)**2
    out["dropped_weight"] = float(1 - p[ok].sum())
    return out


# =============================================================================
# SIMULATION
# =============================================================================
def run(P):
    t_wall = time.time()
    xp, on_gpu = select_backend(P["CPU"], P["DEVICE"])
    U = unit_system(P["Y0"])
    rng = np.random.default_rng(int(P["SEED"]))

    print("=" * 72)
    print(f"DWtunneling v{__version__}   backend: {'CuPy (GPU)' if on_gpu else 'NumPy (CPU)'}")
    print("=" * 72)

    # ---------------- y-grid and transverse modes ----------------------------
    YH = float(P["Y_HALF"])
    Ny = int(P["NY"]) if P["NY"] else next_fast_len(int(math.ceil(2 * YH / P["DY"])))
    dy = 2 * YH / Ny
    y = (np.arange(Ny) - Ny / 2 + 0.5) * dy
    y0, mu, V0 = float(P["Y0"]), float(P["MU"]), float(P["V_STEP"])
    omega0 = 2 * y0 * np.sqrt(mu)
    VL_y = 0.5 * omega0**2 * (y - y0)**2
    VR_y = 0.5 * mu * (y**2 - y0**2)**2
    EL, chiL = transverse_modes(y, VL_y, 2)
    ER, chiR = transverse_modes(y, VR_y, 4)
    Ey = EL[0]
    delta_y = Ey - 0.5 * (ER[0] + ER[1])               # (1/2) hbar omega = E_bar, Sec. 2
    ER = ER + delta_y
    VR_y = VR_y + delta_y
    J0 = 0.5 * (ER[1] - ER[0])
    th = dict(V=V0, E0R=ER[0], E1R=ER[1], Ey=Ey)

    # ---------------- incident energy and regime ------------------------------
    if P["KX0"] is not None:
        k0 = float(P["KX0"])
        Delta = 0.5 * k0**2 - V0
    else:
        Delta = P["DETUNING_MEV"] / U["meV"]
        if Delta + V0 <= 0:
            raise ValueError("Delta + V_STEP must be positive")
        k0 = float(np.sqrt(2 * (Delta + V0)))
    sigx = float(P["SIGX"])
    sigk = 1.0 / (2.0 * sigx)
    d0 = V0 + ER[0] - Ey - 0.5 * k0**2                  # = -Delta - J0
    d1 = V0 + ER[1] - Ey - 0.5 * k0**2                  # = -Delta + J0
    evan = (d0 > 0) and (d1 > 0)
    prop = (d0 <= 0) and (d1 <= 0)
    regime = "evanescent" if evan else ("propagative" if prop else "mixed")
    kc = float(np.sqrt(2 * (V0 + ER[0] - Ey)))         # threshold of channel s
    w_above = float(0.5 * erfc((kc - k0) / (np.sqrt(2) * sigk)))
    kL1 = 2 * (EL[1] - Ey) - k0**2                     # left first-excited channel
    print(f"[MODES] dy={dy:.4f} Ny={Ny}  hbar*omega0={omega0*U['meV']:.4f} meV  "
          f"hbar*J0={J0*U['ueV']:.2f} ueV  delta_y={delta_y*U['ueV']:.2f} ueV")
    print(f"[ENERGY] Delta={Delta*U['meV']:+.4f} meV  kx0={k0:.6f}  sigma_k={sigk:.3e}  "
          f"regime={regime}")
    print(f"[CHECK] d0={d0:.6f} must equal -Delta-hbar*J0={-Delta-J0:.6f}")
    print(f"[CHECK] spectral weight above channel threshold k_c={kc:.4f}: {w_above:.2e}")
    print(f"[CHECK] left first-excited channel "
          f"{'OPEN' if kL1 < 0 else 'closed'} (kappa_L1={np.sqrt(max(kL1, 0)):.3f})")
    if evan and w_above > 1e-6:
        print("[WARN] non-negligible spectral weight above threshold: reflection not complete")

    ks0, ka0 = (float(v) for v in kappas(k0, th)) if evan else (np.nan, np.nan)
    Xeq = 1.0 / (ka0 - ks0) if evan else np.nan
    tau_ent_th = float(np.sqrt(np.pi / 2) / (k0 * sigk))           # tau_B, Eq. (18)
    if evan:
        tau_i = float(tau_dwell(k0, th, "indep"))
        tau_D = float(tau_dwell(k0, th, "dirichlet"))
        tau_i_av, _ = tau_dwell_packet(k0, sigk, th, "indep")
        tau_D_av, _ = tau_dwell_packet(k0, sigk, th, "dirichlet")
        Ppen_th = tau_i_av * k0 / (sigx * np.sqrt(2 * np.pi))
    else:
        tau_i = tau_D = tau_i_av = tau_D_av = Ppen_th = np.nan

    # ---------------- packet placement, run length, x-domain ------------------
    x0 = float(P["X0"]) if P["X0"] is not None else -float(P["FRONT_MARGIN"]) * sigx
    T_focus = float(P["T_CHIRP"]) if P["T_CHIRP"] is not None else abs(x0) / k0
    dt = float(P["DT"])
    abs_R = float(P["ABS_RIGHT"]) if P["ABS_RIGHT"] is not None else (40.0 if evan else 75.0)
    abs_L = float(P["ABS_LEFT"])
    x_max_req = float(P["X_MAX"]) if P["X_MAX"] is not None else (150.0 if evan else 650.0)
    if P["T_END"] is not None:
        T_end = float(P["T_END"])
    elif evan:
        T_end = T_focus + float(P["T_AFTER_FACTOR"]) * tau_ent_th
    else:
        T_end = T_focus + (x_max_req - abs_R) / k0 + 3 * sigx / k0
    n_steps = int(math.ceil(T_end / dt))
    T_end = n_steps * dt
    back = max(abs(x0) + 7 * sigx, k0 * max(T_end - T_focus, 0) + 7 * sigx)
    x_min_req = float(P["X_MIN"]) if P["X_MIN"] is not None else -(back + abs_L + 10.0)

    # ---------------- step-aligned x-grid --------------------------------------
    if P["NX"]:
        Nx = int(P["NX"])
        dx = (x_max_req - x_min_req) / Nx
    else:
        dx = float(P["DX"])
        Nx = next_fast_len(int(math.ceil((x_max_req - x_min_req) / dx)))
    i0 = Nx - int(math.ceil(x_max_req / dx))
    x = (np.arange(Nx) - i0 + 0.5) * dx               # x[i0-1] = -dx/2, x[i0] = +dx/2
    x_min, x_max = x[0] - dx / 2, x[-1] + dx / 2
    X_ROI = float(P["X_ROI"]) if P["X_ROI"] is not None else (
        min(x_max - abs_R - 5, max(40.0, 3 * Xeq)) if evan else x_max - abs_R)
    kxmax, kymax = np.pi / dx, np.pi / dy
    print(f"[GRID] Nx={Nx} dx={dx:.4f} x=[{x_min:.1f},{x_max:.1f}]  Ny={Ny} dy={dy:.4f}  "
          f"({Nx*Ny/1e6:.1f} M points)")
    print(f"[TIME] dt={dt}  n_steps={n_steps}  T_end={T_end:.1f}  T_focus={T_focus:.1f}  "
          f"kmax^2 dt/2: x {0.5*kxmax**2*dt:.2f}, y {0.5*kymax**2*dt:.2f} rad")
    print(f"[PACKET] x0={x0:.1f} sigx={sigx}  chirp={'on' if P['CHIRP'] else 'off'}  "
          f"absorbers L={abs_L} R={abs_R}")
    if evan:
        print(f"[THEORY] kappa_s={ks0:.5f} kappa_a={ka0:.5f}  X_eq=1/dkappa={Xeq:.2f}  "
              f"tau_d(k0): indep {tau_i:.4f}, dirichlet {tau_D:.4f}  "
              f"packet-avg: {tau_i_av:.4f} / {tau_D_av:.4f}  tau_B Eq.(18) {tau_ent_th:.2f}  "
              f"P_pen~{Ppen_th:.4f}")

    # ---------------- initial state (pre-chirped Gaussian) ---------------------
    kx_h = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    a = np.exp(-(kx_h - k0)**2 / (4 * sigk**2) - 1j * kx_h * x0)
    if P["CHIRP"]:
        a = a * np.exp(0.5j * (kx_h - k0)**2 * T_focus)
    psi_x = Nx * np.fft.ifft(a * np.exp(1j * kx_h * x[0]))
    psi_x /= np.sqrt(np.sum(np.abs(psi_x)**2) * dx)
    rho_x0 = np.abs(psi_x)**2
    P_init = float(np.sum(rho_x0[i0:]) * dx)
    edge0 = float(max(rho_x0[:5].max(), rho_x0[-5:].max()) / rho_x0.max())
    print(f"[INIT] P(x>0, t=0) = {P_init:.2e}   (vs P_pen ~ {Ppen_th:.3e})   "
          f"edge density / max = {edge0:.1e}")

    # ---------------- trajectory seeding --------------------------------------
    N = int(P["N_TRAJ"])
    cdf_x = np.concatenate([[0.0], np.cumsum(rho_x0) * dx])
    cdf_x /= cdf_x[-1]
    xe = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    if P["SEED_MODE"] == "front":
        u_lo = 1.0 - float(P["FRONT_FRAC"])
        w_seed = float(P["FRONT_FRAC"])
    else:
        u_lo, w_seed = 0.0, 1.0
    Xs = np.interp(rng.uniform(u_lo, 1.0, N), cdf_x, xe)
    q_front = float(np.interp(u_lo, cdf_x, xe))
    rho_y0 = np.abs(chiL[:, 0])**2
    cdf_y = np.concatenate([[0.0], np.cumsum(rho_y0) * dy])
    cdf_y /= cdf_y[-1]
    ye = np.concatenate([y - dy / 2, [y[-1] + dy / 2]])
    Ys = np.interp(rng.uniform(0, 1, N), cdf_y, ye)
    print(f"[SEED] {N} trajectories, mode={P['SEED_MODE']} (weight {w_seed}), "
          f"x in [{Xs.min():.1f}, {Xs.max():.1f}]")

    # plotting subset: random among the trajectories most likely to penetrate
    n_hist = min(int(P["N_HIST"]), N)
    if evan and P["SEED_MODE"] == "born":
        f_c = min(1.0, 2.0 * Ppen_th)
        cand = np.argsort(Xs)[-max(n_hist, int(f_c * N)):]
    else:
        cand = np.arange(N)
    hist_idx = np.sort(rng.choice(cand, size=n_hist, replace=False))

    # ---------------- device arrays -------------------------------------------
    c128 = xp.complex128
    xd, yd = xp.asarray(x), xp.asarray(y)
    psi = xp.asarray(np.outer(chiL[:, 0], psi_x)).astype(c128)
    if P["STEP_W"] > 0:
        s_x = 0.5 * (1 + np.tanh(x / P["STEP_W"]))
    else:
        s_x = (np.arange(Nx) >= i0).astype(float)
    V = (1 - s_x)[None, :] * VL_y[:, None] + s_x[None, :] * (V0 + VR_y[:, None])
    eV = xp.asarray(np.exp(-0.5j * dt * V))
    del V
    kx = xp.asarray(kx_h)
    ky = xp.asarray(2 * np.pi * np.fft.fftfreq(Ny, d=dy))
    Kprop = xp.exp(-0.5j * dt * (kx[None, :]**2 + ky[:, None]**2))
    ikx = 1j * kx.copy()
    iky = 1j * ky.copy()
    if Nx % 2 == 0:
        ikx[Nx // 2] = 0
    if Ny % 2 == 0:
        iky[Ny // 2] = 0
    IKX, IKY = ikx[None, :], iky[:, None]
    FILT = None
    if P["VEL_FILTER"] > 0:
        fk = float(P["VEL_FILTER"])
        FILT = (xp.exp(-(xp.abs(kx) / (fk * kxmax))**36)[None, :] *
                xp.exp(-(xp.abs(ky) / (fk * kymax))**36)[:, None])

    # absorbers: quadratic absorbing rate, amplitude factor per step
    def _abs_mask(width):
        if width <= 0:
            return None
        gmax = 3 * float(P["ABS_DEPTH"]) * k0 / width
        s = np.clip(np.arange(int(math.ceil(width / dx)), 0, -1) * dx / width, 0, 1)
        return np.exp(-gmax * s**2 * dt)
    mL = _abs_mask(abs_L)
    mR = _abs_mask(abs_R)
    nL = 0 if mL is None else mL.size
    nR = 0 if mR is None else mR.size
    mL_d = None if mL is None else xp.asarray(mL)[None, :]
    mR_d = None if mR is None else xp.asarray(mR[::-1])[None, :]
    absorbed = xp.zeros(1)

    cut, clip = float(P["VEL_CUT"]), float(P["VEL_CLIP"])
    use_flag = (cut > 0) or (clip > 0)

    def fft2(a):
        return xp.fft.fft2(a)

    def ifft2(a):
        return xp.fft.ifft2(a)

    def velocity(ps):
        Ph = fft2(ps)
        if FILT is not None:
            Ph *= FILT
            ps = ifft2(Ph)
        else:
            ps = ps.copy()                       # psi is updated in place later
        dpx = ifft2(Ph * IKX)
        dpy = ifft2(Ph * IKY)
        cps = xp.conj(ps)
        rho = (cps * ps).real
        rmax = rho.max()
        vx = (cps * dpx).imag / xp.maximum(rho, 1e-300)
        vy = (cps * dpy).imag / xp.maximum(rho, 1e-300)
        flag = None
        if cut > 0:
            good = rho > cut * rmax
            vx = xp.where(good, vx, 0.0)
            vy = xp.where(good, vy, 0.0)
            flag = ~good
        if clip > 0:
            vm = xp.sqrt(vx * vx + vy * vy)
            ref = vm[good] if cut > 0 else vm
            vlim = clip * max(float(xp.percentile(ref, 95)), 1e-12)
            sc = xp.minimum(1.0, vlim / (vm + 1e-300))
            vx *= sc
            vy *= sc
            flag = (sc < 1.0) if flag is None else (flag | (sc < 1.0))
        return vx, vy, flag, (ps, dpx, dpy, rmax)

    xg0, yg0 = float(x[0]), float(y[0])

    def interp(F, X, Y):
        fx = (X - xg0) / dx
        fy = (Y - yg0) / dy
        ix = xp.clip(xp.floor(fx), 0, Nx - 2).astype(xp.int32)
        iy = xp.clip(xp.floor(fy), 0, Ny - 2).astype(xp.int32)
        tx = xp.clip(fx - ix, 0.0, 1.0)
        ty = xp.clip(fy - iy, 0.0, 1.0)
        return ((1 - tx) * (1 - ty) * F[iy, ix] + tx * (1 - ty) * F[iy, ix + 1] +
                (1 - tx) * ty * F[iy + 1, ix] + tx * ty * F[iy + 1, ix + 1])

    def nearest(F, X, Y):
        ix = xp.clip(xp.rint((X - xg0) / dx), 0, Nx - 1).astype(xp.int32)
        iy = xp.clip(xp.rint((Y - yg0) / dy), 0, Ny - 1).astype(xp.int32)
        return F[iy, ix]

    # trajectories and accumulators
    X = xp.asarray(Xs)
    Y = xp.asarray(Ys)
    nan = float("nan")
    A = dict(
        dwell=xp.zeros(N), xpath=xp.zeros(N),
        t_entry=xp.full(N, nan), t_exit=xp.full(N, nan), y_entry=xp.full(N, nan),
        t_turn=xp.full(N, nan), x_turn=xp.full(N, nan), n_turn=xp.zeros(N, xp.int32),
        x_max=X.copy(), t_xmax=xp.zeros(N), n_enter=xp.zeros(N, xp.int32),
        t_mig=xp.full(N, nan), x_mig=xp.full(N, nan),
        n_reg_in=xp.zeros(N, xp.int32), n_reg_all=xp.zeros(N, xp.int32),
    )
    inside0 = X > 0
    A["t_entry"] = xp.where(inside0, 0.0, A["t_entry"])
    A["y_entry"] = xp.where(inside0, Y, A["y_entry"])
    A["n_enter"] += inside0.astype(xp.int32)
    hidx = xp.asarray(hist_idx)
    n_hrec = n_steps // int(P["HIST_STRIDE"]) + 1
    HX = xp.full((n_hrec, n_hist), nan, dtype=xp.float32)
    HY = xp.full((n_hrec, n_hist), nan, dtype=xp.float32)
    HV = xp.full((n_hrec, n_hist), nan, dtype=xp.float32)
    Ht = np.arange(n_hrec) * int(P["HIST_STRIDE"]) * dt

    # wave-function series and accumulators
    Pser = xp.zeros(n_steps + 1)
    Fser = xp.zeros(n_steps + 1)
    Pser[0] = xp.sum(xp.abs(psi[:, i0:])**2) * dx * dy
    Fser[0] = xp.mean((X > 0).astype(xp.float64))
    D2 = xp.zeros((Ny, Nx))
    chiR_d = xp.asarray(chiR.T.astype(np.complex128))
    chiL_d = xp.asarray(chiL.T.astype(np.complex128))
    WR = xp.zeros((chiR.shape[1], Nx))
    WL = xp.zeros((chiL.shape[1], Nx))
    psi_star = psi.copy()
    Pmax = xp.asarray(Pser[0]).copy()
    t_star_d = xp.zeros(1)
    win = max(50.0, 0.15 * T_focus)
    rho_ref = float(xp.max(xp.abs(psi)**2))
    edge_max = xp.zeros(4)
    t_store = np.zeros(1)

    vx_n, vy_n, fl_n, G_n = velocity(psi)
    interp_psi = (P["VEL_INTERP"] == "psi")

    def vel_psi(Ga, Gb, X, Y):
        """j/rho at the particles from bilinearly interpolated psi and grad psi;
        Gb (optional) is averaged with Ga (field at the midpoint in time)."""
        ps = interp(Ga[0], X, Y)
        px = interp(Ga[1], X, Y)
        py = interp(Ga[2], X, Y)
        rmax = Ga[3]
        if Gb is not None:
            ps = 0.5 * (ps + interp(Gb[0], X, Y))
            px = 0.5 * (px + interp(Gb[1], X, Y))
            py = 0.5 * (py + interp(Gb[2], X, Y))
            rmax = 0.5 * (Ga[3] + Gb[3])
        cps = xp.conj(ps)
        rho = (cps * ps).real
        r = xp.maximum(rho, 1e-300)
        vx = (cps * px).imag / r
        vy = (cps * py).imag / r
        if cut > 0:
            good = rho > cut * rmax
            vx = xp.where(good, vx, 0.0)
            vy = xp.where(good, vy, 0.0)
        return vx, vy
    vprev = xp.full(N, nan)
    hs, ms = int(P["HIST_STRIDE"]), int(P["MODE_STRIDE"])
    mons, migy = int(P["MON_STRIDE"]), float(P["MIG_Y"])

    def store_hist(j, Xc, Yc, vxf):
        HX[j] = Xc[hidx].astype(xp.float32)
        HY[j] = Yc[hidx].astype(xp.float32)
        HV[j] = interp(vxf, Xc[hidx], Yc[hidx]).astype(xp.float32)

    store_hist(0, X, Y, vx_n)

    print(f"[RUN] starting {n_steps} steps ...")
    for n in tqdm(range(n_steps), desc="steps", file=sys.stderr, mininterval=5):
        tn = n * dt
        t1 = tn + dt
        # ---- Schroedinger step (Strang) ----
        psi *= eV
        psi = ifft2(fft2(psi) * Kprop)
        psi *= eV
        if mL_d is not None:
            sl = psi[:, :nL]
            absorbed += xp.sum(xp.abs(sl)**2 * (1 - mL_d**2)) * dx * dy
            psi[:, :nL] = sl * mL_d
        if mR_d is not None:
            sr = psi[:, Nx - nR:]
            absorbed += xp.sum(xp.abs(sr)**2 * (1 - mR_d**2)) * dx * dy
            psi[:, Nx - nR:] = sr * mR_d
        vx_1, vy_1, fl_1, G_1 = velocity(psi)

        # ---- trajectories: midpoint rule, field linear in time ----
        if interp_psi:
            v1x, v1y = vel_psi(G_n, None, X, Y)
            Xm = X + 0.5 * dt * v1x
            Ym = Y + 0.5 * dt * v1y
            v2x, v2y = vel_psi(G_n, G_1, Xm, Ym)
        else:
            v1x = interp(vx_n, X, Y)
            v1y = interp(vy_n, X, Y)
            Xm = X + 0.5 * dt * v1x
            Ym = Y + 0.5 * dt * v1y
            v2x = 0.5 * (interp(vx_n, Xm, Ym) + interp(vx_1, Xm, Ym))
            v2y = 0.5 * (interp(vy_n, Xm, Ym) + interp(vy_1, Xm, Ym))
        Xn = xp.clip(X + dt * v2x, x[0], x[-1])
        Yn = xp.clip(Y + dt * v2y, y[0], y[-1])

        # ---- per-trajectory accumulators ----
        inA, inB = X > 0, Xn > 0
        A["dwell"] += 0.5 * dt * (inA.astype(xp.float64) + inB.astype(xp.float64))
        A["xpath"] += xp.where(inA | inB, xp.abs(Xn - X), 0.0)
        ent = (~inA) & inB
        ext = inA & (~inB)
        den = xp.where(Xn != X, Xn - X, 1.0)
        tc = tn + dt * (-X) / den
        first = ent & xp.isnan(A["t_entry"])
        A["t_entry"] = xp.where(first, tc, A["t_entry"])
        A["y_entry"] = xp.where(first, Yn, A["y_entry"])
        A["n_enter"] += ent.astype(xp.int32)
        A["t_exit"] = xp.where(ext, tc, A["t_exit"])
        up = Xn > A["x_max"]
        A["x_max"] = xp.where(up, Xn, A["x_max"])
        A["t_xmax"] = xp.where(up, t1, A["t_xmax"])
        trn = (vprev > 0) & (v1x <= 0) & inA
        frac = vprev / xp.where(trn, vprev - v1x, 1.0)
        tt = tn - dt + frac * dt
        ftrn = trn & xp.isnan(A["t_turn"])
        A["t_turn"] = xp.where(ftrn, tt, A["t_turn"])
        A["x_turn"] = xp.where(ftrn, X, A["x_turn"])
        A["n_turn"] += trn.astype(xp.int32)
        mig = (Y >= migy) & (Yn < migy) & inB & xp.isnan(A["t_mig"])
        dyy = xp.where(Y != Yn, Y - Yn, 1.0)
        A["t_mig"] = xp.where(mig, tn + dt * (Y - migy) / dyy, A["t_mig"])
        A["x_mig"] = xp.where(mig, Xn, A["x_mig"])
        if use_flag:
            f = nearest(fl_n, X, Y)
            A["n_reg_all"] += f.astype(xp.int32)
            A["n_reg_in"] += (f & inA).astype(xp.int32)
        vprev = v1x
        X, Y = Xn, Yn
        vx_n, vy_n, fl_n, G_n = vx_1, vy_1, fl_1, G_1

        # ---- wave-function diagnostics at t1 ----
        Pn = xp.sum(xp.abs(psi[:, i0:])**2) * dx * dy
        Pser[n + 1] = Pn
        Fser[n + 1] = xp.mean(inB.astype(xp.float64))
        if abs(t1 - T_focus) < win:
            better = Pn > Pmax
            Pmax = xp.maximum(Pmax, Pn)
            xp.copyto(psi_star, psi, where=better)
            t_star_d = xp.where(better, t1, t_star_d)
        if (n + 1) % ms == 0:
            w = ms * dt
            D2 += (xp.abs(psi)**2) * w
            WR += xp.abs(chiR_d @ psi * dy)**2 * w
            WL += xp.abs(chiL_d @ psi * dy)**2 * w
        if (n + 1) % hs == 0:
            store_hist((n + 1) // hs, X, Y, vx_n)
        if (n + 1) % mons == 0:
            a2 = xp.abs(psi)**2
            em = xp.stack([a2[:, :5].max(), a2[:, -5:].max(), a2[:5].max(), a2[-5:].max()])
            edge_max = xp.maximum(edge_max, em / rho_ref)

    # ---------------- transfer to host -----------------------------------------
    def H(a):
        return xp.asnumpy(a) if on_gpu else np.asarray(a)

    norm_end = float(xp.sum(xp.abs(psi)**2) * dx * dy)
    psi_star_h = H(psi_star)
    t_star_cap = float(H(t_star_d)[0])
    R = dict(
        version=__version__, params=json.dumps(P), regime=regime,
        x=x, y=y, dx=dx, dy=dy, i0=i0, dt=dt, n_steps=n_steps, T_end=T_end,
        k0=k0, sigk=sigk, sigx=sigx, x0=x0, T_focus=T_focus, Delta=Delta,
        J0=J0, delta_y=delta_y, Ey=Ey, EL=EL, ER=ER, V0=V0, omega0=omega0,
        ks=ks0, ka=ka0, Xeq=Xeq, kc=kc, w_above=w_above, X_ROI=X_ROI,
        tau_i=tau_i, tau_D=tau_D, tau_i_av=tau_i_av, tau_D_av=tau_D_av,
        tau_ent_th=tau_ent_th, Ppen_th=Ppen_th, P_init=P_init,
        N=N, w_seed=w_seed, q_front=q_front, seed_mode=P["SEED_MODE"],
        X_init=Xs.astype(np.float32), X_final=H(X).astype(np.float32),
        Pser=H(Pser), Fser=H(Fser), t_star_cap=t_star_cap,
        D2=H(D2).astype(np.float32), WR=H(WR), WL=H(WL), chiR=chiR, chiL=chiL,
        HX=H(HX), HY=H(HY), HV=H(HV), Ht=Ht, hist_idx=hist_idx,
        norm_end=norm_end, absorbed=float(H(absorbed)[0]), edge_max=H(edge_max),
        abs_L=abs_L, abs_R=abs_R, mig_y=migy, use_flag=use_flag,
        vel_cut=cut, vel_clip=clip, vel_filter=float(P["VEL_FILTER"]),
        vel_interp=str(P["VEL_INTERP"]),
        chirp=bool(P["CHIRP"]), wall_s=time.time() - t_wall,
    )
    for k_, v_ in A.items():
        R["A_" + k_] = H(v_)
    # quantities derived from psi(t*)
    a2s = np.abs(psi_star_h)**2
    R["rho_x_star"] = a2s.sum(0) * dy
    s2 = np.sum(psi_star_h**2)
    nn = np.sum(a2s)
    R["real_defect"] = float(np.sqrt(max(0.0, 1 - abs(s2) / nn) / 2))
    sub = psi_star_h[:, max(0, i0 - int(50 / dx)):]
    R["real_defect_near"] = float(np.sqrt(max(0.0, 1 - abs(np.sum(sub**2)) /
                                              np.sum(np.abs(sub)**2)) / 2))
    if P["SAVE_PSI_STAR"]:
        R["psi_star"] = psi_star_h.astype(np.complex64)
    return R


# =============================================================================
# ANALYSIS (host only; works on the dict returned by run() or loaded from NPZ)
# =============================================================================
def analyze(R):
    S = {}
    dt, dx, dy, i0 = R["dt"], R["dx"], R["dy"], int(R["i0"])
    x = R["x"]
    w = float(R["w_seed"])
    U = unit_system(json.loads(str(R["params"]))["Y0"])
    S["units"] = U
    Pser = R["Pser"]
    t = np.arange(Pser.size) * dt
    j = int(np.argmax(Pser))
    S["t_star"] = float(t[j])
    S["P_max"] = float(Pser[j])
    S["dwell_wf"] = float(np.trapezoid(Pser, dx=dt))
    S["born_dev"] = float(np.max(np.abs(w * R["Fser"] - Pser)) / max(S["P_max"], 1e-300))
    S["t_star_capture_ok"] = bool(abs(R["t_star_cap"] - S["t_star"]) <= 2 * dt)

    dw = R["A_dwell"]
    ent = R["A_n_enter"] > 0
    ne = int(ent.sum())
    N = int(R["N"])
    S["n_entered"] = ne
    S["P_pen_traj"] = w * ne / N
    S["dwell_all"] = w * float(dw.mean())
    S["dwell_all_se"] = w * float(dw.std(ddof=1) / np.sqrt(N)) if N > 1 else 0.0
    S["dwell_entered"] = float(dw[ent].mean()) if ne else np.nan
    S["dwell_entered_se"] = float(dw[ent].std(ddof=1) / np.sqrt(ne)) if ne > 1 else np.nan
    S["ratio_traj_wf"] = S["dwell_all"] / S["dwell_wf"] if S["dwell_wf"] > 0 else np.nan
    S["n_still_inside"] = int((R["X_final"] > 0).sum())
    S["frac_reentry"] = float((R["A_n_enter"][ent] > 1).mean()) if ne else np.nan
    if R["seed_mode"] == "front" and ne:
        S["front_margin"] = float(R["X_init"][ent].min() - R["q_front"])

    ts = S["t_star"]
    tt = R["A_t_turn"][ent]
    ok = np.isfinite(tt)
    S["turn_valid_frac"] = float(ok.mean()) if ne else np.nan
    S["turn_mean"] = float(np.mean(tt[ok] - ts)) if ok.any() else np.nan
    S["turn_std"] = float(np.std(tt[ok] - ts)) if ok.any() else np.nan
    S["turn_iqr"] = float(np.subtract(*np.percentile(tt[ok] - ts, [75, 25]))) if ok.any() else np.nan
    S["turn_multi_frac"] = float((R["A_n_turn"][ent] > 1).mean()) if ne else np.nan
    txm = R["A_t_xmax"][ent] - ts
    S["txmax_std"] = float(np.std(txm)) if ne else np.nan
    te, tx = R["A_t_entry"][ent], R["A_t_exit"][ent]
    tx_eff = np.where(np.isfinite(tx), tx, np.inf)
    S["frac_contains_tstar"] = float(np.mean((te <= ts) & (tx_eff >= ts))) if ne else np.nan

    if R["use_flag"]:
        nin = R["A_n_reg_in"][ent]
        steps_in = np.maximum(np.rint(dw[ent] / dt), 1)
        S["reg_traj_frac"] = float((nin > 0).mean()) if ne else np.nan
        S["reg_step_frac"] = float(nin.sum() / steps_in.sum()) if ne else np.nan

    # table for conditional statistics
    xm = R["A_x_max"]
    rows = []
    if R["regime"] == "evanescent":
        Xeq = float(R["Xeq"])
        for Xth in [0.0, 1.0, 2.0, 5.0, 0.5 * Xeq, Xeq, 1.5 * Xeq, 2 * Xeq]:
            m = xm > Xth
            if m.sum() == 0:
                rows.append((Xth, 0.0, 0, np.nan, np.nan, np.nan))
                continue
            sp = R["A_xpath"][m] / np.maximum(dw[m], 1e-300)
            rows.append((Xth, w * m.mean(), int(m.sum()), float(dw[m].mean()),
                         float(xm[m].mean()), float(sp.mean())))
    S["cond_table"] = rows

    # survival of the maximal depth vs psi(t*)
    rx = R["rho_x_star"]
    S_psi = np.cumsum((rx * dx)[::-1])[::-1]          # S_psi[i] = int_{x_i - dx/2}^inf
    S["xb"] = x[i0:] - dx / 2
    S["S_psi"] = S_psi[i0:]
    xs_sorted = np.sort(xm)
    S["S_traj"] = w * (1.0 - np.searchsorted(xs_sorted, S["xb"], side="right") / xm.size)

    # mode analysis of the time-integrated weights
    D2 = R["D2"].astype(np.float64)
    Dx = D2.sum(0) * dy
    WR, WL = R["WR"], R["WL"]
    S["Dx"] = Dx
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(x > 0, 1 - (WR[0] + WR[1]) / Dx, 1 - WL[0] / Dx)
    S["mode_resid"] = resid
    if R["regime"] == "evanescent":
        th = dict(V=R["V0"], E0R=R["ER"][0], E1R=R["ER"][1], Ey=R["Ey"])
        xp_ = np.clip(x, 0, None)
        S["theory_prof"] = {pres: packet_profiles(xp_, float(R["k0"]), float(R["sigk"]), th, pres)
                            for pres in ("dirichlet", "indep")}
        cmp_ = {}
        for xx in (1.0, 3.0, 6.0, 10.0):
            jx = int(np.argmin(np.abs(x - xx)))
            cmp_[f"{xx:g}"] = {pres: (float(WR[0][jx] / S["theory_prof"][pres]["s"][jx]),
                                      float(WR[1][jx] / S["theory_prof"][pres]["a"][jx]))
                               for pres in ("dirichlet", "indep")}
        S["mode_cmp"] = cmp_
        S["resid_at"] = {f"{xx:g}": float(np.interp(xx, x, resid)) for xx in (0.5, 1, 2, 5)}
        S["resid_at_neg"] = {f"{xx:g}": float(np.interp(-xx, x, resid)) for xx in (0.5, 1, 2)}
        # rho_a(x) from the time-integrated density
        y = R["y"]
        low = D2[y < R["mig_y"]].sum(0)
        upp = D2[y >= R["mig_y"]].sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            S["rho_a"] = low / (low + upp)
            S["rho_a_th"] = {pres: S["theory_prof"][pres]["low"] /
                             (S["theory_prof"][pres]["low"] + S["theory_prof"][pres]["up"])
                             for pres in ("dirichlet", "indep")}

    # mean v_x(t - t*) of penetrating plotting-subset trajectories (deceleration)
    HX, HV, Ht = R["HX"], R["HV"], R["Ht"]
    msk = HX > 0
    if msk.any() and R["regime"] == "evanescent":
        tb = Ht[:, None] * np.ones_like(HX) - ts
        tw = 0.25 * float(R["tau_ent_th"])
        sel = msk & (np.abs(tb) < tw)
        if sel.sum() > 10:
            S["alpha_fit"] = float(-np.polyfit(tb[sel], HV[sel], 1)[0])
    return S


def _ppen_dirichlet(R):
    """Narrow-band penetration probability tau_d / tau_B for the matching
    condition of the paper (A_s = A_a), from the packet-averaged dwell time."""
    return float(R["tau_D_av"]) * float(R["k0"]) / (float(R["sigx"]) * np.sqrt(2 * np.pi))


def report(R, S):
    U = S["units"]
    ps = U["ps"]
    L = []
    pr = L.append
    pr("=" * 72)
    pr(f"SUMMARY  v{R['version']}   regime={R['regime']}   Delta={R['Delta']*U['meV']:+.4f} meV  "
       f"sigx={R['sigx']}  N={R['N']}  wall={R['wall_s']/60:.1f} min")
    pr("-" * 72)
    pr(f"norm(end)+absorbed = {R['norm_end']+R['absorbed']:.10f}   absorbed = {R['absorbed']:.2e}")
    pr(f"max boundary density / initial max  [xL, xR, yL, yR] = "
       f"{np.array2string(R['edge_max'], precision=1)}"
       + ("   <-- WARNING: enlarge domain/absorber" if np.max(R['edge_max']) > 1e-10 else ""))
    pr(f"P(x>0, t=0) = {R['P_init']:.2e}    spectral weight above threshold = {R['w_above']:.2e}")
    pr(f"t* = {S['t_star']:.2f} (T_focus {R['T_focus']:.2f}); psi(t*) captured: "
       f"{S['t_star_capture_ok']}")
    pr(f"realness defect of psi(t*): full {R['real_defect']:.2e}, x>-50: {R['real_defect_near']:.2e}")
    pr(f"Born check max|F_traj - P|/P_max = {S['born_dev']:.2e}")
    pr("-" * 72)
    pr("DWELL TIME (code units; ps in brackets)")
    pr(f"  wave function  int P(x>0) dt : {S['dwell_wf']:.5f}  [{S['dwell_wf']*ps:.4f}]")
    pr(f"  trajectories, all            : {S['dwell_all']:.5f} +- {S['dwell_all_se']:.5f}  "
       f"[{S['dwell_all']*ps:.4f}]   ratio traj/wf = {S['ratio_traj_wf']:.5f}")
    if R["regime"] == "evanescent":
        pr(f"  theory tau_d(k0): indep {R['tau_i']:.5f}, dirichlet {R['tau_D']:.5f};  "
           f"packet-avg: {R['tau_i_av']:.5f} / {R['tau_D_av']:.5f}")
        pr(f"  ratio wf / packet-avg: indep {S['dwell_wf']/R['tau_i_av']:.5f}, "
           f"dirichlet {S['dwell_wf']/R['tau_D_av']:.5f}")
    pr(f"  entered trajectories          : {S['dwell_entered']:.3f} +- {S['dwell_entered_se']:.3f}  "
       f"[{S['dwell_entered']*ps:.2f}]   Eq.(18): {R['tau_ent_th']:.3f}")
    pr(f"  P_pen: trajectories {S['P_pen_traj']:.5f}, max_t P(x>0,t) {S['P_max']:.5f}, "
       f"theory {R['Ppen_th']:.5f}")
    if R["regime"] == "evanescent":
        pr(f"         theory with the paper's matching (A_s=A_a): {_ppen_dirichlet(R):.5f}; "
           f"the value above uses independent matching")
    pr(f"  still inside at t_end: {S['n_still_inside']}   re-entering: {S['frac_reentry']:.2e}   "
       f"penetration interval contains t*: {S['frac_contains_tstar']:.5f}")
    if "front_margin" in S:
        pr(f"  front seeding: lowest penetrator starts {S['front_margin']:.2f} above the band edge")
    pr("-" * 72)
    pr("TURNAROUND (relative to t*)")
    pr(f"  v_x zero crossing found: {S['turn_valid_frac']:.4f}   multiple crossings: "
       f"{S['turn_multi_frac']:.4f}")
    pr(f"  t_turn - t*: mean {S['turn_mean']:.3f}, std {S['turn_std']:.3f}, IQR {S['turn_iqr']:.3f}"
       f"   (tau_entered ~ {R['tau_ent_th']:.1f})")
    pr(f"  t(x_max) - t*: std {S['txmax_std']:.3f}")
    if "alpha_fit" in S:
        pr(f"  deceleration v_x ~ -alpha (t-t*): alpha = {S['alpha_fit']:.3e} (code)")
    if R["use_flag"]:
        pr(f"  velocity regularisation hit: {S['reg_traj_frac']:.2e} of penetrating trajectories, "
           f"{S['reg_step_frac']:.2e} of their steps in x>0")
    if R["regime"] == "evanescent":
        pr("-" * 72)
        pr("MODES (time-integrated)")
        pr("  simulation / packet-averaged two-mode theory  (symmetric, antisymmetric):")
        for xx, dd in S["mode_cmp"].items():
            pr(f"    x={xx:>3}:  A_s=A_a ({dd['dirichlet'][0]:.4f}, {dd['dirichlet'][1]:.4f})   "
               f"independent ({dd['indep'][0]:.4f}, {dd['indep'][1]:.4f})")
        pr(f"  higher-mode weight x>0: {S['resid_at']}   x<0: {S['resid_at_neg']}")
        pr("-" * 72)
        pr("CONDITIONAL STATISTICS  (x_max > X)")
        pr(f"  {'X':>7} {'P(uncond)':>11} {'n':>8} {'<dwell>':>9} {'<x_max>':>8} {'<path/dwell>':>13}")
        for r in S["cond_table"]:
            pr(f"  {r[0]:7.2f} {r[1]:11.3e} {r[2]:8d} {r[3]:9.2f} {r[4]:8.3f} {r[5]:13.5f}")
        pr(f"  (X_eq = {R['Xeq']:.2f}; speeds in code units, x {U['kms']:.1f} -> km/s)")
    pr("=" * 72)
    txt = "\n".join(L)
    print(txt)
    return txt


# =============================================================================
# FIGURES
# =============================================================================
OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#000000"]
NAVY, GOLD = "#003366", "#DAA520"


def _save(fig, d, name):
    fig.savefig(os.path.join(d, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_traj3(R, S, d, n_high=6):
    U = S["units"]
    um, ps = U["um"], U["ps"]
    HX, HY, Ht = R["HX"], R["HY"], R["Ht"]
    pen = np.where(np.nanmax(HX, axis=0) > 0)[0]
    if pen.size == 0:
        return
    my = R["mig_y"]
    migr = [j for j in pen if np.any((HX[:, j] > 0) & (HY[:, j] < my))]
    rng = np.random.default_rng(1)
    deep = [j for j in pen[np.argsort(-np.nanmax(HX[:, pen], axis=0))] if j not in migr]
    high = (list(rng.choice(migr, size=min(n_high, len(migr)), replace=False)) +
            deep[::max(1, len(deep) // n_high)])[:n_high]
    tr = (Ht - S["t_star"]) * ps
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.22)
    ax, bx, cx = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for j in pen:
        m = HX[:, j] >= 0
        if m.sum() < 2:
            continue
        ax.plot(HX[m, j] * um, HY[m, j] * um, color=NAVY, lw=0.4, alpha=0.35)
        bx.plot(tr[m], HX[m, j] * um, color=NAVY, lw=0.4, alpha=0.35)
    for j in migr:
        m = HX[:, j] >= 0
        cx.plot(tr[m], HY[m, j] * um, color=NAVY, lw=0.6, alpha=0.6)
    for c, j in zip(OI, high):
        m = HX[:, j] >= 0
        for a_, xv, yv in ((ax, HX[m, j] * um, HY[m, j] * um), (bx, tr[m], HX[m, j] * um),
                           (cx, tr[m], HY[m, j] * um)):
            a_.plot(xv, yv, color=c, lw=1.6)
    y0u = float(json.loads(str(R["params"]))["Y0"]) * um
    for a_ in (ax, cx):
        a_.axhline(y0u, color=GOLD, ls="--", lw=1.2)
        a_.axhline(-y0u, color=GOLD, ls="--", lw=1.2)
        a_.axhline(0, color=GOLD, lw=1.0, alpha=0.7)
    ax.set_xlim(0, min(R["X_ROI"], 1.1 * float(np.nanmax(HX[:, pen]))) * um)
    ax.set_ylim(-1.6 * y0u, 1.6 * y0u)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(f"(a) trajectories in x > 0 ({pen.size} of the stored subset; "
                 f"{len(high)} highlighted in all panels)")
    bx.set_xlabel("t − t* (ps)")
    bx.set_ylabel("x (µm)")
    bx.set_title("(b) penetration depth")
    cx.set_xlabel("t − t* (ps)")
    cx.set_ylabel("y (µm)")
    cx.set_title(f"(c) transverse position: migrating ({len(migr)}, dark) and highlighted")
    for a_ in (ax, bx, cx):
        a_.grid(alpha=0.25)
    _save(fig, d, "F1_trajectories_3panel")


def fig_migration(R, S, d):
    ent = R["A_n_enter"] > 0
    ok = ent & np.isfinite(R["A_t_mig"]) & (R["A_y_entry"] >= R["mig_y"])
    if ok.sum() < 10:
        return
    T_half = np.pi / (2 * R["J0"])
    tau = (R["A_t_mig"][ok] - R["A_t_entry"][ok]) / T_half
    up = ent & (R["A_y_entry"] >= R["mig_y"])
    top = max(2.5, float(np.percentile(tau, 99.5)))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(tau, bins=np.linspace(0, top, 50), density=True, color=OI[0], alpha=0.6,
            edgecolor="white", label=f"simulation: {ok.sum()} migrations "
                                     f"({ok.sum()/max(up.sum(),1):.1%} of penetrating)")
    tt = np.linspace(0, 1, 300)
    ax.plot(tt, 0.5 * np.pi * np.sin(np.pi * tt), color=OI[1], lw=2,
            label=r"two-level clock: $(\pi/2)\sin(\pi\tau)$")
    ax.set_xlabel(r"$\tau = (t_{\rm mig}-t_{\rm entry})\,/\,(\pi/2J_0)$")
    ax.set_ylabel("probability density")
    ax.set_title(f"Migration time to y < {R['mig_y']:g} inside the step ({R['regime']})")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, d, "F2_migration_histogram")


def fig_density(R, S, d):
    from matplotlib.colors import LogNorm
    U = S["units"]
    x, y, D2 = R["x"], R["y"], R["D2"]
    xl = -20.0 if R["regime"] == "evanescent" else -100.0
    mx = (x >= xl) & (x <= R["X_ROI"])
    my = np.abs(y) <= 15
    Z = D2[np.ix_(my, mx)]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    zmax = Z.max()
    im = ax.imshow(np.maximum(Z, zmax * 1e-12), origin="lower", aspect="auto", cmap="viridis",
                   extent=[x[mx][0] * U["um"], x[mx][-1] * U["um"], y[my][0] * U["um"],
                           y[my][-1] * U["um"]], norm=LogNorm(vmin=zmax * 1e-10, vmax=zmax))
    ax.axvline(0, color="w", lw=0.8, ls=":")
    fig.colorbar(im, ax=ax, label=r"$\int dt\,|\psi|^2$ (dwell density)")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(r"Time-integrated density; its integral over $x>0$ is the dwell time")
    _save(fig, d, "F3_dwell_density")


def fig_modes(R, S, d):
    U = S["units"]
    um = U["um"]
    x = R["x"]
    WR, WL, Dx = R["WR"], R["WL"], S["Dx"]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    mp = (x > 0) & (x < R["X_ROI"])
    mn = (x < 0) & (x > -15)
    ax.semilogy(x[mp] * um, Dx[mp], color="k", lw=2, label=r"$\int dy\,dt\,|\psi|^2$")
    ax.semilogy(x[mn] * um, Dx[mn], color="k", lw=2)
    ax.semilogy(x[mp] * um, WR[0][mp], color=OI[0], lw=1.5, label="symmetric mode")
    ax.semilogy(x[mp] * um, WR[1][mp], color=OI[1], lw=1.5, label="antisymmetric mode")
    tp = S["theory_prof"]
    for key, c in (("s", OI[0]), ("a", OI[1])):
        ax.semilogy(x[mp] * um, tp["dirichlet"][key][mp], color=c, ls="--", lw=1,
                    label="two-mode theory, $A_s=A_a$" if key == "s" else None)
        ax.semilogy(x[mp] * um, tp["indep"][key][mp], color=c, ls=":", lw=1,
                    label="two-mode theory, independent matching" if key == "s" else None)
    lo = max(Dx[mp].max() * 1e-14, 1e-300)
    ax.set_ylim(lo, Dx.max() * 3)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_ylabel("time-integrated weight")
    ax.set_title("Mode-resolved time-integrated weights vs packet-averaged two-mode theory")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    m2 = (x > -15) & (x < R["X_ROI"])
    bx.semilogy(x[m2] * um, np.clip(np.abs(S["mode_resid"][m2]), 1e-16, None), color=OI[2], lw=1.5)
    bx.axvline(0, color="gray", lw=0.8)
    bx.set_xlabel("x (µm)")
    bx.set_ylabel("weight outside the two-mode space")
    bx.set_title("x<0: 1 − (left ground mode); x>0: 1 − (doublet)")
    bx.grid(alpha=0.25)
    _save(fig, d, "F4_mode_decay")


def fig_penetration(R, S, d):
    U = S["units"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5))
    xb = S["xb"]
    m = S["S_psi"] > 1e-14
    ax.semilogy(xb[m] * U["um"], S["S_psi"][m], color="k", lw=2,
                label=r"$\int_X^\infty \rho(x,t^*)\,dx$")
    ok = S["S_traj"] > 0
    ax.semilogy(xb[ok] * U["um"], S["S_traj"][ok], color=OI[0], lw=1.5,
                label=r"trajectories: Prob$(x_{\max}>X)$")
    if R["regime"] == "evanescent":
        ax.axvline(R["Xeq"] * U["um"], color=OI[1], ls="--", lw=1, label=r"$X_{eq}=1/\delta\kappa$")
    ax.set_xlim(0, R["X_ROI"] * U["um"])
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("probability")
    ax.set_title("(a) maximal penetration depth vs density at t*")
    ax.legend()
    ax.grid(alpha=0.25)
    t = (np.arange(R["Pser"].size) * R["dt"] - S["t_star"]) * U["ps"]
    bx.plot(t, R["Pser"], color="k", lw=2, label=r"$P(x>0,t)$ from $\psi$")
    bx.plot(t, R["w_seed"] * R["Fser"], color=OI[0], lw=1.2, ls="--",
            label="fraction of trajectories in x > 0")
    bx.set_xlabel("t − t* (ps)")
    bx.set_ylabel("probability")
    bx.set_title(f"(b) Born check (max rel. deviation {S['born_dev']:.1e})")
    bx.legend()
    bx.grid(alpha=0.25)
    _save(fig, d, "F5_penetration_and_born_check")


def fig_rho_a(R, S, d):
    U = S["units"]
    x = R["x"]
    th = dict(V=R["V0"], E0R=R["ER"][0], E1R=R["ER"][1], Ey=R["Ey"])
    m = (x > 0) & (x < R["X_ROI"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x[m] * U["um"], S["rho_a"][m], color="k", lw=2,
            label=r"simulation: $\int dt$ density, $y<%g$ vs all" % R["mig_y"])
    for pres, c, lab in (("dirichlet", OI[0], r"two-mode theory, $A_s=A_a$"),
                         ("indep", OI[1], "two-mode theory, independent matching")):
        ax.plot(x[m] * U["um"], S["rho_a_th"][pres][m], color=c, ls="--", lw=1.5,
                label=lab + " (packet-averaged)")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel(r"$\rho_a(x)$")
    ax.set_title("Relative population of the auxiliary guide inside the step")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, d, "F8_rho_a")


def fig_turnaround(R, S, d):
    U = S["units"]
    ps = U["ps"]
    ent = R["A_n_enter"] > 0
    if ent.sum() < 2:
        return
    ts = S["t_star"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    tt = R["A_t_turn"][ent]
    ok = np.isfinite(tt)
    a_ = axs[0]
    if ok.any():
        dtt = (tt[ok] - ts) * ps
        lim = max(np.percentile(np.abs(dtt), 99), 1e-3)
        a_.hist(dtt, bins=np.linspace(-lim, lim, 60), color=OI[0], alpha=0.6,
                label=r"$v_x$ zero crossing")
    dtx = (R["A_t_xmax"][ent] - ts) * ps
    lim2 = max(np.percentile(np.abs(dtx), 99), 1e-3)
    a_.hist(dtx, bins=np.linspace(-lim2, lim2, 60), histtype="step", color=OI[1], lw=1.5,
            label=r"time of $x_{\max}$")
    a_.set_xlabel("t − t* (ps)")
    a_.set_ylabel("trajectories")
    a_.set_title(f"(a) turnaround times (std {S['turn_std']*ps:.3f} ps)")
    a_.legend()
    b_ = axs[1]
    te, tx = R["A_t_entry"][ent], R["A_t_exit"][ent]
    okk = np.isfinite(te) & np.isfinite(tx)
    din, dout = (ts - te[okk]) * ps, (tx[okk] - ts) * ps
    if din.size > 20000:
        s_ = np.random.default_rng(0).choice(din.size, 20000, replace=False)
        din, dout = din[s_], dout[s_]
    b_.scatter(din, dout, s=3, alpha=0.3, color=OI[0])
    mxv = max(din.max(), dout.max()) if din.size else 1
    b_.plot([0, mxv], [0, mxv], "k--", lw=1)
    b_.set_xlabel("t* − t_entry (ps)")
    b_.set_ylabel("t_exit − t* (ps)")
    b_.set_title("(b) time symmetry of the penetration intervals")
    c_ = axs[2]
    HX, HV, Ht = R["HX"], R["HV"], R["Ht"]
    msk = HX > 0
    if msk.any():
        tb = (Ht[:, None] * np.ones_like(HX) - ts)
        edges = np.linspace(-R["tau_ent_th"], R["tau_ent_th"], 41)
        idx = np.digitize(tb[msk], edges) - 1
        vv = HV[msk]
        cen = 0.5 * (edges[1:] + edges[:-1])
        mv = np.array([vv[idx == i].mean() if np.any(idx == i) else np.nan for i in range(cen.size)])
        c_.plot(cen * ps, mv * U["kms"], "o", ms=4, color=OI[0], label="mean $v_x$ (subset, x>0)")
        if "alpha_fit" in S:
            c_.plot(cen * ps, -S["alpha_fit"] * cen * U["kms"], "--", color=OI[1],
                    label=rf"fit $-\alpha(t-t^*)$, $\alpha$={S['alpha_fit']:.2e}")
        c_.legend()
    c_.axhline(0, color="gray", lw=0.8)
    c_.set_xlabel("t − t* (ps)")
    c_.set_ylabel(r"$v_x$ (km/s)")
    c_.set_title("(c) longitudinal velocity near the turning time")
    for a in axs:
        a.grid(alpha=0.25)
    _save(fig, d, "F9_turnaround_timing")


def fig_prop_density_traj(R, S, d):
    U = S["units"]
    um = U["um"]
    x, y, D2 = R["x"], R["y"], R["D2"]
    mx = (x >= -50) & (x <= R["X_ROI"])
    my = np.abs(y) <= 15
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
    ax.imshow(D2[np.ix_(my, mx)], origin="lower", aspect="auto", cmap="viridis",
              extent=[x[mx][0] * um, x[mx][-1] * um, y[my][0] * um, y[my][-1] * um])
    ax.set_ylabel("y (µm)")
    ax.set_title("(a) time-integrated density")
    bx.set_facecolor(plt.cm.viridis(0.0))
    HX, HY = R["HX"], R["HY"]
    for j in range(min(HX.shape[1], 300)):
        m = (HX[:, j] >= x[mx][0]) & (HX[:, j] <= R["X_ROI"])
        if m.sum() > 1:
            bx.plot(HX[m, j] * um, HY[m, j] * um, color=plt.cm.viridis(0.65), lw=0.5, alpha=0.5)
    bx.set_ylim(y[my][0] * um, y[my][-1] * um)
    bx.set_xlabel("x (µm)")
    bx.set_ylabel("y (µm)")
    bx.set_title("(b) Bohmian trajectories")
    _save(fig, d, "F6_propagative_density_trajectories")


def fig_prop_beating(R, S, d):
    from scipy.optimize import curve_fit
    x, y, D2 = R["x"], R["y"], R["D2"].astype(float)
    m = (x > 20) & (x < R["X_ROI"])
    upp = D2[y >= 0].sum(0)
    low = D2[y < 0].sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        Dm = (upp - low) / (upp + low)
    ER, Ey = R["ER"], R["Ey"]
    Einj = 0.5 * R["k0"]**2 + Ey
    kk0 = np.sqrt(max(2 * (Einj - R["V0"] - ER[0]), 0))
    kk1 = np.sqrt(max(2 * (Einj - R["V0"] - ER[1]), 0))
    dk = abs(kk0 - kk1)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x[m], Dm[m], color="k", lw=1.5, label="simulation")
    try:
        f = lambda xx, A_, k_, ph, c: c + A_ * np.cos(k_ * xx + ph)
        p, _ = curve_fit(f, x[m], Dm[m], p0=[0.8, dk, 0, 0], maxfev=20000)
        ax.plot(x[m], f(x[m], *p), color=OI[1], ls="--",
                label=f"fit Δk={p[1]:.5f} (theory {dk:.5f})")
        S["beat_dk_fit"] = float(p[1])
    except Exception:
        pass
    S["beat_dk_th"] = float(dk)
    ax.set_xlabel("x (code)")
    ax.set_ylabel("(U − L)/(U + L)")
    ax.set_title("Population beating between the guides (propagative regime)")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, d, "F7_propagative_beating")


def make_figures(R, S, d):
    os.makedirs(d, exist_ok=True)
    jobs = [fig_migration, fig_density, fig_penetration]
    if R["regime"] == "evanescent":
        jobs += [fig_traj3, fig_modes, fig_rho_a, fig_turnaround]
    elif R["regime"] == "propagative":
        jobs += [fig_prop_density_traj, fig_prop_beating]
    for f in jobs:
        try:
            f(R, S, d)
        except Exception as e:
            print(f"[FIG] {f.__name__} failed: {type(e).__name__}: {e}")
    print(f"[FIG] figures written to {d}")


# =============================================================================
# OUTPUT
# =============================================================================
def batch_json(R, S, P):
    def f(v):
        try:
            v = float(v)
            return v if np.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    U = S["units"]
    return {
        "version": __version__, "run_tag": P["RUN_TAG"],
        "detuning_convention": "paper", "eq3_enforced": True,
        "sigma_k_convention": "std_of_psihat_1_over_2sigx",
        "kx0": f(R["k0"]), "sigx": f(R["sigx"]), "sigma_k": f(R["sigk"]),
        "V_STEP": f(R["V0"]), "Delta_code": f(R["Delta"]), "delta_y": f(R["delta_y"]),
        "J0_energy": f(R["J0"]), "E0_R": f(R["ER"][0]), "E1_R": f(R["ER"][1]),
        "kappa0": f(R["ks"]), "kappa1": f(R["ka"]), "y0": f(json.loads(R["params"])["Y0"]),
        "dt": f(R["dt"]), "dx": f(R["dx"]), "dy": f(R["dy"]), "Nx": int(R["x"].size),
        "Ny": int(R["y"].size), "x_min": f(R["x"][0] - R["dx"] / 2),
        "x_max": f(R["x"][-1] + R["dx"] / 2), "x0": f(R["x0"]), "chirp": R["chirp"],
        "n_traj": int(R["N"]), "n_steps": int(R["n_steps"]), "seed_mode": R["seed_mode"],
        "regime_flags": {"d0": f(R["V0"] + R["ER"][0] - R["Ey"] - 0.5 * R["k0"]**2),
                         "d1": f(R["V0"] + R["ER"][1] - R["Ey"] - 0.5 * R["k0"]**2),
                         "evanescent": R["regime"] == "evanescent",
                         "propagative": R["regime"] == "propagative"},
        "unit_conversions": {"L0_m": U["L0"], "T0_s": U["T0"], "length_to_um": U["um"],
                             "time_to_ps": U["ps"]},
        "params": json.loads(R["params"]),
        "tunneling_speed": {
            "dwell_time_entered_mean": f(S["dwell_entered"]),
            "dwell_time_entered_se": f(S["dwell_entered_se"]),
            "dwell_time_all_mean": f(S["dwell_all"]),
            "dwell_time_all_se": f(S["dwell_all_se"]),
            "dwell_wf_integral": f(S["dwell_wf"]),
            "tau_entered_theory": f(R["tau_ent_th"]),
            "tau_d2d_theory": f(R["tau_i"]),
            "tau_d2d_dirichlet": f(R["tau_D"]),
            "tau_d2d_indep_packet": f(R["tau_i_av"]),
            "tau_d2d_dirichlet_packet": f(R["tau_D_av"]),
            "n_still_inside": int(S["n_still_inside"]),
            "units": "code",
        },
        "diagnostics": {
            "t_star": f(S["t_star"]), "P_max": f(S["P_max"]), "P_pen_traj": f(S["P_pen_traj"]),
            "P_pen_theory": f(R["Ppen_th"]),
            "P_pen_theory_dirichlet": (f(_ppen_dirichlet(R))
                                       if R["regime"] == "evanescent" else None),
            "ratio_traj_wf": f(S["ratio_traj_wf"]),
            "born_dev": f(S["born_dev"]), "real_defect": f(R["real_defect"]),
            "real_defect_near": f(R["real_defect_near"]), "turn_std": f(S["turn_std"]),
            "frac_contains_tstar": f(S["frac_contains_tstar"]),
            "absorbed": f(R["absorbed"]), "edge_max": [f(v) for v in R["edge_max"]],
            "P_init": f(R["P_init"]), "w_above": f(R["w_above"]),
            "mode_cmp": S.get("mode_cmp"),
            "reg_traj_frac": f(S.get("reg_traj_frac")),
            "alpha_fit": f(S.get("alpha_fit")),
        },
    }


def save_npz(R, path):
    out = {}
    for k, v in R.items():
        out[k] = np.asarray(v)
    np.savez_compressed(path, **out)


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    R = {}
    for k in z.files:
        v = z[k]
        R[k] = v.item() if v.ndim == 0 else v
    return R


def main():
    P = parse_params()
    if P["REPLOT"]:
        R = load_npz(P["REPLOT"])
        S = analyze(R)
        report(R, S)
        make_figures(R, S, os.path.join(os.path.dirname(P["REPLOT"]), "figs"))
        return R, S
    R = run(P)
    S = analyze(R)
    tag = P["RUN_TAG"] or (datetime.now().strftime("%Y%m%d_%H%M%S") +
                           f"_D{R['Delta']*S['units']['meV']:+.3f}_sx{R['sigx']:g}")
    d = os.path.join(P["OUTDIR"], tag)
    os.makedirs(d, exist_ok=True)
    txt = report(R, S)
    with open(os.path.join(d, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    save_npz(R, os.path.join(d, "data.npz"))
    js = batch_json(R, S, P)
    with open(os.path.join(P["OUTDIR"], f"VEL_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(js, fh, indent=2)
    if P["FIGS"]:
        make_figures(R, S, os.path.join(d, "figs"))
    print(f"[OUT] {d}")
    return R, S


if __name__ == "__main__":
    R, S = main()
