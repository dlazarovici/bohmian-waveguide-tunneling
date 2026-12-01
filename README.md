# Bohmian trajectories in a coupled-waveguide tunneling model — simulation code

Simulation and analysis code accompanying

> C. Beck, S. Goldstein, D. Lazarovici, R. Tumulka, and N. Zanghì,
> *Tunneling Time, Dwell Time, and Bohmian Velocity in a Classically Forbidden Region* (2026)

and its extended companion paper,
*Velocity of a Quantum Particle in a Classically Forbidden Region*,
[arXiv:2607.00100](https://arxiv.org/abs/2607.00100).
Both respond to Sharoglazova et al., Nature **643**, 67 (2025).
Equation, section, and figure numbers below refer to the first paper.

A two-dimensional split-operator solver (GPU via CuPy, NumPy fallback) for a
Gaussian wave packet impinging on a potential step in a coupled double-well
waveguide, with Bohmian trajectories, dwell-time statistics, and
transverse-mode diagnostics.

The code was written with the assistance of Claude Opus (Anthropic) and
validated by D. Lazarovici through the checks described in Appendix A of the
paper.

## Files

| file | version | role |
|---|---|---|
| `DWtunneling.py` | 2.1.1 | main simulation; one run per invocation |
| `batch_sigx_sweep.py` | 2.1.1 | runs a sweep over the packet width, one process per GPU |
| `plot_dwell_time_from_batch.py` | 2.10 | dwell-time figure from the sweep results |

This is release 2.1.2. The simulation is numerically identical to 2.1, the
version that produced the data of the paper; later changes concern the
documentation and the plotting script.

## Requirements

- `numpy >= 2.0`, `scipy`, `matplotlib`
- `cupy` and a CUDA-capable GPU for production runs (without it the code falls
  back to NumPy, which is adequate for small test runs only)
- optional: `tqdm` (progress bar)

```bash
conda create -n dwtun python=3.11
conda activate dwtun
conda install -c conda-forge cupy "numpy>=2" scipy matplotlib tqdm
```

## Model and units

For `x < 0` a harmonic guide centred at `y = +y0` (the main waveguide); for
`x > 0` a step `V_STEP` plus the quartic double well `0.5*mu*(y^2 - y0^2)^2`
(paper, Eq. (1)). The condition that the harmonic ground-state energy equals
the doublet average (paper, Sec. 2) is implemented by adding a constant
(about 30 µeV) to the double well.

Code units are `hbar = m = 1` with length unit `L0 = 2 µm`, hence
`E0 = hbar^2/(m L0^2) = 2.50 meV` and `T0 = hbar/E0 = 0.264 ps`
for `m = 6.95e-36 kg`. With the default parameters, `hbar*omega = 0.522 meV`,
`hbar*J0 = 26.3 µeV`, and `V_STEP = 0.2048` is a step of 0.512 meV above the
doublet average. The packet width `SIGX` (code units) corresponds to the
spectral width `sigma_k = 1/(2*SIGX)`; `SIGX = 100` is
`sigma_k = 2.5e-3 µm^-1`. The detuning `DETUNING_MEV` is `E_k - V0` in meV.

The module docstring of `DWtunneling.py` lists the numerical conventions and
the correspondence between code quantities and the symbols of the paper.

## Usage

```bash
python DWtunneling.py --DETUNING_MEV -0.07 --SIGX 100 --OUTDIR runs
```

Every entry of the `PARAMS` block can be given as `--KEY value`. `NX` (`NY`)
takes precedence over `DX` (`DY`); pass `--NX 0` to set the grid by `DX`.

Each run writes

- `<OUTDIR>/<tag>/summary.txt` — dwell times, penetration probability, and the
  numerical checks (norm, boundary densities, equivariance, mode weights),
- `<OUTDIR>/<tag>/data.npz` — full data,
- `<OUTDIR>/<tag>/figs/` — diagnostic figures,
- `<OUTDIR>/VEL_<tag>.json` — the summary read by the plotting script.

Figures can be re-made from saved data with
`python DWtunneling.py --REPLOT <OUTDIR>/<tag>/data.npz`.

A quick test on a CPU (about two minutes):

```bash
python DWtunneling.py --CPU true --DETUNING_MEV -0.09 --SIGX 20 \
    --NX 1024 --NY 128 --DT 0.05 --N_TRAJ 4000 --N_HIST 500
```

## Reproducing the figures of the paper

| figure | regime | command |
|---|---|---|
| Fig. 2(a) | propagating | `python DWtunneling.py --DETUNING_MEV 0.15 --SIGX 100 --NX 8192 --NY 1024` |
| Fig. 2(b) | evanescent | `python DWtunneling.py --DETUNING_MEV -0.07 --SIGX 100 --NX 4096 --NY 512` |
| Fig. 3 | evanescent | `python batch_sigx_sweep.py`, then `python plot_dwell_time_from_batch.py batch_out --delta -0.09` |

Fig. 2 shows the output `figs/F2_migration_histogram` of the two runs (10^6
trajectories each). Fig. 3 is the output `dwell_time_analysis_top` of the
plotting script; the sweep uses `DETUNING_MEV = -0.09`,
`SIGX = 60, 70, ..., 140`, and 3 × 10^5 trajectories per point (the defaults
of `batch_sigx_sweep.py`).

## Checking a run

At startup the code prints `hbar*J0` (26.25 µeV for the default potential) and
the check `d0 = -Delta - hbar*J0`, which must hold to all printed digits. The
summary reports, among other things, the conserved norm including the absorbed
part, the maximal density at the domain boundaries, and the maximal deviation
between the fraction of trajectories in `x > 0` and the quantum probability
(equivariance). The values obtained for the runs of the paper are given in its
Appendix A.

## License

GPL-3.0-or-later — see `LICENSE`.

## Citation

Please cite the paper and this repository; see `CITATION.cff`.
