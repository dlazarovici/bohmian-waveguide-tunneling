#!/usr/bin/env python3
"""
batch_sigx_sweep.py -- version 2.1.1

Drives DWtunneling.py (>= v2.1) over a list of sigma_x values at fixed detuning
(the dwell-time sweep of Fig. 3 of "Tunneling Time, Dwell Time, and Bohmian
Velocity in a Classically Forbidden Region").  One subprocess per GPU at a time;
with a single GPU the runs simply execute one after another.  The defaults below
are the settings used for that figure.

Each run writes  <outdir>/VEL_<tag>.json            (read by the plotter)
                 <outdir>/<tag>/data.npz, summary.txt (full data, re-plottable)
                 <outdir>/logs/<tag>.log

Usage
-----
    python batch_sigx_sweep.py                          # defaults below
    python batch_sigx_sweep.py --delta -0.09 --sigx 60,80,100,120,140 --gpus 0,1
    python batch_sigx_sweep.py --dry_run                # print commands only
    python batch_sigx_sweep.py --set N_TRAJ=500000 --set DT=0.005
Then:
    python plot_dwell_time_from_batch.py batch_out --delta -0.09

Notes
-----
* The grid is set by DX (NX=0), not by a fixed NX: domain and run length scale
  with sigma_x, so a fixed NX would coarsen dx for the wide packets.
* Runs are launched longest-first (largest sigma_x) for better GPU balance.
* Existing results are skipped (resume after interruption) unless --force; a
  result is only reused if it was produced by DWtunneling >= 2.1 with the same
  detuning, V_STEP and sigma_x.

Changelog
---------
2.1.1  Documentation only: references to the revised paper (Fig. 3, Eq. (18)).
2.1  Rewrite for DWtunneling 2.x: upper-case parameters, automatic domain and
     run length (no x_min/x_max/n_steps), fixed dx across the sweep,
     V_STEP = 0.2048 (step to the doublet average, 0.538 meV - hbar*J0), GPU
     queue with auto-detection, resume/skip, simulator version check, per-run
     logs, run summary table.
1.x  run_batch.py / batch_sigx_sweep.py for DWfinal.py.
"""

__version__ = "2.1.1"

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DEFAULT = os.path.join(HERE, "DWtunneling.py")
MIN_SIM_VERSION = (2, 1)

# ---- sweep definition (defaults; all overridable on the command line) ----
DETUNING_MEV = -0.09                       # paper convention: Delta = E_k - V0
SIGX_VALUES = [60, 70, 80, 90, 100, 110, 120, 130, 140]
COMMON = dict(                             # passed to DWtunneling.py as --KEY value
    V_STEP=0.2048,      # step to the doublet average: 0.538 meV - hbar*J0 = 0.512 meV
    N_TRAJ=300000,
    NX=0,               # 0 -> grid from DX
    DX=0.35,
    NY=512,
    DT=0.01,
    VEL_INTERP="psi",
    N_HIST=200,         # paths are not needed for the dwell plot; keep files small
    HIST_STRIDE=20,
    FIGS="false",       # figures can be made later with --REPLOT
    SEED=42,
)


def sim_version(path):
    with open(path, encoding="utf-8") as fh:
        m = re.search(r'__version__\s*=\s*"(\d+)\.(\d+)', fh.read())
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def detect_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                             timeout=10).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU "))
        return list(range(n)) if n else [0]
    except Exception:
        return [0]


def run_tag(delta, sigx):
    return f"D{delta:+.3f}_sigx{sigx:g}"


def existing_ok(json_path, delta, sigx, v_step):
    """True if a usable result for this point already exists."""
    try:
        with open(json_path, encoding="utf-8") as fh:
            d = json.load(fh)
        ver = tuple(int(v) for v in str(d.get("version", "0.0")).split(".")[:2])
        p = d.get("params", {})
        return (ver >= MIN_SIM_VERSION
                and abs(float(p.get("DETUNING_MEV", 1e9)) - delta) < 1e-9
                and abs(float(p.get("V_STEP", 1e9)) - v_step) < 1e-9
                and abs(float(d.get("sigx", -1)) - sigx) < 1e-9
                and p.get("VEL_INTERP", "v") == "psi")
    except Exception:
        return False


def build_cmd(sim, delta, sigx, outdir, tag, gpu, params):
    cmd = [sys.executable, sim, "--DETUNING_MEV", str(delta), "--SIGX", str(sigx),
           "--OUTDIR", outdir, "--RUN_TAG", tag]
    for k, v in params.items():
        cmd += [f"--{k}", str(v)]
    if gpu is not None:
        cmd += ["--DEVICE", str(gpu)]
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--outdir", default="batch_out")
    ap.add_argument("--delta", type=float, default=DETUNING_MEV,
                    help="detuning Delta = E_k - V0 in meV (paper convention)")
    ap.add_argument("--sigx", default=",".join(str(s) for s in SIGX_VALUES),
                    help="comma-separated sigma_x values (code units)")
    ap.add_argument("--gpus", default=None,
                    help="comma-separated GPU ids (default: all detected)")
    ap.add_argument("--sim", default=SIM_DEFAULT, help="path to DWtunneling.py")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override/add a DWtunneling parameter (repeatable)")
    ap.add_argument("--force", action="store_true", help="re-run existing points")
    ap.add_argument("--dry_run", action="store_true", help="print commands only")
    args = ap.parse_args()

    sim = os.path.abspath(args.sim)
    if not os.path.exists(sim):
        sys.exit(f"[ERROR] simulator not found: {sim}")
    ver = sim_version(sim)
    if ver < MIN_SIM_VERSION:
        sys.exit(f"[ERROR] {os.path.basename(sim)} is version {ver[0]}.{ver[1]}; "
                 f"need >= {MIN_SIM_VERSION[0]}.{MIN_SIM_VERSION[1]} "
                 "(earlier versions bias the trajectory dwell times by ~5%).")

    params = dict(COMMON)
    for kv in args.set:
        k, _, v = kv.partition("=")
        params[k.strip().upper()] = v.strip()
    sigxs = sorted({float(s) for s in args.sigx.split(",") if s.strip()}, reverse=True)
    gpus = ([int(g) for g in args.gpus.split(",")] if args.gpus else detect_gpus())
    outdir = os.path.abspath(args.outdir)
    logdir = os.path.join(outdir, "logs")
    os.makedirs(logdir, exist_ok=True)
    v_step = float(params["V_STEP"])

    jobs = []
    for s in sigxs:
        tag = run_tag(args.delta, s)
        js = os.path.join(outdir, f"VEL_{tag}.json")
        if not args.force and existing_ok(js, args.delta, s, v_step):
            print(f"[SKIP] {tag}: result exists ({os.path.basename(js)})")
            continue
        jobs.append((s, tag))

    print(f"[BATCH] DWtunneling v{ver[0]}.{ver[1]}  Delta = {args.delta:+.4f} meV  "
          f"V_STEP = {v_step}  GPUs = {gpus}  runs = {len(jobs)}  -> {outdir}")
    if args.dry_run:
        for s, tag in jobs:
            print("  " + " ".join(build_cmd(sim, args.delta, s, outdir, tag,
                                             gpus[0], params)))
        return

    free = queue.Queue()
    for g in gpus:
        free.put(g)

    def worker(sigx, tag):
        gpu = free.get()
        try:
            cmd = build_cmd(sim, args.delta, sigx, outdir, tag, gpu, params)
            log = os.path.join(logdir, f"{tag}.log")
            t0 = time.time()
            print(f"[START] {tag} on GPU {gpu}", flush=True)
            with open(log, "w", buffering=1, encoding="utf-8") as lf:
                lf.write("CMD: " + " ".join(cmd) + "\n\n")
                rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=HERE)
            ok = rc == 0 and os.path.exists(os.path.join(outdir, f"VEL_{tag}.json"))
            return dict(tag=tag, sigx=sigx, gpu=gpu, rc=rc, ok=ok,
                        dur=time.time() - t0, log=log)
        finally:
            free.put(gpu)

    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(worker, s, t) for s, t in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[{'OK' if r['ok'] else 'FAIL'}] {r['tag']} GPU{r['gpu']} rc={r['rc']} "
                  f"{r['dur']/60:.1f} min  log={r['log']}", flush=True)

    # summary table from the JSON files
    print("\n[SUMMARY]")
    print(f"  {'sigx':>6} {'wf dwell':>10} {'traj all':>10} {'ratio':>8} {'entered':>10} "
          f"{'Eq.(18)':>9} {'Born dev':>9}")
    for s in sorted(sigxs):
        js = os.path.join(outdir, f"VEL_{run_tag(args.delta, s)}.json")
        if not os.path.exists(js):
            print(f"  {s:6g}   (missing)")
            continue
        with open(js, encoding="utf-8") as fh:
            d = json.load(fh)
        ts, dg = d["tunneling_speed"], d.get("diagnostics", {})
        wf, al = ts.get("dwell_wf_integral"), ts.get("dwell_time_all_mean")
        print(f"  {s:6g} {wf:10.4f} {al:10.4f} {al/wf:8.4f} "
              f"{ts['dwell_time_entered_mean']:10.2f} {ts['tau_entered_theory']:9.2f} "
              f"{dg.get('born_dev', float('nan')):9.1e}")
    n_bad = sum(not r["ok"] for r in results)
    if n_bad:
        print(f"\n[WARNING] {n_bad} run(s) failed; see logs in {logdir}")
    print(f"\n[NEXT] python plot_dwell_time_from_batch.py {outdir} --delta {args.delta}")


if __name__ == "__main__":
    main()
