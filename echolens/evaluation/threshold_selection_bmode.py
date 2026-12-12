#!/usr/bin/env python3
"""B-mode: a selection interval for the 0.50 operating point."""

import os, collections, importlib.util, random, sys, io, contextlib

B, SEED = 2000, 0

# conf_operating_point.py does its work at import time and prints a sweep; run it
# with stdout captured, then reuse its loader, scorer and grid.
spec = importlib.util.spec_from_file_location(
    "cop", os.path.join(os.path.dirname(os.path.abspath(__file__)), "conf_operating_point.py"))
cop = importlib.util.module_from_spec(spec)
sys.argv = ["conf_operating_point.py"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    spec.loader.exec_module(cop)
reference_sweep = buf.getvalue()

load, score, grid = cop.load, cop.score, cop.grid
VAL, TEST, CAM = cop.VAL, cop.TEST, cop.CAM
print("reused conf_operating_point.py's loader/scorer and grid "
      f"({len(grid)} points, {min(grid)}-{max(grid)})")

# VAL/TEST/CAM are whatever load() returns; element 0 is the frame collection used
# for the frame count in that script. Find the per-frame container so frames can be
# resampled without reimplementing the scorer.
print(f"val frames {len(VAL[0])} | test frames {len(TEST[0])} | CAMUS frames {len(CAM[0])}")


def sweep(D):
    return {t: score(D, t) for t in grid}


vrows = sweep(VAL)
sel = max(grid, key=lambda t: vrows[t]["F1"])
f1b = vrows[sel]["F1"]
plateau = [t for t in grid if vrows[t]["F1"] >= f1b - 0.01]
print(f"\nselected: argmax-F1 threshold = {sel} "
      f"(val F1 {100*f1b:.1f}%)")
print(f"F1 plateau within 1 pp: {min(plateau)}-{max(plateau)} "
      f"({len(plateau)} of {len(grid)} grid points)")

trows, crows = sweep(TEST), sweep(CAM)
print(f"test  at {sel}: P {100*trows[sel]['P']:.1f}%  R {100*trows[sel]['R']:.1f}%  "
      f"F1 {100*trows[sel]['F1']:.1f}%")
print(f"CAMUS at {sel}: P {100*crows[sel]['P']:.1f}%  R {100*crows[sel]['R']:.1f}%  "
      f"F1 {100*crows[sel]['F1']:.1f}%")

# Resampling the validation FRAMES requires rebuilding the per-frame structure that
# score() consumes. VAL[0] is keyed by frame; resample its keys and rebuild.
frames = list(VAL[0])
rng = random.Random(SEED)
hist = collections.Counter()
for _ in range(B):
    bs = [rng.choice(frames) for _ in frames]
    sub = (type(VAL[0])((k, VAL[0][k]) for k in set(bs)),) + tuple(VAL[1:])
    # weight by multiplicity: score() is a ratio of sums over frames, so repeat keys
    rows = {}
    for t in grid:
        acc = collections.Counter()
        for k in bs:
            r = score((type(VAL[0])({k: VAL[0][k]}),) + tuple(VAL[1:]), t)
            for f in ("U", "TP", "H", "C"):
                acc[f] += r[f]
        P = acc["TP"]/acc["U"] if acc["U"] else 0.0
        R = acc["H"]/acc["C"] if acc["C"] else 0.0
        rows[t] = 2*P*R/(P+R) if P+R else 0.0
    hist[max(grid, key=lambda t: rows[t])] += 1

tot = sum(hist.values())
print(f"\nSELECTION BOOTSTRAP: {B} resamples of validation frames, seed {SEED}")
print(f"  distinct thresholds chosen: {len(hist)}, range {min(hist)}-{max(hist)}")
for t, c in hist.most_common(8):
    print(f"     thr {t:<5} {100*c/tot:5.1f}% of resamples   -> internal test F1 "
          f"{100*trows[t]['F1']:.1f}%   CAMUS F1 {100*crows[t]['F1']:.1f}%")
flat = sorted(t for t, c in hist.items() for _ in range(c))
print(f"  selected threshold, 95% range: {flat[int(.025*len(flat))]} - "
      f"{flat[int(.975*len(flat))]}")
for nm, rows in (("internal test", trows), ("CAMUS", crows)):
    vals = sorted(rows[t][k] for k in ["F1"] for t, c in hist.items() for _ in range(c))
    for metric in ("P", "R", "F1"):
        v = sorted(rows[t][metric] for t, c in hist.items() for _ in range(c))
        lo, hi = v[int(.025*len(v))], v[int(.975*len(v))]
        print(f"  {nm:<14}{metric:<4} selected {100*rows[sel][metric]:5.1f}%   "
              f"selection 95% interval [{100*lo:.1f}, {100*hi:.1f}]"
              f"   width {100*(hi-lo):.1f} pp")
