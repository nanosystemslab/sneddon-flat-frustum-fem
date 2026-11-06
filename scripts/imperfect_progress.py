"""
Read of the tilted and composite runs from their Koa logs, including runs that have not
finished and written simulation_parameters.json. Uses the newest log of each run in
logs/koa/ (pulled by hpc/koa/sync_from_koa.sh); each run's stiffness k = F/D comes from
the aligned half model with the same mesh arguments (aligned_run). The polycarbonate
master curve reads the 16 nm FP runs through logged_depths. The tables in the paper come
from scripts/imperfection_results.py.

    python scripts/imperfect_progress.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

B = 10.728
E_STAR = 200_000.0 / (1.0 - 0.28**2)
LINE = re.compile(r"^  D = +([-\d.]+) nm \(h = +([-\d.]+)\): F = +([-\d.]+) mN .*?M = +([-\d.]+) mN um \(ref +([-\d.]+)\), "
                  r"area/pi b\^2 = ([\d.]+), edge ([-+\d.na]+) nm, (\d+) Newton")


def newest_logs(logs_dir=None):
    runs = {}
    for path in Path(logs_dir or REPO / "logs" / "koa").glob("sfff-imp_*.out"):
        head = path.read_text(errors="replace").split("\n", 1)[0]
        m = re.match(r"\[task \d+\] (\S+) ", head)
        job = int(re.search(r"sfff-imp_(\d+)_", path.name).group(1))
        if m and (m.group(1).startswith(("tilt_", "composite_"))):
            if m.group(1) not in runs or job > runs[m.group(1)][0]:
                runs[m.group(1)] = (job, path)
    return {name: path for name, (job, path) in sorted(runs.items())}


def aligned_run(name):
    """The aligned half model with the same mesh arguments as the tilted or composite run name:
    tilt_<deg>deg_h<h><suffix> -> tilt_0deg_h<h><suffix>, composite_<deg>deg_r<r>_h<h> -> tilt_0deg_h<h>."""
    m = re.fullmatch(r"tilt_[\d.]+deg_h(\d+)(\S*)", name) or re.fullmatch(r"composite_[\d.]+deg_r\d+_h(\d+)()", name)
    return f"tilt_0deg_h{m.group(1)}{m.group(2)}" if m else None


def aligned_stiffness(run="tilt_0deg_h16"):
    """Load per depth of the aligned half model (mN/nm), from its finished run."""
    base = json.loads((REPO / "results_imperfect" / run / "simulation_parameters.json").read_text())
    return np.mean([r["F_fem_uN"] / r["D_um"] for r in base["results"]["fp"]]) * 1e-6


def logged_depths(logs_dir=None):
    """Every solved depth of the tilted and composite runs in their newest logs, as dicts."""
    for name, path in newest_logs(logs_dir).items():
        deg = float(re.search(r"_([\d.]+)deg", name).group(1))
        if deg == 0.0:
            continue
        unit = 1e3 * B * np.tan(np.radians(deg))
        punch, tilted = None, True
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r"^=== (\w+) ", line)
            if m:
                punch = m.group(1)
                t = re.search(r"tilt ([\d.]+) deg", line)       # a --sharp-baseline section is aligned
                tilted = t is None or float(t.group(1)) > 0.0
            m = LINE.match(line)
            if m and tilted:
                D, h, F, M, M_ref, area = (float(v) for v in m.groups()[:6])
                yield dict(name=name, log=path.name, theta_deg=deg, punch=punch, D=D, h=h, eta=h / unit, F=F,
                           M_ratio=M / M_ref, area=area, newton=int(m.group(8)))


def main():
    stiffness = {}
    print("k = F/D of each run's aligned half model (aligned_run); runs without one print no F/(k h) or F/(k D)\n")
    print(f"{'run':28s} {'punch':5s} {'D nm':>8s} {'h nm':>8s} {'eta':>6s} {'F/(k h)':>8s} {'1-1/eta':>8s} "
          f"{'F/(k D)':>8s} {'M/M_full':>9s} {'area':>7s} {'Newton':>6s}")
    last = None
    for r in logged_depths():
        if last is not None and r["name"] != last["name"]:
            print(f"{'':28s} ({last['name']}: {last['log']})")
        last = r
        name, punch, D, h, F, eta, its, area = r["name"], r["punch"], r["D"], r["h"], r["F"], r["eta"], r["newton"], r["area"]
        base = aligned_run(name)
        if base not in stiffness:
            path = REPO / "results_imperfect" / str(base) / "simulation_parameters.json"
            stiffness[base] = aligned_stiffness(base) if path.exists() else None
        k = stiffness[base]
        full = f"{1 - 1 / eta:8.4f}" if eta >= 3.0 else f"{'':8s}"
        by_h = f"{F / (k * h):8.4f}" if k else f"{'':8s}"
        by_D = f"{F / (k * D):8.4f}" if k and D > 0 else f"{'':8s}"
        print(f"{name:28s} {punch:5s} {D:8.1f} {h:8.2f} {eta:6.3f} {by_h} {full} {by_D} "
              f"{r['M_ratio']:9.4f} {area:7.4f} {its:6d}")
    if last is not None:
        print(f"{'':28s} ({last['name']}: {last['log']})")


if __name__ == "__main__":
    main()
