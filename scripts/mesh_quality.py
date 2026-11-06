"""
Element aspect ratios (longest over shortest edge) of the frustum_contact.py
meshes of the mesh-refinement and flank-band series, around the punch
(rho < 3 b and depth < 3 b, where the limit is 3:1) and farther away (10:1).

Each mesh is rebuilt with frustum_contact.build_mesh (L = 100 b, growth 0.3,
as on Koa); the 1 nm meshes take about 8 min each. Writes one row per mesh
and region to <out-dir>/mesh_quality.csv.

Run from the repo root:
    python scripts/mesh_quality.py [--out-dir figures_contact] [--only band12_h4,mesh_h4]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import frustum_contact as fc  # noqa: E402

L_FACTOR, GROWTH = 100, 0.3
MESHES = [  # name, h_min (nm), band (nm)
    ("mesh_h4", 4, 0), ("mesh_h2", 2, 0), ("mesh_h1", 1, 0),
    ("band12_h4", 4, 12), ("band12_h2", 2, 12), ("band12_h1", 1, 12),
]
NEAR_B = 3.0                     # "around the punch": rho < 3 b and z > -3 b
LIMITS = {"around the punch": 3.0, "farther away": 10.0}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    p.add_argument("--only", default=None, help="comma-separated mesh names (default: all six)")
    return p.parse_args(argv)


def quality_rows(name, h_nm, band_nm):
    domain, _, _ = fc.build_mesh(L_FACTOR, 1e-3 * h_nm, GROWTH, MPI.COMM_WORLD, band=1e-3 * band_nm)
    ratio = fc.edge_aspect_ratio(domain)
    n_local = domain.topology.index_map(3).size_local
    centre = domain.geometry.x[domain.geometry.dofmap[:n_local, :4]].mean(axis=1)
    near = (np.hypot(centre[:, 0], centre[:, 1]) < NEAR_B * fc.B_FLAT) & (centre[:, 2] > -NEAR_B * fc.B_FLAT)
    rows = []
    for region, sel in (("around the punch", near), ("farther away", ~near)):
        r = ratio[sel]
        limit = LIMITS[region]
        rows.append({"mesh": name, "h_min_nm": h_nm, "band_nm": band_nm, "cells": len(ratio), "region": region,
                     "cells_in_region": len(r), "median": round(float(np.median(r)), 3),
                     "p99": round(float(np.percentile(r, 99)), 3), "max": round(float(r.max()), 3),
                     "limit": limit, "over_limit": int(np.sum(r > limit)),
                     "over_limit_pct": round(100 * float(np.mean(r > limit)), 4)})
    return rows


def main(argv=None):
    args = parse_args(argv)
    only = set(args.only.split(",")) if args.only else None
    out = Path(args.out_dir) / "mesh_quality.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = None
        for name, h_nm, band_nm in MESHES:
            if only and name not in only:
                continue
            t0 = time.perf_counter()
            for row in quality_rows(name, h_nm, band_nm):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                print(f"  {name:10s} {row['region']:17s} {row['cells_in_region']:9d} cells: median {row['median']:.2f}, "
                      f"99% {row['p99']:.2f}, max {row['max']:.2f}; over {row['limit']:g}:1 {row['over_limit']} "
                      f"({row['over_limit_pct']:.3f} %)", flush=True)
            f.flush()
            print(f"  ({name}: {time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"  {out}")


if __name__ == "__main__":
    main()
