"""
A diamond punch's series compliance against its height. The coupled runs of
elastic_punch_contact.py show that F = F_rigid (D - C F), where C is the punch's
shortening weighted by the rigid punch's contact forces, per unit load; reciprocity makes
that exact with the shortening under the elastic punch's own contact forces, while the
contact set holds. Here the punch is loaded by the rigid punch's pressure instead, which
needs no contact solve, so the height can be swept cheaply; that substitution is the
approximation (C within 0.1 % of the coupled frustum and 2.7 % of the coupled cylinder at
H = 2 b, the estimate on a 16 nm mesh and the coupled runs on 4 nm). The
cylinder keeps softening with height; the frustum's shaft saturates, as its section grows.

Run:
    python punch_height_compliance.py --out figures_contact/punch_height_compliance.txt
"""

import argparse
import os

import numpy as np
from mpi4py import MPI

import elastic_punch_contact as ep
import frustum_contact as fc

B = fc.B_FLAT
_T_NODES, _T_WEIGHTS = np.polynomial.legendre.leggauss(16)


def rigid_ring_forces(nodes, F):
    """
    The sector's share of the load F on each ring hat, under the flat punch's exact
    pressure F / (2 pi b sqrt(b^2 - r^2)): (1/4) int N_k(r) r / (b sqrt(b^2 - r^2)) dr F,
    in t = sqrt(b^2 - r^2), where the integrand is smooth.
    """
    nodes = np.asarray(nodes, dtype=float)
    inside = nodes[nodes <= B * (1.0 + 1e-12)]
    forces = np.zeros(len(nodes))
    for i in range(len(inside) - 1):
        r0, r1 = inside[i], min(inside[i + 1], B)
        t0, t1 = np.sqrt(max(B**2 - r0**2, 0.0)), np.sqrt(max(B**2 - r1**2, 0.0))
        t = 0.5 * (t0 + t1) + 0.5 * (t0 - t1) * _T_NODES
        w = 0.5 * (t0 - t1) * _T_WEIGHTS
        r = np.sqrt(B**2 - t**2)
        up = (r - r0) / (r1 - r0)
        forces[i] += np.sum(w * (1.0 - up))
        forces[i + 1] += np.sum(w * up)
    return 0.25 * F / B * forces


def shaft_compliance(punch, H_factor, E):
    """Uniaxial compression of the shaft: H / (pi E b R), R the radius at the top."""
    H = H_factor * B
    R = B + H * np.tan(fc.ALPHA) if punch == "fec" else B
    return H / (np.pi * E * B * R)


def load_ratio(C, k_rigid):
    """F / F_rigid at equal top displacement, k_rigid the rigid punch's stiffness."""
    return 1.0 / (1.0 + C * k_rigid)


def series_compliance(punch, H_factor, E, nu, h_min=0.016, growth=0.3, h_max_factor=0.05, solver="gamg",
                      comm=MPI.COMM_WORLD):
    """The punch's series compliance C (um/uN), its shaft term, and the rest as a fraction of the half-space tip's."""
    domain, _, ft = ep.build_punch_mesh(punch, H_factor, h_min, growth, comm, h_max_factor=h_max_factor)
    model = ep.setup_punch(domain, ft, punch, E=E, nu=nu, solver=solver)
    nodes = fc.ring_nodes(h_min, growth)
    F = 1.0
    forces = rigid_ring_forces(nodes, F)
    ep.set_ring_forces(model, nodes, forces)
    ep.solve_punch(model)
    c, _ = ep.surface_profile(model, nodes)
    C = 4.0 * float(np.sum(forces * c)) / F**2
    shaft = shaft_compliance(punch, H_factor, E)
    tip = (1.0 - nu**2) / (2.0 * B * E)
    return {"C_um_per_uN": C, "shaft_um_per_uN": shaft, "tip_fraction": (C - shaft) / tip,
            "cells": domain.topology.index_map(3).size_global}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diamond punch's series compliance against its height")
    parser.add_argument("--hmin-nm", type=float, default=16.0)
    parser.add_argument("--growth", type=float, default=0.3)
    parser.add_argument("--out", type=str, default="figures_contact/punch_height_compliance.txt")
    args = parser.parse_args(argv)
    # Punch elements grow with the height: their facets matter less in a wider shaft
    sweep = [(1.0, 0.05), (2.0, 0.05), (5.0, 0.15), (10.0, 0.3)]
    k = 2.0 * B * fc.E_STAR
    lines = [f"Series compliance C of a diamond punch under the rigid flat punch's pressure, h_min = {args.hmin_nm:g} nm, "
             f"growth {args.growth:g}; F/F_rigid = 1/(1 + C k), k = 2 b E* on steel = {k/1e3:.1f} mN/um"]
    results = {}
    for E_gpa, nu in ((1200.0, 0.2), (1140.0, 0.07)):
        lines.append(f"\nE = {E_gpa:g} GPa, nu = {nu:g}")
        for punch in ("fp", "fec"):
            for H_factor, hmax in sweep:
                res = series_compliance(punch, H_factor, 1e3 * E_gpa, nu, h_min=1e-3 * args.hmin_nm, growth=args.growth,
                                        h_max_factor=hmax)
                results[(E_gpa, punch, H_factor)] = res
                C = res["C_um_per_uN"]
                lines.append(f"  {punch:3s} H = {H_factor:4g} b: C = {1e3*1e3*C:9.6f} nm/mN = shaft {1e3*1e3*res['shaft_um_per_uN']:9.6f} "
                             f"+ {res['tip_fraction']:.3f} x tip; F/F_rigid on steel {load_ratio(C, k):.4f}; "
                             f"{res['cells']} cells")
                if MPI.COMM_WORLD.rank == 0:
                    print(lines[-1], flush=True)
        for H_factor, _ in sweep:
            fp, fec = results[(E_gpa, "fp", H_factor)], results[(E_gpa, "fec", H_factor)]
            ratio = load_ratio(fec["C_um_per_uN"], k) / load_ratio(fp["C_um_per_uN"], k) - 1.0
            lines.append(f"  H = {H_factor:4g} b: FEC/FP - 1 on steel at equal top displacement {100*ratio:+.2f} %")
            if MPI.COMM_WORLD.rank == 0:
                print(lines[-1], flush=True)
    if MPI.COMM_WORLD.rank == 0:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
