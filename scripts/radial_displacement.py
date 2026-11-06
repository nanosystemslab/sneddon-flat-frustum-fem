"""
Radial displacement of the substrate's top surface around the punch edge at
the small-strain limit (842.5 nm), for the flat punch and the frustum, against
the half-space flat punch's u_r(b) = -(1 - 2 nu) D / (pi (1 - nu)).

frustum_contact.py, like the handbook, measures the gap vertically at the
reference position and leaves u_r out of it. On the frustum's flank the full
first-order gap also has cot(alpha) (u_r of the substrate - u_r of the punch);
this measures how large that term is next to the 11 nm of flank contact.

A small, coarse domain is enough, since u_r varies slowly across the edge:
L = 20 b, h_min = 20 nm, growth 0.3 (loads about 4 % above the handbook),
MUMPS; about 10 min on the Mac.

Run from the repo root:
    python scripts/radial_displacement.py
"""
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402
import frustum_contact as fc  # noqa: E402

D = 0.8425                                      # um, the runs' last depth


def main():
    b, nu = fc.B_FLAT, fc.NU_SUBSTRATE
    domain, _, facet_tags = fc.build_mesh(L_factor=20.0, h_min=0.02, growth=0.3, comm=MPI.COMM_WORLD)
    r = np.array([0.5 * b, 0.9 * b, b - 0.02, b, b + 0.011, b + 0.1])
    points = np.column_stack([r, np.zeros_like(r), np.zeros_like(r)])      # on y = 0, u_x = u_r
    handbook = {"fp": an.fp_force(D, b, fc.E_STAR),
                "fec": an.solution_at_depth(D, b, fc.ALPHA, fc.E_SUBSTRATE, nu)["F"]}
    for punch in ("fp", "fec"):
        model = fc.setup_model(domain, facet_tags, punch, degree=2, kappa0=1e3, solver="mumps")
        res = fc.solve_depth(model, D)
        u = fc.displacement_at(model, points)
        print(f"{punch}: D = {1e3 * D:.1f} nm, F/F_handbook - 1 = {100 * (res['F'] / handbook[punch] - 1):+.2f} %")
        for ri, ui in zip(r, u):
            print(f"   rho - b = {1e3 * (ri - b):+8.1f} nm: u_r = {1e3 * ui[0]:+8.1f} nm, u_z = {1e3 * ui[2]:+8.1f} nm")
    print(f"half-space flat punch at the edge: u_r(b) = -(1-2nu) D / (pi (1-nu)) = "
          f"{-1e3 * (1 - 2 * nu) * D / (np.pi * (1 - nu)):.1f} nm")


if __name__ == "__main__":
    main()
