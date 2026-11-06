"""
Stage 2 check of the coupled solve (elastic_punch_contact.solve_coupled) on
the coarse meshes of tests/test_punch_coupling.py: the diamond punch pressed
into steel by its top, the flat punch to 0.7 um and the frustum to 4.8 um
(past the small-strain limit, so that its flank contact spans elements of
these meshes). For each punch it prints:
  - a punch a million times stiffer than diamond, against the rigid punch;
  - the misfit of each pass, with and without Aitken relaxation. Unrelaxed,
    each pass shrinks it by the ratio of the punch's compliance to the
    substrate's for its slowest shape;
  - the loads on the shaft, the contact and the substrate's base;
  - the punch's shortening c on the axis, at the edge and weighted by the
    ring forces (sum F_k c_k / F, the work-conjugate mean), against its shaft
    in uniaxial stress, F H / (pi E b R) with R the radius at its top; the
    same with the confined modulus M, a lower bound on the weighted mean
    (complementary energy: each section carries F); and its tip as a
    half-space, F / (2 b E*), the indenter's term in the reduced modulus;
  - the load against the rigid punch's, and the reduced-modulus estimate.

Coarse meshes: the numbers check the coupling, not the physics (stage 3).
About 3 min on the Mac. Run from the repo root:
    python scripts/coupling_check.py | tee figures_contact/coupling_check.txt
"""
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import elastic_punch_contact as ep  # noqa: E402
import frustum_contact as fc  # noqa: E402

L_FACTOR, H_MIN, GROWTH = 10.0, 0.1, 0.6        # the coupling tests' coarse meshes
H_MAX, BAND = 0.1, 0.6
DEPTH = {"fp": 0.7, "fec": 4.8}                  # um, the displacement of the punch's top


def punch_compliances(punch):
    """
    Shortening of the punch per unit load (um/uN): its shaft in uniaxial
    stress, int dz / (E pi R(z)^2) = H / (pi E b R) with R the radius at its
    top; the same with the confined modulus M = E (1 - nu) / ((1 + nu)(1 - 2 nu))
    in place of E; and its tip as a half-space, 1 / (2 b E*).
    """
    b, H, E, nu = fc.B_FLAT, ep.H_FACTOR * fc.B_FLAT, ep.E_PUNCH, ep.NU_PUNCH
    R = b if punch == "fp" else b + H * np.tan(fc.ALPHA)
    M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    return H / (np.pi * E * b * R), H / (np.pi * M * b * R), (1 - nu**2) / (2 * b * E)


def rings(punch):
    """Ring nodes over the punch's lower surface: the face, and the frustum's flank band"""
    if punch == "fp":
        return fc.ring_nodes(H_MIN, GROWTH, r_out=fc.B_FLAT)
    return fc.ring_nodes(H_MIN, GROWTH, r_out=fc.B_FLAT + BAND, band=BAND)


def contact_edge(model):
    """The frustum's contact radius, averaged over three rays"""
    radii = fc.B_FLAT + np.linspace(-H_MIN, BAND, 1401)
    return float(np.mean(fc.contact_edge(model, radii, np.radians([5.0, 45.0, 85.0]))))


def fmt(values):
    return " ".join(f"{v:.1e}" for v in values)


def main():
    comm = MPI.COMM_WORLD
    b = fc.B_FLAT
    domain, _, ft = fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=comm, band=BAND)
    punch_meshes = {p: ep.build_punch_mesh(p, ep.H_FACTOR, H_MIN, GROWTH, comm, h_max_factor=H_MAX, band=BAND)
                    for p in ("fp", "fec")}
    flat = fc.setup_model(domain, ft, "fp", degree=2, kappa0=1e3, solver="mumps")
    fc.solve_depth(flat, DEPTH["fp"])

    def coupled(punch, E, **kwargs):
        """The rigid punch's solve, then the coupled solve from it, as in the tests"""
        substrate = fc.setup_model(domain, ft, punch, degree=2, kappa0=1e3, solver="mumps")
        if punch == "fec":
            fc.start_from(substrate, flat.uh, DEPTH["fp"])        # the frustum starts from the flat punch
        punch_domain, _, punch_ft = punch_meshes[punch]
        elastic = ep.setup_punch(punch_domain, punch_ft, punch, E=E, solver="mumps")
        rigid = fc.solve_depth(substrate, DEPTH[punch])
        if punch == "fec":
            rigid["edge"] = contact_edge(substrate)
        t0 = time.perf_counter()
        res = ep.solve_coupled(substrate, elastic, DEPTH[punch], rings(punch), **kwargs)
        res["seconds"] = time.perf_counter() - t0
        p, area = fc.ring_pressure(substrate, rings(punch))
        res["ring_forces"] = p * area
        if punch == "fec":
            res["edge"] = contact_edge(substrate)
        return rigid, res

    for punch in ("fp", "fec"):
        D, nodes = DEPTH[punch], rings(punch)
        shaft, confined, tip = punch_compliances(punch)
        print(f"{punch.upper()} at D = {1e3 * D:.0f} nm: {len(nodes)} rings, out to r - b = {1e3 * (nodes[-1] - b):.0f} nm")

        rigid, res = coupled(punch, 1e6 * ep.E_PUNCH)
        print(f"  punch 1e6 x stiffer than diamond: max|c| / D = {np.max(np.abs(res['rise'])) / D:.1e}, "
              f"F / F_rigid - 1 = {res['F'] / rigid['F'] - 1:+.1e} ({res['coupling_iterations']} passes)")

        rigid, res = coupled(punch, ep.E_PUNCH)
        _, plain = coupled(punch, ep.E_PUNCH, aitken=False)
        for name, run in (("Aitken", res), ("unrelaxed", plain)):
            print(f"  diamond, {name:9s}: {run['coupling_iterations']:2d} passes, {run['newton_iterations']:2d} Newton "
                  f"iterations, {run['seconds']:3.0f} s; misfit per pass {fmt(run['coupling_misfit'])}")
        misfit = np.array(plain["coupling_misfit"])
        print(f"    unrelaxed misfit ratio over the last passes: {fmt(misfit[-3:] / misfit[-4:-1])}")
        print(f"  loads: F_rigid = {rigid['F']:.1f} uN, F = {res['F']:.1f} uN; "
              f"F_top / F - 1 = {res['F_top'] / res['F'] - 1:+.1e}, F_bottom / F - 1 = {res['F_bottom'] / res['F'] - 1:+.1e}")
        F, c = res["F"], res["rise"]
        c0, cb = c[0], np.interp(b, nodes, c)
        c_mean = np.dot(res["ring_forces"], c) / res["ring_forces"].sum()
        print(f"  shortening: c(0) = {1e3 * c0:.1f} nm, c(b) = {1e3 * cb:.1f} nm, weighted mean {1e3 * c_mean:.1f} nm; "
              f"F times the shaft's compliance {1e3 * F * shaft:.1f} nm, its lower bound {1e3 * F * confined:.1f} nm, "
              f"the half-space tip's {1e3 * F * tip:.1f} nm")
        print(f"    weighted mean = shaft + {(c_mean - F * shaft) / (F * tip):.3f} x half-space tip")
        # Reduced-modulus view: the substrate indented by D - c(0), the punch's
        # compliance relative to the substrate's half-space value 1 / (2 b E*_steel)
        ratio = {k: v * 2 * b * fc.E_STAR for k, v in (("shaft", shaft), ("tip", tip))}
        print(f"  c(0) / (D - c(0)) = {c0 / (D - c0):.3f}; relative to the substrate's half-space compliance: "
              f"shaft {ratio['shaft']:.3f}, half-space tip {ratio['tip']:.3f} (E*_steel / E*_diamond)")
        print(f"  F / F_rigid = {F / rigid['F']:.4f}; (D - c(0)) / D = {(D - c0) / D:.4f}; reduced modulus "
              f"1 / (1 + tip) = {1 / (1 + ratio['tip']):.4f}, with the shaft 1 / (1 + tip + shaft) = "
              f"{1 / (1 + ratio['tip'] + ratio['shaft']):.4f}")
        if punch == "fec":
            print(f"  contact edge (3 rays): a - b = {1e3 * (rigid['edge'] - b):.0f} nm rigid, "
                  f"{1e3 * (res['edge'] - b):.0f} nm diamond")


if __name__ == "__main__":
    main()
