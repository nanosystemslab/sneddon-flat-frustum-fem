"""
Tests for the elastic punch of elastic_punch_contact.py on small, coarse
sector meshes: its mesh, and its elastic solve under ring forces on its
lower surface. Expected values come from exact geometry, uniaxial
compression and equilibrium, not from the FEM itself.
"""

import numpy as np
import pytest
from mpi4py import MPI

import elastic_punch_contact as ep
import frustum_analytical as an
import frustum_contact as fc

B = 10.728
ALPHA = np.radians(30.0)
E_STAR = 200_000.0 / 0.9216
H = ep.H_FACTOR * B
H_MIN, GROWTH = 0.1, 0.6       # um; coarse on purpose, as in test_frustum_contact.py
H_MAX = 0.1                    # largest element / b, twice the scripts' default
BAND = 0.6                     # um; the frustum's flank band in these tests


@pytest.fixture(scope="module", params=["fp", "fec"])
def punch_mesh(request):
    return request.param, ep.build_punch_mesh(request.param, ep.H_FACTOR, H_MIN, GROWTH, MPI.COMM_WORLD,
                                              h_max_factor=H_MAX, band=BAND)


@pytest.fixture(scope="module")
def fp_punch():
    domain, _, ft = ep.build_punch_mesh("fp", ep.H_FACTOR, H_MIN, GROWTH, MPI.COMM_WORLD, h_max_factor=H_MAX)
    return ep.setup_punch(domain, ft, "fp", solver="mumps")


@pytest.fixture(scope="module")
def fec_punch():
    domain, _, ft = ep.build_punch_mesh("fec", ep.H_FACTOR, H_MIN, GROWTH, MPI.COMM_WORLD,
                                        h_max_factor=H_MAX, band=BAND)
    return ep.setup_punch(domain, ft, "fec", solver="mumps")


def _facet_midpoints(domain, facets):
    from dolfinx.mesh import compute_midpoints
    return compute_midpoints(domain, domain.topology.dim - 1, facets)


def test_punch_facets_are_classified_by_position(punch_mesh):
    punch, (domain, _, ft) = punch_mesh
    tol = 1e-9 * H
    # Flank facets are chords of the curved wall: their midpoints lie inside
    # it by up to h^2 / (8 r) for elements h on a wall of radius r
    sag = 0.3

    def on_flank(x):
        r_wall = B + x[:, 2] * np.tan(ALPHA) if punch == "fec" else B
        r = np.hypot(x[:, 0], x[:, 1])
        return (r < r_wall + tol) & (r > r_wall - sag) & (x[:, 2] > -tol) & (x[:, 2] < H + tol)

    checks = {
        ep.FACE_TAG: lambda x: (np.abs(x[:, 2]) < tol) & (np.hypot(x[:, 0], x[:, 1]) < B),
        ep.TOP_TAG: lambda x: np.abs(x[:, 2] - H) < tol,
        ep.FLANK_TAG: on_flank,
        ep.PUNCH_SYM_X_TAG: lambda x: np.abs(x[:, 0]) < tol,
        ep.PUNCH_SYM_Y_TAG: lambda x: np.abs(x[:, 1]) < tol,
    }
    for tag, inside in checks.items():
        mid = _facet_midpoints(domain, ft.find(tag))
        assert MPI.COMM_WORLD.allreduce(len(mid), op=MPI.SUM) > 0, tag
        assert np.all(inside(mid)), f"{punch}: tag {tag} has misplaced facets"


def test_punch_face_is_a_quarter_disk(punch_mesh):
    import ufl
    from dolfinx import fem
    _, (domain, _, ft) = punch_mesh
    ds = ufl.Measure("ds", domain=domain, subdomain_data=ft)
    one = fem.Constant(domain, 1.0)
    area = MPI.COMM_WORLD.allreduce(fem.assemble_scalar(fem.form(one * ds(ep.FACE_TAG))), op=MPI.SUM)
    assert area == pytest.approx(np.pi * B**2 / 4, rel=1e-4)


def _median_flank_element_size(domain, facet_tags, r_lo, r_hi):
    """Median edge length of the flank facets with centroids over r_lo < r < r_hi."""
    from dolfinx.mesh import entities_to_geometry
    facets = facet_tags.find(ep.FLANK_TAG)
    xyz = domain.geometry.x[entities_to_geometry(domain, domain.topology.dim - 1, facets)]
    r = np.hypot(*xyz.mean(axis=1)[:, :2].T)
    edges = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2).mean(axis=1)
    return np.median(edges[(r > r_lo) & (r < r_hi)])


def test_band_refines_the_punch_flank_to_the_edge_element_size():
    # As on the substrate: with the band the frustum's flank stays at h_min
    # over b < r < b + band, where the substrate can touch it
    sizes = {}
    for w in (0.0, BAND):
        domain, _, ft = ep.build_punch_mesh("fec", ep.H_FACTOR, H_MIN, GROWTH, MPI.COMM_WORLD,
                                            h_max_factor=H_MAX, band=w)
        sizes[w] = _median_flank_element_size(domain, ft, B + 0.25 * BAND, B + 0.75 * BAND)
    assert sizes[BAND] < 1.5 * H_MIN < sizes[0.0]


def test_projected_ring_areas_cover_the_face_and_the_flank(fp_punch, fec_punch):
    # The lower surface is weighted by its projection on the substrate,
    # int phi_i |n_z| ds: the 60-degree flank counts half its area
    def exact(nodes):
        lo, mid, hi = np.r_[nodes[0], nodes[:-1]], nodes, np.r_[nodes[1:], nodes[-1]]
        return np.pi / 2 * ((mid - lo) * (lo + 2 * mid) + (hi - mid) * (2 * mid + hi)) / 6

    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    _, area = ep.surface_profile(fp_punch, nodes)
    assert np.sum(area) == pytest.approx(np.pi * B**2 / 4, rel=1e-4)

    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B + BAND, band=BAND)
    _, area = ep.surface_profile(fec_punch, nodes)
    flank = (np.r_[nodes[0], nodes[:-1]] > B) & (np.r_[nodes[1:], np.inf] < nodes[-1])
    assert np.count_nonzero(flank) >= 3
    assert area[flank] == pytest.approx(exact(nodes)[flank], rel=0.25)
    assert np.sum(area[flank]) == pytest.approx(np.sum(exact(nodes)[flank]), rel=0.05)


def test_rigid_translation_has_a_flat_profile(fec_punch):
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B + BAND, band=BAND)
    fec_punch.uh.interpolate(lambda x: np.vstack([np.zeros_like(x[0]), np.zeros_like(x[0]),
                                                  np.full_like(x[0], 0.042)]))
    c, area = ep.surface_profile(fec_punch, nodes)
    assert np.all(area > 0.0)
    assert c == pytest.approx(np.full(len(nodes), 0.042), rel=1e-12)


def test_uniform_pressure_shortens_the_cylinder_by_F_H_over_E_A(fp_punch):
    # A uniform pressure on the face of a cylinder with a frictionless top is
    # uniaxial stress -p throughout: the face rises p H / E above the top,
    # which carries p A. The flat facets of the curved side wall tilt off it
    # and carry no traction, which costs this mesh 0.07-0.22 %; a top bonded
    # to the shaft would shorten it 0.8-1.1 % less
    p0 = 1000.0
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    _, area = ep.surface_profile(fp_punch, nodes)
    ep.set_ring_forces(fp_punch, nodes, p0 * area)
    res = ep.solve_punch(fp_punch)
    c, _ = ep.surface_profile(fp_punch, nodes)
    assert c == pytest.approx(np.full(len(nodes), p0 * H / ep.E_PUNCH), rel=3e-3)
    assert res["F_top"] == pytest.approx(fc.N_SECTORS * p0 * np.sum(area), rel=1e-10)


def _handbook_ring_forces(model, nodes, D=4.8):
    """Ring forces of the handbook frustum pressure at depth D on the punch's rings."""
    a = an.radius_from_depth(D, B, ALPHA)
    _, area = ep.surface_profile(model, nodes)
    return an.ring_average(lambda r: an.pressure(r, a, B, ALPHA, E_STAR), nodes) * area


def test_top_carries_the_ring_forces(fec_punch):
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B + BAND, band=BAND)
    forces = _handbook_ring_forces(fec_punch, nodes)
    assert np.count_nonzero(forces[nodes > B]) >= 2              # some load on the flank
    ep.set_ring_forces(fec_punch, nodes, forces)
    assert fec_punch.load.sum() == pytest.approx(np.sum(forces), rel=1e-12)
    res = ep.solve_punch(fec_punch)
    assert res["F_top"] == pytest.approx(fc.N_SECTORS * np.sum(forces), rel=1e-9)


def test_ring_profile_and_ring_forces_are_work_conjugate(fec_punch):
    # sum_k F_k c_k = sum_i f_i u_i: the punch does the same work on the
    # rings as the nodal forces do on its surface nodes
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B + BAND, band=BAND)
    forces = _handbook_ring_forces(fec_punch, nodes)
    ep.set_ring_forces(fec_punch, nodes, forces)
    fec_punch.uh.interpolate(lambda x: np.vstack([0.01 * x[0], -0.02 * x[1],
                                                  0.003 * x[0]**2 + 0.01 * x[1] - 0.002 * x[2] + 0.05]))
    c, _ = ep.surface_profile(fec_punch, nodes)
    assert np.dot(forces, c) == pytest.approx(fec_punch.load.dot(fec_punch.uh.x.petsc_vec), rel=1e-12)


def test_ring_forces_need_punch_surface_under_them(fp_punch):
    # The flat punch's surface ends at b: a force on a ring beyond it would be lost
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B + BAND, band=BAND)
    forces = np.where(nodes > B + H_MIN, 1.0, 0.0)
    with pytest.raises(ValueError):
        ep.set_ring_forces(fp_punch, nodes, forces)
