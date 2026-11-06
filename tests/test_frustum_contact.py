"""
Tests for the rigid-punch contact FEM (frustum_contact.py) on a small, coarse
sector mesh. Expected values come from the handbook solution, exact geometry
and equilibrium, not from the FEM itself.

Some frustum tests run at 4.8 um, past the 5 % small-strain limit of the
paper's results (842.5 nm): there the cone-flank contact (a - b = 345 nm)
spans several elements of this coarse mesh, while inside the limit it is at
most 11 nm wide. They test the implementation, not the physical range.
"""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from mpi4py import MPI

import frustum_analytical as an
import frustum_contact as fc

B = 10.728
ALPHA = np.radians(30.0)
E_STAR = 200_000.0 / 0.9216
L_FACTOR = 10.0
R = L_FACTOR * B
H_MIN, GROWTH = 0.1, 0.6       # um; coarse on purpose, accuracy is the convergence study's job
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def mesh():
    return fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD)


@pytest.fixture(scope="module")
def fp_wide():
    domain, _, facet_tags = fc.build_mesh(L_factor=2 * L_FACTOR, h_min=H_MIN, growth=GROWTH,
                                          comm=MPI.COMM_WORLD)
    return fc.setup_model(domain, facet_tags, punch="fp", degree=2, kappa0=1e3, solver="mumps")


@pytest.fixture(scope="module")
def fp(mesh):
    domain, _, facet_tags = mesh
    return fc.setup_model(domain, facet_tags, punch="fp", degree=2, kappa0=1e3, solver="mumps")


@pytest.fixture(scope="module")
def fec(mesh):
    domain, _, facet_tags = mesh
    return fc.setup_model(domain, facet_tags, punch="fec", degree=2, kappa0=1e3, solver="mumps")


def _facet_midpoints(domain, facets):
    from dolfinx.mesh import compute_midpoints
    return compute_midpoints(domain, domain.topology.dim - 1, facets)


def test_boundary_facets_are_classified_by_position(mesh):
    domain, _, ft = mesh
    tol = 1e-9 * R
    checks = {
        fc.BOTTOM_TAG: lambda x: np.abs(x[:, 2] + R) < tol,
        fc.TOP_INNER_TAG: lambda x: (np.abs(x[:, 2]) < tol) & (np.hypot(x[:, 0], x[:, 1]) < B),
        fc.TOP_OUTER_TAG: lambda x: (np.abs(x[:, 2]) < tol) & (np.hypot(x[:, 0], x[:, 1]) > B),
        fc.SYM_X_TAG: lambda x: np.abs(x[:, 0]) < tol,
        fc.SYM_Y_TAG: lambda x: np.abs(x[:, 1]) < tol,
    }
    for tag, inside in checks.items():
        mid = _facet_midpoints(domain, ft.find(tag))
        assert MPI.COMM_WORLD.allreduce(len(mid), op=MPI.SUM) > 0, tag
        assert np.all(inside(mid)), f"tag {tag} has misplaced facets"


def _median_surface_element_size(domain, facet_tags, r_lo, r_hi):
    """Median edge length of the top-surface facets with centroids at r_lo < r < r_hi."""
    from dolfinx.mesh import entities_to_geometry
    facets = facet_tags.find(fc.TOP_OUTER_TAG)
    xyz = domain.geometry.x[entities_to_geometry(domain, domain.topology.dim - 1, facets)]
    r = np.hypot(*xyz.mean(axis=1)[:, :2].T)
    edges = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2).mean(axis=1)
    return np.median(edges[(r > r_lo) & (r < r_hi)])


def test_band_refines_the_cone_flank_to_the_edge_element_size():
    # Without the band the elements grow with the distance from the edge ring,
    # h = h_min + growth |r - b|; with it they stay at h_min out to b + band,
    # so the frustum's contact edge on the flank lies in edge-sized elements
    band = 0.6
    sizes = {}
    for w in (0.0, band):
        domain, _, ft = fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD, band=w)
        sizes[w] = _median_surface_element_size(domain, ft, B + 0.25 * band, B + 0.75 * band)
    assert sizes[band] < 1.5 * H_MIN < sizes[0.0]


def test_flat_face_area_is_a_quarter_disk(mesh):
    import ufl
    from dolfinx import fem
    domain, _, ft = mesh
    ds = ufl.Measure("ds", domain=domain, subdomain_data=ft)
    one = fem.Constant(domain, 1.0)
    area = MPI.COMM_WORLD.allreduce(
        fem.assemble_scalar(fem.form(one * ds(fc.TOP_INNER_TAG))), op=MPI.SUM)
    assert area == pytest.approx(np.pi * B**2 / 4, rel=1e-4)


@pytest.mark.parametrize("leg, ratio", [(1.0, np.sqrt(2.0)), (4.0, np.sqrt(17.0))])
def test_edge_aspect_ratio_is_longest_over_shortest_edge(leg, ratio):
    # Corner tetrahedron with legs (leg, 1, 1): edges leg, 1, 1, sqrt(leg^2 + 1) twice, sqrt(2)
    import basix.ufl
    import ufl
    from dolfinx.mesh import create_mesh
    x = np.array([[0.0, 0.0, 0.0], [leg, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    domain = create_mesh(MPI.COMM_SELF, np.array([[0, 1, 2, 3]], dtype=np.int64), x,
                         ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))))
    assert fc.edge_aspect_ratio(domain) == pytest.approx([ratio])


def test_flat_punch_is_in_equilibrium(fp):
    res = fc.solve_depth(fp, 0.7)
    assert res["F_bottom"] == pytest.approx(res["F"], rel=1e-8)


def test_quarter_model_reports_no_moment(fp):
    # x >= 0 only: the integral of p x would be about E* D b^2, not a moment about the axis
    assert fc.solve_depth(fp, 0.7)["M"] is None


def test_flat_punch_load_is_linear_in_depth(fp):
    F1 = fc.solve_depth(fp, 0.7)["F"]
    F2 = fc.solve_depth(fp, 1.4)["F"]
    assert F2 / F1 == pytest.approx(2.0, rel=1e-6)


def test_flat_punch_load_is_slightly_stiffer_than_half_space(fp):
    # Finite domain and discretization both stiffen; the sector load must be
    # scaled to the full punch (2 E* b d, Eq. 2.20).
    err = fc.solve_depth(fp, 0.7)["F"] / (2 * E_STAR * B * 0.7) - 1.0
    assert 0.0 < err < 0.25


def test_load_scales_with_the_substrate_modulus(mesh, fp):
    # The penalty kappa0 E / h scales with E as well, so the penalized
    # problem, and the load with it, is linear in the substrate's modulus
    domain, _, ft = mesh
    soft = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps", E=fc.E_SUBSTRATE / 100)
    assert fc.solve_depth(soft, 0.7)["F"] == pytest.approx(fc.solve_depth(fp, 0.7)["F"] / 100, rel=1e-9)


def test_substrate_poisson_ratio_enters_through_the_reduced_modulus(mesh, fp):
    # F = 2 E* b D with E* = E / (1 - nu^2), up to the finite domain's
    # stiffening, which depends on nu only weakly
    domain, _, ft = mesh
    model = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps", nu=0.35)
    ratio = fc.solve_depth(model, 0.7)["F"] / fc.solve_depth(fp, 0.7)["F"]
    assert ratio == pytest.approx((1 - fc.NU_SUBSTRATE**2) / (1 - 0.35**2), rel=1e-2)


def test_flat_punch_contact_covers_the_flat_face(fp):
    # The pressure is singular at the punch edge and the P2 surface oscillates
    # in the first element there, so about half an edge element of the rim
    # (area loss ~ h_min / b) shows no contact. The face inside is all in contact.
    res = fc.solve_depth(fp, 0.7)
    full = np.pi * B**2
    assert full * (1.0 - 1.5 * H_MIN / B) < res["contact_area"] <= full * (1.0 + 1e-4)
    r = np.linspace(0.0, B - 3.0 * H_MIN, 25)
    for theta in np.radians([5.0, 45.0, 85.0]):
        assert np.all(fc.contact_pressure(fp, r, theta) > 0.0)


def test_newton_measures_convergence_against_the_current_displacement(mesh):
    # PETSc caches vector norms and does not see writes through the NumPy
    # array: a norm taken of the zero initial state would stay 0, and the
    # relative test |du| <= rtol |u| could never pass.
    domain, _, ft = mesh
    model = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps")
    assert fc.solve_depth(model, 0.7)["newton_iterations"] <= 10


def test_flat_punch_warm_start_is_exact_after_a_depth_step(fp):
    # The flat-punch problem is homogeneous in (u, D), so the previous solution
    # scaled by the depth ratio already solves the next depth.
    fc.solve_depth(fp, 0.7)
    assert fc.solve_depth(fp, 1.4)["newton_iterations"] == 1


@pytest.mark.parametrize("punch, D", [("fp", 0.7), ("fec", 4.8)])
def test_gamg_matches_mumps(mesh, request, punch, D):
    # The large Koa runs use CG + GAMG instead of the direct solver.
    domain, _, ft = mesh
    direct = request.getfixturevalue(punch)
    iterative = fc.setup_model(domain, ft, punch=punch, degree=2, kappa0=1e3, solver="gamg")
    assert fc.solve_depth(iterative, D)["F"] == pytest.approx(fc.solve_depth(direct, D)["F"], rel=1e-6)


def test_gamg_survives_the_exact_flat_punch_warm_start(mesh):
    # After a depth step the scaled warm start leaves only round-off in the
    # residual, which a relative CG tolerance alone can never reduce further.
    domain, _, ft = mesh
    iterative = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="gamg")
    F1 = fc.solve_depth(iterative, 0.7)["F"]
    res = fc.solve_depth(iterative, 1.4)
    assert res["newton_iterations"] == 1
    assert res["F"] == pytest.approx(2.0 * F1, rel=1e-9)


def test_frustum_started_from_the_flat_punch_needs_fewer_newton_iterations(mesh, fp):
    # From zero, Newton first assumes contact wherever the rigid cone would
    # penetrate, D tan(alpha) = 486 nm past the flat edge at 842.5 nm, and sheds
    # it a few points per iteration. The flat punch's solution, rescaled to the
    # same depth, overshoots the handbook's 11 nm flank contact by only 7 nm.
    domain, _, ft = mesh
    fc.solve_depth(fp, 0.7)
    cold, warm = (fc.setup_model(domain, ft, punch="fec", degree=2, kappa0=1e3, solver="mumps")
                  for _ in range(2))
    fc.start_from(warm, fp.uh, float(fp.depth.value))
    res_cold, res_warm = fc.solve_depth(cold, 0.8425), fc.solve_depth(warm, 0.8425)
    assert res_cold["newton_iterations"] >= 10
    assert res_warm["newton_iterations"] <= 3
    assert res_warm["F"] == pytest.approx(res_cold["F"], rel=1e-10)     # the solution is unique


def test_stiff_penalty_newton_converges_instead_of_cycling(mesh, fec):
    # With kappa0 = 1e4, full semismooth Newton steps from the flat punch's
    # solution cycle through the same nine contact sets forever, raising the
    # penalized energy on some steps. Steps that must lower it cannot cycle.
    domain, _, ft = mesh
    fp_stiff, fec_stiff = (fc.setup_model(domain, ft, punch=p, degree=2, kappa0=1e4, solver="mumps")
                           for p in ("fp", "fec"))
    fc.solve_depth(fp_stiff, 0.7)
    fc.start_from(fec_stiff, fp_stiff.uh, 0.7)
    F_stiff = fc.solve_depth(fec_stiff, 4.8)["F"]
    # A ten times stiffer penalty barely changes the load
    assert F_stiff == pytest.approx(fc.solve_depth(fec, 4.8)["F"], rel=1e-3)


def test_penalty_penetration_is_small(fp):
    # Largest at the P2 vertex nodes next to the singular edge
    res = fc.solve_depth(fp, 0.7)
    assert 0.0 < res["max_penetration"] < 5e-3 * 0.7


def test_load_is_converged_in_the_penalty(mesh, fp):
    # A stiffer penalty lets the surface follow the punch more closely, so the
    # load rises, but by much less than the reported accuracy.
    domain, _, ft = mesh
    stiff = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e4, solver="mumps")
    rise = fc.solve_depth(stiff, 0.7)["F"] / fc.solve_depth(fp, 0.7)["F"] - 1.0
    assert 0.0 < rise < 1e-3


def test_frustum_contact_spreads_onto_the_cone_flank(fec):
    a_ref = an.radius_from_depth(4.8, B, ALPHA)            # 11.073 um
    res = fc.solve_depth(fec, 4.8)
    assert res["contact_radius"] > B + 0.2
    assert res["contact_radius"] == pytest.approx(a_ref, abs=0.1)


def test_frustum_to_flat_punch_load_ratio(fec, fp):
    # Handbook: F_FEC / F_FP - 1 = 1.09 % at 4800 nm; the small domain
    # stiffens the wider FEC contact a little more than the FP.
    ratio = fc.solve_depth(fec, 4.8)["F"] / fc.solve_depth(fp, 4.8)["F"] - 1.0
    assert 0.008 < ratio < 0.016


def test_surface_deflection_is_axisymmetric(fec):
    # Along both symmetry planes and halfway between them; the tolerance is
    # the interpolation error of the coarse mesh (h ~ 2-7 um at these radii).
    fc.solve_depth(fec, 4.8)
    r = np.array([1.25 * B, 2.0 * B])
    w0, w45, w90 = (fc.surface_displacement(fec, r, np.radians(t)) for t in (0.0, 45.0, 90.0))
    np.testing.assert_allclose(w0, w45, rtol=1e-2)
    np.testing.assert_allclose(w90, w45, rtol=1e-2)


def test_symmetry_planes_constrain_only_the_normal_displacement(fec):
    # u_y = 0 on y = 0 and u_x = 0 on x = 0, while the radial displacement
    # slides freely: it matches the value halfway between the planes.
    fc.solve_depth(fec, 4.8)
    rho, z = 1.5 * B, -0.5 * B
    u = fc.displacement_at(fec, np.array([[rho, 0.0, z], [0.0, rho, z],
                                          [rho / np.sqrt(2), rho / np.sqrt(2), z]]))
    scale = np.abs(u[:, 2]).max()
    assert abs(u[0, 1]) < 1e-12 * scale
    assert abs(u[1, 0]) < 1e-12 * scale
    u_r = np.array([u[0, 0], u[1, 1], (u[2, 0] + u[2, 1]) / np.sqrt(2)])
    assert np.all(u_r > 0.0)
    np.testing.assert_allclose(u_r[:2], u_r[2], rtol=5e-2)   # h ~ 5 um here


def test_surface_displacement_follows_handbook(fec):
    fc.solve_depth(fec, 4.8)
    a = an.radius_from_depth(4.8, B, ALPHA)
    w = fc.surface_displacement(fec, np.array([0.5 * B, 2.0 * B]), np.radians(45.0))
    assert w[0] == pytest.approx(4.8, rel=1e-3)                  # under the flat end
    # Outside the contact the fixed base (H = 10 b) holds the surface up. The
    # deficit is below the Boussinesq displacement at the base's depth,
    # F (1 + nu)(3 - 2 nu) / (2 pi E H) = 0.52 um.
    w_hb = an.surface_displacement(2.0 * B, a, B, ALPHA)
    assert w_hb - 0.52 < w[1] < w_hb


def test_domain_error_halves_when_the_domain_doubles(fp, fp_wide):
    # The fixed base and the finite radius act at a distance ~ L, so their
    # effect decays like b / L: doubling L should halve both the load excess
    # and the deflection deficit outside the punch (half-space: w = D/3 at 2b).
    D = 0.7
    errors = []
    for model in (fp, fp_wide):
        F = fc.solve_depth(model, D)["F"]
        w = fc.surface_displacement(model, 2.0 * B, np.radians(45.0))[0]
        errors.append((F / (2 * E_STAR * B * D) - 1.0, D / 3.0 - w))
    (eF, ew), (eF_wide, ew_wide) = errors
    assert eF > 0.0 and ew > 0.0
    assert 0.4 < eF_wide / eF < 0.62
    assert 0.35 < ew_wide / ew < 0.65


def test_contact_pressure_is_compressive_under_the_punch(fec):
    fc.solve_depth(fec, 4.8)
    p = fc.contact_pressure(fec, np.array([0.0, 0.5 * B, 2.0 * B]), np.radians(45.0))
    a = an.radius_from_depth(4.8, B, ALPHA)
    assert p[0] == pytest.approx(an.pressure(0.0, a, B, ALPHA, E_STAR), rel=0.25)
    assert p[1] > p[0] > 0.0
    assert p[2] == 0.0


def test_ring_nodes_step_from_the_edge_ring_by_the_element_size():
    # Rings no finer than the mesh: h = h_min + growth |r - b| at the node nearer the edge
    h_min, growth = 0.001, 0.3
    nodes = fc.ring_nodes(h_min, growth, r_out=B + 0.05)
    assert nodes[0] == 0.0 and B in nodes and nodes[-1] >= B + 0.05
    assert np.all(np.diff(nodes) > 0.0)
    i = int(np.searchsorted(nodes, B))
    steps = np.diff(nodes[i - 2:i + 3])
    assert steps == pytest.approx([h_min + growth * h_min, h_min, h_min, h_min + growth * h_min])
    assert fc.ring_nodes(h_min, growth, r_out=B)[-1] == B            # flat punch: rings end at the edge
    # A flank band keeps the elements, and so the rings, at h_min out to b + band
    banded = fc.ring_nodes(h_min, growth, r_out=B + 0.05, band=0.012)
    flank = banded[(banded > B) & (banded <= B + 0.012)]
    assert np.diff(np.concatenate([[B], flank])) == pytest.approx(np.full(len(flank), h_min))
    assert len(flank) == 12


def test_hat_sums_split_each_value_between_its_two_nearest_nodes():
    # A value at a node goes to that node, one between two nodes splits by
    # distance, and one past the last node is left out
    nodes = np.array([0.0, 1.0, 3.0])
    rho = np.array([0.0, 1.0, 2.5, 3.0, 3.5])
    values = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    sums = fc.hat_sums(rho, values, nodes, MPI.COMM_SELF)
    assert sums == pytest.approx([1.0, 2.0 + 0.25 * 4.0, 0.75 * 4.0 + 8.0])


@pytest.mark.parametrize("h_min, growth", [(0.1, 0.6), (0.004, 0.3), (0.002, 0.3), (0.001, 0.3), (0.0005, 0.3)])
def test_ring_on_the_axis_is_as_wide_as_the_elements_there(h_min, growth):
    # Stepping in from the edge can land just short of the axis (0.4 um at
    # h_min = 2 nm, where the elements are 3 um): a ring that thin holds no
    # node with any area and its average is meaningless
    nodes = fc.ring_nodes(h_min, growth)
    assert nodes[1] >= h_min + growth * (B - nodes[1])


def test_ring_areas_are_the_areas_of_the_rings(fp):
    # The nodal areas weighted by each hat add up to the hat's area on the
    # sector, (pi/2) int N_k r dr; the flat punch's last ring is the half inside the face
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    _, area = fc.ring_pressure(fp, nodes)
    lo, mid, hi = np.r_[nodes[0], nodes[:-1]], nodes, np.r_[nodes[1:], nodes[-1]]
    exact = np.pi / 2 * ((mid - lo) * (lo + 2 * mid) + (hi - mid) * (2 * mid + hi)) / 6
    assert area == pytest.approx(exact, rel=0.25)
    assert np.sum(area) == pytest.approx(np.pi * B**2 / 4, rel=1e-4)


@pytest.mark.parametrize("punch, D", [("fp", 0.7), ("fec", 4.8)])
def test_ring_pressures_add_up_to_the_load(request, punch, D):
    # The hats sum to one, so the ring averages times the ring areas give back
    # the integral of the contact pressure over the contact, the load
    model = request.getfixturevalue(punch)
    F = fc.solve_depth(model, D)["F"]
    a = an.radius_from_depth(D, B, ALPHA) if punch == "fec" else B
    p, area = fc.ring_pressure(model, fc.ring_nodes(H_MIN, GROWTH, r_out=B + 3 * (a - B)))
    assert fc.N_SECTORS * np.sum(p * area) == pytest.approx(F, rel=1e-10)


def test_ring_pressure_is_smooth_where_the_pointwise_penalty_pressure_jumps(fp):
    # kappa = kappa0 E / h changes from cell to cell while the penetration u_z - g
    # is continuous, so the pointwise pressure jumps between neighbouring cells
    # (0.81..1.61 x handbook on this mesh). By the discrete equilibrium the nodal
    # contact forces are the elastic reactions; their ring averages follow the
    # handbook within the stiffening of this small substrate (+9 % in load).
    D = 0.7
    fc.solve_depth(fp, D)
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    inside = nodes < B - 2 * H_MIN                                  # away from the singular edge
    p, _ = fc.ring_pressure(fp, nodes)
    ratio = (p / an.ring_average(lambda r: an.fp_pressure(r, D, B, E_STAR), nodes))[inside]
    assert np.all((1.0 < ratio) & (ratio < 1.12))
    assert np.abs(np.diff(ratio)).max() < 0.04
    r = np.linspace(0.0, B - 2 * H_MIN, 300)
    pointwise = fc.contact_pressure(fp, r, np.radians(45.0)) / an.fp_pressure(r, D, B, E_STAR)
    assert np.abs(np.diff(pointwise)).max() > 0.2


def test_contact_edge_is_where_the_penetration_changes_sign(fec):
    # Each ray crosses the edge at a different place in its element (278..402 nm
    # on this mesh, h = 0.3 um there); the mean over the rays is within a few
    # percent of the handbook's a - b = 345 nm
    D = 4.8
    fc.solve_depth(fec, D)
    a = an.radius_from_depth(D, B, ALPHA)
    thetas = np.radians(np.arange(0.5, 90.0, 1.0))
    edges = fc.contact_edge(fec, B + np.linspace(-H_MIN, 3 * (a - B), 2001), thetas)
    assert edges.shape == thetas.shape
    assert np.mean(edges) - B == pytest.approx(a - B, rel=0.05)
    # The penalty pressure is kappa times the penetration: zero past the edge, not inside it
    for theta, edge in zip(thetas[::30], edges[::30]):
        inside, outside = fc.contact_pressure(fec, [edge - 1e-3, edge + 1e-3], theta)
        assert inside > 0.0 and outside == 0.0


def test_contact_edge_needs_radii_that_bracket_it(fec):
    fc.solve_depth(fec, 4.8)
    with pytest.raises(ValueError):
        fc.contact_edge(fec, B + np.linspace(0.0, 0.1, 50), [np.radians(45.0)])     # still in contact at the end


@pytest.mark.parametrize("punch, D", [("fp", 0.7), ("fec", 4.8)])
def test_uniform_punch_rise_is_a_shallower_rigid_punch(mesh, request, punch, D):
    # An elastic punch with its top at depth D that has shortened by c has its
    # surface at g + c: for a uniform c, the rigid punch at depth D - c. Started
    # from that solution, the risen punch is already solved.
    domain, _, ft = mesh
    rigid = request.getfixturevalue(punch)
    risen = fc.setup_model(domain, ft, punch=punch, degree=2, kappa0=1e3, solver="mumps")
    c = 0.1 * D
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B + 1.0)
    fc.set_punch_rise(risen, nodes, np.full(len(nodes), c))
    ref = fc.solve_depth(rigid, D - c)
    fc.start_from(risen, rigid.uh, D)
    res = fc.solve_depth(risen, D)
    assert res["newton_iterations"] == 1
    for key in ("F", "contact_area", "max_penetration"):
        assert res[key] == pytest.approx(ref[key], rel=1e-8)
    r, theta = np.linspace(0.0, B + 1.0, 23), np.radians(45.0)
    np.testing.assert_allclose(fc.contact_pressure(risen, r, theta), fc.contact_pressure(rigid, r, theta),
                               rtol=1e-6)
    if punch == "fec":
        radii, thetas = B + np.linspace(-H_MIN, 1.0, 1101), np.radians([5.0, 45.0, 85.0])
        np.testing.assert_allclose(fc.contact_edge(risen, radii, thetas), fc.contact_edge(rigid, radii, thetas),
                                   rtol=1e-9)


def test_punch_rise_unloads_the_flat_punch_by_reciprocity(mesh, fp):
    # With the contact set fixed (the whole face) the penalized problem is
    # linear and symmetric, so by reciprocity raising the punch surface by
    # c(r) lowers the load by sum_i f_i c(r_i) / D, with f_i the rigid punch's
    # nodal contact forces at depth D: on the ring hats, N sum_k F_k c_k / D.
    # A bowed rise that vanishes at the edge keeps the face in contact.
    D = 0.7
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    F_rigid = fc.solve_depth(fp, D)["F"]
    p, area = fc.ring_pressure(fp, nodes)
    rise = 0.05 * D * (1.0 - (nodes / B)**2)
    domain, _, ft = mesh
    risen = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps")
    fc.set_punch_rise(risen, nodes, rise)
    fc.start_from(risen, fp.uh, D)
    F = fc.solve_depth(risen, D)["F"]
    assert F == pytest.approx(F_rigid - fc.N_SECTORS * np.dot(p * area, rise) / D, rel=1e-7)


def test_raising_the_punch_carries_the_contact_set_to_the_next_solve(mesh):
    # Raised, the punch would leave the solved surface below it, out of
    # contact, and Newton would rebuild the contact set from nothing (13 steps
    # on this mesh). Moved up with the punch, the surface keeps its
    # penetration; a uniform rise is a shallower punch with the same contact
    # set, solved in one step. The fixed base must stay put.
    domain, _, ft = mesh
    model = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps")
    D, c = 0.7, 0.07
    F = fc.solve_depth(model, D)["F"]
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    fc.set_punch_rise(model, nodes, np.full(len(nodes), c))
    assert np.all(model.uh.x.array[model.bottom_z_dofs] == 0.0)
    res = fc.solve_depth(model, D)
    assert res["newton_iterations"] <= 2
    assert res["F"] == pytest.approx(F * (D - c) / D, rel=1e-8)


def test_raised_flat_punch_warm_start_is_exact_after_a_depth_step(mesh):
    # An elastic punch twice as deep shortens twice as much, so a depth sweep
    # raises the punch with the depth. Scaled about the raised surface, the
    # displacement keeps the flat punch's homogeneity in (u, D, rise): the
    # next depth is already solved. Scaled about the fixed base it would take
    # the rise along and press the face 2c too deep.
    domain, _, ft = mesh
    model = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps")
    D, c = 0.7, 0.07
    nodes = fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    fc.set_punch_rise(model, nodes, np.full(len(nodes), c))
    F = fc.solve_depth(model, D)["F"]
    fc.set_punch_rise(model, nodes, np.full(len(nodes), 2 * c))
    res = fc.solve_depth(model, 2 * D)
    assert np.all(model.uh.x.array[model.bottom_z_dofs] == 0.0)
    assert res["newton_iterations"] == 1
    assert res["F"] == pytest.approx(2 * F, rel=1e-9)


def test_script_sweeps_up_to_the_small_strain_limit_by_default(tmp_path):
    out = tmp_path / "serial"
    fc.main(["--L-factor", str(L_FACTOR), "--hmin-nm", "100", "--growth", str(GROWTH),
             "--solver", "mumps", "--out-dir", str(out)])
    summary = json.loads((out / "simulation_parameters.json").read_text())
    assert summary["mesh"]["band_um"] == 0.0                    # no flank band unless asked for
    for punch in ("fp", "fec"):
        rows = summary["results"][punch]
        # every 100 nm, then the 5 % limit itself (842.5 nm)
        assert [round(1e3 * row["D_um"], 6) for row in rows] == [100, 200, 300, 400, 500, 600, 700, 800, 842.5]
        for row in rows:
            assert 0.0 < row["mean_strain"] <= an.SMALL_STRAIN_LIMIT
            assert abs(row["force_balance_rel"]) < 1e-6
            assert 0.0 < row["F_error_rel"] < 0.25
        profile = np.load(out / f"profile_{punch}_D842.5nm.npz")
        assert profile["w_um"].shape == profile["r_um"].shape == profile["w_handbook_um"].shape
        r = profile["r_um"]
        assert np.diff(r[(r > B - 0.03) & (r < B + 0.05)]).max() < 0.25e-3 + 1e-12   # uniform across the edge
        # Pressure as ring averages over the whole contact, the handbook averaged over the same rings
        rho = profile["rho_ring_um"]
        assert rho.shape == profile["p_ring_MPa"].shape == profile["p_ring_handbook_MPa"].shape
        assert B in rho
        assert fc.N_SECTORS * np.sum(profile["p_ring_MPa"] * profile["ring_area_um2"]) == pytest.approx(
            rows[-1]["F_fem_uN"], rel=1e-9)
        assert (out / f"fields_{punch}_D842.5nm.xdmf").exists()      # the deepest depth by default
    # The frustum's contact edge, measured on 90 rays
    for row in summary["results"]["fec"]:
        assert row["contact_edge_min_um"] <= row["contact_edge_um"] <= row["contact_edge_max_um"]
        assert row["contact_edge_sd_um"] >= 0.0
    edges = np.load(out / "profile_fec_D842.5nm.npz")
    assert edges["edge_um"].shape == edges["edge_theta_rad"].shape == (90,)
    assert np.mean(edges["edge_um"]) == pytest.approx(summary["results"]["fec"][-1]["contact_edge_um"])
    assert len((out / "load_depth.csv").read_text().splitlines()) == 1 + 2 * 9
    # The frustum starts from the flat punch's solution (13 iterations from zero here)
    assert summary["results"]["fec"][0]["newton_iterations"] <= 3


def _mpirun():
    return shutil.which("mpirun", path=os.path.dirname(sys.executable)) or shutil.which("mpirun")


def _two_ranks_start(mpirun):
    """True when mpirun can start a 2-rank job here (it cannot behind some host firewalls)."""
    probe = "from mpi4py import MPI; print(MPI.COMM_WORLD.size)"
    try:
        out = subprocess.run([mpirun, "-n", "2", sys.executable, "-c", probe],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.stdout.split() == ["2", "2"]


def test_script_runs_in_parallel_and_matches_serial(tmp_path, fp):
    mpirun = _mpirun()
    if mpirun is None or not _two_ranks_start(mpirun):
        pytest.skip("mpirun cannot start 2 ranks on this host")
    out = tmp_path / "mpi2"
    cmd = [mpirun, "-n", "2",
           sys.executable, os.path.join(REPO, "frustum_contact.py"),
           "--L-factor", str(L_FACTOR), "--hmin-nm", "100", "--growth", "0.6",
           "--depths-nm", "700,842.5", "--solver", "mumps", "--export-depth-nm", "0",
           "--out-dir", str(out)]
    subprocess.run(cmd, check=True, cwd=REPO, capture_output=True, timeout=600)
    summary = json.loads((out / "simulation_parameters.json").read_text())
    rows = summary["results"]["fp"]
    assert [round(row["D_um"], 6) for row in rows] == [0.7, 0.8425]
    for row in rows + summary["results"]["fec"]:
        assert abs(row["force_balance_rel"]) < 1e-6
    assert rows[0]["F_fem_uN"] == pytest.approx(fc.solve_depth(fp, 0.7)["F"], rel=1e-6)
