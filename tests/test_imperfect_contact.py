"""
Rounded edge and tilt on the rigid-punch contact FEM, on small coarse meshes.
Expected values come from exact geometry and the analytical solutions (rounded
edge by the MDR; tilted flat punch in full contact), not from the FEM itself.
Coarse meshes need large features, so the rounding here is 1 um.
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
import imperfect_contact as ic

B = fc.B_FLAT
ALPHA = fc.ALPHA
E_STAR = fc.E_STAR
L_FACTOR = 10.0
H_MIN, GROWTH = 0.1, 0.6
RHO = 1.0
THETA = np.radians(1.0)


def _model(mesh, punch, **kw):
    domain, _, facet_tags = mesh
    return fc.setup_model(domain, facet_tags, punch=punch, degree=2, kappa0=1e3, solver="mumps", **kw)


@pytest.fixture(scope="module")
def quarter():
    return fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD, band_inner=RHO)


@pytest.fixture(scope="module")
def half():
    return fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD, sector_deg=180.0)


# ---- punch surface (NumPy) ------------------------------------------------

def test_surface_defaults_to_the_sharp_punch():
    x = np.array([0.0, 5.0, B + 1.0])
    y = np.array([0.0, 2.0, 0.0])
    r = np.hypot(x, y)
    for punch in ("fp", "fec"):
        assert np.allclose(fc.imperfect_surface(punch, x, y, 0.5)[0], fc.punch_surface(punch, r, 0.5), atol=1e-14)


@pytest.mark.parametrize("punch,alpha", [("fp", 0.0), ("fec", ALPHA)])
def test_rounded_surface_is_the_analytical_profile(punch, alpha):
    r = np.linspace(0.0, B + (1.0 if punch == "fec" else 0.0), 200)
    z, _ = fc.imperfect_surface(punch, r, 0.0 * r, 0.5, rounding=RHO)
    assert np.allclose(z, -0.5 + an.rounded_profile(r, B, alpha, RHO), atol=1e-13)


@pytest.mark.parametrize("rounding", [0.0, RHO])
def test_tilted_surface_is_the_rigid_rotation_of_the_punch(rounding):
    # Points on the punch in its own frame, rotated about the face centre: the
    # surface function must return their height, with the leading edge at x > 0 lowest
    theta, depth = np.radians(3.0), 0.8
    rp = np.linspace(0.0, B + 2.0, 40)
    for phi in (0.0, 1.0, np.pi):
        xp, yp = rp * np.cos(phi), rp * np.sin(phi)
        zp = an.rounded_profile(rp, B, ALPHA, rounding) if rounding else an.profile(rp, B, ALPHA)
        x = xp * np.cos(theta) + zp * np.sin(theta)
        z = -depth - xp * np.sin(theta) + zp * np.cos(theta)
        got, r_punch = fc.imperfect_surface("fec", x, yp, depth, rounding=rounding, tilt=theta)
        assert np.allclose(got, z, atol=1e-6)
        assert np.allclose(r_punch, rp, atol=1e-6)


@pytest.mark.parametrize("punch", ["fp", "fec"])
def test_the_iterations_a_form_can_afford_are_enough_in_the_contact_zone(punch):
    # Near the corner at 3 deg, the UFL form's four steps
    theta, rounding = np.radians(3.0), 0.05
    r = np.linspace(B - 1.0, B + 0.1, 400)
    x, y = r * np.cos(0.3), r * np.sin(0.3)
    exact, _ = fc.imperfect_surface(punch, x, y, 0.8, rounding=rounding, tilt=theta)
    short, _ = fc.imperfect_surface(punch, x, y, 0.8, rounding=rounding, tilt=theta, iterations=4)
    assert np.max(np.abs(short - exact)) < 2e-4          # um


# ---- half mesh ------------------------------------------------------------

def test_half_mesh_has_one_symmetry_plane_and_half_the_face(half):
    domain, _, facet_tags = half
    counts = fc.facet_counts(facet_tags, MPI.COMM_WORLD)
    assert counts[fc.SYM_X_TAG] == 0 and counts[fc.SYM_Y_TAG] > 0
    import dolfinx.fem as dfem
    import ufl
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    area = dfem.assemble_scalar(dfem.form(dfem.Constant(domain, 1.0) * ds(fc.TOP_INNER_TAG)))
    assert area == pytest.approx(0.5 * np.pi * B**2, rel=1e-3)


def test_band_inner_refines_the_land_side_only(quarter):
    domain, _, facet_tags = quarter
    from dolfinx.mesh import compute_midpoints
    tops = facet_tags.find(fc.TOP_INNER_TAG)
    mid = compute_midpoints(domain, 2, tops)
    h = domain.h(2, tops)
    r = np.hypot(mid[:, 0], mid[:, 1])
    in_band = (r > B - 0.8 * RHO) & (r < B - 0.2 * RHO)
    far = r < B - 3.0 * RHO
    assert in_band.any() and far.any()
    assert h[in_band].mean() < 0.5 * h[far].mean()


def test_half_mesh_gives_the_quarter_mesh_load():
    q = fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD)
    h = fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD, sector_deg=180.0)
    fq = fc.solve_depth(_model(q, "fp"), 0.7)["F"]
    fh = fc.solve_depth(_model(h, "fp", sector_deg=180.0), 0.7)["F"]
    assert fh == pytest.approx(fq, rel=5e-3)


# ---- rounded edge ---------------------------------------------------------

@pytest.mark.parametrize("punch,alpha", [("fp", 0.0), ("fec", ALPHA)])
def test_rounded_load_change_matches_the_analytical_one(quarter, punch, alpha):
    D = 0.8
    sharp = fc.solve_depth(_model(quarter, "fp"), D)["F"]
    res = fc.solve_depth(_model(quarter, punch, rounding=RHO), D)
    ref = an.rounded_solution_at_depth(D, B, alpha, RHO, E_STAR)
    # The domain's compliance is in series with the contact's, so this small domain's stiffening,
    # F_sharp / F_handbook = 1.09 at L = 10 b, scales the change (-7.65 % at -7.05 % analytical)
    stiffening = sharp / an.fp_force(D, B, E_STAR)
    assert res["F"] / sharp - 1.0 == pytest.approx(stiffening * ref["F_ratio_minus_1"], abs=0.003)
    assert res["F_bottom"] == pytest.approx(res["F"], rel=1e-7)


def test_rounded_contact_radius_matches_the_analytical_one(quarter):
    D = 0.8
    res = fc.solve_depth(_model(quarter, "fp", rounding=RHO), D)
    assert res["contact_radius"] == pytest.approx(an.rounded_radius_from_depth(D, B, 0.0, RHO), abs=0.1)


# ---- tilt -----------------------------------------------------------------

@pytest.fixture(scope="module")
def fp_flat(half):
    return _model(half, "fp", sector_deg=180.0)


@pytest.fixture(scope="module")
def fp_tilted(half):
    return _model(half, "fp", sector_deg=180.0, tilt=THETA)


def test_tilt_leaves_the_load_unchanged_in_full_contact(fp_flat, fp_tilted):
    D = 0.8425                                    # above the lift-off depth, 374.5 nm at 1 deg
    assert D > an.tilted_fp_liftoff_depth(THETA, B)
    assert fc.solve_depth(fp_tilted, D)["F"] == pytest.approx(fc.solve_depth(fp_flat, D)["F"], rel=2e-3)


def test_tilt_moment_matches_the_analytical_one(fp_tilted):
    res = fc.solve_depth(fp_tilted, 0.8425)
    assert res["M"] == pytest.approx(an.tilted_fp_moment(THETA, B, E_STAR), rel=0.05)


def test_full_contact_covers_the_foreshortened_face(fp_flat, fp_tilted):
    # Against the aligned punch on this mesh: both miss the same part of the rim's cells, -0.73 % here, halving with h
    tilted = fc.solve_depth(fp_tilted, 0.8425)["contact_area"]
    flat = fc.solve_depth(fp_flat, 0.8425)["contact_area"]
    assert tilted == pytest.approx(flat * np.cos(THETA), rel=1e-3)


def test_untilted_half_model_has_no_moment(fp_flat):
    res = fc.solve_depth(fp_flat, 0.8425)
    # The unstructured half mesh is not symmetric: -1.1e-3 here, -2.0e-4 at half the element size
    assert abs(res["M"]) < 2e-3 * an.tilted_fp_moment(THETA, B, E_STAR)


def test_trailing_side_lifts_off_below_the_liftoff_depth(half):
    # A fresh model, since depths after this one would start from its lifted state
    D = 0.5 * an.tilted_fp_liftoff_depth(THETA, B)
    model = _model(half, "fp", sector_deg=180.0, tilt=THETA)
    res = fc.solve_depth(model, D)
    assert res["contact_area"] < 0.98 * np.pi * B**2
    flat = fc.solve_depth(_model(half, "fp", sector_deg=180.0), D)
    assert 1.0 < res["F"] / flat["F"] < 1.12        # 1.05 here; the same mesh and domain cancel
    assert res["F_bottom"] == pytest.approx(res["F"], rel=1e-7)
    p = fc.contact_pressure(model, np.array([0.8 * B]), 0.0)[0], fc.contact_pressure(model, np.array([0.99 * B]), np.pi - 0.05)[0]
    assert p[0] > 0.0 and p[1] == 0.0


def test_depths_can_start_above_the_surface_when_tilted(half):
    # The leading edge touches first with the face centre still above the surface: D < 0
    model = _model(half, "fp", sector_deg=180.0, tilt=THETA)
    offset = an.first_contact_offset(THETA, B)
    res = fc.solve_depth(model, -0.5 * offset)
    assert res["F"] > 0.0
    assert res["contact_area"] < 0.5 * np.pi * B**2


def test_a_repeated_depth_leaves_the_tilted_warm_start_usable(half):
    model = _model(half, "fp", sector_deg=180.0, tilt=THETA)
    for D in (0.6, 0.7, 0.7):
        again = fc.solve_depth(model, D)
    assert again["newton_iterations"] == 1
    assert fc.solve_depth(model, 0.8)["F"] == pytest.approx(fc.solve_depth(_model(half, "fp", sector_deg=180.0, tilt=THETA), 0.8)["F"], rel=1e-6)


def test_secant_warm_start_needs_one_newton_step_once_in_full_contact(half):
    model = _model(half, "fp", sector_deg=180.0, tilt=THETA)
    fc.solve_depth(model, 0.6)
    fc.solve_depth(model, 0.7)
    assert fc.solve_depth(model, 0.8)["newton_iterations"] <= 2


def test_tilted_frustum_contact_reaches_further_on_the_leading_side(half):
    # 4.8 um, past the strain limit: the coarse mesh needs a flank contact several elements wide
    model = _model(half, "fec", sector_deg=180.0, tilt=THETA)
    fc.solve_depth(model, 4.8)
    edges = fc.contact_edge_search(model, np.array([0.05, np.pi - 0.05]), B - 1.0, B + 2.0)
    assert edges[0] > edges[1] > B


def test_wedge_pressure_splits_into_the_flat_punch_and_the_tilt_term(fp_flat, fp_tilted):
    fc.solve_depth(fp_flat, 0.8425)
    fc.solve_depth(fp_tilted, 0.8425)
    nodes = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    lead, _ = fc.wedge_pressure(fp_tilted, nodes, 0.0, np.radians(20.0))
    trail, _ = fc.wedge_pressure(fp_tilted, nodes, np.pi, np.radians(20.0))
    flat, _ = fc.wedge_pressure(fp_flat, nodes, 0.0, np.radians(20.0))
    ref = an.tilted_fp_pressure(6.0, 0.0, 0.8425, THETA, B, E_STAR), an.tilted_fp_pressure(6.0, np.pi, 0.8425, THETA, B, E_STAR)
    # The mean is the aligned punch's on this mesh; the difference is the tilt term, which the small domain barely touches
    assert 0.5 * (lead[3] + trail[3]) == pytest.approx(flat[3], rel=0.01)
    assert 0.5 * (lead[3] - trail[3]) == pytest.approx(0.5 * (ref[0] - ref[1]), rel=0.05)


# ---- driver ---------------------------------------------------------------

def test_driver_writes_loads_against_the_references(tmp_path):
    out = tmp_path / "run"
    ic.main(["--L-factor", "10", "--hmin-nm", "100", "--growth", "0.6", "--rounding-nm", "1000",
             "--tilt-deg", "1", "--depths-nm", "400,800", "--punches", "fp,fec", "--solver", "mumps",
             "--sharp-baseline", "--out-dir", str(out)])
    with open(out / "simulation_parameters.json") as f:
        summary = json.load(f)
    assert summary["imperfection"] == {"rounding_um": 1.0, "tilt_deg": 1.0}
    # Runs before version 2 refined only the coarse interval past the last point in contact
    # and could miss a flank strip; the figures read the version to leave those rings out
    assert summary["edge_search"] == fc.EDGE_SEARCH_VERSION >= 2
    assert summary["geometry"]["sector_deg"] == 180.0
    assert [r["D_um"] for r in summary["results"]["fp"]] == [0.4, 0.8]
    assert set(summary["results"]) == {"fp", "fec", "fp_sharp"}
    row = summary["results"]["fp"][1]
    assert abs(row["force_balance_rel"]) < 1e-6
    assert row["h_first_contact_um"] == pytest.approx(0.8 + an.first_contact_offset(THETA, B, 0.0, 1.0), rel=1e-12)
    for key in ("M_fem_uNum", "M_analytical_uNum", "F_analytical_uN", "contact_area_um2"):
        assert key in row
    assert os.path.exists(out / "load_depth.csv")
    assert os.path.exists(out / "profile_fec_D800nm.npz")


def test_driver_passes_its_newton_limit_to_the_solver(tmp_path):
    # Partial contact on a tilted punch takes about 50 steps from zero, so the driver must not stop there
    assert ic.parse_args([]).max_newton >= 200
    with pytest.raises(RuntimeError, match="did not converge in 1 iterations"):
        ic.main(["--L-factor", "10", "--hmin-nm", "100", "--growth", "0.6", "--tilt-deg", "1", "--depths-nm", "400",
                 "--punches", "fp", "--solver", "mumps", "--max-newton", "1", "--out-dir", str(tmp_path / "run")])


def test_mesh_only_records_the_run_mesh_and_solves_nothing(tmp_path):
    # Sizing a run before submitting it: the same mesh the solve would use, and no solve
    args = ["--L-factor", "10", "--hmin-nm", "100", "--growth", "0.6", "--rounding-nm", "1000", "--band-nm", "24"]
    domain, _, _ = fc.build_mesh(10.0, 0.1, 0.6, MPI.COMM_WORLD, h_max_factor=0.2, band=0.024, band_inner=1.0,
                                 sector_deg=fc.SECTOR_DEG)
    out = tmp_path / "run"
    ic.main(args + ["--mesh-only", "--out-dir", str(out)])
    with open(out / "mesh_size.json") as f:
        size = json.load(f)
    assert size["cells"] == domain.topology.index_map(3).size_global
    assert size["vertices"] == domain.topology.index_map(0).size_global
    assert size["sector_deg"] == fc.SECTOR_DEG and size["args"][:2] == ["--L-factor", "10"]
    assert not os.path.exists(out / "simulation_parameters.json")


def test_baseline_skips_depths_above_the_surface(tmp_path):
    out = tmp_path / "run"
    ic.main(["--L-factor", "10", "--hmin-nm", "100", "--growth", "0.6", "--tilt-deg", "1", "--depths-nm=-50,400",
             "--punches", "fp", "--solver", "mumps", "--sharp-baseline", "--out-dir", str(out)])
    summary = json.loads((out / "simulation_parameters.json").read_text())
    assert [r["D_um"] for r in summary["results"]["fp"]] == [-0.05, 0.4]
    assert [r["D_um"] for r in summary["results"]["fp_sharp"]] == [0.4]


def _two_ranks():
    mpirun = shutil.which("mpirun", path=os.path.dirname(sys.executable)) or shutil.which("mpirun")
    if mpirun is None:
        return None
    probe = "from mpi4py import MPI; print(MPI.COMM_WORLD.size)"
    try:
        out = subprocess.run([mpirun, "-n", "2", sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return mpirun if out.stdout.split() == ["2", "2"] else None


@pytest.mark.parametrize("flags,kw,sector", [(["--tilt-deg", "1", "--band-nm", "0"], {"tilt": THETA}, 180.0),
                                             (["--rounding-nm", "1000", "--band-nm", "0"], {"rounding": RHO}, 90.0)])
def test_driver_in_parallel_matches_serial(tmp_path, flags, kw, sector):
    mpirun = _two_ranks()
    if mpirun is None:
        pytest.skip("mpirun cannot start 2 ranks on this host")
    out = tmp_path / "mpi2"
    repo = os.path.join(os.path.dirname(__file__), "..")
    subprocess.run([mpirun, "-n", "2", sys.executable, os.path.join(repo, "imperfect_contact.py"), "--L-factor", "10",
                    "--hmin-nm", "100", "--growth", "0.6", "--depths-nm", "800", "--punches", "fp,fec",
                    "--solver", "mumps", "--out-dir", str(out), *flags],
                   check=True, cwd=repo, capture_output=True, timeout=1200)
    summary = json.loads((out / "simulation_parameters.json").read_text())
    for row in summary["results"]["fp"] + summary["results"]["fec"]:
        assert abs(row["force_balance_rel"]) < 1e-6
    mesh = fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD,
                         band_inner=kw.get("rounding", 0.0), sector_deg=sector)
    serial = fc.solve_depth(_model(mesh, "fp", sector_deg=sector, **kw), 0.8)
    assert summary["results"]["fp"][0]["F_fem_uN"] == pytest.approx(serial["F"], rel=1e-5)
