"""
Tests for the coupled solve of elastic_punch_contact.py: the elastic punch
pressed into the elastic substrate, the substrate's contact solve and the
punch's elastic solve repeated until they agree, on small, coarse sector
meshes like those of test_frustum_contact.py and test_elastic_punch.py.
Expected values come from the rigid punch, equilibrium and compliance
estimates, not from the coupled FEM itself.

The frustum runs at 4.8 um, past the small-strain limit, so that its
cone-flank contact (a - b = 345 nm) spans elements of these meshes, as in
test_frustum_contact.py.
"""

import json

import numpy as np
import pytest
from mpi4py import MPI

import elastic_punch_contact as ep
import frustum_contact as fc

B = 10.728
L_FACTOR = 10.0
H_MIN, GROWTH = 0.1, 0.6       # um; coarse on purpose, as in the other test files
H_MAX = 0.1                    # largest punch element / b, as in test_elastic_punch.py
BAND = 0.6                     # um; flank band of both meshes, past the frustum's contact edge
DEPTH = {"fp": 0.7, "fec": 4.8}    # um, the displacement of the punch's top


@pytest.fixture(scope="module")
def substrate_mesh():
    return fc.build_mesh(L_factor=L_FACTOR, h_min=H_MIN, growth=GROWTH, comm=MPI.COMM_WORLD, band=BAND)


@pytest.fixture(scope="module")
def punch_meshes():
    return {punch: ep.build_punch_mesh(punch, ep.H_FACTOR, H_MIN, GROWTH, MPI.COMM_WORLD,
                                       h_max_factor=H_MAX, band=BAND)
            for punch in ("fp", "fec")}


@pytest.fixture(scope="module")
def flat(substrate_mesh):
    # The rigid flat punch's solution, from which the frustum starts (fc.start_from)
    domain, _, ft = substrate_mesh
    model = fc.setup_model(domain, ft, punch="fp", degree=2, kappa0=1e3, solver="mumps")
    fc.solve_depth(model, DEPTH["fp"])
    return model


def _rings(punch, r_out=B + BAND):
    """Ring nodes over the punch's lower surface: the face, and the frustum's flank out to r_out."""
    if punch == "fp":
        return fc.ring_nodes(H_MIN, GROWTH, r_out=B)
    return fc.ring_nodes(H_MIN, GROWTH, r_out=r_out, band=BAND)


def _models(substrate_mesh, punch_meshes, flat, punch, E=ep.E_PUNCH):
    """Substrate and punch models; the frustum's substrate starts from the flat punch's solution."""
    domain, _, ft = substrate_mesh
    substrate = fc.setup_model(domain, ft, punch=punch, degree=2, kappa0=1e3, solver="mumps")
    if punch == "fec":
        fc.start_from(substrate, flat.uh, DEPTH["fp"])
    punch_domain, _, punch_ft = punch_meshes[punch]
    return substrate, ep.setup_punch(punch_domain, punch_ft, punch, E=E, solver="mumps")


def _coupled(substrate_mesh, punch_meshes, flat, punch, E):
    """The rigid punch's solve at the test depth, then the coupled solve, which starts from it."""
    substrate, elastic = _models(substrate_mesh, punch_meshes, flat, punch, E)
    rigid = fc.solve_depth(substrate, DEPTH[punch])
    return substrate, elastic, rigid, ep.solve_coupled(substrate, elastic, DEPTH[punch], _rings(punch))


@pytest.fixture(scope="module", params=["fp", "fec"])
def diamond(request, substrate_mesh, punch_meshes, flat):
    return (request.param, *_coupled(substrate_mesh, punch_meshes, flat, request.param, ep.E_PUNCH))


@pytest.fixture(scope="module", params=["fp", "fec"])
def stiff(request, substrate_mesh, punch_meshes, flat):
    return (request.param, *_coupled(substrate_mesh, punch_meshes, flat, request.param, 1e6 * ep.E_PUNCH))


def test_a_stiff_punch_gives_the_rigid_result(stiff):
    # A punch a million times stiffer than diamond shortens a millionth as
    # much, and the substrate sees the rigid punch
    punch, _, _, rigid, res = stiff
    assert np.max(np.abs(res["rise"])) < 1e-6 * DEPTH[punch]
    assert res["F"] == pytest.approx(rigid["F"], rel=1e-6)


def test_shaft_contact_and_base_carry_the_same_load(diamond):
    _, _, _, _, res = diamond
    assert res["F_top"] == pytest.approx(res["F"], rel=1e-9)
    assert res["F_bottom"] == pytest.approx(res["F"], rel=1e-8)


def test_coupled_solve_converges_in_a_few_passes(diamond):
    # Unrelaxed, each pass would shrink the misfit by the punch-to-substrate
    # compliance ratio of its slowest shape, 0.44 for the cylinder (its
    # compliant corner) and 0.22 for the frustum (scripts/coupling_check.py)
    _, _, _, _, res = diamond
    assert res["coupling_misfit"][-1] <= 1e-8
    assert len(res["coupling_misfit"]) == res["coupling_iterations"] <= 12


def test_diamond_punch_shortens_by_its_shaft_and_part_of_a_half_space_tip(diamond):
    # The shortening weighted by the ring forces, sum F_k c_k / F, is twice
    # the punch's strain energy over F. Every horizontal section carries F,
    # at the least energy as a uniform stress with no lateral strain, so it is
    # at least F int dz / (M A(z)), M the confined modulus (complementary
    # energy). The edge-heavy pressure on the face adds less than the reduced
    # modulus's half-space tip, F / (2 b E*), which spreads the load without
    # end: 9 % of it for the cylinder and 14 % for the frustum here.
    punch, substrate, _, rigid, res = diamond
    H, E, nu = ep.H_FACTOR * B, ep.E_PUNCH, ep.NU_PUNCH
    R = B if punch == "fp" else B + H * np.tan(fc.ALPHA)       # radius at the top
    M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    p, area = fc.ring_pressure(substrate, _rings(punch))
    shortening = np.dot(p * area, res["rise"]) / np.sum(p * area)
    F = res["F"]
    assert F * H / (np.pi * M * B * R) < shortening < F * (H / (np.pi * E * B * R) + (1 - nu**2) / (2 * B * E))
    assert F < rigid["F"]


def test_substrate_surface_takes_the_shape_of_the_deformed_punch(diamond):
    # In contact the substrate's surface is the punch's lower surface, lowered
    # by the top displacement and raised by the punch's own shortening, to
    # within the penalty's penetration (below 5e-3 D, test_frustum_contact.py)
    punch, substrate, _, _, res = diamond
    D = DEPTH[punch]
    r = np.linspace(0.0, B - 3 * H_MIN, 20)
    u_z = -fc.surface_displacement(substrate, r, np.radians(45.0))
    face = -D + np.interp(r, _rings(punch), res["rise"])
    assert np.max(np.abs(u_z - face)) < 5e-3 * D


def test_aitken_relaxation_saves_passes(substrate_mesh, punch_meshes, flat):
    # Unrelaxed, the misfit shrinks by 0.44 each pass for the diamond
    # cylinder on steel; relaxed, much faster
    substrate, elastic = _models(substrate_mesh, punch_meshes, flat, "fp")
    plain = ep.solve_coupled(substrate, elastic, DEPTH["fp"], _rings("fp"), rtol=1e-6, aitken=False)
    relaxed = ep.solve_coupled(substrate, elastic, DEPTH["fp"], _rings("fp"), rtol=1e-6)
    assert relaxed["coupling_iterations"] <= 0.6 * plain["coupling_iterations"]
    assert relaxed["F"] == pytest.approx(plain["F"], rel=1e-6)


def test_coupled_solve_needs_rings_past_the_contact_edge(substrate_mesh, punch_meshes, flat):
    # At 4.8 um the rigid frustum's contact reaches 345 nm past the edge: rings
    # that stop 200 nm past it would leave part of the contact force off the punch
    substrate, elastic = _models(substrate_mesh, punch_meshes, flat, "fec")
    with pytest.raises(ValueError, match="last ring"):
        ep.solve_coupled(substrate, elastic, DEPTH["fec"], _rings("fec", r_out=B + 0.2))


def test_warm_start_from_the_converged_rise_takes_one_pass(diamond):
    punch, substrate, elastic, _, res = diamond
    again = ep.solve_coupled(substrate, elastic, DEPTH[punch], _rings(punch), rise=res["rise"])
    assert again["coupling_iterations"] == 1
    assert again["F"] == pytest.approx(res["F"], rel=1e-8)


def test_coupled_solve_reports_each_pass(diamond):
    # Long runs log each pass: its misfit and Newton iterations
    punch, substrate, elastic, _, res = diamond
    lines = []
    again = ep.solve_coupled(substrate, elastic, DEPTH[punch], _rings(punch), rise=res["rise"], log=lines.append)
    assert len(lines) == again["coupling_iterations"] == 1
    assert f"{again['coupling_misfit'][0]:.1e}" in lines[0]


def _sweep(tmp_path, *extra):
    """The script's depth sweep on the coarse meshes of these tests; returns the output folder and summary."""
    out = tmp_path / "sweep"
    ep.main(["--L-factor", str(L_FACTOR), "--hmin-nm", str(1e3 * H_MIN), "--growth", str(GROWTH),
             "--band-nm", str(1e3 * BAND), "--punch-hmax-factor", str(H_MAX), "--solver", "mumps",
             "--out-dir", str(out), *extra])
    return out, json.loads((out / "simulation_parameters.json").read_text())


def test_script_sweeps_the_depths_and_splits_the_top_displacement(tmp_path):
    out, summary = _sweep(tmp_path, "--depths-nm", "350,700")
    for punch in ("fp", "fec"):
        rows = summary["results"][punch]
        assert [round(1e3 * row["D_um"], 6) for row in rows] == [350, 700]
        for row in rows:
            assert row["coupling_misfit"] <= 1e-8
            assert abs(row["shaft_balance_rel"]) < 1e-9 and abs(row["force_balance_rel"]) < 1e-8
            # The top moves down by the substrate's indentation plus the punch's
            # shortening, less the penalty's penetration
            assert row["indentation_axis_um"] + row["shortening_axis_um"] == pytest.approx(row["D_um"], rel=5e-3)
            assert 0.0 < row["shortening_axis_um"] < row["shortening_edge_um"]     # the face bows
        profile = np.load(out / f"profile_{punch}_D700nm.npz")
        rho, forces, rise = profile["rho_ring_um"], profile["ring_force_uN"], profile["rise_um"]
        assert rho.shape == forces.shape == rise.shape
        assert fc.N_SECTORS * forces.sum() == pytest.approx(rows[-1]["F_uN"], rel=1e-9)
        assert np.dot(forces, rise) / forces.sum() == pytest.approx(rows[-1]["shortening_mean_um"], rel=1e-12)
        assert profile["w_um"].shape == profile["r_um"].shape
    # The flat punch's coupled problem is linear in the depth: each depth
    # starts from the last one's solution scaled, rise included, and is solved
    fp = summary["results"]["fp"]
    assert fp[1]["coupling_iterations"] == 1 and fp[1]["newton_iterations"] == 1
    assert fp[1]["F_uN"] == pytest.approx(2 * fp[0]["F_uN"], rel=1e-8)
    # The frustum's contact edge, on 90 rays, between the flat edge and the last ring
    edges = np.load(out / "profile_fec_D700nm.npz")
    assert edges["edge_um"].shape == edges["edge_theta_rad"].shape == (90,)
    row = summary["results"]["fec"][-1]
    assert B < row["contact_edge_min_um"] <= row["contact_edge_um"] <= row["contact_edge_max_um"] < rho[-1]
    assert len((out / "load_depth.csv").read_text().splitlines()) == 1 + 2 * 2


def test_script_presses_a_polymer_with_a_nearly_rigid_punch(tmp_path):
    # Diamond on a 3 GPa polymer, 64 times more compliant than steel: the
    # punch shortens well under 1 % as much as the substrate is indented
    # (21 % on steel), within the same bounds on its compliance as on steel.
    # A pass shrinks the misfit by the punch-to-substrate compliance ratio,
    # about 0.44 / 64 = 0.007 here: the first by 0.006 (0.65 on steel)
    out, summary = _sweep(tmp_path, "--depths-nm", "700", "--punches", "fp",
                          "--E-substrate-gpa", "3", "--nu-substrate", "0.35")
    assert summary["material"]["substrate"] == {"E_MPa": 3000.0, "nu": 0.35,
                                                "E_star_MPa": pytest.approx(3000 / (1 - 0.35**2))}
    row = summary["results"]["fp"][0]
    assert row["shortening_axis_um"] / row["indentation_axis_um"] < 0.01
    E, nu, F = ep.E_PUNCH, ep.NU_PUNCH, row["F_uN"]
    H, M = ep.H_FACTOR * B, E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    assert F * H / (np.pi * M * B**2) < row["shortening_mean_um"] < F * (H / (np.pi * E * B**2) + (1 - nu**2) / (2 * B * E))
    assert np.load(out / "profile_fp_D700nm.npz")["coupling_misfit"][1] < 0.01
