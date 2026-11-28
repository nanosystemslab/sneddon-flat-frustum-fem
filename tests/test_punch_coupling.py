"""
Tests for elastic_punch_contact.py's coupled punch-substrate solve on coarse sector meshes,
against the rigid punch, equilibrium and compliance bounds (frustum at 4.8 um, as elsewhere).
"""

import json

import numpy as np
import pytest
from mpi4py import MPI

import elastic_punch_contact as ep
import frustum_contact as fc

B = 10.728
L_FACTOR = 10.0
H_MIN, GROWTH = 0.1, 0.6       # um; coarse on purpose
H_MAX = 0.1                    # largest punch element / b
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
    # A near-rigid punch reproduces the rigid solve
    punch, _, _, rigid, res = stiff
    assert np.max(np.abs(res["rise"])) < 1e-6 * DEPTH[punch]
    assert res["F"] == pytest.approx(rigid["F"], rel=1e-6)


def test_shaft_contact_and_base_carry_the_same_load(diamond):
    _, _, _, _, res = diamond
    assert res["F_top"] == pytest.approx(res["F"], rel=1e-9)
    assert res["F_bottom"] == pytest.approx(res["F"], rel=1e-8)


def test_coupled_solve_converges_in_a_few_passes(diamond):
    # Unrelaxed contraction per pass: 0.44 cylinder, 0.22 frustum (scripts/coupling_check.py)
    _, _, _, _, res = diamond
    assert res["coupling_misfit"][-1] <= 1e-8
    assert len(res["coupling_misfit"]) == res["coupling_iterations"] <= 12


def test_diamond_punch_shortens_by_its_shaft_and_part_of_a_half_space_tip(diamond):
    # Bounds on sum F_k c_k / F: below by F int dz / (M A(z)) (M the confined modulus,
    # complementary energy), above by adding the half-space tip F / (2 b E*)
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
    # In contact the surface is the punch's lower surface, to within the penalty penetration
    punch, substrate, _, _, res = diamond
    D = DEPTH[punch]
    r = np.linspace(0.0, B - 3 * H_MIN, 20)
    u_z = -fc.surface_displacement(substrate, r, np.radians(45.0))
    face = -D + np.interp(r, _rings(punch), res["rise"])
    assert np.max(np.abs(u_z - face)) < 5e-3 * D


def test_aitken_relaxation_saves_passes(substrate_mesh, punch_meshes, flat):
    # Relaxation beats the unrelaxed 0.44 per pass
    substrate, elastic = _models(substrate_mesh, punch_meshes, flat, "fp")
    plain = ep.solve_coupled(substrate, elastic, DEPTH["fp"], _rings("fp"), rtol=1e-6, aitken=False)
    relaxed = ep.solve_coupled(substrate, elastic, DEPTH["fp"], _rings("fp"), rtol=1e-6)
    assert relaxed["coupling_iterations"] <= 0.6 * plain["coupling_iterations"]
    assert relaxed["F"] == pytest.approx(plain["F"], rel=1e-6)


def test_coupled_solve_needs_rings_past_the_contact_edge(substrate_mesh, punch_meshes, flat):
    # Rings must cover the flank contact (345 nm past the edge at 4.8 um)
    substrate, elastic = _models(substrate_mesh, punch_meshes, flat, "fec")
    with pytest.raises(ValueError, match="last ring"):
        ep.solve_coupled(substrate, elastic, DEPTH["fec"], _rings("fec", r_out=B + 0.2))


def test_warm_start_from_the_converged_rise_takes_one_pass(diamond):
    punch, substrate, elastic, _, res = diamond
    again = ep.solve_coupled(substrate, elastic, DEPTH[punch], _rings(punch), rise=res["rise"])
    assert again["coupling_iterations"] == 1
    assert again["F"] == pytest.approx(res["F"], rel=1e-8)


def test_coupled_solve_reports_each_pass(diamond):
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
            # Top displacement = indentation + shortening - penalty penetration
            assert row["indentation_axis_um"] + row["shortening_axis_um"] == pytest.approx(row["D_um"], rel=5e-3)
            assert 0.0 < row["shortening_axis_um"] < row["shortening_edge_um"]     # the face bows
        profile = np.load(out / f"profile_{punch}_D700nm.npz")
        rho, forces, rise = profile["rho_ring_um"], profile["ring_force_uN"], profile["rise_um"]
        assert rho.shape == forces.shape == rise.shape
        assert fc.N_SECTORS * forces.sum() == pytest.approx(rows[-1]["F_uN"], rel=1e-9)
        assert np.dot(forces, rise) / forces.sum() == pytest.approx(rows[-1]["shortening_mean_um"], rel=1e-12)
        assert profile["w_um"].shape == profile["r_um"].shape
    # The FP coupled problem is linear in depth: scaled warm starts are already solved
    fp = summary["results"]["fp"]
    assert fp[1]["coupling_iterations"] == 1 and fp[1]["newton_iterations"] == 1
    assert fp[1]["F_uN"] == pytest.approx(2 * fp[0]["F_uN"], rel=1e-8)
    edges = np.load(out / "profile_fec_D700nm.npz")
    assert edges["edge_um"].shape == edges["edge_theta_rad"].shape == (90,)
    row = summary["results"]["fec"][-1]
    assert B < row["contact_edge_min_um"] <= row["contact_edge_um"] <= row["contact_edge_max_um"] < rho[-1]
    assert len((out / "load_depth.csv").read_text().splitlines()) == 1 + 2 * 2


def test_script_presses_a_polymer_with_a_nearly_rigid_punch(tmp_path):
    # Diamond on a 3 GPa polymer: shortening < 1 % of the indentation, misfit ratio ~0.44 / 64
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
