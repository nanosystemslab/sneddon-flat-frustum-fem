"""
Tests for the probe-scale figures of the contact FEM (plot_contact_figures.py),
on a synthetic run laid out like frustum_contact.py's output.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

import frustum_analytical as an
import plot_contact_figures as pcf

B, ALPHA, E, NU = 10.728, np.radians(30.0), 200_000.0, 0.28
E_STAR = an.reduced_modulus(E, NU)


def _row(D, F_fem, F_ref, a_fem, a_ref):
    return {"D_um": D, "F_fem_uN": F_fem, "F_analytical_uN": F_ref, "F_error_rel": F_fem / F_ref - 1.0,
            "contact_radius_um": a_fem, "contact_radius_analytical_um": a_ref}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    # Handbook values with the FEM's 0.9 % excess load, the area it loses at
    # the rim of the discretized contact, a finite pressure where the handbook
    # one is singular (inf), penalty jumps in the pointwise pressure, ring
    # averages on rings one element wide and the frustum's measured contact edge
    path = tmp_path_factory.mktemp("mesh_h1_g0.3")
    r = np.unique(np.concatenate([np.linspace(0.0, 0.9 * B, 10),
                                  B * (1.0 + np.array([-1e-3, -1e-4, 0.0, 1e-4, 1e-3])),
                                  B + 2.5e-4 * np.arange(-160, 241),
                                  np.linspace(1.1 * B, 80.0 * B, 10)]))
    jumps = np.where(np.arange(len(r)) % 2 == 0, 0.8, 1.3)
    results = {"fp": [], "fec": []}
    for D in (0.1, 0.8425):
        ref = an.solution_at_depth(D, B, ALPHA, E, NU)
        profiles = {"fp": (ref["F_fp"], B, an.fp_surface_displacement(r, D, B),
                           lambda x: an.fp_pressure(x, D, B, E_STAR), B),
                    "fec": (ref["F"], ref["a"], an.surface_displacement(r, ref["a"], B, ALPHA),
                            lambda x: an.pressure(x, ref["a"], B, ALPHA, E_STAR), B + 0.05)}
        for punch, (F_ref, a_ref, w, p_hb, r_out) in profiles.items():
            row = _row(D, 1.009 * F_ref, F_ref, a_ref - 4e-4, a_ref)
            p = p_hb(r)
            p_fem = np.where(np.isfinite(p), 1.009 * p * jumps, 3e6)
            rings = np.concatenate([[0.0], B - np.geomspace(5.0, 1e-3, 12), [B]])
            if punch == "fec":
                rings = np.concatenate([rings, B + np.geomspace(1e-3, r_out - B, 6)])
                edges = np.full(90, a_ref + 2e-4)
                row.update(contact_edge_um=a_ref + 2e-4, contact_edge_sd_um=0.0,
                           contact_edge_min_um=a_ref + 2e-4, contact_edge_max_um=a_ref + 2e-4)
            p_ring_hb = an.ring_average(p_hb, rings)
            extra = {"edge_theta_rad": np.radians(np.arange(0.5, 90.0, 1.0)), "edge_um": edges} if punch == "fec" else {}
            results[punch].append(row)
            np.savez_compressed(path / f"profile_{punch}_D{1e3 * D:g}nm.npz", r_um=r, theta_rad=np.pi / 4,
                                w_um=0.99 * w, p_MPa=p_fem, w_handbook_um=w, p_handbook_MPa=p, D_um=D,
                                rho_ring_um=rings, p_ring_MPa=1.009 * p_ring_hb, ring_area_um2=np.ones_like(rings),
                                p_ring_handbook_MPa=p_ring_hb, **extra)
    summary = {"geometry": {"b_um": B, "half_angle_deg": 30.0, "L_factor": 100.0},
               "material": {"E_MPa": E, "nu": NU, "E_star_MPa": E_STAR},
               "small_strain": {"limit": 0.05, "D_limit_um": an.small_strain_depth(B)},
               "mesh": {"h_min_um": 0.001, "growth": 0.3}, "results": results}
    (path / "simulation_parameters.json").write_text(json.dumps(summary))
    return path


def test_frustum_is_compared_with_the_flat_punch_on_the_same_mesh():
    # Both punches lose area at the rim of the discretized contact (the FEM
    # flat punch's radius is 9.999 < b); the area difference on one mesh cancels it
    summary = {"geometry": {"b_um": 10.0},
               "results": {"fp": [_row(0.5, 1000.0, 990.0, 9.999, 10.0)],
                           "fec": [_row(0.5, 1000.3, 990.2, 10.009, 10.011)]}}
    comparison = pcf.compare_punches(summary)
    assert comparison["D_um"] == pytest.approx([0.5])
    assert comparison["load_ratio_fem"] == pytest.approx([3e-4])
    assert comparison["load_ratio_handbook"] == pytest.approx([0.2 / 990.0])
    assert comparison["area_change_fem"] == pytest.approx([(10.009**2 - 9.999**2) / 100.0])
    assert comparison["area_change_handbook"] == pytest.approx([1.0011**2 - 1.0])


def test_frustum_area_change_comes_from_its_measured_contact_edge():
    # With the edge measured on rays, the frustum's area is pi a_edge^2 and the
    # flat punch's is pi b^2: the flat face is in contact up to its rim
    fec = _row(0.5, 1000.3, 990.2, 10.009, 10.011)
    fec["contact_edge_um"] = 10.0105
    summary = {"geometry": {"b_um": 10.0},
               "results": {"fp": [_row(0.5, 1000.0, 990.0, 9.999, 10.0)], "fec": [fec]}}
    assert pcf.compare_punches(summary)["area_change_fem"] == pytest.approx([1.00105**2 - 1.0])


def test_pressure_figure_shows_the_ring_averages(run_dir):
    # Not the pointwise penalty pressure, which jumps between neighbouring cells
    summary = pcf.load_summary(run_dir)
    fig = pcf.plot_pressure(run_dir, summary, 0.8425, pcf.series_styles())
    for punch, label in (("fp", "FP FEM"), ("fec", "FEC FEM")):
        rings = pcf.load_profile(run_dir, punch, 0.8425)["rho_ring_um"]
        for ax, to_rho in ((fig.axes[0], lambda x: x), (fig.axes[1], lambda x: B + 1e-3 * x)):
            fem = [line for line in ax.lines if line.get_label() == label][0]
            assert len(fem.get_xdata()) > 0
            assert np.all(np.isin(np.round(to_rho(fem.get_xdata()), 9), np.round(rings, 9)))
    plt.close(fig)


def test_edge_displacement_markers_are_thinned_to_readable_spacing(run_dir):
    # The run samples every 0.25 nm across the edge; one marker per 2.5 nm is legible
    summary = pcf.load_summary(run_dir)
    fig = pcf.plot_displacement(run_dir, summary, 0.8425, pcf.series_styles())
    fem = [line for line in fig.axes[1].lines if line.get_label() == "FEC FEM"][0]
    assert np.diff(np.sort(fem.get_xdata())).min() >= 2.5 - 1e-6
    assert len(fem.get_xdata()) >= 30                         # -30..50 nm
    plt.close(fig)


def _panel_letters(fig):
    """Panel labels in reading order: top to bottom, then left to right."""
    found = []
    for ax in fig.axes:
        box = ax.get_position()
        for text in ax.texts:
            if len(text.get_text()) == 3 and text.get_text()[0] == "(" and text.get_text()[2] == ")":
                found.append((-round(box.y1, 3), box.x0, text.get_text()))
    return [label for *_, label in sorted(found)]


def test_fem_figure_puts_displacement_pressure_and_frustum_against_fp_in_one(run_dir):
    # The journal's limit on figures: the three two-panel figures become one, lettered (a) to (f)
    summary = pcf.load_summary(run_dir)
    fig = pcf.plot_fem_vs_handbook(run_dir, summary, 0.8425, pcf.series_styles())
    assert len(fig.axes) == 6
    assert _panel_letters(fig) == ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    # Each row is the figure it replaces: displacement, pressure (log), frustum against FP
    assert [ax.get_yscale() for ax in fig.axes] == ["linear", "linear", "log", "log", "linear", "linear"]
    plt.close(fig)


def test_profiles_default_to_the_deepest_solved_depth(run_dir):
    summary = pcf.load_summary(run_dir)
    assert pcf.profile_depth(summary, None) == pytest.approx(0.8425)
    assert pcf.profile_depth(summary, 100.0) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        pcf.profile_depth(summary, 650.0)                  # no profile saved there


def test_profiles_are_read_at_probe_scale(run_dir):
    profile = pcf.load_profile(run_dir, "fec", 0.8425)
    with np.load(run_dir / "profile_fec_D842.5nm.npz") as saved:
        assert np.array_equal(profile["r_um"], saved["r_um"])        # micrometers, not rescaled
        assert np.array_equal(profile["p_MPa"], saved["p_MPa"])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("depth_args", [[], ["--depth-nm", "100"]])
def test_script_draws_every_figure_from_a_run(run_dir, tmp_path, depth_args):
    pcf.main([str(run_dir), "--out-dir", str(tmp_path), "--no-tex", *depth_args])
    for name in ("displacement_profile", "contact_pressure", "load_depth", "fec_vs_fp", "fem_vs_handbook"):
        for ext in ("pdf", "png"):
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 0
