"""
The elastic-punch figure for the paper (scripts/figures/plot_elastic_punch.py): the surface
and the punch's shortening at one depth, (a) and (b), and the load against punch height, (c),
in one figure, on a synthetic run laid out like elastic_punch_contact.py's output.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "figures"))
import plot_elastic_punch as pep  # noqa: E402

B, D = 10.728, 0.8425

COMPLIANCE = """E = 1200 GPa, nu = 0.2
  fp  H =  1.0 b: C =   0.10 nm/mN, F/F_rigid on steel 0.95
  fp  H =  2.0 b: C =   0.20 nm/mN, F/F_rigid on steel 0.88
  fec H =  1.0 b: C =   0.11 nm/mN, F/F_rigid on steel 0.94
  fec H =  2.0 b: C =   0.21 nm/mN, F/F_rigid on steel 0.87
E = 1140 GPa, nu = 0.07
  fp  H =  1.0 b: C =   0.09 nm/mN, F/F_rigid on steel 0.96
  fp  H =  2.0 b: C =   0.19 nm/mN, F/F_rigid on steel 0.89
"""


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("elastic")
    el, rg = root / "elastic", root / "rigid"
    el.mkdir()
    rg.mkdir()
    r = np.concatenate([np.linspace(0.0, 0.99 * B, 50), B + 1e-3 * np.arange(-40, 61), np.linspace(1.01 * B, 4 * B, 30)])
    rings = B + 1e-3 * np.linspace(-600.0, 150.0, 76)
    results = {}
    for punch, edge in (("fp", B), ("fec", B + 0.011)):
        w = D * np.sqrt(edge / np.maximum(r, edge))            # flat under the face, decaying outside
        np.savez(el / f"profile_{punch}_D842.5nm.npz", r_um=r, w_um=0.85 * w, rho_ring_um=rings,
                 rise_um=0.12 + 0.01 * (rings - B))
        np.savez(rg / f"profile_{punch}_D842.5nm.npz", r_um=r, w_um=w)
        results[punch] = [{"D_um": D, "shaft_uniaxial_um": 0.12, "contact_edge_um": edge, "shortening_edge_um": 0.13}]
    (el / "simulation_parameters.json").write_text(json.dumps(
        {"geometry": {"b_um": B}, "mesh": {"h_min_um": 0.004}, "results": results}))
    compliance = root / "punch_height_compliance.txt"
    compliance.write_text(COMPLIANCE)
    return el, rg, compliance


def _panel_letters(fig):
    """Panel labels in reading order: top to bottom, then left to right."""
    found = []
    for ax in fig.axes:
        box = ax.get_position()
        for text in ax.texts:
            s = text.get_text()
            if len(s) == 3 and s[0] == "(" and s[2] == ")":
                found.append((-round(box.y1, 3), box.x0, s))
    return [label for *_, label in sorted(found)]


def test_profiles_and_punch_height_share_one_figure(runs):
    el, rg, compliance = runs
    fig = pep.plot_with_height(el, rg, D, compliance)
    assert len(fig.axes) == 3
    assert _panel_letters(fig) == ["(a)", "(b)", "(c)"]
    height = fig.axes[2]
    assert height.get_xlabel() == r"Punch height $H/b$"
    assert len(height.lines) == 3                      # FP and FEC at 1200 GPa, FP at 1140 GPa
    plt.close(fig)


def test_script_writes_the_paper_figure_when_given_the_compliance_table(runs, tmp_path):
    el, rg, compliance = runs
    pep.main([str(el), str(rg), "--out-dir", str(tmp_path), "--no-tex", "--height-table", str(compliance)])
    for name in ("elastic_punch_profiles_h4", "elastic_punch_with_height_h4"):
        for ext in ("pdf", "png"):
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 0


def test_the_surface_panel_is_labelled_by_the_top_displacement(runs):
    """D is the face-centre depth; under an elastic punch the prescribed 842.5 nm is the top's."""
    el, rg, compliance = runs
    fig = pep.plot_with_height(el, rg, D, compliance)
    titles = [ax.get_legend().get_title().get_text() for ax in fig.axes if ax.get_legend() is not None]
    assert "Top displacement 842.5 nm" in titles
    assert not any(t.startswith("$D") for t in titles)
    plt.close(fig)
