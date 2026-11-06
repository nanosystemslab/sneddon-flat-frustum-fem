"""The additivity check of the rounded-and-tilted runs in scripts/imperfection_results.py."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import imperfection_results as ir  # noqa: E402

K = 2.0  # load per depth of the sharp aligned flat punch, uN/um


def rows(pairs, h0=0.0):
    return [{"D_um": D, "F_fem_uN": F, "h_first_contact_um": D + h0} for D, F in pairs]


def runs(rho, tau, extra=0.0):
    """Rounding alone lowers the load by rho, tilt alone changes it by tau, and the
    combined punch by (1 + rho)(1 + tau)(1 + extra) - 1, at depths 0.1 and 0.5 um."""
    depths = (0.1, 0.5)
    rounding = {"results": {"fp": rows([(D, K * D * (1 + rho)) for D in depths]),
                            "fp_sharp": rows([(D, K * D) for D in depths])}}
    aligned = {"results": {"fp": rows([(D, K * D) for D in depths])}}
    tilt = {"results": {"fp": rows([(D, K * D * (1 + tau)) for D in depths], h0=0.05)}}
    composite = {"results": {"fp": rows([(D, K * D * (1 + rho) * (1 + tau) * (1 + extra)) for D in depths], h0=0.049),
                             "fp_sharp": rows([(D, K * D) for D in depths])}}
    return composite, rounding, tilt, aligned


def test_effects_that_add_leave_no_difference():
    out = ir.composite_additivity(*runs(rho=-0.005, tau=0.0002))
    assert [r["D_nm"] for r in out] == pytest.approx([100.0, 500.0])
    for r in out:
        assert r["punch"] == "fp"
        assert r["composite"] == pytest.approx(-0.005 * 1.0002 + 0.0002, abs=1e-12)
        assert r["rounding"] == pytest.approx(-0.005)
        assert r["tilt"] == pytest.approx(0.0002)
        assert r["difference"] == pytest.approx(0.0, abs=1e-12)


def test_an_interaction_shows_as_the_difference():
    out = ir.composite_additivity(*runs(rho=-0.005, tau=0.0, extra=0.001))
    assert all(r["difference"] == pytest.approx(0.001 * 0.995, rel=1e-9) for r in out)


def test_the_cone_is_counted_once_for_the_frustum():
    """The frustum's rounded and tilted runs both carry the cone's own change c against the
    sharp aligned FP, so adding them must remove one c: (1 + rho)(1 + tau)(1 + c) - 1."""
    rho, tau, c = -0.001, 0.0002, 0.0003
    composite, rounding, tilt, aligned = runs(rho=rho, tau=tau)
    depths = (0.1, 0.5)
    rounding["results"]["fec"] = rows([(D, K * D * (1 + rho) * (1 + c)) for D in depths])
    tilt["results"]["fec"] = rows([(D, K * D * (1 + tau) * (1 + c)) for D in depths], h0=0.05)
    aligned["results"]["fec"] = rows([(D, K * D * (1 + c)) for D in depths])
    composite["results"]["fec"] = rows([(D, K * D * (1 + rho) * (1 + tau) * (1 + c)) for D in depths], h0=0.049)
    fec = [r for r in ir.composite_additivity(composite, rounding, tilt, aligned) if r["punch"] == "fec"]
    assert len(fec) == 2
    assert all(r["difference"] == pytest.approx(0.0, abs=1e-12) for r in fec)


def test_depths_missing_from_a_reference_run_are_skipped():
    composite, rounding, tilt, aligned = runs(rho=-0.005, tau=0.0)
    rounding["results"]["fp"] = rounding["results"]["fp"][:1]
    out = ir.composite_additivity(composite, rounding, tilt, aligned)
    assert [r["D_nm"] for r in out] == pytest.approx([100.0])


def ring(phi_deg, edge_nm):
    """A profile's contact edge on rays at azimuth phi_deg, edge_nm beyond the rim."""
    return {"edge_theta_rad": ir.np.radians(phi_deg), "edge_um": ir.B + 1e-3 * ir.np.asarray(edge_nm)}


def test_edge_change_reads_the_tilted_ring_against_the_aligned_one():
    """A mesh that reads every flank strip 2 nm short shifts both rings alike, so the
    tilt's change matches the estimate's change even though each ring is 2 nm low."""
    phi = ir.np.array([2.5, 92.5, 177.5])
    deg, D = 1.0, 0.8425
    est = [1e3 * ir.an.tilted_flank_width(ir.np.radians(p), D, ir.np.radians(deg), ir.B, ir.ALPHA) for p in phi]
    est0 = 1e3 * ir.an.tilted_flank_width(0.0, D, 0.0, ir.B, ir.ALPHA)
    out = ir.edge_ring_change(ring(phi, [est0 - 2.0] * 3), ring(phi, ir.np.array(est) - 2.0), deg, D)
    assert [r["phi_deg"] for r in out] == pytest.approx(phi)
    assert [r["tilted_nm"] for r in out] == pytest.approx(ir.np.array(est) - 2.0)
    assert [r["estimate_nm"] for r in out] == pytest.approx(est)
    assert [r["change_fem_nm"] for r in out] == pytest.approx([r["change_estimate_nm"] for r in out])
    assert out[0]["change_estimate_nm"] > 0.0 > out[2]["change_estimate_nm"]


def test_edge_change_refuses_rings_on_different_rays():
    with pytest.raises(ValueError):
        ir.edge_ring_change(ring([2.5, 7.5], [9.0, 9.0]), ring([5.0, 10.0], [9.0, 9.0]), 1.0, 0.8425)


def test_a_tilted_run_is_read_against_the_aligned_run_of_its_own_folder_kind():
    assert ir.aligned_run("tilt_1deg_h8") == "tilt_0deg_h8"
    assert ir.aligned_run("tilt_0.27deg_h8") == "tilt_0deg_h8"
    assert ir.aligned_run("tilt_1deg_h4_edge") == "tilt_0deg_h4_edge"
    assert ir.aligned_run("tilt_1deg_h16_g0.15") is None


def test_the_fec_fp_ratio_skips_a_frustum_only_rerun(tmp_path, monkeypatch):
    """tilt_*_edge folders rerun only the frustum, so they have no FP to divide by."""
    import json
    both = {"results": {"fp": rows([(0.5, 1.0)]), "fec": rows([(0.5, 1.001)])}}
    fec_only = {"results": {"fec": rows([(0.5, 1.001)])}}
    for name, s in (("tilt_1deg_h8", both), ("tilt_1deg_h4_edge", fec_only)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "simulation_parameters.json").write_text(json.dumps(s))
    monkeypatch.setattr(ir, "RESULTS", tmp_path)
    lines = ir.tilted_ratio_section()
    assert [l.split()[0] for l in lines[2:]] == ["tilt_1deg_h8"]
    assert "+0.1000" in lines[2]
