"""
Tests for the convergence analysis of the Koa studies (analyze_convergence.py),
on synthetic data whose limits are known exactly.
"""

import json

import numpy as np
import pytest

import analyze_convergence as ac


@pytest.mark.parametrize("h, p", [([4.0, 2.0, 1.0], 1.5),          # edge size, ratio 2
                                  ([0.5, 0.3, 0.2], 4.0)])         # growth, uneven ratios
def test_power_law_limit_recovers_the_limit_and_order(h, p):
    h = np.array(h)
    limit, order = ac.power_law_limit(h, 1.0 + 0.03 * h**p)
    assert limit == pytest.approx(1.0, rel=1e-10)
    assert order == pytest.approx(p, rel=1e-8)


@pytest.mark.parametrize("F", [[1.02, 1.00, 1.01],      # oscillates
                               [1.03, 1.02, 1.00]])     # converges ever faster: no positive order
def test_power_law_limit_rejects_levels_no_power_law_fits(F):
    with pytest.raises(ValueError):
        ac.power_law_limit([4.0, 2.0, 1.0], F)


def test_inverse_domain_fit_recovers_the_infinite_domain_value():
    L = np.array([25.0, 50.0, 100.0, 200.0, 400.0])
    limit, slope = ac.extrapolate_inverse_L(L, 2.0 + 0.8 / L)
    assert limit == pytest.approx(2.0, rel=1e-12)
    assert slope == pytest.approx(0.8, rel=1e-12)


def _summary(L, h_um, growth, kappa0, F_error_rel_at_700nm):
    return {"geometry": {"L_factor": L}, "mesh": {"h_min_um": h_um, "growth": growth},
            "contact": {"kappa0": kappa0},
            "results": {"fp": [{"D_um": 0.1, "F_error_rel": 9.9},
                               {"D_um": 0.7, "F_error_rel": F_error_rel_at_700nm}]}}


def test_series_picks_one_study_ordered_from_coarse_to_fine():
    runs = {"h16": _summary(100, 0.016, 0.3, 1e3, 0.012),
            "h32": _summary(100, 0.032, 0.3, 1e3, 0.014),
            "L25": _summary(25, 0.008, 0.3, 1e3, 0.040),      # another study
            "h8": _summary(100, 0.008, 0.3, 1e3, 0.011)}
    h, err = ac.series(runs, vary="h_min_um", fixed={"L_factor": 100, "growth": 0.3, "kappa0": 1e3},
                       punch="fp", D_um=0.7, field="F_error_rel")
    assert list(h) == [0.032, 0.016, 0.008]
    assert list(err) == [0.014, 0.012, 0.011]


def test_series_leaves_out_runs_that_predate_a_measurement():
    # The frustum's contact edge is measured on rays only from the refinement round on
    runs = {f"h{h}": _summary(100, h, 0.3, 1e3, 0.01) for h in (0.004, 0.002, 0.001)}
    for name, edge in (("h0.002", 10.7391), ("h0.001", 10.7389)):
        runs[name]["results"]["fp"][1]["contact_edge_um"] = edge
    h, edges = ac.series(runs, "h_min_um", {"L_factor": 100}, "fp", 0.7, "contact_edge_um")
    assert list(h) == [0.002, 0.001]
    assert list(edges) == [10.7391, 10.7389]


def test_flank_band_runs_form_their_own_study():
    # Runs made before the band option have none; banded runs share L, growth
    # and kappa0 with the mesh study but must not join it
    runs = {"h4": _summary(100, 0.004, 0.3, 1e3, 0.011), "h2": _summary(100, 0.002, 0.3, 1e3, 0.010)}
    for h in (0.004, 0.002, 0.001):
        runs[f"band_h{h}"] = _summary(100, h, 0.3, 1e3, 0.009)
        runs[f"band_h{h}"]["mesh"]["band_um"] = 0.012
    h, _ = ac.series(runs, "h_min_um", ac.MESH, "fp", 0.7, "F_error_rel")
    assert list(h) == [0.004, 0.002]
    h, _ = ac.series(runs, "h_min_um", ac.BAND, "fp", 0.7, "F_error_rel")
    assert list(h) == [0.004, 0.002, 0.001]


def test_error_budget_recovers_what_remains_after_each_study():
    # Additive synthetic errors on top of a true FEM-vs-handbook discrepancy
    # of 1e-4: domain 0.8 / L, bulk grading 2 g^3, penalty -0.05 / kappa0
    err = lambda L, g, k: 1e-4 + 0.8 / L + 2.0 * g**3 - 0.05 / k
    runs = {f"L{L}": _summary(L, 0.008, 0.3, 1e3, err(L, 0.3, 1e3)) for L in (25, 50, 100, 200, 400)}
    runs |= {f"g{g}": _summary(100, 0.004, g, 1e3, err(100, g, 1e3)) for g in (0.5, 0.3, 0.2)}
    runs |= {f"k{k:g}": _summary(100, 0.008, 0.3, k, err(100, 0.3, k)) for k in (1e2, 1e4)}
    budget = ac.error_budget(runs, "fp", 0.7)
    assert budget["total"] == pytest.approx(err(100, 0.3, 1e3), rel=1e-12)
    assert budget["domain"] == pytest.approx(0.8 / 100, rel=1e-9)
    assert budget["domain_largest"] == pytest.approx(0.8 / 100, rel=1e-9)
    assert budget["grading"] == pytest.approx(2.0 * 0.3**3, rel=1e-9)
    assert budget["penalty"] == pytest.approx(-0.05 / 1e3, rel=1e-9)
    assert budget["residual"] == pytest.approx(1e-4, abs=1e-12)
    assert budget["residual_largest"] == pytest.approx(1e-4, abs=1e-12)


def test_load_runs_reads_every_summary(tmp_path):
    for name, L in [("dom_L25", 25.0), ("dom_L50", 50.0)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "simulation_parameters.json").write_text(
            json.dumps({"geometry": {"L_factor": L}, "results": {}}))
    (tmp_path / "unfinished").mkdir()                      # a task still running
    runs = ac.load_runs(tmp_path)
    assert sorted(runs) == ["dom_L25", "dom_L50"]
    assert runs["dom_L50"]["geometry"]["L_factor"] == 50.0
