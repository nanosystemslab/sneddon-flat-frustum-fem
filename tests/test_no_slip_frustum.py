"""
The frustum with no slip, by superposing infinitesimal flat punches (handbook
Sect. 2.6.1). Expected values are closed forms and the handbook's own results.
"""

import numpy as np
import pytest

import frustum_analytical as an
import no_slip_frustum as ns

NU = 0.28
XI_LIMIT = 842.5 * np.tan(np.radians(30.0)) / 10728.0


def test_stiffness_ratio_matches_handbook_eq_2_141():
    assert ns.stiffness_ratio(NU) == pytest.approx((1 - NU) * np.log(3 - 4 * NU) / (1 - 2 * NU), rel=1e-14)
    assert ns.stiffness_ratio(NU) == pytest.approx(1.0330, abs=5e-5)


def test_stiffness_ratio_is_one_when_incompressible():
    assert ns.stiffness_ratio(0.5) == 1.0


def test_incompressible_march_recovers_the_frictionless_handbook_solution():
    # eps = 0 at nu = 0.5, where stick and slip give the same contact
    xis = ns.xi_grid(XI_LIMIT, 150)
    x = ns.radius_ratio(xis, 0.5)
    assert x[-1] - 1.0 == pytest.approx(an.radius_ratio_from_xi(XI_LIMIT) - 1.0, rel=2e-3)


def test_no_slip_contact_at_the_strain_limit():
    xis = ns.xi_grid(XI_LIMIT, 300)
    x = ns.radius_ratio(xis, NU)
    assert 10728.0 * (x[-1] - 1.0) == pytest.approx(4.2, abs=0.1)
    assert ns.load_excess(xis, x)[-1] == pytest.approx(1.01e-4, rel=0.01)


def test_kernel_is_zero_at_and_inside_the_edge():
    kernel = ns._kernel_table(ns._oscillation_index(NU))
    assert np.all(kernel(np.array([0.5, 1.0 - 1e-9, 1.0])) == 0.0)
    assert kernel(np.array([1.5]))[0] > 0.0


def test_no_slip_contact_settles_with_the_grid():
    # the largest root, not the first one bracketed, so refining the grid moves the edge by < 0.1 nm
    edges = [10728.0 * (ns.radius_ratio(ns.xi_grid(XI_LIMIT, n), NU)[-1] - 1.0) for n in (300, 1200)]
    assert abs(edges[1] - edges[0]) < 0.1
    assert edges[1] == pytest.approx(4.2, abs=0.08)


def test_no_slip_lowers_the_contact_below_frictionless():
    xis = ns.xi_grid(0.25, 200)
    x = ns.radius_ratio(xis, NU)
    assert x[-1] - 1.0 < an.radius_ratio_from_xi(0.25) - 1.0
