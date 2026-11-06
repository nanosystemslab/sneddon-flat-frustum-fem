"""
Tests for the handbook truncated-cone (FEC) and flat-punch (FP) solutions.

Expected values come from outside the module: hand evaluation of the
handbook formulas at round arguments, the manuscript's Table 2 (audited
independently), the complete-cone and flat-punch limits, and Boussinesq's
point-load far field.
"""

import numpy as np
import pytest
from scipy.integrate import quad

import frustum_analytical as an

B = 10.728                 # um, probe flat-tip radius
ALPHA = np.radians(30.0)   # cone half-angle from the axis
E, NU = 200_000.0, 0.28    # MPa, steel
E_STAR = 200_000.0 / 0.9216  # E/(1 - nu^2) = 217013.89 MPa


def test_reduced_modulus_for_rigid_indenter():
    assert an.reduced_modulus(E, NU) == pytest.approx(217_013.888889, rel=1e-9)


def test_depth_and_load_at_twice_the_flat_radius():
    # a = 2b: phi0 = pi/3, cot(30 deg) = sqrt(3), by hand:
    # d = 2b sqrt(3) pi/3 = 3.6275987284 b
    # F = E* sqrt(3) (2b)^2 (pi/3 + sqrt(3)/4) = 10.2551974576 E* b^2
    a = 2.0 * B
    assert an.depth_from_radius(a, B, ALPHA) == pytest.approx(3.6275987284 * B, rel=1e-9)
    assert an.force_from_radius(a, B, ALPHA, E_STAR) == pytest.approx(
        10.2551974576 * E_STAR * B**2, rel=1e-9)


def test_radius_from_depth_inverts_depth_from_radius():
    for a_over_b in [1.0 + 1e-8, 1.0007, 1.032, 1.5, 3.0]:
        d = an.depth_from_radius(a_over_b * B, B, ALPHA)
        assert an.radius_from_depth(d, B, ALPHA) == pytest.approx(a_over_b * B, rel=1e-12)


def test_zero_depth_contact_radius_is_the_flat_radius():
    assert an.radius_from_depth(0.0, B, ALPHA) == B


def test_complete_cone_limit_when_flat_end_vanishes():
    # Handbook Sect. 2.5.2 (b = 0): d = (pi/2) a cot(alpha), F = (pi/2) E* cot(alpha) a^2
    a, b_tiny = 5.0, 1e-9
    cot = np.sqrt(3.0)
    assert an.depth_from_radius(a, b_tiny, ALPHA) == pytest.approx(np.pi / 2 * a * cot, rel=1e-8)
    assert an.force_from_radius(a, b_tiny, ALPHA, E_STAR) == pytest.approx(
        np.pi / 2 * E_STAR * cot * a**2, rel=1e-8)


def test_load_tends_to_flat_punch_as_contact_shrinks_to_flat_end():
    # FP limit, Eq. (2.20): F = 2 E* b d
    a = B * (1.0 + 1e-10)
    d = an.depth_from_radius(a, B, ALPHA)
    assert an.force_from_radius(a, B, ALPHA, E_STAR) / (2 * E_STAR * B * d) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("d_nm, p_center_fec, p_center_fp, dsigma_pct, a_over_b", [
    # Manuscript Table 2 (sigma_zz(0) = -p(0) in MPa, average-pressure deviation in %)
    (300, 1932, 1932, -0.02, 1.000),
    (1500, 9648, 9659, -0.54, 1.003),
    (3000, 19234, 19317, -2.10, 1.013),
    (4800, 30577, 30907, -5.11, 1.032),
])
def test_reproduces_manuscript_table_2(d_nm, p_center_fec, p_center_fp, dsigma_pct, a_over_b):
    s = an.solution_at_depth(d_nm * 1e-3, B, ALPHA, E, NU)
    assert s["p_center"] == pytest.approx(p_center_fec, abs=0.5)
    assert s["p_center_fp"] == pytest.approx(p_center_fp, abs=0.5)
    assert 100 * s["dsigma_mean"] == pytest.approx(dsigma_pct, abs=0.005)
    assert s["a_over_b"] == pytest.approx(a_over_b, abs=0.0005)


def test_contact_area_within_0p2_percent_up_to_831_nm():
    # Revision item 9: at 831 nm the area has grown 0.2 % (a/b = 1.000999)
    assert 100 * an.solution_at_depth(0.831, B, ALPHA, E, NU)["area_change"] == pytest.approx(0.1999, abs=2e-4)


def test_mean_contact_strain_at_700_nm():
    # p_m / E*: flat punch 2 d / (pi b) = 4.1539 %; the frustum spreads the load
    # over a slightly larger area (Table 2: -0.118 %), giving 4.1490 %
    assert an.mean_contact_strain(0.7, B, ALPHA) == pytest.approx(0.041490, abs=2e-6)


def test_flat_punch_reaches_the_5_percent_strain_limit_first_at_842_nm():
    # Flat punch: 2 d / (pi b) = 0.05 at d = 0.025 pi b = 842.575 nm. The
    # frustum's contact is a little larger there, so it stays just below 5 %.
    assert an.SMALL_STRAIN_LIMIT == 0.05
    d = an.small_strain_depth(B)
    assert d == pytest.approx(0.842575, abs=1e-6)
    assert 0.0499 < an.mean_contact_strain(d, B, ALPHA) < 0.05


def test_pressure_integrates_to_the_load():
    a = an.radius_from_depth(4.8, B, ALPHA)
    integrand = lambda r: 2 * np.pi * r * an.pressure(r, a, B, ALPHA, E_STAR)
    F_int = quad(integrand, 0.0, B, limit=400)[0] + quad(integrand, B, a, limit=400)[0]
    assert F_int == pytest.approx(an.force_from_radius(a, B, ALPHA, E_STAR), rel=1e-9)


def test_pressure_vanishes_at_the_contact_edge_and_beyond():
    a = an.radius_from_depth(4.8, B, ALPHA)
    p_mean = an.force_from_radius(a, B, ALPHA, E_STAR) / (np.pi * a**2)
    assert an.pressure(a * (1 - 1e-10), a, B, ALPHA, E_STAR) < 1e-3 * p_mean
    assert an.pressure(1.1 * a, a, B, ALPHA, E_STAR) == 0.0


def test_pressure_is_singular_at_the_flat_to_cone_junction():
    a = an.radius_from_depth(4.8, B, ALPHA)
    near = an.pressure(B * (1 - 1e-6), a, B, ALPHA, E_STAR)
    nearer = an.pressure(B * (1 - 1e-9), a, B, ALPHA, E_STAR)
    assert nearer > near > an.pressure(0.0, a, B, ALPHA, E_STAR)


def test_surface_displacement_is_continuous_at_the_contact_edge():
    a = an.radius_from_depth(4.8, B, ALPHA)
    inside = an.surface_displacement(a * (1 - 1e-12), a, B, ALPHA)
    outside = an.surface_displacement(a * (1 + 1e-12), a, B, ALPHA)
    assert outside == pytest.approx(inside, rel=1e-8)


def test_surface_displacement_inside_contact_follows_the_punch():
    a = an.radius_from_depth(4.8, B, ALPHA)
    d = 4.8
    assert an.surface_displacement(0.5 * B, a, B, ALPHA) == pytest.approx(d, rel=1e-12)
    r = 0.5 * (B + a)   # on the cone flank: w = d - (r - b) cot(alpha)
    assert an.surface_displacement(r, a, B, ALPHA) == pytest.approx(d - (r - B) * np.sqrt(3), rel=1e-12)


def test_surface_displacement_far_field_is_boussinesq():
    # Handbook Eq. (2.2): w -> F / (pi E* r) far from the contact
    a = an.radius_from_depth(4.8, B, ALPHA)
    F = an.force_from_radius(a, B, ALPHA, E_STAR)
    r = 300.0 * a
    assert an.surface_displacement(r, a, B, ALPHA) == pytest.approx(F / (np.pi * E_STAR * r), rel=1e-4)


def test_flat_punch_pressure_integrates_to_flat_punch_load():
    d = 0.7
    F_int = quad(lambda r: 2 * np.pi * r * an.fp_pressure(r, d, B, E_STAR), 0.0, B, limit=200)[0]
    assert F_int == pytest.approx(2 * E_STAR * B * d, rel=1e-8)


def test_flat_punch_surface_displacement():
    d = 0.7
    assert an.fp_surface_displacement(0.3 * B, d, B) == pytest.approx(d)
    # Eq. (2.22) at r = 2b: (2d/pi) arcsin(1/2) = d/3
    assert an.fp_surface_displacement(2 * B, d, B) == pytest.approx(d / 3, rel=1e-12)


def _hat_integrals(nodes, k, I0, I1):
    """
    int N_k f dr for the hat N_k of nodes[k], from antiderivatives I0 of f and
    I1 of r f: N_k = (r - r0)/(r1 - r0) rising, (r2 - r)/(r2 - r1) falling.
    """
    total = 0.0
    if k > 0:
        r0, r1 = nodes[k - 1], nodes[k]
        total += ((I1(r1) - I1(r0)) - r0 * (I0(r1) - I0(r0))) / (r1 - r0)
    if k < len(nodes) - 1:
        r1, r2 = nodes[k], nodes[k + 1]
        total += (r2 * (I0(r2) - I0(r1)) - (I1(r2) - I1(r1))) / (r2 - r1)
    return total


def _ring_area(nodes, k):
    """int N_k r dr: antiderivatives r^2/2 and r^3/3."""
    return _hat_integrals(nodes, k, lambda r: r**2 / 2, lambda r: r**3 / 3)


def test_ring_average_of_a_uniform_pressure_is_that_pressure():
    nodes = np.array([0.0, 0.3, 1.0, 2.5])
    assert an.ring_average(lambda r: np.full_like(r, 7.0), nodes) == pytest.approx(np.full(4, 7.0), rel=1e-12)


def test_ring_average_of_the_flat_punch_pressure_across_its_singular_edge():
    # Closed form from the antiderivatives of r / sqrt(b^2 - r^2) and
    # r^2 / sqrt(b^2 - r^2); the last hat ends at the edge, where p ~ (b - r)^(-1/2)
    d = 0.7
    nodes = B * np.array([0.0, 0.5, 0.9, 0.99, 0.999, 1.0])
    I0 = lambda r: -np.sqrt(B**2 - r**2)
    I1 = lambda r: 0.5 * B**2 * np.arcsin(r / B) - 0.5 * r * np.sqrt(B**2 - r**2)
    expected = [E_STAR * d / np.pi * _hat_integrals(nodes, k, I0, I1) / _ring_area(nodes, k)
                for k in range(len(nodes))]
    got = an.ring_average(lambda r: an.fp_pressure(r, d, B, E_STAR), nodes)
    assert got == pytest.approx(expected, rel=1e-9)


def test_ring_averages_add_up_to_the_frustum_load():
    # The hats sum to one, so the ring averages weighted by the ring areas add up
    # to the load, across the log singularity at r = b and the contact edge r = a
    a = an.radius_from_depth(4.8, B, ALPHA)
    nodes = np.array([0.0, 0.5 * B, 0.9 * B, 0.99 * B, B, 0.5 * (B + a), a, 1.1 * a])
    p = an.ring_average(lambda r: an.pressure(r, a, B, ALPHA, E_STAR), nodes)
    load = sum(2 * np.pi * p[k] * _ring_area(nodes, k) for k in range(len(nodes)))
    assert load == pytest.approx(an.force_from_radius(a, B, ALPHA, E_STAR), rel=1e-6)
    assert p[-1] == pytest.approx(0.0, abs=1e-6 * p[0])     # its hat is mostly outside the contact


# ----------------------------------------------------------------------------
# The flat-punch criterion along xi = D tan(alpha) / b
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("b, alpha_deg", [(B, 30.0), (50.0, 72.0), (1.0, 10.0)])
@pytest.mark.parametrize("x", [1.001, 1.1, 2.0, 20.0])
def test_xi_and_load_ratio_hold_for_any_probe(b, alpha_deg, x):
    # The handbook's own depth and load, at very different probes, must give the xi-only forms
    alpha = np.radians(alpha_deg)
    a = x * b
    d = an.depth_from_radius(a, b, alpha)
    assert an.xi_from_radius_ratio(x) == pytest.approx(d * np.tan(alpha) / b, rel=1e-12)
    assert an.load_ratio(x) == pytest.approx(
        an.force_from_radius(a, b, alpha, E_STAR) / an.fp_force(d, b, E_STAR), rel=1e-12)


def test_small_xi_expansions():
    # By hand: a - b = b xi^2 / 2, so area excess xi^2; load excess xi^2 / 6
    x = 1.0005
    xi = an.xi_from_radius_ratio(x)
    assert x - 1.0 == pytest.approx(xi**2 / 2, rel=1e-3)
    assert x**2 - 1.0 == pytest.approx(xi**2, rel=2e-3)
    assert an.load_ratio(x) - 1.0 == pytest.approx(xi**2 / 6, rel=2e-3)


def test_load_ratio_reaches_the_complete_cone():
    # Cone: F = (2/pi) E* cot(alpha) d^2 against F_FP = 2 E* b d, so the ratio is xi / pi
    x = 1e6
    assert an.load_ratio(x) == pytest.approx(an.xi_from_radius_ratio(x) / np.pi, rel=1e-5)


def test_xi_at_excess_for_area_against_a_direct_evaluation():
    # Area + 1 %: x = sqrt(1.01), then xi = x arccos(1/x), with no solver involved
    x = np.sqrt(1.01)
    assert an.xi_at_excess("area", 0.01) == pytest.approx(x * np.arccos(1.0 / x), rel=1e-9)


def test_xi_at_excess_for_load_returns_that_excess():
    xi = an.xi_at_excess("load", 0.01)
    x = an.radius_ratio_from_xi(xi)
    assert an.load_ratio(x) - 1.0 == pytest.approx(0.01, rel=1e-9)
    assert xi == pytest.approx(0.2475, abs=5e-4)


def test_xi_at_excess_rejects_an_unknown_quantity():
    with pytest.raises(ValueError):
        an.xi_at_excess("stiffness", 0.01)


def test_radius_ratio_from_xi_inverts_xi():
    for x in (1.0001, 1.01, 3.0, 50.0):
        assert an.radius_ratio_from_xi(an.xi_from_radius_ratio(x)) == pytest.approx(x, rel=1e-10)
    assert an.radius_ratio_from_xi(0.0) == 1.0


@pytest.mark.parametrize("strain", [0.01, 0.05])
def test_half_angle_at_xi_gives_that_excess_on_the_full_solution(strain):
    # At the half-angle returned, the FP's strain-limit depth must give a load excess of 1 %
    alpha = an.half_angle_at_xi(an.xi_at_excess("load", 0.01), strain)
    d = an.small_strain_depth(B, strain)
    assert an.solution_at_depth(d, B, alpha, E, NU)["F_ratio_minus_1"] == pytest.approx(0.01, rel=1e-8)


# ---------------------------------------------------------------------------
# Rounded edge: flat land, circular arc tangent to it, then the flank (or, for
# the flat punch, alpha = 0, the vertical wall). b stays the sharp-corner radius.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0.0, ALPHA])
def test_rounded_profile_starts_flat_and_ends_on_the_flank(alpha):
    rho = 0.2
    r1, r2 = an.rounded_arc_limits(B, alpha, rho)
    assert r1 == pytest.approx(B - rho * np.tan(0.5 * (0.5 * np.pi - alpha)), rel=1e-14)
    assert an.rounded_profile(r1, B, alpha, rho) == pytest.approx(0.0, abs=1e-14)
    assert an.rounded_slope(r1, B, alpha, rho) == pytest.approx(0.0, abs=1e-12)
    if alpha > 0.0:
        assert an.rounded_profile(r2, B, alpha, rho) == pytest.approx((r2 - B) / np.tan(alpha), rel=1e-12)
        assert an.rounded_slope(r2, B, alpha, rho) == pytest.approx(1.0 / np.tan(alpha), rel=1e-12)
    else:
        assert r2 == pytest.approx(B, rel=1e-14)


def test_rounded_profile_is_the_sharp_frustum_outside_the_arc():
    rho = 0.2
    r = np.array([0.0, 5.0, B + 1.0, B + 3.0])
    assert np.allclose(an.rounded_profile(r, B, ALPHA, rho), an.profile(r, B, ALPHA), atol=1e-13)


def test_rounded_frustum_tends_to_the_sharp_one_as_the_radius_vanishes():
    a = 11.0
    rho = 1e-6
    assert an.rounded_depth_from_radius(a, B, ALPHA, rho) == pytest.approx(an.depth_from_radius(a, B, ALPHA), rel=1e-5)
    assert an.rounded_force_from_radius(a, B, ALPHA, rho, E_STAR) == pytest.approx(
        an.force_from_radius(a, B, ALPHA, E_STAR), rel=1e-5)


def test_rounded_flat_punch_is_hertz_when_the_land_vanishes():
    # b = rho on the flat punch: r1 = 0 and the whole profile is a sphere of radius rho.
    # Exact sphere, handbook Sect. 2.5.6: d = (a/2) ln((R + a)/(R - a)),
    # F = E* [(a^2 + R^2)/2 ln((R + a)/(R - a)) - a R]
    R, a = 1.0, 0.4
    log = np.log((R + a) / (R - a))
    assert an.rounded_depth_from_radius(a, R, 0.0, R) == pytest.approx(0.5 * a * log, rel=1e-9)
    assert an.rounded_force_from_radius(a, R, 0.0, R, E_STAR) == pytest.approx(
        E_STAR * (0.5 * (a**2 + R**2) * log - a * R), rel=1e-9)


def test_rounded_flat_punch_follows_the_handbook_parabola_for_shallow_contact():
    # Handbook Eqs. (2.98)-(2.99), f = (r - b1)^2 / (2 R), land b1; good while a - b1 << R
    rho, a_excess = 1.0, 2e-3
    b1 = B - rho
    a = b1 + a_excess
    phi = np.arccos(b1 / a)
    d = a**2 / rho * (np.sin(phi) - phi * np.cos(phi))
    F = E_STAR * a**3 / (3.0 * rho) * (np.sin(phi) * (4.0 - np.cos(phi)**2) - 3.0 * phi * np.cos(phi))
    assert an.rounded_depth_from_radius(a, B, 0.0, rho) == pytest.approx(d, rel=1e-3)
    assert an.rounded_force_from_radius(a, B, 0.0, rho, E_STAR) == pytest.approx(F, rel=1e-3)


def test_rounded_frustum_and_flat_punch_with_one_land_coincide_until_the_arc_ends():
    # Same land and edge radius: identical surfaces up to the frustum's end of arc, so
    # identical contact, by the MDR depending only on f inside the contact
    rho = 0.2
    r1, r2 = an.rounded_arc_limits(B, ALPHA, rho)
    fp_b = r1 + rho                              # flat punch with the same land
    a = 0.5 * (r1 + r2)
    assert an.rounded_depth_from_radius(a, fp_b, 0.0, rho) == pytest.approx(
        an.rounded_depth_from_radius(a, B, ALPHA, rho), rel=1e-9)
    assert an.rounded_force_from_radius(a, fp_b, 0.0, rho, E_STAR) == pytest.approx(
        an.rounded_force_from_radius(a, B, ALPHA, rho, E_STAR), rel=1e-9)


@pytest.mark.parametrize("alpha", [0.0, ALPHA])
@pytest.mark.parametrize("rho", [0.05, 0.5])
def test_rounded_radius_from_depth_inverts_the_depth(alpha, rho):
    d = 0.8425
    a = an.rounded_radius_from_depth(d, B, alpha, rho)
    assert an.rounded_depth_from_radius(a, B, alpha, rho) == pytest.approx(d, rel=1e-8)
    r1, r2 = an.rounded_arc_limits(B, alpha, rho)
    assert a > r1


def test_rounded_flat_punch_never_reaches_its_wall():
    assert an.rounded_radius_from_depth(5.0, B, 0.0, 0.1) < B


def test_rounding_lowers_the_load_at_equal_depth():
    d = 0.8425
    sharp = an.fp_force(d, B, E_STAR)
    rounded = an.rounded_solution_at_depth(d, B, 0.0, 0.1, E_STAR)["F"]
    assert 0.98 * sharp < rounded < sharp


def test_rounded_flank_engagement_depth_is_where_the_contact_leaves_the_arc():
    rho = 0.1
    d_e = an.flank_engagement_depth(B, ALPHA, rho)
    r1, r2 = an.rounded_arc_limits(B, ALPHA, rho)
    assert an.rounded_radius_from_depth(d_e, B, ALPHA, rho) == pytest.approx(r2, rel=1e-9)


@pytest.mark.parametrize("alpha", [0.0, ALPHA])
def test_rounded_pressure_integrates_to_the_load(alpha):
    rho = 0.5
    a = an.rounded_radius_from_depth(0.8425, B, alpha, rho)
    F = an.rounded_force_from_radius(a, B, alpha, rho, E_STAR)
    # r = a sin(t) removes the inverse-square-root-free end at a and clusters near the edge
    t, w = np.polynomial.legendre.leggauss(200)
    r = a * np.sin(0.25 * np.pi * (t + 1.0))
    weights = 0.25 * np.pi * w * a * np.cos(0.25 * np.pi * (t + 1.0))
    p = an.rounded_pressure(r, a, B, alpha, rho, E_STAR)
    assert np.sum(2.0 * np.pi * r * p * weights) == pytest.approx(F, rel=2e-3)


def test_rounded_pressure_is_finite_and_vanishes_at_the_contact_edge():
    rho = 0.5
    a = an.rounded_radius_from_depth(0.8425, B, ALPHA, rho)
    r1, _ = an.rounded_arc_limits(B, ALPHA, rho)
    p = an.rounded_pressure(np.array([0.0, r1, 0.5 * (r1 + a), a * (1 - 1e-9), a * 1.01]), a, B, ALPHA, rho, E_STAR)
    assert np.all(np.isfinite(p))
    assert p[3] < 1e-2 * p[1]
    assert p[4] == 0.0


def test_rounded_peak_pressure_lies_inside_the_contact_and_above_the_centre():
    rho = 0.5
    a = an.rounded_radius_from_depth(0.8425, B, 0.0, rho)
    r_peak, p_peak = an.rounded_peak_pressure(a, B, 0.0, rho, E_STAR)
    assert 0.0 < r_peak < a
    assert p_peak > an.rounded_pressure(np.array([0.0]), a, B, 0.0, rho, E_STAR)[0]


# ---------------------------------------------------------------------------
# Tilted flat punch in full contact, depth d at the face centre
# ---------------------------------------------------------------------------

def test_tilted_fp_pressure_integrates_to_the_untilted_load_and_the_moment():
    d, theta = 0.8425, np.radians(1.0)
    t, wt = np.polynomial.legendre.leggauss(120)
    r = B * np.sin(0.25 * np.pi * (t + 1.0))
    wr = 0.25 * np.pi * wt * B * np.cos(0.25 * np.pi * (t + 1.0))
    phi = (np.arange(240) + 0.5) * 2.0 * np.pi / 240
    R, PHI = np.meshgrid(r, phi, indexing="ij")
    p = an.tilted_fp_pressure(R, PHI, d, theta, B, E_STAR)
    weight = R * wr[:, None] * (2.0 * np.pi / 240)
    assert np.sum(p * weight) == pytest.approx(an.fp_force(d, B, E_STAR), rel=1e-6)
    assert np.sum(p * R * np.cos(PHI) * weight) == pytest.approx(an.tilted_fp_moment(theta, B, E_STAR), rel=1e-6)


def test_tilted_fp_trailing_edge_lifts_off_at_its_depth():
    theta = np.radians(1.0)
    d = an.tilted_fp_liftoff_depth(theta, B)
    assert d == pytest.approx(2.0 * B * np.tan(theta), rel=1e-14)
    r = B * (1.0 - 1e-6)
    assert an.tilted_fp_pressure(r, np.pi, 1.001 * d, theta, B, E_STAR) > 0.0
    assert an.tilted_fp_pressure(r, np.pi, 0.999 * d, theta, B, E_STAR) < 0.0


def test_liftoff_tilt_at_the_strain_limit():
    # 842.5 nm: arctan(842.5 / (2 * 10728)) = 2.25 degrees
    assert np.degrees(an.tilted_fp_liftoff_angle(0.8425, B)) == pytest.approx(2.2486, abs=1e-3)


def test_first_contact_offset_is_the_height_of_the_face_centre():
    theta = np.radians(1.0)
    # The sharp corner, at b in the punch's frame, sits at w = -b sin(theta)
    assert an.first_contact_offset(theta, B) == pytest.approx(B * np.sin(theta), rel=1e-14)


def test_first_contact_offset_on_a_rounded_edge_is_the_lowest_point_of_the_arc():
    theta, rho = np.radians(2.0), 0.5
    r1, _ = an.rounded_arc_limits(B, ALPHA, rho)
    psi = np.linspace(0.0, 0.5 * np.pi - ALPHA, 200001)
    xp, zp = r1 + rho * np.sin(psi), rho * (1.0 - np.cos(psi))
    lowest = np.max(xp * np.sin(theta) - zp * np.cos(theta))
    assert an.first_contact_offset(theta, B, ALPHA, rho) == pytest.approx(lowest, rel=1e-9)


def test_tilted_flank_width_reduces_to_the_untilted_flank_and_is_wider_on_the_leading_side():
    d = 0.8425
    untilted = an.tilted_flank_width(0.0, d, 0.0, B, ALPHA)
    xi = d * np.tan(ALPHA) / B
    assert untilted == pytest.approx(0.5 * B * xi**2, rel=1e-12)
    theta = np.radians(1.0)
    assert (an.tilted_flank_width(0.0, d, theta, B, ALPHA) > untilted
            > an.tilted_flank_width(np.pi, d, theta, B, ALPHA) > 0.0)


# ---------------------------------------------------------------------------
# Radial displacement left out of the contact law (Harding & Sneddon 1945)
# ---------------------------------------------------------------------------

def test_radial_edge_displacement_at_the_strain_limit():
    assert an.radial_edge_displacement(0.8425, 0.28) == pytest.approx(-0.1639, abs=5e-5)
    assert an.radial_edge_displacement(0.8425, 0.5) == 0.0


def test_radial_load_estimate_is_the_inward_motion_over_the_radius():
    # F/F_Sneddon - 1 = |u_r| / b: +1.53 % at the strain limit, zero when incompressible
    assert an.radial_load_excess(0.8425, B, 0.28) == pytest.approx(0.0153, abs=5e-5)
    assert an.radial_load_excess(0.8425, B, 0.5) == 0.0
