"""
Handbook reference solutions for a rigid truncated cone (flat-ended cone, FEC)
and a rigid cylindrical flat punch (FP) indenting an elastic half-space.

Reference: V. L. Popov, M. Hess, E. Willert, Handbook of Contact Mechanics:
Exact Solutions of Axisymmetric Contact Problems (Springer, 2019),
doi:10.1007/978-3-662-58709-6
  - Sect. 2.3:   method of dimensionality reduction (MDR), Eqs. (2.6)-(2.17)
  - Sect. 2.5.1: cylindrical flat punch, Eqs. (2.18)-(2.22)
  - Sect. 2.5.9: truncated cone, Eqs. (2.71)-(2.76). The truncated-cone
                 solution was first published by Ejike (1969), as cited in
                 the handbook.

Conventions
-----------
- alpha is the cone half-angle measured from the indenter axis (paper
  convention). The handbook's slope angle theta is measured from the surface,
  so tan(theta) = cot(alpha).
- d, F and p are positive in compression; w is the downward surface
  displacement (handbook sign convention, w = d under a flat contact).
- E* = E / (1 - nu^2) for a rigid indenter (Eq. 2.1).
- Any consistent units (the FEM uses um, uN, MPa).
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

# Results are restricted to small strain: mean contact strain p_m / E*
# (= 2 d / (pi b) for a flat punch of radius b) of at most 5 %.
SMALL_STRAIN_LIMIT = 0.05


def reduced_modulus(E, nu):
    """Eq. (2.1) with a rigid indenter: E* = E / (1 - nu^2)."""
    return E / (1.0 - nu**2)


# ============================================================================
# Truncated cone (FEC), handbook Sect. 2.5.9
# ============================================================================

def profile(r, b, alpha):
    """Eq. (2.71): f(r) = 0 for r <= b, (r - b) cot(alpha) for r > b."""
    r = np.asarray(r, dtype=float)
    return np.where(r > b, (r - b) / np.tan(alpha), 0.0)


def depth_from_radius(a, b, alpha):
    """Eq. (2.72): d(a) = a cot(alpha) phi0, phi0 = arccos(b/a) (Eq. 2.73)."""
    return a / np.tan(alpha) * np.arccos(b / a)


def radius_from_depth(d, b, alpha):
    """Contact radius a >= b at depth d, by inverting Eq. (2.72)."""
    if d <= 0.0:
        return float(b)
    hi = 2.0 * b
    while depth_from_radius(hi, b, alpha) < d:
        hi *= 2.0
    return brentq(lambda a: depth_from_radius(a, b, alpha) - d, b, hi,
                  xtol=1e-15 * b, rtol=1e-15)


def force_from_radius(a, b, alpha, E_star):
    """Eq. (2.72): F(a) = E* cot(alpha) a^2 (phi0 + cos(phi0) sin(phi0))."""
    phi0 = np.arccos(b / a)
    return E_star / np.tan(alpha) * a**2 * (phi0 + np.cos(phi0) * np.sin(phi0))


def mean_contact_strain(d, b, alpha):
    """Mean contact strain p_m / E* at depth d: cot(alpha) (phi0 + cos(phi0) sin(phi0)) / pi (Eq. 2.72)."""
    phi0 = np.arccos(b / radius_from_depth(d, b, alpha))
    return (phi0 + np.cos(phi0) * np.sin(phi0)) / (np.pi * np.tan(alpha))


def small_strain_depth(b, strain=SMALL_STRAIN_LIMIT):
    """
    Largest depth with both punches at or below the mean-strain limit. The flat
    punch, with the smaller contact, reaches it first: 2 d / (pi b) = strain.
    """
    return 0.5 * np.pi * b * strain


def pressure(r, a, b, alpha, E_star):
    """
    Eq. (2.75): contact pressure p(r) = -sigma_zz(r, 0) at contact radius a.

    The integrands of Eq. (2.75) are singular at their lower limits. The
    substitutions x = b cosh(t) (r < b) and x = r cosh(u) (b < r < a) make
    them smooth. p is logarithmically singular at the flat-to-cone junction
    r = b (returned as inf) and zero from the contact edge r = a outward.
    """
    r_arr = np.atleast_1d(np.asarray(r, dtype=float))
    pref = E_star / (np.pi * np.tan(alpha))
    out = np.zeros_like(r_arr)
    T = np.arccosh(a / b)
    for i, ri in enumerate(r_arr):
        if ri < b:
            rho2 = (ri / b)**2
            # b dx / sqrt(x^2 - b^2) = b dt and arccos(b/x) = arctan(sinh t)
            f = lambda t: (1.0 + np.sinh(t) * np.arctan(np.sinh(t))) / np.sqrt(np.cosh(t)**2 - rho2)
            out[i] = pref * quad(f, 0.0, T, limit=200)[0]
        elif ri == b:
            out[i] = np.inf
        elif ri < a:
            # dx / sqrt(x^2 - r^2) = du
            f = lambda u: (b / np.sqrt((ri * np.cosh(u))**2 - b**2)
                           + np.arccos(b / (ri * np.cosh(u))))
            out[i] = pref * quad(f, 0.0, np.arccosh(a / ri), limit=200)[0]
    return out if np.ndim(r) else float(out[0])


def surface_displacement(r, a, b, alpha):
    """
    Downward surface displacement w(r) at contact radius a: w = d - f(r)
    inside the contact (Eq. 2.71), Eq. (2.76) outside it.
    """
    r_arr = np.atleast_1d(np.asarray(r, dtype=float))
    phi0 = np.arccos(b / a)
    d = depth_from_radius(a, b, alpha)
    out = np.empty_like(r_arr)
    for i, ri in enumerate(r_arr):
        if ri <= a:
            out[i] = d - float(profile(ri, b, alpha))
        else:
            # x = r sin(s): dx / sqrt(r^2 - x^2) = ds
            f = lambda s: ri * np.sin(s) * np.arccos(min(1.0, b / (ri * np.sin(s))))
            integral = quad(f, np.arcsin(b / ri), np.arcsin(a / ri), limit=200)[0]
            out[i] = 2.0 / (np.pi * np.tan(alpha)) * (a * phi0 * np.arcsin(a / ri) - integral)
    return out if np.ndim(r) else float(out[0])


def solution_at_depth(d, b, alpha, E, nu):
    """FEC quantities at depth d, with the FP values at the same depth."""
    E_star = reduced_modulus(E, nu)
    a = radius_from_depth(d, b, alpha)
    F = force_from_radius(a, b, alpha, E_star)
    F_fp = fp_force(d, b, E_star)
    p_mean = F / (np.pi * a**2)          # Eq. (2.74)
    p_mean_fp = F_fp / (np.pi * b**2)
    return {
        "d": d, "a": a, "a_over_b": a / b,
        "area_change": (a / b)**2 - 1.0,
        "F": F, "F_fp": F_fp, "F_ratio_minus_1": F / F_fp - 1.0,
        "p_mean": p_mean, "p_mean_fp": p_mean_fp, "dsigma_mean": p_mean / p_mean_fp - 1.0,
        "p_center": float(pressure(0.0, a, b, alpha, E_star)),
        "p_center_fp": float(fp_pressure(0.0, d, b, E_star)),
    }


# ============================================================================
# The flat-punch criterion along xi = d tan(alpha) / b
# ============================================================================
# With x = a / b, Eq. (2.72) makes xi, the area ratio and the load ratio at equal
# depth functions of x alone, so they hold for any b and alpha.

def xi_from_radius_ratio(x):
    """xi = d tan(alpha) / b = x arccos(1 / x), from Eq. (2.72)."""
    x = np.asarray(x, dtype=float)
    return x * np.arccos(1.0 / x)


def radius_ratio_from_xi(xi):
    """Contact radius ratio x = a / b at xi, by inverting xi_from_radius_ratio."""
    if xi <= 0.0:
        return 1.0
    hi = 2.0
    while xi_from_radius_ratio(hi) < xi:
        hi *= 2.0
    return brentq(lambda x: xi_from_radius_ratio(x) - xi, 1.0, hi, xtol=1e-15, rtol=1e-14)


def load_ratio(x):
    """F_FEC / F_FP at equal depth: (x / 2) (1 + cos(phi0) sin(phi0) / phi0), phi0 = arccos(1 / x)."""
    x = np.asarray(x, dtype=float)
    phi0 = np.arccos(1.0 / x)
    return 0.5 * x * (1.0 + np.cos(phi0) * np.sin(phi0) / phi0)


def xi_at_excess(quantity, excess):
    """xi at which the frustum's "area" or "load" exceeds the flat punch's by the fraction excess."""
    ratios = {"area": lambda x: x**2, "load": load_ratio}
    if quantity not in ratios:
        raise ValueError(f"quantity must be 'area' or 'load', not {quantity!r}")
    ratio = ratios[quantity]
    hi = 2.0
    while ratio(hi) - 1.0 < excess:
        hi *= 2.0
    # Solve in x - 1, which is small near the flat punch
    t = brentq(lambda t: ratio(1.0 + t) - 1.0 - excess, 1e-14, hi, xtol=1e-16, rtol=1e-13)
    return float(xi_from_radius_ratio(1.0 + t))


def half_angle_at_xi(xi, strain=SMALL_STRAIN_LIMIT):
    """Half-angle at which a depth at the mean-strain limit reaches xi (independent of b)."""
    return float(np.arctan(xi / small_strain_depth(1.0, strain)))


# ============================================================================
# Cylindrical flat punch (FP), handbook Sect. 2.5.1
# ============================================================================

def fp_force(d, b, E_star):
    """Eq. (2.20): F = 2 E* b d."""
    return 2.0 * E_star * b * d


def fp_pressure(r, d, b, E_star):
    """Eq. (2.22): p(r) = E* d / (pi sqrt(b^2 - r^2)) for r < b, zero outside."""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = E_star * d / (np.pi * np.sqrt(b**2 - r**2))
    return np.where(r < b, p, np.where(r == b, np.inf, 0.0))


def fp_surface_displacement(r, d, b):
    """Eq. (2.22): w = d for r <= b, (2d/pi) arcsin(b/r) for r > b."""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_out = 2.0 * d / np.pi * np.arcsin(np.minimum(1.0, b / r))
    return np.where(r <= b, d, w_out)


# ============================================================================
# Rounded edge, by the MDR (handbook Sect. 2.3); parabolic flat punch Sect. 2.5.14
# ============================================================================
# Flat land r <= r1, a circular arc of radius rho tangent to it, then the flank
# of half-angle alpha, or for alpha = 0 the flat punch's vertical wall. b stays
# the sharp-corner radius, where flank and face would meet: the dimension a
# profile of the probe measures. The handbook's closed form replaces the arc
# with a parabola, which is good only while the contact stays low on the arc.

def rounded_arc_limits(b, alpha, rho):
    """Radii where the arc starts on the land and ends on the flank (r2 = b for the flat punch)."""
    turn = 0.5 * np.pi - alpha
    r1 = b - rho * np.tan(0.5 * turn)
    return r1, r1 + rho * np.sin(turn)


def rounded_profile(r, b, alpha, rho):
    """Height f(r) of the punch surface above its land. A flat punch's stays at rho past its wall."""
    r = np.asarray(r, dtype=float)
    r1, r2 = rounded_arc_limits(b, alpha, rho)
    s = np.clip(r - r1, 0.0, r2 - r1)
    f = rho - np.sqrt(np.maximum(rho**2 - s**2, 0.0))
    return f + np.maximum(r - r2, 0.0) / np.tan(alpha) if alpha > 0.0 else f


def rounded_slope(r, b, alpha, rho):
    """Slope f'(r): zero on the land, s / sqrt(rho^2 - s^2) on the arc, cot(alpha) on the flank."""
    r = np.asarray(r, dtype=float)
    r1, r2 = rounded_arc_limits(b, alpha, rho)
    s = np.clip(r - r1, 0.0, r2 - r1)
    with np.errstate(divide="ignore"):
        arc = s / np.sqrt(np.maximum(rho**2 - s**2, 0.0))
    return np.where(r > r2, 1.0 / np.tan(alpha), arc) if alpha > 0.0 else arc


def _rounded_integrals(a, b, alpha, rho):
    """
    I0 = int_0^a f'(r) dr / sqrt(a^2 - r^2) and I2 = the same with (r/a)^2, with
    r = a sin(t) so that dr / sqrt(a^2 - r^2) = dt. The arc is numerical, the
    flank closed-form: the sharp frustum's arccos(b/a) terms of Eq. (2.72).
    """
    r1, r2 = rounded_arc_limits(b, alpha, rho)
    if a <= r1:
        return 0.0, 0.0
    t1, t2 = np.arcsin(r1 / a), np.arcsin(min(r2 / a, 1.0))
    slope = lambda t: float(rounded_slope(a * np.sin(t), b, alpha, rho))
    I0 = quad(slope, t1, t2, limit=400, epsabs=1e-12, epsrel=1e-9)[0]
    I2 = quad(lambda t: slope(t) * np.sin(t)**2, t1, t2, limit=400, epsabs=1e-12, epsrel=1e-9)[0]
    if a > r2:
        cot = 1.0 / np.tan(alpha)
        I0 += cot * (0.5 * np.pi - t2)
        I2 += cot * (0.25 * np.pi - 0.5 * t2 + 0.25 * np.sin(2.0 * t2))
    return I0, I2


def rounded_depth_from_radius(a, b, alpha, rho):
    """MDR: d(a) = g(a) = a int_0^a f'(r) dr / sqrt(a^2 - r^2) (Eq. 2.13 of the handbook's method)."""
    return a * _rounded_integrals(a, b, alpha, rho)[0]


def rounded_force_from_radius(a, b, alpha, rho, E_star):
    """MDR: F(a) = 2 E* int_0^a r^2 f'(r) dr / sqrt(a^2 - r^2)."""
    return 2.0 * E_star * a**2 * _rounded_integrals(a, b, alpha, rho)[1]


def rounded_radius_from_depth(d, b, alpha, rho):
    """Contact radius at depth d. A rounded flat punch's approaches its wall only as d grows without limit."""
    r1, _ = rounded_arc_limits(b, alpha, rho)
    if d <= 0.0:
        return float(r1)
    if alpha > 0.0:
        hi = 2.0 * b
        while rounded_depth_from_radius(hi, b, alpha, rho) < d:
            hi *= 2.0
    else:
        hi = b - 1e-6 * rho        # within this of the wall the depth is many times the strain limit's
        if rounded_depth_from_radius(hi, b, alpha, rho) < d:
            return float(hi)
    return brentq(lambda a: rounded_depth_from_radius(a, b, alpha, rho) - d, r1, hi,
                  xtol=1e-14 * b, rtol=1e-13)


def flank_engagement_depth(b, alpha, rho):
    """Depth at which a rounded frustum's contact leaves the arc for the flank. A sharp one's is zero."""
    return rounded_depth_from_radius(rounded_arc_limits(b, alpha, rho)[1], b, alpha, rho)


def rounded_solution_at_depth(d, b, alpha, rho, E_star):
    """Rounded punch at depth d, against the sharp flat punch of radius b that an analysis would assume."""
    a = rounded_radius_from_depth(d, b, alpha, rho)
    r1, r2 = rounded_arc_limits(b, alpha, rho)
    F = rounded_force_from_radius(a, b, alpha, rho, E_star)
    F_fp = fp_force(d, b, E_star)
    return {"d": d, "a": a, "land": r1, "arc_end": r2, "on_flank": bool(a > r2), "F": F, "F_fp_sharp": F_fp,
            "F_ratio_minus_1": F / F_fp - 1.0, "area_change": (a / b)**2 - 1.0}


def _rounded_equivalent_slope(x, b, alpha, rho):
    """g'(x) = I0(x) + x int f''(x sin t) sin(t) dt; f' is continuous, so the limits add no term."""
    r1, r2 = rounded_arc_limits(b, alpha, rho)
    if x <= r1:
        return 0.0
    t1, t2 = np.arcsin(r1 / x), np.arcsin(min(r2 / x, 1.0))

    def curvature(t):
        s = x * np.sin(t) - r1
        return rho**2 / max(rho**2 - s**2, 1e-30)**1.5 * np.sin(t)

    return _rounded_integrals(x, b, alpha, rho)[0] + x * quad(curvature, t1, t2, limit=200, epsabs=1e-11, epsrel=1e-8)[0]


def rounded_pressure(r, a, b, alpha, rho, E_star):
    """MDR: p(r) = (E*/pi) int_r^a g'(x) dx / sqrt(x^2 - r^2); finite everywhere, zero from the contact edge out."""
    r_arr = np.atleast_1d(np.asarray(r, dtype=float))
    r1, r2 = rounded_arc_limits(b, alpha, rho)
    breaks = [r2] if r1 < r2 < a else None
    out = np.zeros_like(r_arr)
    for i, ri in enumerate(r_arr):
        if ri >= a:
            continue
        if ri > r1:
            # x = r cosh(u): dx / sqrt(x^2 - r^2) = du
            f = lambda u: _rounded_equivalent_slope(ri * np.cosh(u), b, alpha, rho)
            pts = [np.arccosh(r2 / ri)] if breaks and ri < r2 else None
            out[i] = quad(f, 0.0, np.arccosh(a / ri), limit=100, points=pts, epsabs=1e-8, epsrel=1e-6)[0]
        else:
            f = lambda x: _rounded_equivalent_slope(x, b, alpha, rho) / np.sqrt(x**2 - ri**2)
            out[i] = quad(f, r1, a, limit=100, points=breaks, epsabs=1e-8, epsrel=1e-6)[0]
    out *= E_star / np.pi
    return out if np.ndim(r) else float(out[0])


def rounded_peak_pressure(a, b, alpha, rho, E_star):
    """Largest contact pressure at contact radius a and the radius where it occurs."""
    r1, _ = rounded_arc_limits(b, alpha, rho)
    lo = max(r1 - (a - r1), 0.0)
    radii = np.linspace(lo, a, 41)[:-1]
    p = rounded_pressure(radii, a, b, alpha, rho, E_star)
    i = int(np.argmax(p))
    res = minimize_scalar(lambda r: -rounded_pressure(r, a, b, alpha, rho, E_star),
                          bounds=(radii[max(i - 1, 0)], radii[min(i + 1, len(radii) - 1)]),
                          method="bounded", options={"xatol": 1e-4 * (a - lo)})
    return float(res.x), float(-res.fun)


# ============================================================================
# Tilted flat punch in full contact: depth d at the face centre, leading edge at phi = 0
# ============================================================================
# The surface w = d + r tan(theta) cos(phi) over the whole face superposes the
# flat punch and the rotated punch: linear, so the load does not see the tilt.

def tilted_fp_pressure(r, phi, d, theta, b, E_star):
    """p = (E*/pi) (d + 2 r tan(theta) cos(phi)) / sqrt(b^2 - r^2); negative means this contact cannot hold."""
    return E_star / np.pi * (d + 2.0 * np.tan(theta) * r * np.cos(phi)) / np.sqrt(b**2 - r**2)


def tilted_fp_moment(theta, b, E_star):
    """Moment holding the tilt, about the face centre: M = (4/3) E* b^3 tan(theta)."""
    return 4.0 / 3.0 * E_star * b**3 * np.tan(theta)


def tilted_fp_liftoff_depth(theta, b):
    """Centre depth below which the trailing edge lifts off: d = 2 b tan(theta)."""
    return 2.0 * b * np.tan(theta)


def tilted_fp_liftoff_angle(d, b):
    """Tilt at which the trailing edge lifts off at centre depth d."""
    return np.arctan(d / (2.0 * b))


def first_contact_offset(theta, b, alpha=0.0, rho=0.0):
    """
    Height of the face centre above the surface when the punch first touches.
    The point of the arc whose tangent is level at this tilt is lowest:
    r1 sin(theta) + rho (1 - cos(theta)); b sin(theta) for a sharp corner.
    """
    r1, _ = rounded_arc_limits(b, alpha, rho)
    return r1 * np.sin(theta) + rho * (1.0 - np.cos(theta))


def tilted_flank_width(phi, d, theta, b, alpha):
    """
    Estimate of a tilted frustum's flank contact at azimuth phi, in full contact:
    the sharp result a - b = b xi^2 / 2 with the depth and flank angle local to
    that side, since the edge's stress intensity goes as d + 2 b tan(theta) cos(phi).
    """
    d_local = max(d + 2.0 * b * np.tan(theta) * np.cos(phi), 0.0)
    return 0.5 * (d_local * np.tan(alpha + theta * np.cos(phi)))**2 / b


# ============================================================================
# Radial displacement, which the contact law leaves out (Harding & Sneddon 1945)
# ============================================================================

def radial_edge_displacement(d, nu):
    """Radial surface displacement at a flat punch's edge, Harding & Sneddon Eq. (3.3.5): -(1-2 nu) d / (pi (1-nu))."""
    return -(1.0 - 2.0 * nu) * d / (np.pi * (1.0 - nu))


def radial_load_excess(d, b, nu):
    """
    Estimate, not a solution, of the load the reference-gap law misses: the
    material at the edge came from radius b + |u_r|, so F / F_Sneddon - 1 = |u_r| / b.
    """
    return abs(radial_edge_displacement(d, nu)) / b


# ============================================================================
# Ring averages, to compare with the FEM's ring-averaged contact pressure
# ============================================================================

def ring_average(p, nodes, n=48):
    """
    Averages of the pressure p(r) over rings weighted by the hat functions of
    the nodes 0 = r_0 < r_1 < ... (piecewise linear, N_k(r_j) = 1 if j = k else 0):
        p_k = int p N_k r dr / int N_k r dr.
    The hats sum to one, so sum_k p_k 2 pi int N_k r dr is the load inside the
    last node. Each hat side is integrated by n-point Gauss-Legendre after
    r = lo + (hi - lo)(1 - cos(pi t))/2, which clusters the points at both ends
    and removes the inverse-square-root (flat punch) and logarithmic (frustum)
    singularities at r = b when b is a node.
    """
    nodes = np.asarray(nodes, dtype=float)
    x, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (x + 1.0)
    rise = 0.5 * (1.0 - np.cos(np.pi * t))            # N_{k+1} on [r_k, r_{k+1}]; N_k = 1 - rise
    weights = 0.25 * np.pi * np.sin(np.pi * t) * w     # dr/dt and the Gauss weights on [0, 1]
    width = np.diff(nodes)[:, None]
    r = nodes[:-1, None] + width * rise
    dr = width * weights
    p_r = np.reshape(p(r.ravel()), r.shape) * r * dr
    num, den = np.zeros(len(nodes)), np.zeros(len(nodes))
    num[:-1] += np.sum(p_r * (1.0 - rise), axis=1)
    num[1:] += np.sum(p_r * rise, axis=1)
    den[:-1] += np.sum(r * dr * (1.0 - rise), axis=1)
    den[1:] += np.sum(r * dr * rise, axis=1)
    return num / den


if __name__ == "__main__":
    b, alpha, E, nu = 10.728, np.radians(30.0), 200_000.0, 0.28
    print("Truncated cone, b = 10.728 um, alpha = 30 deg, steel (E = 200 GPa, nu = 0.28)")
    print(f"{'D (nm)':>7} {'a/b':>9} {'dA/A %':>8} {'F/F_FP-1 %':>11} {'dsig %':>8} "
          f"{'p(0) FEC':>9} {'p(0) FP':>9}")
    for d_nm in [168.5, 300, 500, 700, 842.5]:          # 1 % to 5 % mean contact strain
        s = solution_at_depth(d_nm * 1e-3, b, alpha, E, nu)
        print(f"{d_nm:7.1f} {s['a_over_b']:9.6f} {100*s['area_change']:8.4f} "
              f"{100*s['F_ratio_minus_1']:11.4f} {100*s['dsigma_mean']:8.3f} "
              f"{s['p_center']:9.1f} {s['p_center_fp']:9.1f}")
